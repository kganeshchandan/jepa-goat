from __future__ import annotations

import json
import random
import time
from io import BytesIO
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import h5py
import torch
from PIL import Image
from torch.utils.data import Dataset


ACTION_KEYS = ("up", "down", "left", "right")
ACTION_DIM = 4


@dataclass(frozen=True)
class EpisodeIndex:
    episode_dir: Path
    episode_id: str
    steps: list[dict[str, Any]]


def latest_collection(root: Path = Path("data")) -> Path:
    runs = sorted(path for path in root.glob("collection_*") if (path / "run.json").exists())
    if not runs:
        raise FileNotFoundError(f"No collection_* runs with run.json found under {root}")
    return runs[-1]


def normalize_data_dirs(data_dirs: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(data_dirs, (str, Path)):
        return [Path(data_dirs)]
    paths = [Path(path) for path in data_dirs]
    if not paths:
        raise ValueError("At least one data collection directory is required")
    return paths


def discover_episodes(data_dir: Path) -> list[Path]:
    episodes_dir = data_dir / "episodes"
    if not episodes_dir.exists():
        raise FileNotFoundError(f"Missing episodes directory: {episodes_dir}")
    episodes = sorted(path for path in episodes_dir.iterdir() if path.is_dir())
    if not episodes:
        raise FileNotFoundError(f"No episodes found in {episodes_dir}")
    return episodes


def split_episode_dirs(
    data_dirs: str | Path | Sequence[str | Path],
    split: str,
    train_fraction: float = 0.8,
    seed: int = 0,
) -> list[Path]:
    episodes = []
    for data_dir in normalize_data_dirs(data_dirs):
        episodes.extend(discover_episodes(data_dir))
    shuffled = episodes[:]
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) == 1:
        return shuffled
    split_idx = max(1, min(len(shuffled) - 1, round(len(shuffled) * train_fraction)))
    if split == "train":
        return sorted(shuffled[:split_idx])
    if split == "val":
        return sorted(shuffled[split_idx:])
    if split == "all":
        return sorted(shuffled)
    raise ValueError(f"split must be train, val, or all; got {split!r}")


class JepaEpisodeDataset(Dataset):
    def __init__(
        self,
        data_dir: str | Path | Sequence[str | Path],
        split: str = "train",
        horizon: int = 5,
        image_size: int = 128,
        context_frames: int = 1,
        grayscale: bool = False,
        preload_frames: bool = False,
        frame_cache_path: str | Path | None = None,
        sample_mode: str = "pair",
        frame_skip: int = 1,
        predict_frame_blocks: int | None = None,
        train_fraction: float = 0.8,
        seed: int = 0,
    ) -> None:
        if sample_mode not in {"pair", "sequence", "skipped_decoder"}:
            raise ValueError(
                "sample_mode must be 'pair', 'sequence', or 'skipped_decoder', "
                f"got {sample_mode!r}"
            )
        if frame_skip < 1:
            raise ValueError(f"frame_skip must be >= 1, got {frame_skip}")
        self.data_dirs = normalize_data_dirs(data_dir)
        self.data_dir = self.data_dirs[0]
        self.split = split
        self.horizon = horizon
        self.frame_skip = frame_skip
        self.predict_frame_blocks = (
            predict_frame_blocks
            if predict_frame_blocks is not None
            else max(1, horizon // frame_skip)
        )
        if self.sample_mode_is_skipped(sample_mode):
            expected_horizon = self.predict_frame_blocks * self.frame_skip
            if horizon != expected_horizon:
                raise ValueError(
                    "skipped_decoder expects horizon == predict_frame_blocks * frame_skip; "
                    f"got horizon={horizon}, predict_frame_blocks={self.predict_frame_blocks}, "
                    f"frame_skip={self.frame_skip}"
                )
        self.image_size = image_size
        self.sample_mode = sample_mode
        self.context_frames = 1 if sample_mode in {"sequence", "skipped_decoder"} else max(1, context_frames)
        self.grayscale = grayscale
        self.preload_frames = preload_frames
        self.frame_cache_path = None if frame_cache_path is None else Path(frame_cache_path)
        self.frame_cache: dict[Path, torch.Tensor] = {}
        self.episode_dirs = split_episode_dirs(self.data_dirs, split, train_fraction, seed)
        self.episodes = [self._load_episode(path) for path in self.episode_dirs]
        self.samples: list[tuple[int, int]] = []
        for episode_idx, episode in enumerate(self.episodes):
            min_start = self.context_frames - 1
            max_start = len(episode.steps) - self.horizon
            for step_idx in range(min_start, max(0, max_start)):
                self.samples.append((episode_idx, step_idx))
        if not self.samples:
            raise ValueError(
                f"No samples for split={split}; need episodes longer than horizon={horizon}"
            )
        if self.preload_frames:
            self._preload_frames()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode_idx, step_idx = self.samples[index]
        episode = self.episodes[episode_idx]
        context_row = episode.steps[step_idx]
        target_row = episode.steps[step_idx + self.horizon]
        action_rows = episode.steps[step_idx : step_idx + self.horizon]
        if self.sample_mode == "skipped_decoder":
            frame_indices = [
                step_idx + block_idx * self.frame_skip
                for block_idx in range(self.predict_frame_blocks)
            ]
            target_indices = [
                step_idx + (block_idx + 1) * self.frame_skip
                for block_idx in range(self.predict_frame_blocks)
            ]
            frame_seq = self._load_frame_indices(episode, frame_indices)
            target_seq = self._load_frame_indices(episode, target_indices)
            action_blocks = []
            for block_idx in range(self.predict_frame_blocks):
                block_rows = action_rows[
                    block_idx * self.frame_skip : (block_idx + 1) * self.frame_skip
                ]
                action_blocks.append([_action_vector(row) for row in block_rows])
            state = _state_targets(target_row)
            return {
                "frame_seq": frame_seq,
                "action_blocks": torch.tensor(action_blocks, dtype=torch.float32),
                "target_frame": target_seq[-1],
                "target_seq": target_seq,
                "state": state,
                "meta": {
                    "episode_id": episode.episode_id,
                    "step": context_row["step"],
                    "target_step": target_row["step"],
                    "context_frames": self.context_frames,
                    "frame_skip": self.frame_skip,
                    "predict_frame_blocks": self.predict_frame_blocks,
                    "frame_path": context_row["frame_path"],
                    "target_frame_path": target_row["frame_path"],
                },
            }
        if self.sample_mode == "sequence":
            frame_seq = self._load_frame_sequence(episode, step_idx, step_idx + self.horizon)
            actions = torch.tensor([_action_vector(row) for row in action_rows], dtype=torch.float32)
            state = _state_targets(target_row)
            return {
                "frame_seq": frame_seq,
                "actions": actions,
                "state": state,
                "meta": {
                    "episode_id": episode.episode_id,
                    "step": context_row["step"],
                    "target_step": target_row["step"],
                    "context_frames": self.context_frames,
                    "frame_path": context_row["frame_path"],
                    "target_frame_path": target_row["frame_path"],
                },
            }
        frame_t = self._load_frame_stack(episode, step_idx)
        frame_tk = self._load_frame_stack(episode, step_idx + self.horizon)
        actions = torch.tensor([_action_vector(row) for row in action_rows], dtype=torch.float32)
        state = _state_targets(target_row)
        return {
            "frame_t": frame_t,
            "actions": actions,
            "frame_tk": frame_tk,
            "state": state,
            "meta": {
                "episode_id": episode.episode_id,
                "step": context_row["step"],
                "target_step": target_row["step"],
                "context_frames": self.context_frames,
                "frame_path": context_row["frame_path"],
                "target_frame_path": target_row["frame_path"],
            },
        }

    def _load_episode(self, episode_dir: Path) -> EpisodeIndex:
        metadata = json.loads((episode_dir / "episode.json").read_text(encoding="utf-8"))
        with (episode_dir / "steps.jsonl").open("r", encoding="utf-8") as f:
            steps = [json.loads(line) for line in f if line.strip()]
        return EpisodeIndex(episode_dir, metadata["episode_id"], steps)

    def _load_frame(self, path: Path) -> torch.Tensor:
        cached = self.frame_cache.get(path)
        if cached is not None:
            return cached.float() / 255.0
        data = self._read_frame_uint8(path)
        return data.float() / 255.0

    def _read_frame_uint8(self, path: Path) -> torch.Tensor:
        image = Image.open(path).convert("L" if self.grayscale else "RGB")
        if self.image_size:
            image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        data = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        channels = 1 if self.grayscale else 3
        return data.view(image.height, image.width, channels).permute(2, 0, 1).contiguous()

    def _load_frame_stack(self, episode: EpisodeIndex, end_idx: int) -> torch.Tensor:
        start_idx = end_idx - self.context_frames + 1
        frames = [
            self._load_frame(episode.episode_dir / episode.steps[idx]["frame_path"])
            for idx in range(start_idx, end_idx + 1)
        ]
        return torch.cat(frames, dim=0)

    def _load_frame_sequence(
        self,
        episode: EpisodeIndex,
        start_idx: int,
        end_idx: int,
    ) -> torch.Tensor:
        frames = [
            self._load_frame(episode.episode_dir / episode.steps[idx]["frame_path"])
            for idx in range(start_idx, end_idx + 1)
        ]
        return torch.stack(frames, dim=0)

    def _load_frame_indices(
        self,
        episode: EpisodeIndex,
        indices: list[int],
    ) -> torch.Tensor:
        frames = [
            self._load_frame(episode.episode_dir / episode.steps[idx]["frame_path"])
            for idx in indices
        ]
        return torch.stack(frames, dim=0)

    def _preload_frames(self) -> None:
        frame_paths = sorted(
            {
                episode.episode_dir / row["frame_path"]
                for episode in self.episodes
                for row in episode.steps
                if row.get("frame_path")
            }
        )
        update_every = max(1, len(frame_paths) // 100)
        for idx, path in enumerate(frame_paths, start=1):
            self.frame_cache[path] = self._read_frame_uint8(path)
            if idx == 1 or idx == len(frame_paths) or idx % update_every == 0:
                _print_progress(f"cache {self.split}", idx, len(frame_paths))
        print()
        total_bytes = sum(frame.numel() * frame.element_size() for frame in self.frame_cache.values())
        total_mb = total_bytes / (1024 * 1024)
        print(
            f"Preloaded {len(self.frame_cache)} {self.split} frames "
            f"as uint8 cache ({total_mb:.1f} MB)"
        )

    @staticmethod
    def sample_mode_is_skipped(sample_mode: str) -> bool:
        return sample_mode == "skipped_decoder"


class JepaHdf5Dataset(Dataset):
    def __init__(
        self,
        hdf5_path: str | Path,
        split: str = "train",
        horizon: int = 5,
        image_size: int = 128,
        context_frames: int = 1,
        grayscale: bool = False,
        preload_frames: bool = False,
        frame_cache_path: str | Path | None = None,
        sample_mode: str = "pair",
        frame_skip: int = 1,
        predict_frame_blocks: int | None = None,
        train_fraction: float = 0.8,
        seed: int = 0,
    ) -> None:
        if sample_mode not in {"pair", "sequence", "skipped_decoder"}:
            raise ValueError(
                "sample_mode must be 'pair', 'sequence', or 'skipped_decoder', "
                f"got {sample_mode!r}"
            )
        if frame_skip < 1:
            raise ValueError(f"frame_skip must be >= 1, got {frame_skip}")
        self.hdf5_path = Path(hdf5_path)
        self.split = split
        self.horizon = horizon
        self.image_size = image_size
        self.grayscale = grayscale
        self.preload_frames = preload_frames
        self.frame_cache_path = None if frame_cache_path is None else Path(frame_cache_path)
        self.sample_mode = sample_mode
        self.context_frames = 1 if sample_mode in {"sequence", "skipped_decoder"} else max(1, context_frames)
        self.frame_skip = frame_skip
        self.predict_frame_blocks = (
            predict_frame_blocks
            if predict_frame_blocks is not None
            else max(1, horizon // frame_skip)
        )
        if sample_mode == "skipped_decoder":
            expected_horizon = self.predict_frame_blocks * self.frame_skip
            if horizon != expected_horizon:
                raise ValueError(
                    "skipped_decoder expects horizon == predict_frame_blocks * frame_skip; "
                    f"got horizon={horizon}, predict_frame_blocks={self.predict_frame_blocks}, "
                    f"frame_skip={self.frame_skip}"
                )
        self._h5: h5py.File | None = None
        self.frame_cache: dict[int, torch.Tensor] | None = None
        with h5py.File(self.hdf5_path, "r") as h5:
            self.format = str(h5.attrs.get("format"))
            if self.format not in {"jepa_goat_hdf5_v1", "jepa_goat_hdf5_raw_v1"}:
                raise ValueError(f"Unsupported HDF5 format in {self.hdf5_path}")
            if self.format == "jepa_goat_hdf5_v1":
                self.image_size = int(h5.attrs["image_size"])
                self.grayscale = bool(h5.attrs["grayscale"])
            starts = [int(value) for value in h5["episode_starts"][:]]
            lengths = [int(value) for value in h5["episode_lengths"][:]]
            raw_ids = h5["episode_ids"][:]
            self.episode_ids = [
                value.decode("utf-8") if isinstance(value, bytes) else str(value)
                for value in raw_ids
            ]
        episode_indices = split_episode_indices(len(starts), split, train_fraction, seed)
        self.episode_starts = starts
        self.episode_lengths = lengths
        self.episode_indices = episode_indices
        self.samples: list[tuple[int, int]] = []
        for episode_idx in episode_indices:
            min_start = self.context_frames - 1
            max_start = lengths[episode_idx] - self.horizon
            for local_step in range(min_start, max(0, max_start)):
                self.samples.append((episode_idx, local_step))
        if not self.samples:
            raise ValueError(
                f"No samples for split={split}; need episodes longer than horizon={horizon}"
            )
        self.episode_dirs = [Path(self.episode_ids[idx]) for idx in episode_indices]
        if self.preload_frames:
            self._preload_frames()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        h5 = self.h5
        episode_idx, local_step = self.samples[index]
        base = self.episode_starts[episode_idx]
        global_step = base + local_step
        target_global = global_step + self.horizon
        action_rows = h5["actions"][global_step:target_global]
        state = torch.from_numpy(h5["states"][target_global]).float()
        episode_id = self.episode_ids[episode_idx]
        step_value = int(h5["steps"][global_step])
        target_step_value = int(h5["steps"][target_global])

        if self.sample_mode == "skipped_decoder":
            frame_indices = [
                global_step + block_idx * self.frame_skip
                for block_idx in range(self.predict_frame_blocks)
            ]
            target_indices = [
                global_step + (block_idx + 1) * self.frame_skip
                for block_idx in range(self.predict_frame_blocks)
            ]
            frame_seq = self._frames(frame_indices)
            target_seq = self._frames(target_indices)
            return {
                "frame_seq": frame_seq,
                "action_blocks": torch.from_numpy(
                    action_rows.reshape(
                        self.predict_frame_blocks,
                        self.frame_skip,
                        action_rows.shape[-1],
                    )
                ).float(),
                "target_frame": target_seq[-1],
                "target_seq": target_seq,
                "state": state,
                "meta": self._meta(
                    episode_id,
                    step_value,
                    target_step_value,
                    frame_skip=self.frame_skip,
                    predict_frame_blocks=self.predict_frame_blocks,
                ),
            }
        if self.sample_mode == "sequence":
            frame_seq = self._frames(list(range(global_step, target_global + 1)))
            return {
                "frame_seq": frame_seq,
                "actions": torch.from_numpy(action_rows).float(),
                "state": state,
                "meta": self._meta(episode_id, step_value, target_step_value),
            }
        frame_t = self._frame_stack(global_step)
        frame_tk = self._frame_stack(target_global)
        return {
            "frame_t": frame_t,
            "actions": torch.from_numpy(action_rows).float(),
            "frame_tk": frame_tk,
            "state": state,
            "meta": self._meta(episode_id, step_value, target_step_value),
        }

    @property
    def h5(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self.hdf5_path, "r")
        return self._h5

    def _frame(self, global_idx: int) -> torch.Tensor:
        if self.frame_cache is not None:
            return self.frame_cache[global_idx].float() / 255.0
        return self._read_frame_uint8(global_idx).float() / 255.0

    def _frames(self, global_indices: list[int]) -> torch.Tensor:
        frames = [self._frame(idx) for idx in global_indices]
        return torch.stack(frames, dim=0)

    def _frame_stack(self, end_global_idx: int) -> torch.Tensor:
        start_idx = end_global_idx - self.context_frames + 1
        frames = [self._frame(idx) for idx in range(start_idx, end_global_idx + 1)]
        return torch.cat(frames, dim=0)

    def _meta(
        self,
        episode_id: str,
        step: int,
        target_step: int,
        frame_skip: int | None = None,
        predict_frame_blocks: int | None = None,
    ) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "episode_id": episode_id,
            "step": step,
            "target_step": target_step,
            "context_frames": self.context_frames,
            "frame_path": "",
            "target_frame_path": "",
        }
        if frame_skip is not None:
            meta["frame_skip"] = frame_skip
        if predict_frame_blocks is not None:
            meta["predict_frame_blocks"] = predict_frame_blocks
        return meta

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

    def __del__(self) -> None:
        handle = getattr(self, "_h5", None)
        if handle is not None:
            handle.close()

    def _read_frame_uint8(self, global_idx: int) -> torch.Tensor:
        if self.format == "jepa_goat_hdf5_v1":
            return torch.from_numpy(self.h5["images"][global_idx])
        raw = self.h5["frame_png"][global_idx]
        image = Image.open(BytesIO(raw.tobytes())).convert("L" if self.grayscale else "RGB")
        if self.image_size:
            image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        data = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        channels = 1 if self.grayscale else 3
        return data.view(image.height, image.width, channels).permute(2, 0, 1).contiguous()

    def _preload_frames(self) -> None:
        frame_indices = self._cache_frame_indices()
        total = len(frame_indices)
        if self.frame_cache_path is not None:
            cache_path = self._split_frame_cache_path()
            if cache_path.exists():
                payload = torch.load(cache_path, map_location="cpu")
                cached_indices = [int(value) for value in payload["frame_indices"]]
                if cached_indices == frame_indices:
                    self.frame_cache = {
                        int(idx): frame
                        for idx, frame in zip(cached_indices, payload["frames"])
                    }
                    total_bytes = sum(
                        frame.numel() * frame.element_size()
                        for frame in self.frame_cache.values()
                    )
                    print(
                        f"Loaded {len(self.frame_cache)} {self.split} HDF5 frames "
                        f"from disk cache ({total_bytes / (1024 * 1024):.1f} MB): {cache_path}"
                    )
                    return
                print(f"Ignoring stale frame cache: {cache_path}")
        self.frame_cache = {}
        started_at = time.time()
        last_progress_at = 0.0
        for count, frame_idx in enumerate(frame_indices, start=1):
            self.frame_cache[frame_idx] = self._read_frame_uint8(frame_idx)
            now = time.time()
            if count == 1 or count == total or now - last_progress_at >= 0.25:
                _print_cache_progress(f"h5 cache {self.split}", count, total, started_at)
                last_progress_at = now
        print()
        total_bytes = sum(frame.numel() * frame.element_size() for frame in self.frame_cache.values())
        total_mb = total_bytes / (1024 * 1024)
        print(
            f"Preloaded {len(self.frame_cache)} {self.split} HDF5 frames "
            f"as uint8 cache ({total_mb:.1f} MB)"
        )
        if self.frame_cache_path is not None:
            cache_path = self._split_frame_cache_path()
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            frames = [self.frame_cache[idx] for idx in frame_indices]
            torch.save(
                {
                    "format": "jepa_goat_decoded_frame_cache_v1",
                    "hdf5_path": str(self.hdf5_path),
                    "split": self.split,
                    "image_size": self.image_size,
                    "grayscale": self.grayscale,
                    "frame_indices": frame_indices,
                    "frames": frames,
                },
                cache_path,
            )
            print(f"Saved decoded frame cache: {cache_path}")

    def _cache_frame_indices(self) -> list[int]:
        indices: set[int] = set()
        for episode_idx in self.episode_indices:
            start = self.episode_starts[episode_idx]
            length = self.episode_lengths[episode_idx]
            indices.update(range(start, start + length))
        return sorted(indices)

    def _split_frame_cache_path(self) -> Path:
        if self.frame_cache_path is None:
            raise ValueError("frame_cache_path is not set")
        if self.frame_cache_path.suffix:
            return self.frame_cache_path.with_name(
                f"{self.frame_cache_path.stem}_{self.split}{self.frame_cache_path.suffix}"
            )
        return self.frame_cache_path / (
            f"{self.hdf5_path.stem}_{self.split}_{self.image_size}_"
            f"{'gray' if self.grayscale else 'rgb'}.pt"
        )


def split_episode_indices(
    num_episodes: int,
    split: str,
    train_fraction: float = 0.8,
    seed: int = 0,
) -> list[int]:
    indices = list(range(num_episodes))
    random.Random(seed).shuffle(indices)
    if num_episodes == 1:
        selected = indices
    else:
        split_idx = max(1, min(num_episodes - 1, round(num_episodes * train_fraction)))
        if split == "train":
            selected = indices[:split_idx]
        elif split == "val":
            selected = indices[split_idx:]
        elif split == "all":
            selected = indices
        else:
            raise ValueError(f"split must be train, val, or all; got {split!r}")
    return sorted(selected)

def _print_progress(label: str, current: int, total: int) -> None:
    width = 28
    ratio = current / max(1, total)
    filled = min(width, int(width * ratio))
    bar = "#" * filled + "-" * (width - filled)
    print(f"\r{label:>11} [{bar}] {current}/{total}", end="", flush=True)


def _print_cache_progress(label: str, current: int, total: int, started_at: float) -> None:
    width = 28
    elapsed = max(1e-6, time.time() - started_at)
    rate = current / elapsed
    remaining = max(0, total - current)
    eta = remaining / max(1e-6, rate)
    ratio = current / max(1, total)
    filled = min(width, int(width * ratio))
    bar = "#" * filled + "-" * (width - filled)
    print(
        "\r"
        f"{label:>14} [{bar}] {current}/{total} "
        f"({ratio * 100:5.1f}%) {rate:6.1f} fps eta {_format_seconds(eta)}",
        end="",
        flush=True,
    )


def _format_seconds(seconds: float) -> str:
    seconds = int(max(0, seconds))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m"
    return f"{minutes:02d}m{sec:02d}s"


def _action_vector(row: dict[str, Any]) -> list[float]:
    keys = row["keys"]
    return [float(keys[name]) for name in ACTION_KEYS]


def _state_targets(row: dict[str, Any]) -> torch.Tensor:
    probe = row["probe"]
    obj = row["object"]
    target = row["target"]
    return torch.tensor(
        [
            probe["position"][0],
            probe["position"][1],
            obj["position"][0],
            obj["position"][1],
            obj["angle"],
            target["position"][0],
            target["position"][1],
            target["rotation"],
            row["distance_to_target"],
        ],
        dtype=torch.float32,
    )
