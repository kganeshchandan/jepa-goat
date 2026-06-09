from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset


ACTION_KEYS = ("up", "down", "left", "right")
ACTION_DIM = 2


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
        preload_frames: bool = False,
        train_fraction: float = 0.8,
        seed: int = 0,
    ) -> None:
        self.data_dirs = normalize_data_dirs(data_dir)
        self.data_dir = self.data_dirs[0]
        self.split = split
        self.horizon = horizon
        self.image_size = image_size
        self.context_frames = max(1, context_frames)
        self.preload_frames = preload_frames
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
        image = Image.open(path).convert("RGB")
        if self.image_size:
            image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        data = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        return data.view(image.height, image.width, 3).permute(2, 0, 1).contiguous()

    def _load_frame_stack(self, episode: EpisodeIndex, end_idx: int) -> torch.Tensor:
        start_idx = end_idx - self.context_frames + 1
        frames = [
            self._load_frame(episode.episode_dir / episode.steps[idx]["frame_path"])
            for idx in range(start_idx, end_idx + 1)
        ]
        return torch.cat(frames, dim=0)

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


def _print_progress(label: str, current: int, total: int) -> None:
    width = 28
    ratio = current / max(1, total)
    filled = min(width, int(width * ratio))
    bar = "#" * filled + "-" * (width - filled)
    print(f"\r{label:>11} [{bar}] {current}/{total}", end="", flush=True)


def _action_vector(row: dict[str, Any]) -> list[float]:
    keys = row["keys"]
    ax = float(keys["right"]) - float(keys["left"])
    ay = float(keys["down"]) - float(keys["up"])
    length = (ax * ax + ay * ay) ** 0.5
    if length > 0.0:
        ax /= length
        ay /= length
    return [ax, ay]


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
