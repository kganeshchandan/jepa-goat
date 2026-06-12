#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import h5py
import numpy as np

from jepa_goat_ml.data import discover_episodes, normalize_data_dirs


ACTION_KEYS = ("up", "down", "left", "right")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pack one or more GOAT collection folders into a preprocessed HDF5 dataset."
    )
    parser.add_argument("--data-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Ignored for raw HDF5 storage; image resizing happens in the dataloader.",
    )
    parser.add_argument(
        "--grayscale",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Ignored for raw HDF5 storage; color conversion happens in the dataloader.",
    )
    parser.add_argument(
        "--compression",
        choices=("none", "gzip", "lzf"),
        default="gzip",
        help="Compression for metadata arrays. Raw PNG bytes are already compressed.",
    )
    parser.add_argument("--gzip-level", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.out.exists() and not args.overwrite:
        raise FileExistsError(f"{args.out} exists; pass --overwrite to replace it")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    episode_dirs = []
    for data_dir in normalize_data_dirs(args.data_dir):
        episode_dirs.extend(discover_episodes(data_dir))
    episode_dirs = sorted(episode_dirs)
    if not episode_dirs:
        raise FileNotFoundError("No episodes found")

    episodes = [load_episode(path) for path in episode_dirs]
    total_steps = sum(len(episode["steps"]) for episode in episodes)
    compression_kwargs = compression_options(args)

    with h5py.File(args.out, "w") as h5:
        h5.attrs["format"] = "jepa_goat_hdf5_raw_v1"
        h5.attrs["storage"] = "raw_png_bytes"
        h5.attrs["data_dirs_json"] = json.dumps([str(path) for path in args.data_dir])

        frame_png = h5.create_dataset(
            "frame_png",
            shape=(total_steps,),
            dtype=h5py.vlen_dtype(np.dtype("uint8")),
        )
        actions = h5.create_dataset(
            "actions",
            shape=(total_steps, 4),
            dtype="uint8",
            chunks=(min(8192, max(1, total_steps)), 4),
            **compression_kwargs,
        )
        states = h5.create_dataset(
            "states",
            shape=(total_steps, 9),
            dtype="float32",
            chunks=(min(8192, max(1, total_steps)), 9),
            **compression_kwargs,
        )
        steps_ds = h5.create_dataset("steps", shape=(total_steps,), dtype="int64")
        episode_starts = h5.create_dataset("episode_starts", shape=(len(episodes),), dtype="int64")
        episode_lengths = h5.create_dataset("episode_lengths", shape=(len(episodes),), dtype="int64")
        episode_ids = h5.create_dataset(
            "episode_ids",
            shape=(len(episodes),),
            dtype=h5py.string_dtype(encoding="utf-8"),
        )
        source_dirs = h5.create_dataset(
            "episode_source_dirs",
            shape=(len(episodes),),
            dtype=h5py.string_dtype(encoding="utf-8"),
        )
        episode_json = h5.create_dataset(
            "episode_json",
            shape=(len(episodes),),
            dtype=h5py.string_dtype(encoding="utf-8"),
        )
        steps_jsonl = h5.create_dataset(
            "steps_jsonl",
            shape=(len(episodes),),
            dtype=h5py.string_dtype(encoding="utf-8"),
        )

        cursor = 0
        started_at = time.time()
        last_progress_at = 0.0
        for episode_idx, episode in enumerate(episodes):
            episode_start = cursor
            episode_len = len(episode["steps"])
            episode_starts[episode_idx] = episode_start
            episode_lengths[episode_idx] = episode_len
            episode_ids[episode_idx] = episode["episode_id"]
            source_dirs[episode_idx] = str(episode["episode_dir"])
            episode_json[episode_idx] = episode["episode_json_text"]
            steps_jsonl[episode_idx] = episode["steps_jsonl_text"]
            episode_png: list[np.ndarray] = []
            episode_actions = np.empty((episode_len, 4), dtype=np.uint8)
            episode_states = np.empty((episode_len, 9), dtype=np.float32)
            episode_steps = np.empty((episode_len,), dtype=np.int64)
            for local_idx, row in enumerate(episode["steps"], start=1):
                frame_path = episode["episode_dir"] / row["frame_path"]
                write_idx = local_idx - 1
                episode_png.append(np.frombuffer(frame_path.read_bytes(), dtype=np.uint8))
                episode_actions[write_idx] = np.asarray(action_vector(row), dtype=np.uint8)
                episode_states[write_idx] = np.asarray(state_targets(row), dtype=np.float32)
                episode_steps[write_idx] = int(row["step"])
                cursor += 1
                now = time.time()
                should_update = (
                    cursor == 1
                    or cursor == total_steps
                    or now - last_progress_at >= 0.25
                )
                if should_update:
                    print_progress(
                        current=cursor,
                        total=total_steps,
                        episode_idx=episode_idx + 1,
                        num_episodes=len(episodes),
                        local_idx=local_idx,
                        episode_len=len(episode["steps"]),
                        started_at=started_at,
                    )
                    last_progress_at = now
            episode_slice = slice(episode_start, episode_start + episode_len)
            for offset, png_bytes in enumerate(episode_png):
                frame_png[episode_start + offset] = png_bytes
            actions[episode_slice] = episode_actions
            states[episode_slice] = episode_states
            steps_ds[episode_slice] = episode_steps
        print()

        h5.attrs["num_episodes"] = len(episodes)
        h5.attrs["num_steps"] = total_steps
    print(f"wrote: {args.out}")
    return 0


def compression_options(args: argparse.Namespace) -> dict[str, Any]:
    if args.compression == "none":
        return {}
    if args.compression == "gzip":
        return {"compression": "gzip", "compression_opts": args.gzip_level}
    return {"compression": "lzf"}


def load_episode(episode_dir: Path) -> dict[str, Any]:
    episode_json_text = (episode_dir / "episode.json").read_text(encoding="utf-8")
    steps_jsonl_text = (episode_dir / "steps.jsonl").read_text(encoding="utf-8")
    metadata = json.loads(episode_json_text)
    with (episode_dir / "steps.jsonl").open("r", encoding="utf-8") as f:
        steps = [json.loads(line) for line in f if line.strip()]
    return {
        "episode_dir": episode_dir,
        "episode_id": metadata["episode_id"],
        "episode_json_text": episode_json_text,
        "steps_jsonl_text": steps_jsonl_text,
        "steps": steps,
    }


def action_vector(row: dict[str, Any]) -> list[int]:
    keys = row["keys"]
    return [int(bool(keys[name])) for name in ACTION_KEYS]


def state_targets(row: dict[str, Any]) -> list[float]:
    probe = row["probe"]
    obj = row["object"]
    target = row["target"]
    return [
        float(probe["position"][0]),
        float(probe["position"][1]),
        float(obj["position"][0]),
        float(obj["position"][1]),
        float(obj["angle"]),
        float(target["position"][0]),
        float(target["position"][1]),
        float(target["rotation"]),
        float(row["distance_to_target"]),
    ]


def print_progress(
    current: int,
    total: int,
    episode_idx: int,
    num_episodes: int,
    local_idx: int,
    episode_len: int,
    started_at: float,
) -> None:
    width = 30
    elapsed = max(1e-6, time.time() - started_at)
    rate = current / elapsed
    remaining = max(0, total - current)
    eta = remaining / max(1e-6, rate)
    ratio = current / max(1, total)
    filled = min(width, int(width * ratio))
    bar = "#" * filled + "-" * (width - filled)
    print(
        "\r"
        f"hdf5 [{bar}] "
        f"{current}/{total} ({ratio * 100:5.1f}%) "
        f"{rate:6.1f} fps "
        f"eta {format_seconds(eta)} "
        f"episode {episode_idx}/{num_episodes} "
        f"frame {local_idx}/{episode_len}",
        end="",
        flush=True,
    )


def format_seconds(seconds: float) -> str:
    seconds = int(max(0, seconds))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m"
    return f"{minutes:02d}m{sec:02d}s"


if __name__ == "__main__":
    raise SystemExit(main())
