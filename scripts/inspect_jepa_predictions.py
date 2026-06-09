#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from jepa_goat_ml.data import JepaEpisodeDataset, latest_collection
from jepa_goat_ml.models import ActionConditionedJEPA
from jepa_goat_ml.utils import load_checkpoint, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect JEPA latent prediction errors.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, nargs="+", default=None)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    ckpt = load_checkpoint(args.checkpoint, device)
    train_args = ckpt["args"]
    data_dirs = args.data_dir or _checkpoint_data_dirs(train_args) or [latest_collection(Path("data"))]
    horizon = int(train_args.get("horizon", 5))
    image_size = int(train_args.get("image_size", 128))
    context_frames = int(train_args.get("context_frames", 1))
    latent_dim = int(train_args.get("latent_dim", 128))

    dataset = JepaEpisodeDataset(
        data_dirs, args.split, horizon, image_size, context_frames=context_frames
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    model = ActionConditionedJEPA(horizon, latent_dim, context_frames).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    with torch.no_grad():
        for idx, batch in enumerate(loader):
            if idx >= args.num_samples:
                break
            frame_t = batch["frame_t"].to(device)
            frame_tk = batch["frame_tk"].to(device)
            actions = batch["actions"].to(device)
            pred_z = model(frame_t, actions)
            target_z = model.encode_target(frame_tk)
            row = {
                "idx": idx,
                "episode_id": batch["meta"]["episode_id"][0],
                "step": int(batch["meta"]["step"].item()),
                "target_step": int(batch["meta"]["target_step"].item()),
                "latent_mse": float(F.mse_loss(pred_z, target_z).cpu()),
                "distance_to_target": float(batch["state"][0, 8]),
            }
            print(json.dumps(row))
    return 0


def _checkpoint_data_dirs(train_args: dict[str, object]) -> list[Path] | None:
    raw = train_args.get("data_dir")
    if raw is None:
        return None
    if isinstance(raw, list):
        return [Path(path) for path in raw]
    return [Path(str(raw))]


if __name__ == "__main__":
    raise SystemExit(main())
