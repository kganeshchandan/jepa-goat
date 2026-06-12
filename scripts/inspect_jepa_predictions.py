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
from jepa_goat_ml.models import build_model_from_checkpoint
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
    grayscale = bool(train_args.get("grayscale", False))
    sample_mode = str(train_args.get("sample_mode", "pair"))
    frame_skip = int(train_args.get("frame_skip", 1))
    predict_frame_blocks = train_args.get("predict_frame_blocks")
    if predict_frame_blocks is not None:
        predict_frame_blocks = int(predict_frame_blocks)

    dataset = JepaEpisodeDataset(
        data_dirs,
        args.split,
        horizon,
        image_size,
        context_frames=context_frames,
        grayscale=grayscale,
        sample_mode=sample_mode,
        frame_skip=frame_skip,
        predict_frame_blocks=predict_frame_blocks,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    model = build_model_from_checkpoint(ckpt).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    with torch.no_grad():
        for idx, batch in enumerate(loader):
            if idx >= args.num_samples:
                break
            if sample_mode == "sequence":
                actions = batch["actions"].to(device)
                frame_seq = batch["frame_seq"].to(device)
                pred_z_seq, target_z_seq, _ = model.forward_sequence(frame_seq, actions)
                per_step_mse = ((pred_z_seq - target_z_seq) ** 2).mean(dim=2).squeeze(0)
                latent_mse = float(per_step_mse.mean().cpu())
                final_latent_mse = float(per_step_mse[-1].cpu())
            elif sample_mode == "skipped_decoder":
                frame_seq = batch["frame_seq"].to(device)
                action_blocks = batch["action_blocks"].to(device)
                target_frame = batch["target_frame"].to(device)
                pred_z, target_z, _ = model.forward_skipped_decoder(
                    frame_seq,
                    action_blocks,
                    target_frame,
                )
                latent_mse = float(F.mse_loss(pred_z, target_z).cpu())
                final_latent_mse = latent_mse
                per_step_mse = None
            else:
                actions = batch["actions"].to(device)
                frame_t = batch["frame_t"].to(device)
                frame_tk = batch["frame_tk"].to(device)
                pred_z = model(frame_t, actions)
                target_z = encode_future_target(model, frame_tk)
                latent_mse = float(F.mse_loss(pred_z, target_z).cpu())
                final_latent_mse = latent_mse
                per_step_mse = None
            row = {
                "idx": idx,
                "episode_id": batch["meta"]["episode_id"][0],
                "step": int(batch["meta"]["step"].item()),
                "target_step": int(batch["meta"]["target_step"].item()),
                "latent_mse": latent_mse,
                "final_latent_mse": final_latent_mse,
                "distance_to_target": float(batch["state"][0, 8]),
            }
            if per_step_mse is not None:
                row["per_step_mse"] = [float(value) for value in per_step_mse.cpu()]
            print(json.dumps(row))
    return 0


def _checkpoint_data_dirs(train_args: dict[str, object]) -> list[Path] | None:
    raw = train_args.get("data_dir")
    if raw is None:
        return None
    if isinstance(raw, list):
        return [Path(path) for path in raw]
    return [Path(str(raw))]


def encode_future_target(model, frame_tk: torch.Tensor) -> torch.Tensor:
    if getattr(model, "target_encoder_mode", "ema") == "online":
        return model.encode_context(frame_tk)
    return model.encode_target(frame_tk)


if __name__ == "__main__":
    raise SystemExit(main())
