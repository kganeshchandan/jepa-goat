#!/usr/bin/env python
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch import nn
from torch.utils.data import DataLoader

from jepa_goat_ml.data import JepaEpisodeDataset, latest_collection
from jepa_goat_ml.models import ActionConditionedJEPA, build_model_from_checkpoint
from jepa_goat_ml.utils import append_jsonl, load_checkpoint, resolve_device, set_seed, write_json


TARGETS = {
    "probe_pos": (0, 2),
    "object_pos": (2, 4),
    "object_angle": (4, 5),
    "target_pos": (5, 7),
    "target_angle": (7, 8),
    "distance_to_target": (8, 9),
}

STATE_NAMES = (
    "probe_x",
    "probe_y",
    "object_x",
    "object_y",
    "object_angle",
    "target_x",
    "target_y",
    "target_angle",
    "distance_to_target",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate frozen JEPA latents with linear probes.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, nargs="+", default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/probes/debug"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--preload-frames", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--resume-metrics", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    ckpt = load_checkpoint(args.checkpoint, device)
    train_args = ckpt["args"]
    data_dirs = args.data_dir or _checkpoint_data_dirs(train_args) or [latest_collection(Path("data"))]
    horizon = int(train_args.get("horizon", 5))
    image_size = int(train_args.get("image_size", 128))
    context_frames = int(train_args.get("context_frames", 1))
    latent_dim = int(train_args.get("latent_dim", 128))
    grayscale = bool(train_args.get("grayscale", False))

    train_ds = JepaEpisodeDataset(
        data_dirs,
        "train",
        horizon,
        image_size,
        context_frames=context_frames,
        grayscale=grayscale,
        preload_frames=args.preload_frames,
        seed=args.seed,
    )
    val_ds = JepaEpisodeDataset(
        data_dirs,
        "val",
        horizon,
        image_size,
        context_frames=context_frames,
        grayscale=grayscale,
        preload_frames=args.preload_frames,
        seed=args.seed,
    )
    train_loader = DataLoader(train_ds, **loader_kwargs(args, device, shuffle=True))
    val_loader = DataLoader(val_ds, **loader_kwargs(args, device, shuffle=False))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    epoch_metrics_path = args.out_dir / "metrics.jsonl"
    if epoch_metrics_path.exists() and not args.resume_metrics:
        epoch_metrics_path.unlink()

    model = build_model_from_checkpoint(ckpt).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    print(f"Probe device: {device}")
    print(f"Dataset: {len(train_ds)} train samples / {len(val_ds)} val samples")
    print(f"DataLoader workers: {args.num_workers}")
    print(f"Checkpoint: {args.checkpoint}")
    normalizer = StateNormalizer.from_dataset(train_ds).to(device)
    print(f"State normalizer scale: {normalizer.scale.detach().cpu().tolist()}")
    write_json(
        args.out_dir / "config.json",
        {
            "checkpoint": str(args.checkpoint),
            "data_dir": _jsonable_value(data_dirs),
            "device": args.device,
            "device_resolved": str(device),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
            "num_workers": args.num_workers,
            "prefetch_factor": args.prefetch_factor,
            "preload_frames": args.preload_frames,
            "horizon": horizon,
            "image_size": image_size,
            "context_frames": context_frames,
            "grayscale": grayscale,
            "latent_dim": latent_dim,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "max_train_batches": args.max_train_batches,
            "max_val_batches": args.max_val_batches,
            "state_names": STATE_NAMES,
            "normalizer_scale": normalizer.scale.detach().cpu().tolist(),
        },
    )
    probe = nn.Linear(latent_dim, 9).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=args.lr)
    for epoch in range(1, args.epochs + 1):
        train_loss = train_probe_epoch(
            model,
            probe,
            train_loader,
            opt,
            device,
            normalizer,
            args.max_train_batches,
            epoch,
            args.epochs,
        )
        print(f"epoch {epoch}/{args.epochs} probe_train_loss={train_loss:.6f}")
        append_jsonl(
            epoch_metrics_path,
            {
                "epoch": epoch,
                "time": time.time(),
                "probe_train_loss": train_loss,
            },
        )
    metrics = eval_probe(model, probe, val_loader, device, normalizer, args.max_val_batches)

    payload = {
        "checkpoint": str(args.checkpoint),
        "data_dir": _jsonable_value(data_dirs),
        "state_names": STATE_NAMES,
        "normalizer_scale": normalizer.scale.detach().cpu().tolist(),
        "metrics": metrics,
    }
    write_json(args.out_dir / "metrics.json", payload)
    print(payload)
    return 0


def train_probe_epoch(
    model: ActionConditionedJEPA,
    probe: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    normalizer: "StateNormalizer",
    max_batches: int | None,
    epoch: int,
    epochs: int,
) -> float:
    probe.train()
    total = len(loader) if max_batches is None else min(len(loader), max_batches)
    total_loss = 0.0
    batches = 0
    for idx, batch in enumerate(loader):
        frame = batch["frame_t"].to(device)
        y = normalizer.normalize(batch["state"].to(device))
        with torch.no_grad():
            z = model.encode_context(frame)
        pred = probe(z)
        loss = torch.nn.functional.mse_loss(pred, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach().cpu())
        batches += 1
        print_progress(f"probe {epoch}/{epochs}", batches, total, total_loss / batches)
        if max_batches is not None and idx + 1 >= max_batches:
            break
    print()
    return total_loss / max(1, batches)


@torch.no_grad()
def eval_probe(
    model: ActionConditionedJEPA,
    probe: nn.Module,
    loader: DataLoader,
    device: torch.device,
    normalizer: "StateNormalizer",
    max_batches: int | None,
) -> dict[str, dict[str, float]]:
    probe.eval()
    total_sq_norm = torch.zeros(9, device=device)
    total_abs_norm = torch.zeros(9, device=device)
    total_sq = torch.zeros(9, device=device)
    total_abs = torch.zeros(9, device=device)
    count = 0
    total = len(loader) if max_batches is None else min(len(loader), max_batches)
    for idx, batch in enumerate(loader):
        frame = batch["frame_t"].to(device)
        y = batch["state"].to(device)
        y_norm = normalizer.normalize(y)
        z = model.encode_context(frame)
        pred_norm = probe(z)
        pred = normalizer.denormalize(pred_norm)
        total_sq_norm += ((pred_norm - y_norm) ** 2).sum(dim=0)
        total_abs_norm += (pred_norm - y_norm).abs().sum(dim=0)
        total_sq += ((pred - y) ** 2).sum(dim=0)
        total_abs += (pred - y).abs().sum(dim=0)
        count += y.shape[0]
        print_progress(
            "probe val",
            idx + 1,
            total,
            float(total_sq_norm.sum().cpu()) / max(1, count),
        )
        if max_batches is not None and idx + 1 >= max_batches:
            break
    print()
    per_dim_mse_norm = (total_sq_norm / max(1, count)).detach().cpu()
    per_dim_mae_norm = (total_abs_norm / max(1, count)).detach().cpu()
    per_dim_mse = (total_sq / max(1, count)).detach().cpu()
    per_dim_mae = (total_abs / max(1, count)).detach().cpu()
    metrics = {}
    for name, span in TARGETS.items():
        metrics[name] = {
            "normalized_mse": float(per_dim_mse_norm[span[0] : span[1]].mean()),
            "normalized_mae": float(per_dim_mae_norm[span[0] : span[1]].mean()),
            "mse": float(per_dim_mse[span[0] : span[1]].mean()),
            "mae": float(per_dim_mae[span[0] : span[1]].mean()),
        }
    return metrics


class StateNormalizer:
    def __init__(self, scale: torch.Tensor) -> None:
        self.scale = scale

    @classmethod
    def from_dataset(cls, dataset: JepaEpisodeDataset) -> "StateNormalizer":
        width = _read_width(dataset)
        height = _read_height(dataset)
        scale = torch.tensor(
            [
                width,
                height,
                width,
                height,
                math.pi,
                width,
                height,
                math.pi,
                max(width, height),
            ],
            dtype=torch.float32,
        )
        return cls(scale)

    def to(self, device: torch.device) -> "StateNormalizer":
        self.scale = self.scale.to(device)
        return self

    def normalize(self, state: torch.Tensor) -> torch.Tensor:
        return state / self.scale

    def denormalize(self, state: torch.Tensor) -> torch.Tensor:
        return state * self.scale


def _read_width(dataset: JepaEpisodeDataset) -> float:
    config = _read_dataset_config(dataset)
    return float(config.get("width", 400))


def _read_height(dataset: JepaEpisodeDataset) -> float:
    config = _read_dataset_config(dataset)
    return float(config.get("height", 400))


def _read_dataset_config(dataset: JepaEpisodeDataset) -> dict[str, object]:
    import json

    run_path = dataset.data_dir / "run.json"
    if not run_path.exists():
        return {}
    return json.loads(run_path.read_text(encoding="utf-8")).get("config", {})


def _checkpoint_data_dirs(train_args: dict[str, object]) -> list[Path] | None:
    raw = train_args.get("data_dir")
    if raw is None:
        return None
    if isinstance(raw, list):
        return [Path(path) for path in raw]
    return [Path(str(raw))]


def _jsonable_value(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [_jsonable_value(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable_value(item) for item in value]
    return value


def print_progress(label: str, current: int, total: int, loss: float) -> None:
    width = 24
    ratio = current / max(1, total)
    filled = min(width, math.floor(width * ratio))
    bar = "#" * filled + "-" * (width - filled)
    print(f"\r{label:>10} [{bar}] {current}/{total} loss={loss:.6f}", end="", flush=True)


def loader_kwargs(
    args: argparse.Namespace,
    device: torch.device,
    shuffle: bool,
) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "batch_size": args.batch_size,
        "shuffle": shuffle,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    if args.num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = args.prefetch_factor
    return kwargs


if __name__ == "__main__":
    raise SystemExit(main())
