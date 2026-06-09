#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from jepa_goat_ml.data import JepaEpisodeDataset, latest_collection
from jepa_goat_ml.ema import update_ema
from jepa_goat_ml.models import ActionConditionedJEPA
from jepa_goat_ml.utils import append_jsonl, resolve_device, set_seed, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an action-conditioned JEPA on GOAT data.")
    parser.add_argument("--data-dir", type=Path, nargs="+", default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/jepa/debug"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--context-frames", type=int, default=1)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--ema", type=float, default=0.9)
    parser.add_argument("--var-weight", type=float, default=5.0)
    parser.add_argument("--var-target", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--preload-frames", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--resume-metrics", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    data_dirs = args.data_dir or [latest_collection(Path("data"))]
    device = resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "metrics.jsonl"
    if metrics_path.exists() and not args.resume_metrics:
        metrics_path.unlink()

    train_ds = JepaEpisodeDataset(
        data_dirs,
        "train",
        args.horizon,
        args.image_size,
        context_frames=args.context_frames,
        preload_frames=args.preload_frames,
        seed=args.seed,
    )
    val_ds = JepaEpisodeDataset(
        data_dirs,
        "val",
        args.horizon,
        args.image_size,
        context_frames=args.context_frames,
        preload_frames=args.preload_frames,
        seed=args.seed,
    )
    train_loader = DataLoader(
        train_ds,
        **loader_kwargs(args, device, shuffle=True),
    )
    val_loader = DataLoader(
        val_ds,
        **loader_kwargs(args, device, shuffle=False),
    )

    model = ActionConditionedJEPA(args.horizon, args.latent_dim, args.context_frames).to(device)
    optimizer = torch.optim.AdamW(
        list(model.context_encoder.parameters())
        + list(model.action_encoder.parameters())
        + list(model.predictor.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )

    config = _jsonable_args(args) | {
        "data_dir": _jsonable_value(data_dirs),
        "device_resolved": str(device),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "train_episodes": len(train_ds.episode_dirs),
        "val_episodes": len(val_ds.episode_dirs),
    }
    write_json(args.out_dir / "config.json", config)
    print_startup_summary(model, config)
    best_val = float("inf")
    best_val_pred = float("inf")

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            optimizer,
            ema=args.ema,
            var_weight=args.var_weight,
            var_target=args.var_target,
            max_batches=args.max_train_batches,
            label="train",
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            device,
            optimizer=None,
            ema=args.ema,
            var_weight=args.var_weight,
            var_target=args.var_target,
            max_batches=args.max_val_batches,
            label="val",
        )
        row = {
            "epoch": epoch,
            "time": time.time(),
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "train_pred_loss": train_metrics["pred_loss"],
            "val_pred_loss": val_metrics["pred_loss"],
            "train_var_loss": train_metrics["var_loss"],
            "val_var_loss": val_metrics["var_loss"],
            "latent_variance": val_metrics["latent_variance"],
            "context_latent_variance": val_metrics["context_latent_variance"],
            "target_latent_variance": val_metrics["target_latent_variance"],
            "latent_norm": val_metrics["latent_norm"],
            "train_batches": train_metrics["batches"],
            "val_batches": val_metrics["batches"],
        }
        append_jsonl(metrics_path, row)
        save_checkpoint(args.out_dir / "checkpoint_latest.pt", model, optimizer, args, epoch, row)
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            save_checkpoint(args.out_dir / "checkpoint_best.pt", model, optimizer, args, epoch, row)
        if val_metrics["pred_loss"] < best_val_pred:
            best_val_pred = val_metrics["pred_loss"]
            save_checkpoint(args.out_dir / "checkpoint_best_pred.pt", model, optimizer, args, epoch, row)
        print(json.dumps(row, indent=2))
    return 0


def run_epoch(
    model: ActionConditionedJEPA,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    ema: float,
    var_weight: float,
    var_target: float,
    max_batches: int | None,
    label: str,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_pred_loss = 0.0
    total_var_loss = 0.0
    batches = 0
    context_chunks = []
    target_chunks = []

    total_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    for batch in loader:
        frame_t = batch["frame_t"].to(device)
        frame_tk = batch["frame_tk"].to(device)
        actions = batch["actions"].to(device)
        with torch.set_grad_enabled(training):
            context_z = model.encode_context(frame_t)
            action_z = model.action_encoder(actions)
            pred_z = F.normalize(context_z + model.predictor(context_z, action_z), dim=1)
            with torch.no_grad():
                target_z = model.encode_target(frame_tk)
            pred_loss = F.mse_loss(pred_z, target_z)
            var_loss = variance_loss(context_z, var_target)
            loss = pred_loss + var_weight * var_loss
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                update_ema(model.target_encoder, model.context_encoder, ema)
        total_loss += float(loss.detach().cpu())
        total_pred_loss += float(pred_loss.detach().cpu())
        total_var_loss += float(var_loss.detach().cpu())
        context_chunks.append(context_z.detach().cpu())
        target_chunks.append(target_z.detach().cpu())
        batches += 1
        print_progress(label, batches, total_batches, total_loss / batches)
        if max_batches is not None and batches >= max_batches:
            break
    print()

    context_latents = torch.cat(context_chunks, dim=0)
    target_latents = torch.cat(target_chunks, dim=0)
    return {
        "loss": total_loss / max(1, batches),
        "pred_loss": total_pred_loss / max(1, batches),
        "var_loss": total_var_loss / max(1, batches),
        "latent_variance": float(target_latents.var(dim=0).mean()),
        "context_latent_variance": float(context_latents.var(dim=0).mean()),
        "target_latent_variance": float(target_latents.var(dim=0).mean()),
        "latent_norm": float(target_latents.norm(dim=1).mean()),
        "batches": float(batches),
    }


def variance_loss(latents: torch.Tensor, target_std: float) -> torch.Tensor:
    if latents.shape[0] <= 1:
        return latents.new_tensor(0.0)
    std = torch.sqrt(latents.var(dim=0, unbiased=False) + 1e-4)
    return torch.mean(F.relu(target_std - std))


def print_startup_summary(model: ActionConditionedJEPA, config: dict[str, object]) -> None:
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    total = sum(param.numel() for param in model.parameters())
    print("\nJEPA training configuration")
    print(json.dumps(config, indent=2))
    print(f"\nTraining device: {config['device_resolved']}")
    print(
        "Dataset: "
        f"{config['train_samples']} train samples / {config['val_samples']} val samples "
        f"from {config['train_episodes']} train episodes / {config['val_episodes']} val episodes"
    )
    print(f"Model parameters: {trainable:,} trainable / {total:,} total")
    print("\nModel architecture")
    print(model)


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


def print_progress(label: str, current: int, total: int, loss: float) -> None:
    width = 28
    ratio = current / max(1, total)
    filled = min(width, math.floor(width * ratio))
    bar = "#" * filled + "-" * (width - filled)
    message = f"\r{label:>5} [{bar}] {current}/{total} loss={loss:.6f}"
    print(message, end="", flush=True)


def save_checkpoint(
    path: Path,
    model: ActionConditionedJEPA,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    epoch: int,
    metrics: dict[str, float],
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "args": _jsonable_args(args),
            "epoch": epoch,
            "metrics": metrics,
        },
        path,
    )


def _jsonable_args(args: argparse.Namespace) -> dict[str, object]:
    result = {}
    for key, value in vars(args).items():
        result[key] = _jsonable_value(value)
    return result


def _jsonable_value(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [_jsonable_value(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable_value(item) for item in value]
    return value


if __name__ == "__main__":
    raise SystemExit(main())
