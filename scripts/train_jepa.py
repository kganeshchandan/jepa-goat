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

from jepa_goat_ml.data import JepaEpisodeDataset, JepaHdf5Dataset, latest_collection
from jepa_goat_ml.ema import update_ema
from jepa_goat_ml.models import ActionConditionedJEPA, build_model_from_args
from jepa_goat_ml.utils import append_jsonl, resolve_device, set_seed, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a ViT action-token JEPA on GOAT data.")
    parser.add_argument("--data-dir", type=Path, nargs="+", default=None)
    parser.add_argument("--hdf5-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/jepa/debug"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--context-frames", type=int, default=1)
    parser.add_argument("--grayscale", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--encoder-type", choices=("vit",), default="vit")
    parser.add_argument(
        "--predictor-type",
        choices=("action_tokens", "vit", "causal_next", "decoder_next", "transition_encoder", "lewm"),
        default="action_tokens",
    )
    parser.add_argument("--sample-mode", choices=("pair", "sequence", "skipped_decoder"), default=None)
    parser.add_argument("--frame-skip", type=int, default=1)
    parser.add_argument("--predict-frame-blocks", type=int, default=None)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--vit-depth", type=int, default=4)
    parser.add_argument("--vit-heads", type=int, default=4)
    parser.add_argument("--predictor-depth", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--encoder-dropout", type=float, default=0.0)
    parser.add_argument(
        "--encoder-projection",
        choices=("identity", "batchnorm"),
        default="batchnorm",
        help="Projection after ViT CLS before latent loss; batchnorm is LeWM-style.",
    )
    parser.add_argument("--predictor-dropout", type=float, default=None)
    parser.add_argument("--action-dim", type=int, default=4)
    parser.add_argument("--action-vocab-size", type=int, default=16)
    parser.add_argument(
        "--prediction-residual",
        choices=("add", "none"),
        default="none",
        help="Use the old context+delta residual prediction or force predictor-only output.",
    )
    parser.add_argument(
        "--target-encoder-mode",
        choices=("ema", "online"),
        default="online",
        help="Use EMA target encoder or same online encoder for future targets.",
    )
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--ema", type=float, default=0.0)
    parser.add_argument("--var-weight", type=float, default=0.0)
    parser.add_argument("--var-target", type=float, default=0.2)
    parser.add_argument(
        "--mse-weight",
        type=float,
        default=1.0,
        help="Weight for latent MSE prediction loss.",
    )
    parser.add_argument(
        "--contrastive-weight",
        type=float,
        default=0.0,
        help="Weight for batch InfoNCE loss between predicted and target latents.",
    )
    parser.add_argument(
        "--contrastive-temperature",
        type=float,
        default=0.1,
        help="Temperature for batch InfoNCE prediction loss.",
    )
    parser.add_argument("--sigreg-weight", type=float, default=0.1)
    parser.add_argument(
        "--sigreg-mode",
        choices=("epps_pulley", "sketch", "moment"),
        default="epps_pulley",
    )
    parser.add_argument("--sigreg-target-std", type=float, default=1.0)
    parser.add_argument("--sigreg-mean-weight", type=float, default=1.0)
    parser.add_argument("--sigreg-var-weight", type=float, default=1.0)
    parser.add_argument("--sigreg-cov-weight", type=float, default=0.05)
    parser.add_argument("--sigreg-sketches", type=int, default=256)
    parser.add_argument("--sigreg-max-frequency", type=float, default=3.0)
    parser.add_argument("--sigreg-t-min", type=float, default=-5.0)
    parser.add_argument("--sigreg-t-max", type=float, default=5.0)
    parser.add_argument("--sigreg-t-points", type=int, default=17)
    parser.add_argument(
        "--sigreg-on",
        choices=("context", "target", "pred", "both", "context_target", "all"),
        default="context_target",
        help="Which trainable latent batch gets the Gaussian SigReg penalty.",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=14)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--preload-frames", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--frame-cache-path",
        type=Path,
        default=None,
        help="Optional decoded-frame cache path/directory for raw HDF5 datasets.",
    )
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--resume-metrics", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.sample_mode is None:
        if args.predictor_type == "causal_next":
            args.sample_mode = "sequence"
        elif args.predictor_type in {"decoder_next", "transition_encoder", "lewm"}:
            args.sample_mode = "skipped_decoder"
        else:
            args.sample_mode = "pair"
    if args.sample_mode in {"sequence", "skipped_decoder"}:
        args.context_frames = 1
    if args.predictor_type == "causal_next" and args.sample_mode != "sequence":
        raise ValueError("--predictor-type causal_next requires --sample-mode sequence")
    if args.predictor_type in {"decoder_next", "transition_encoder", "lewm"}:
        if args.sample_mode != "skipped_decoder":
            raise ValueError(
                f"--predictor-type {args.predictor_type} requires --sample-mode skipped_decoder"
            )
        if args.predict_frame_blocks is None:
            if args.horizon % args.frame_skip != 0:
                raise ValueError(
                    f"--predictor-type {args.predictor_type} requires horizon divisible by frame_skip "
                    "when --predict-frame-blocks is not set"
                )
            args.predict_frame_blocks = args.horizon // args.frame_skip
        if args.horizon != args.predict_frame_blocks * args.frame_skip:
            raise ValueError(
                f"{args.predictor_type} expects horizon == predict_frame_blocks * frame_skip; "
                f"got horizon={args.horizon}, predict_frame_blocks={args.predict_frame_blocks}, "
                f"frame_skip={args.frame_skip}"
            )
    set_seed(args.seed)
    data_dirs = args.data_dir or ([] if args.hdf5_path is not None else [latest_collection(Path("data"))])
    device = resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "metrics.jsonl"
    if metrics_path.exists() and not args.resume_metrics:
        metrics_path.unlink()

    train_ds = build_dataset(args, data_dirs, "train")
    val_ds = build_dataset(args, data_dirs, "val")
    train_loader = DataLoader(
        train_ds,
        **loader_kwargs(args, device, shuffle=True),
    )
    val_loader = DataLoader(
        val_ds,
        **loader_kwargs(args, device, shuffle=False),
    )

    model = build_model_from_args(_jsonable_args(args)).to(device)
    optimizer = torch.optim.AdamW(
        list(model.context_encoder.parameters())
        + list(model.predictor.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )

    config = _jsonable_args(args) | {
        "data_dir": _jsonable_value(data_dirs),
        "hdf5_path": _jsonable_value(args.hdf5_path),
        "device_resolved": str(device),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "train_episodes": len(train_ds.episode_dirs),
        "val_episodes": len(val_ds.episode_dirs),
    }
    write_json(args.out_dir / "config.json", config)
    print_startup_summary(model, config)
    save_checkpoint(
        args.out_dir / "checkpoint_initial.pt",
        model,
        optimizer,
        args,
        0,
        {
            "epoch": 0,
            "train_loss": 0.0,
            "val_loss": 0.0,
            "train_pred_loss": 0.0,
            "val_pred_loss": 0.0,
            "train_prediction_objective_loss": 0.0,
            "val_prediction_objective_loss": 0.0,
            "train_contrastive_loss": 0.0,
            "val_contrastive_loss": 0.0,
            "train_sigreg_loss": 0.0,
            "val_sigreg_loss": 0.0,
        },
    )
    print(f"Saved initial checkpoint: {args.out_dir / 'checkpoint_initial.pt'}")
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
            target_encoder_mode=args.target_encoder_mode,
            sample_mode=args.sample_mode,
            var_weight=args.var_weight,
            var_target=args.var_target,
            mse_weight=args.mse_weight,
            contrastive_weight=args.contrastive_weight,
            contrastive_temperature=args.contrastive_temperature,
            sigreg_weight=args.sigreg_weight,
            sigreg_mode=args.sigreg_mode,
            sigreg_target_std=args.sigreg_target_std,
            sigreg_mean_weight=args.sigreg_mean_weight,
            sigreg_var_weight=args.sigreg_var_weight,
            sigreg_cov_weight=args.sigreg_cov_weight,
            sigreg_sketches=args.sigreg_sketches,
            sigreg_max_frequency=args.sigreg_max_frequency,
            sigreg_t_min=args.sigreg_t_min,
            sigreg_t_max=args.sigreg_t_max,
            sigreg_t_points=args.sigreg_t_points,
            sigreg_base_step=(epoch - 1) * max(1, len(train_loader)),
            sigreg_on=args.sigreg_on,
            max_batches=args.max_train_batches,
            label="train",
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            device,
            optimizer=None,
            ema=args.ema,
            target_encoder_mode=args.target_encoder_mode,
            sample_mode=args.sample_mode,
            var_weight=args.var_weight,
            var_target=args.var_target,
            mse_weight=args.mse_weight,
            contrastive_weight=args.contrastive_weight,
            contrastive_temperature=args.contrastive_temperature,
            sigreg_weight=args.sigreg_weight,
            sigreg_mode=args.sigreg_mode,
            sigreg_target_std=args.sigreg_target_std,
            sigreg_mean_weight=args.sigreg_mean_weight,
            sigreg_var_weight=args.sigreg_var_weight,
            sigreg_cov_weight=args.sigreg_cov_weight,
            sigreg_sketches=args.sigreg_sketches,
            sigreg_max_frequency=args.sigreg_max_frequency,
            sigreg_t_min=args.sigreg_t_min,
            sigreg_t_max=args.sigreg_t_max,
            sigreg_t_points=args.sigreg_t_points,
            sigreg_base_step=(epoch - 1) * max(1, len(val_loader)),
            sigreg_on=args.sigreg_on,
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
            "train_prediction_objective_loss": train_metrics["prediction_objective_loss"],
            "val_prediction_objective_loss": val_metrics["prediction_objective_loss"],
            "train_contrastive_loss": train_metrics["contrastive_loss"],
            "val_contrastive_loss": val_metrics["contrastive_loss"],
            "train_var_loss": train_metrics["var_loss"],
            "val_var_loss": val_metrics["var_loss"],
            "train_sigreg_loss": train_metrics["sigreg_loss"],
            "val_sigreg_loss": val_metrics["sigreg_loss"],
            "train_sigreg_mean_loss": train_metrics["sigreg_mean_loss"],
            "val_sigreg_mean_loss": val_metrics["sigreg_mean_loss"],
            "train_sigreg_var_loss": train_metrics["sigreg_var_loss"],
            "val_sigreg_var_loss": val_metrics["sigreg_var_loss"],
            "train_sigreg_cov_loss": train_metrics["sigreg_cov_loss"],
            "val_sigreg_cov_loss": val_metrics["sigreg_cov_loss"],
            "train_sigreg_sketch_loss": train_metrics["sigreg_sketch_loss"],
            "val_sigreg_sketch_loss": val_metrics["sigreg_sketch_loss"],
            "latent_variance": val_metrics["latent_variance"],
            "context_latent_variance": val_metrics["context_latent_variance"],
            "target_latent_variance": val_metrics["target_latent_variance"],
            "pred_latent_variance": val_metrics["pred_latent_variance"],
            "latent_norm": val_metrics["latent_norm"],
            "train_batches": train_metrics["batches"],
            "val_batches": val_metrics["batches"],
        }
        append_jsonl(metrics_path, row)
        save_checkpoint(args.out_dir / "checkpoint_latest.pt", model, optimizer, args, epoch, row)
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            save_checkpoint(args.out_dir / "checkpoint_best.pt", model, optimizer, args, epoch, row)
        if val_metrics["prediction_objective_loss"] < best_val_pred:
            best_val_pred = val_metrics["prediction_objective_loss"]
            save_checkpoint(args.out_dir / "checkpoint_best_pred.pt", model, optimizer, args, epoch, row)
        print(json.dumps(row, indent=2))
    return 0


def build_dataset(
    args: argparse.Namespace,
    data_dirs: list[Path],
    split: str,
):
    if args.hdf5_path is not None:
        return JepaHdf5Dataset(
            args.hdf5_path,
            split,
            args.horizon,
            image_size=args.image_size,
            context_frames=args.context_frames,
            grayscale=args.grayscale,
            preload_frames=args.preload_frames,
            frame_cache_path=args.frame_cache_path,
            sample_mode=args.sample_mode,
            frame_skip=args.frame_skip,
            predict_frame_blocks=args.predict_frame_blocks,
            seed=args.seed,
        )
    return JepaEpisodeDataset(
        data_dirs,
        split,
        args.horizon,
        args.image_size,
        context_frames=args.context_frames,
        grayscale=args.grayscale,
        preload_frames=args.preload_frames,
        sample_mode=args.sample_mode,
        frame_skip=args.frame_skip,
        predict_frame_blocks=args.predict_frame_blocks,
        seed=args.seed,
    )


def run_epoch(
    model: ActionConditionedJEPA,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    ema: float,
    target_encoder_mode: str,
    sample_mode: str,
    var_weight: float,
    var_target: float,
    mse_weight: float,
    contrastive_weight: float,
    contrastive_temperature: float,
    sigreg_weight: float,
    sigreg_mode: str,
    sigreg_target_std: float,
    sigreg_mean_weight: float,
    sigreg_var_weight: float,
    sigreg_cov_weight: float,
    sigreg_sketches: int,
    sigreg_max_frequency: float,
    sigreg_t_min: float,
    sigreg_t_max: float,
    sigreg_t_points: int,
    sigreg_base_step: int,
    sigreg_on: str,
    max_batches: int | None,
    label: str,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    if target_encoder_mode == "ema":
        model.target_encoder.eval()
    total_loss = 0.0
    total_pred_loss = 0.0
    total_prediction_objective_loss = 0.0
    total_contrastive_loss = 0.0
    total_var_loss = 0.0
    total_sigreg_loss = 0.0
    total_sigreg_mean_loss = 0.0
    total_sigreg_var_loss = 0.0
    total_sigreg_cov_loss = 0.0
    total_sigreg_sketch_loss = 0.0
    batches = 0
    context_chunks = []
    target_chunks = []
    pred_chunks = []

    total_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    for batch in loader:
        with torch.set_grad_enabled(training):
            if sample_mode == "sequence":
                actions = batch["actions"].to(device)
                frame_seq = batch["frame_seq"].to(device)
                pred_z, target_z, context_z = forward_sequence_batch(
                    model,
                    frame_seq,
                    actions,
                    target_encoder_mode,
                )
            elif sample_mode == "skipped_decoder":
                frame_seq = batch["frame_seq"].to(device)
                action_blocks = batch["action_blocks"].to(device)
                target_frame = batch.get("target_seq", batch["target_frame"]).to(device)
                pred_z, target_z, context_z = forward_skipped_decoder_batch(
                    model,
                    frame_seq,
                    action_blocks,
                    target_frame,
                    target_encoder_mode,
                )
            elif sample_mode == "pair":
                actions = batch["actions"].to(device)
                frame_t = batch["frame_t"].to(device)
                frame_tk = batch["frame_tk"].to(device)
                context_z = model.encode_context(frame_t)
                pred_z = model.predict_from_latents(context_z, actions)
                if target_encoder_mode == "online":
                    target_z = model.encode_context(frame_tk)
                elif target_encoder_mode == "ema":
                    with torch.no_grad():
                        target_z = model.encode_target(frame_tk)
                else:
                    raise ValueError(f"Unknown target_encoder_mode: {target_encoder_mode}")
            else:
                raise ValueError(f"Unknown sample_mode: {sample_mode}")
            pred_loss = F.mse_loss(pred_z, target_z)
            contrastive_loss = batch_contrastive_loss(
                pred_z,
                target_z,
                temperature=contrastive_temperature,
            )
            prediction_objective_loss = (
                mse_weight * pred_loss + contrastive_weight * contrastive_loss
            )
            context_for_reg = flatten_latents(context_z)
            target_for_reg = flatten_latents(target_z)
            pred_for_reg = flatten_latents(pred_z)
            var_loss = variance_loss(context_for_reg, var_target)
            sigreg_loss, sigreg_parts = selected_sigreg_loss(
                context_z=context_for_reg,
                target_z=target_for_reg,
                pred_z=pred_for_reg,
                mode=sigreg_mode,
                target_std=sigreg_target_std,
                mean_weight=sigreg_mean_weight,
                var_weight=sigreg_var_weight,
                cov_weight=sigreg_cov_weight,
                num_sketches=sigreg_sketches,
                max_frequency=sigreg_max_frequency,
                t_min=sigreg_t_min,
                t_max=sigreg_t_max,
                t_points=sigreg_t_points,
                global_step=sigreg_base_step + batches,
                apply_to=sigreg_on,
            )
            loss = prediction_objective_loss + var_weight * var_loss + sigreg_weight * sigreg_loss
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if target_encoder_mode == "ema":
                    update_ema(model.target_encoder, model.context_encoder, ema)
        total_loss += float(loss.detach().cpu())
        total_pred_loss += float(pred_loss.detach().cpu())
        total_prediction_objective_loss += float(prediction_objective_loss.detach().cpu())
        total_contrastive_loss += float(contrastive_loss.detach().cpu())
        total_var_loss += float(var_loss.detach().cpu())
        total_sigreg_loss += float(sigreg_loss.detach().cpu())
        total_sigreg_mean_loss += float(sigreg_parts["mean"].detach().cpu())
        total_sigreg_var_loss += float(sigreg_parts["var"].detach().cpu())
        total_sigreg_cov_loss += float(sigreg_parts["cov"].detach().cpu())
        total_sigreg_sketch_loss += float(sigreg_parts["sketch"].detach().cpu())
        context_chunks.append(flatten_latents(context_z).detach().cpu())
        target_chunks.append(flatten_latents(target_z).detach().cpu())
        pred_chunks.append(flatten_latents(pred_z).detach().cpu())
        batches += 1
        print_progress(label, batches, total_batches, total_loss / batches)
        if max_batches is not None and batches >= max_batches:
            break
    print()

    context_latents = torch.cat(context_chunks, dim=0)
    target_latents = torch.cat(target_chunks, dim=0)
    pred_latents = torch.cat(pred_chunks, dim=0)
    return {
        "loss": total_loss / max(1, batches),
        "pred_loss": total_pred_loss / max(1, batches),
        "prediction_objective_loss": total_prediction_objective_loss / max(1, batches),
        "contrastive_loss": total_contrastive_loss / max(1, batches),
        "var_loss": total_var_loss / max(1, batches),
        "sigreg_loss": total_sigreg_loss / max(1, batches),
        "sigreg_mean_loss": total_sigreg_mean_loss / max(1, batches),
        "sigreg_var_loss": total_sigreg_var_loss / max(1, batches),
        "sigreg_cov_loss": total_sigreg_cov_loss / max(1, batches),
        "sigreg_sketch_loss": total_sigreg_sketch_loss / max(1, batches),
        "latent_variance": float(target_latents.var(dim=0).mean()),
        "context_latent_variance": float(context_latents.var(dim=0).mean()),
        "target_latent_variance": float(target_latents.var(dim=0).mean()),
        "pred_latent_variance": float(pred_latents.var(dim=0).mean()),
        "latent_norm": float(target_latents.norm(dim=1).mean()),
        "batches": float(batches),
    }


def forward_sequence_batch(
    model: ActionConditionedJEPA,
    frame_seq: torch.Tensor,
    actions: torch.Tensor,
    target_encoder_mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if getattr(model, "predictor_type", "action_tokens") != "causal_next":
        raise ValueError("sample_mode='sequence' requires predictor_type='causal_next'")
    if target_encoder_mode == "online":
        return model.forward_sequence(frame_seq, actions)
    if target_encoder_mode != "ema":
        raise ValueError(f"Unknown target_encoder_mode: {target_encoder_mode}")

    batch, steps, channels, height, width = frame_seq.shape
    flat_context = frame_seq[:, :-1].reshape(batch * (steps - 1), channels, height, width)
    context_z = model.encode_context(flat_context).reshape(batch, steps - 1, model.latent_dim)
    with torch.no_grad():
        flat_target = frame_seq[:, 1:].reshape(batch * (steps - 1), channels, height, width)
        target_z = model.encode_target(flat_target).reshape(batch, steps - 1, model.latent_dim)
    pred_z = model.predictor(context_z, actions)
    pred_z = model.prediction_norm(pred_z)
    return pred_z, target_z, context_z


def forward_skipped_decoder_batch(
    model: ActionConditionedJEPA,
    frame_seq: torch.Tensor,
    action_blocks: torch.Tensor,
    target_frame: torch.Tensor,
    target_encoder_mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if getattr(model, "predictor_type", "action_tokens") not in {"decoder_next", "transition_encoder", "lewm"}:
        raise ValueError(
            "sample_mode='skipped_decoder' requires predictor_type='decoder_next' "
            "'transition_encoder', or 'lewm'"
        )
    if target_encoder_mode == "online":
        return model.forward_skipped_decoder(frame_seq, action_blocks, target_frame)
    if target_encoder_mode != "ema":
        raise ValueError(f"Unknown target_encoder_mode: {target_encoder_mode}")

    batch, steps, channels, height, width = frame_seq.shape
    flat = frame_seq.reshape(batch * steps, channels, height, width)
    context_z = model.encode_context(flat).reshape(batch, steps, model.latent_dim)
    with torch.no_grad():
        if target_frame.ndim == 5:
            target_flat = target_frame.reshape(batch * steps, channels, height, width)
            target_z = model.encode_target(target_flat).reshape(batch, steps, model.latent_dim)
        elif target_frame.ndim == 4:
            target_z = model.encode_target(target_frame)
        else:
            raise ValueError(
                f"Expected target_frame [B,C,H,W] or [B,T,C,H,W], got {tuple(target_frame.shape)}"
            )
    if target_frame.ndim == 5:
        pred_z = model.predictor.forward_sequence(context_z, action_blocks)
    else:
        pred_z = model.predictor(context_z, action_blocks)
    pred_z = model.prediction_norm(pred_z)
    return pred_z, target_z, context_z


def flatten_latents(latents: torch.Tensor) -> torch.Tensor:
    if latents.ndim == 2:
        return latents
    if latents.ndim == 3:
        return latents.reshape(latents.shape[0] * latents.shape[1], latents.shape[2])
    raise ValueError(f"Expected latent tensor [B,D] or [B,T,D], got {tuple(latents.shape)}")


def variance_loss(latents: torch.Tensor, target_std: float) -> torch.Tensor:
    if latents.shape[0] <= 1:
        return latents.new_tensor(0.0)
    std = torch.sqrt(latents.var(dim=0, unbiased=False) + 1e-4)
    return torch.mean(F.relu(target_std - std))


def batch_contrastive_loss(
    pred_z: torch.Tensor,
    target_z: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError(f"contrastive_temperature must be > 0, got {temperature}")
    pred = flatten_latents(pred_z)
    target = flatten_latents(target_z)
    if pred.shape != target.shape:
        raise ValueError(
            f"Contrastive loss needs matching pred/target shapes, got "
            f"{tuple(pred.shape)} and {tuple(target.shape)}"
        )
    if pred.shape[0] <= 1:
        return pred.new_tensor(0.0)
    pred = F.normalize(pred, dim=1)
    target = F.normalize(target, dim=1)
    logits = pred @ target.T / temperature
    labels = torch.arange(pred.shape[0], device=pred.device)
    return F.cross_entropy(logits, labels)


def selected_sigreg_loss(
    context_z: torch.Tensor,
    target_z: torch.Tensor,
    pred_z: torch.Tensor,
    mode: str,
    target_std: float,
    mean_weight: float,
    var_weight: float,
    cov_weight: float,
    num_sketches: int,
    max_frequency: float,
    t_min: float,
    t_max: float,
    t_points: int,
    global_step: int,
    apply_to: str,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    latent_groups = {
        "context": [context_z],
        "target": [target_z],
        "pred": [pred_z],
        "both": [context_z, pred_z],
        "context_target": [context_z, target_z],
        "all": [context_z, target_z, pred_z],
    }
    if apply_to in latent_groups:
        return average_sigreg_loss(
            latent_groups[apply_to],
            mode,
            target_std,
            mean_weight,
            var_weight,
            cov_weight,
            num_sketches,
            max_frequency,
            t_min,
            t_max,
            t_points,
            global_step,
        )
    raise ValueError(f"Unknown sigreg target: {apply_to}")


def average_sigreg_loss(
    latents: list[torch.Tensor],
    mode: str,
    target_std: float,
    mean_weight: float,
    var_weight: float,
    cov_weight: float,
    num_sketches: int,
    max_frequency: float,
    t_min: float,
    t_max: float,
    t_points: int,
    global_step: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    losses = []
    parts_list = []
    for index, latent in enumerate(latents):
        loss, parts = gaussian_sigreg_loss(
            latent,
            mode,
            target_std,
            mean_weight,
            var_weight,
            cov_weight,
            num_sketches,
            max_frequency,
            t_min,
            t_max,
            t_points,
            global_step + index,
        )
        losses.append(loss)
        parts_list.append(parts)
    count = len(losses)
    return sum(losses) / count, {
        "mean": sum(parts["mean"] for parts in parts_list) / count,
        "var": sum(parts["var"] for parts in parts_list) / count,
        "cov": sum(parts["cov"] for parts in parts_list) / count,
        "sketch": sum(parts["sketch"] for parts in parts_list) / count,
    }


def gaussian_sigreg_loss(
    latents: torch.Tensor,
    mode: str,
    target_std: float,
    mean_weight: float,
    var_weight: float,
    cov_weight: float,
    num_sketches: int,
    max_frequency: float,
    t_min: float,
    t_max: float,
    t_points: int,
    global_step: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if latents.shape[0] <= 1:
        zero = latents.new_tensor(0.0)
        return zero, {"mean": zero, "var": zero, "cov": zero, "sketch": zero}

    centered = latents - latents.mean(dim=0, keepdim=True)
    mean_loss = latents.mean(dim=0).pow(2).mean()

    variance = centered.var(dim=0, unbiased=False)
    target_var = target_std * target_std
    var_loss = (variance - target_var).pow(2).mean()

    if mode in {"epps_pulley", "sketch"}:
        sketch_loss = epps_pulley_sigreg_loss(
            latents,
            num_sketches=num_sketches,
            global_step=global_step,
            t_min=t_min,
            t_max=t_max,
            t_points=t_points,
        )
        zero = latents.new_tensor(0.0)
        return sketch_loss, {
            "mean": mean_loss,
            "var": var_loss,
            "cov": zero,
            "sketch": sketch_loss,
        }
    if mode != "moment":
        raise ValueError(f"Unknown SigReg mode: {mode}")

    cov = centered.T @ centered / latents.shape[0]
    dim = cov.shape[0]
    if dim <= 1:
        cov_loss = latents.new_tensor(0.0)
    else:
        off_diag = cov - torch.diag_embed(torch.diagonal(cov))
        cov_loss = off_diag.pow(2).sum() / (dim * (dim - 1))

    loss = mean_weight * mean_loss + var_weight * var_loss + cov_weight * cov_loss
    return loss, {"mean": mean_loss, "var": var_loss, "cov": cov_loss, "sketch": loss}


def gaussian_characteristic_sketch_loss(
    latents: torch.Tensor,
    target_std: float,
    num_sketches: int,
    max_frequency: float,
) -> torch.Tensor:
    if num_sketches <= 0:
        return latents.new_tensor(0.0)

    dim = latents.shape[1]
    directions = torch.randn(num_sketches, dim, device=latents.device, dtype=latents.dtype)
    directions = F.normalize(directions, dim=1)
    frequencies = torch.rand(num_sketches, device=latents.device, dtype=latents.dtype)
    frequencies = frequencies.mul(max_frequency).clamp_min(1e-6)
    probes = directions * frequencies.unsqueeze(1)

    projected = latents @ probes.T
    empirical_real = torch.cos(projected).mean(dim=0)
    empirical_imag = torch.sin(projected).mean(dim=0)
    gaussian_real = torch.exp(-0.5 * (target_std * frequencies).pow(2))

    return (empirical_real - gaussian_real).pow(2).mean() + empirical_imag.pow(2).mean()


def epps_pulley_sigreg_loss(
    x: torch.Tensor,
    num_sketches: int = 256,
    global_step: int = 0,
    t_min: float = -5.0,
    t_max: float = 5.0,
    t_points: int = 17,
) -> torch.Tensor:
    if x.ndim != 2:
        raise ValueError(f"SIGReg expects a 2D tensor [batch, dim], got {tuple(x.shape)}")
    if x.shape[0] <= 1 or num_sketches <= 0:
        return x.new_tensor(0.0)
    if t_points < 2:
        raise ValueError("sigreg_t_points must be at least 2")

    generator = torch.Generator(device=x.device)
    generator.manual_seed(int(global_step))

    projections = torch.randn(
        x.shape[1],
        num_sketches,
        generator=generator,
        device=x.device,
        dtype=x.dtype,
    )
    projections = F.normalize(projections, dim=0)
    z = x @ projections

    t = torch.linspace(t_min, t_max, t_points, device=x.device, dtype=x.dtype)
    empirical_cf = torch.exp(1j * z.unsqueeze(-1) * t).mean(dim=0)
    gaussian_cf = torch.exp(-0.5 * t.square())
    exp_f = torch.exp(-0.5 * t.square())
    squared_error = (empirical_cf - gaussian_cf).abs().square() * exp_f
    return x.shape[0] * torch.trapezoid(squared_error, t, dim=-1).mean()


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
