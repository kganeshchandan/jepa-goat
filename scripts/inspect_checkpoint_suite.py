#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

import inspect_action_conditioning as action_inspect
import inspect_goal_similarity as goal_inspect
from jepa_goat_ml.models import build_model_from_checkpoint
from jepa_goat_ml.utils import append_jsonl, load_checkpoint, resolve_device, set_seed, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare initial/best/best_pred JEPA checkpoints with goal-similarity "
            "and action-conditioning diagnostics."
        )
    )
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, nargs="*", default=None)
    parser.add_argument("--episode-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--encoder", choices=("context", "target"), default="context")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--print-every", type=int, default=10)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    checkpoints = resolve_checkpoints(args)
    metadata = json.loads((args.episode_dir / "episode.json").read_text(encoding="utf-8"))
    steps = goal_inspect.read_steps(args.episode_dir)

    rows = []
    for label, checkpoint in checkpoints:
        row = inspect_checkpoint(
            label=label,
            checkpoint=checkpoint,
            episode_dir=args.episode_dir,
            metadata=metadata,
            steps=steps,
            stride=max(1, args.stride),
            encoder=args.encoder,
            device=device,
            seed=args.seed,
            print_every=args.print_every,
        )
        rows.append(row)

    print("\nCheckpoint comparison")
    print_table(rows)
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.out_dir / "summary.json", {"rows": rows})
        jsonl_path = args.out_dir / "checkpoint_suite.jsonl"
        if jsonl_path.exists():
            jsonl_path.unlink()
        for row in rows:
            append_jsonl(jsonl_path, row)
        print(f"wrote: {args.out_dir}")
    return 0


def resolve_checkpoints(args: argparse.Namespace) -> list[tuple[str, Path]]:
    if args.checkpoint:
        return [(path.stem.replace("checkpoint_", ""), path) for path in args.checkpoint]
    if args.run_dir is None:
        raise ValueError("Provide either --run-dir or one or more --checkpoint paths")
    names = ("initial", "best", "best_pred")
    checkpoints = [(name, args.run_dir / f"checkpoint_{name}.pt") for name in names]
    missing = [path for _, path in checkpoints if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing checkpoint(s): " + ", ".join(str(path) for path in missing)
        )
    return checkpoints


def inspect_checkpoint(
    label: str,
    checkpoint: Path,
    episode_dir: Path,
    metadata: dict[str, Any],
    steps: list[dict[str, Any]],
    stride: int,
    encoder: str,
    device: torch.device,
    seed: int,
    print_every: int,
) -> dict[str, Any]:
    ckpt = load_checkpoint(checkpoint, device)
    train_args = ckpt["args"]
    image_size = int(train_args.get("image_size", 128))
    context_frames = int(train_args.get("context_frames", 1))
    horizon = int(train_args.get("horizon", 5))
    latent_dim = int(train_args.get("latent_dim", 128))
    grayscale = bool(train_args.get("grayscale", False))
    predictor_type = str(train_args.get("predictor_type", "action_tokens"))
    frame_skip = int(train_args.get("frame_skip", 1))
    predict_frame_blocks = int(
        train_args.get("predict_frame_blocks", max(1, horizon // max(1, frame_skip)))
    )

    model = build_model_from_checkpoint(ckpt).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    goal_result = run_goal_similarity(
        model,
        checkpoint,
        episode_dir,
        metadata,
        steps,
        image_size,
        context_frames,
        latent_dim,
        grayscale,
        stride,
        encoder,
        device,
    )
    goal_summary = goal_result["summary"]
    action_result = run_action_conditioning(
        model,
        checkpoint,
        episode_dir,
        metadata,
        steps,
        image_size,
        context_frames,
        horizon,
        latent_dim,
        grayscale,
        predictor_type,
        frame_skip,
        predict_frame_blocks,
        stride,
        device,
        seed,
    )
    action_summary = action_result["summary"]

    print_checkpoint_details(
        label=label,
        checkpoint=checkpoint,
        epoch=int(ckpt.get("epoch", -1)),
        goal_summary=goal_summary,
        goal_rows=goal_result["rows"],
        action_summary=action_summary,
        action_rows=action_result["rows"],
        print_every=print_every,
    )

    return {
        "label": label,
        "checkpoint": str(checkpoint),
        "epoch": int(ckpt.get("epoch", -1)),
        "predictor_type": predictor_type,
        "horizon": horizon,
        "frame_skip": frame_skip,
        "predict_frame_blocks": predict_frame_blocks,
        "goal_time_corr": goal_summary["time_cosine_pearson"],
        "goal_distance_corr": goal_summary["distance_cosine_pearson"],
        "goal_cosine_gain": goal_summary["cosine_gain"],
        "goal_positive_delta_fraction": goal_summary["positive_delta_fraction"],
        "action_real_better_zero": action_summary["real_better_than_zero_fraction"],
        "action_real_better_shuffled": action_summary["real_better_than_shuffled_fraction"],
        "action_real_better_reversed": action_summary["real_better_than_reversed_fraction"],
        "action_real_better_all": action_summary["real_better_than_all_wrong_fraction"],
        "action_margin": action_summary["mean_real_margin_vs_wrong_best"],
        "candidate_pred_variance": action_summary["mean_candidate_pred_variance"],
    }


def run_goal_similarity(
    model,
    checkpoint: Path,
    episode_dir: Path,
    metadata: dict[str, Any],
    steps: list[dict[str, Any]],
    image_size: int,
    context_frames: int,
    latent_dim: int,
    grayscale: bool,
    stride: int,
    encoder: str,
    device: torch.device,
) -> dict[str, Any]:
    sampled_indices = goal_inspect.sample_indices(steps, stride, context_frames)
    final_row = steps[-1]
    final_frame = goal_inspect.load_frame_stack(
        episode_dir, steps, len(steps) - 1, image_size, context_frames, grayscale
    ).unsqueeze(0).to(device)
    ns = SimpleNamespace(
        checkpoint=checkpoint,
        stride=stride,
        encoder=encoder,
    )
    with torch.no_grad():
        goal_z = goal_inspect.encode_frame(model, final_frame, encoder)
        rows = []
        for idx in sampled_indices:
            row = steps[idx]
            frame = goal_inspect.load_frame_stack(
                episode_dir, steps, idx, image_size, context_frames, grayscale
            ).unsqueeze(0).to(device)
            z = goal_inspect.encode_frame(model, frame, encoder)
            rows.append(
                {
                    "episode_id": row["episode_id"],
                    "step": int(row["step"]),
                    "step_fraction": float(row["step"]) / max(1.0, float(final_row["step"])),
                    "cosine_to_goal": float(torch.nn.functional.cosine_similarity(z, goal_z).cpu()),
                    "distance_to_target": float(row["distance_to_target"]),
                    "angle_to_target": float(row["angle_to_target"]),
                    "success": bool(row["success"]),
                    "frame_path": row["frame_path"],
                }
            )
    summary = goal_inspect.summarize(
        rows, metadata, episode_dir, ns, image_size, context_frames, latent_dim, grayscale
    )
    return {"summary": summary, "rows": rows}


def run_action_conditioning(
    model,
    checkpoint: Path,
    episode_dir: Path,
    metadata: dict[str, Any],
    steps: list[dict[str, Any]],
    image_size: int,
    context_frames: int,
    horizon: int,
    latent_dim: int,
    grayscale: bool,
    predictor_type: str,
    frame_skip: int,
    predict_frame_blocks: int,
    stride: int,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    import random

    start_idx = max(0, context_frames - 1)
    sample_indices = list(range(start_idx, max(0, len(steps) - horizon), stride))
    if sample_indices and sample_indices[-1] != len(steps) - horizon - 1:
        sample_indices.append(len(steps) - horizon - 1)
    rng = random.Random(seed)
    rows = []
    with torch.no_grad():
        for idx in sample_indices:
            rows.append(
                action_inspect.evaluate_transition(
                    model,
                    steps,
                    episode_dir,
                    idx,
                    horizon,
                    image_size,
                    context_frames,
                    grayscale,
                    predictor_type,
                    frame_skip,
                    predict_frame_blocks,
                    device,
                    rng,
                )
            )
    ns = SimpleNamespace(checkpoint=checkpoint, stride=stride)
    summary = action_inspect.summarize(
        rows, metadata, episode_dir, ns, horizon, image_size, context_frames, latent_dim
    )
    return {"summary": summary, "rows": rows}


def print_checkpoint_details(
    label: str,
    checkpoint: Path,
    epoch: int,
    goal_summary: dict[str, Any],
    goal_rows: list[dict[str, Any]],
    action_summary: dict[str, Any],
    action_rows: list[dict[str, Any]],
    print_every: int,
) -> None:
    print("\n" + "=" * 88)
    print(f"Checkpoint: {label}  epoch={epoch}")
    print(f"path: {checkpoint}")
    print("-" * 88)
    goal_inspect.print_summary(goal_summary)
    goal_inspect.print_rows(goal_rows, print_every)
    print("-" * 88)
    action_inspect.print_summary(action_summary)
    action_inspect.print_rows(action_rows, print_every)


def print_table(rows: list[dict[str, Any]]) -> None:
    columns = [
        ("checkpoint", "label", 11),
        ("epoch", "epoch", 5),
        ("goal_t", "goal_time_corr", 8),
        ("goal_d", "goal_distance_corr", 8),
        ("gain", "goal_cosine_gain", 8),
        ("act>0", "action_real_better_zero", 7),
        ("act>shuf", "action_real_better_shuffled", 9),
        ("act>rev", "action_real_better_reversed", 8),
        ("act>all", "action_real_better_all", 8),
        ("margin", "action_margin", 9),
        ("pred_var", "candidate_pred_variance", 9),
    ]
    header = "  ".join(name.rjust(width) for name, _, width in columns)
    print(header)
    print("-" * len(header))
    for row in rows:
        cells = []
        for _, key, width in columns:
            value = row[key]
            if isinstance(value, float):
                cells.append(f"{value:>{width}.4f}")
            else:
                cells.append(f"{str(value):>{width}}")
        print("  ".join(cells))


if __name__ == "__main__":
    raise SystemExit(main())
