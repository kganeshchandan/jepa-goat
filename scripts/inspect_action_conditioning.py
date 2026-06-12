#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn.functional as F
from PIL import Image

from jepa_goat_ml.data import latest_collection
from jepa_goat_ml.models import ActionConditionedJEPA, build_model_from_checkpoint
from jepa_goat_ml.mpc import make_action_candidates
from jepa_goat_ml.utils import append_jsonl, load_checkpoint, resolve_device, set_seed, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check whether JEPA future prediction is sensitive to the action sequence."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episode-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--episode-id", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--print-every", type=int, default=10)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    rng = random.Random(args.seed)
    device = resolve_device(args.device)
    ckpt = load_checkpoint(args.checkpoint, device)
    train_args = ckpt["args"]
    image_size = int(train_args.get("image_size", 128))
    context_frames = int(train_args.get("context_frames", 1))
    horizon = int(train_args.get("horizon", 5))
    latent_dim = int(train_args.get("latent_dim", 128))
    grayscale = bool(train_args.get("grayscale", False))
    predictor_type = str(train_args.get("predictor_type", "action_tokens"))
    frame_skip = int(train_args.get("frame_skip", 1))
    predict_frame_blocks = int(train_args.get("predict_frame_blocks", max(1, horizon // max(1, frame_skip))))
    episode_dir = resolve_episode_dir(args)

    model = build_model_from_checkpoint(ckpt).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    metadata = json.loads((episode_dir / "episode.json").read_text(encoding="utf-8"))
    steps = read_steps(episode_dir)
    start_idx = max(0, context_frames - 1)
    sample_indices = list(range(start_idx, max(0, len(steps) - horizon), max(1, args.stride)))
    if sample_indices and sample_indices[-1] != len(steps) - horizon - 1:
        sample_indices.append(len(steps) - horizon - 1)

    rows = []
    with torch.no_grad():
        for idx in sample_indices:
            row = evaluate_transition(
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
            rows.append(row)

    summary = summarize(rows, metadata, episode_dir, args, horizon, image_size, context_frames, latent_dim)
    print_summary(summary)
    print_rows(rows, args.print_every)

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.out_dir / "summary.json", summary)
        rows_path = args.out_dir / "action_conditioning.jsonl"
        if rows_path.exists():
            rows_path.unlink()
        for row in rows:
            append_jsonl(rows_path, row)
        print(f"wrote: {args.out_dir}")
    return 0


def evaluate_transition(
    model: ActionConditionedJEPA,
    steps: list[dict[str, Any]],
    episode_dir: Path,
    idx: int,
    horizon: int,
    image_size: int,
    context_frames: int,
    grayscale: bool,
    predictor_type: str,
    frame_skip: int,
    predict_frame_blocks: int,
    device: torch.device,
    rng: random.Random,
) -> dict[str, Any]:
    context = steps[idx]
    target = steps[idx + horizon]
    if predictor_type == "causal_next":
        frame_seq = load_frame_sequence(
            episode_dir, steps, idx, idx + horizon, image_size, grayscale
        ).unsqueeze(0).to(device)
        frame_t = frame_seq[:, 0]
        frame_tk = frame_seq[:, -1]
        target_frame = None
    elif predictor_type in {"decoder_next", "transition_encoder", "lewm"}:
        frame_seq = load_skipped_frame_sequence(
            episode_dir,
            steps,
            idx,
            frame_skip,
            predict_frame_blocks,
            image_size,
            grayscale,
        ).unsqueeze(0).to(device)
        target_frame = load_frame(
            episode_dir / target["frame_path"], image_size, grayscale
        ).unsqueeze(0).to(device)
        frame_t = frame_seq[:, 0]
        frame_tk = target_frame
    else:
        frame_seq = None
        target_frame = None
        frame_t = load_frame_stack(
            episode_dir, steps, idx, image_size, context_frames, grayscale
        ).unsqueeze(0).to(device)
        frame_tk = load_frame_stack(
            episode_dir, steps, idx + horizon, image_size, context_frames, grayscale
        ).unsqueeze(0).to(device)
    real_actions = action_sequence(steps[idx : idx + horizon]).unsqueeze(0).to(device)
    zero_actions = torch.zeros_like(real_actions)
    reversed_actions = torch.flip(real_actions, dims=[1])

    wrong_start = rng.randrange(0, max(1, len(steps) - horizon))
    shuffled_actions = action_sequence(steps[wrong_start : wrong_start + horizon]).unsqueeze(0).to(device)

    target_z = encode_future_target(model, frame_tk)
    if predictor_type == "causal_next":
        real_z = predict_sequence_final(model, frame_seq, real_actions)
        zero_z = predict_sequence_final(model, frame_seq, zero_actions)
        shuffled_z = predict_sequence_final(model, frame_seq, shuffled_actions)
        reversed_z = predict_sequence_final(model, frame_seq, reversed_actions)
    elif predictor_type in {"decoder_next", "transition_encoder", "lewm"}:
        real_z = predict_decoder_next(model, frame_seq, real_actions)
        zero_z = predict_decoder_next(model, frame_seq, zero_actions)
        shuffled_z = predict_decoder_next(model, frame_seq, shuffled_actions)
        reversed_z = predict_decoder_next(model, frame_seq, reversed_actions)
    else:
        real_z = model(frame_t, real_actions)
        zero_z = model(frame_t, zero_actions)
        shuffled_z = model(frame_t, shuffled_actions)
        reversed_z = model(frame_t, reversed_actions)

    candidates, _ = make_action_candidates(horizon, include_two_phase=False)
    repeated_pred = predict_candidates(model, frame_t, candidates.to(device))
    sensitivity = float(repeated_pred.var(dim=0).mean().detach().cpu())
    repeated_cos_std = float(
        F.cosine_similarity(repeated_pred, repeated_pred.mean(dim=0, keepdim=True), dim=1)
        .std(unbiased=False)
        .detach()
        .cpu()
    )

    real_mse = mse(real_z, target_z)
    zero_mse = mse(zero_z, target_z)
    shuffled_mse = mse(shuffled_z, target_z)
    reversed_mse = mse(reversed_z, target_z)
    wrong_best = min(zero_mse, shuffled_mse, reversed_mse)
    return {
        "episode_id": context["episode_id"],
        "step": int(context["step"]),
        "target_step": int(target["step"]),
        "distance_to_target": float(target["distance_to_target"]),
        "real_mse": real_mse,
        "zero_mse": zero_mse,
        "shuffled_mse": shuffled_mse,
        "reversed_mse": reversed_mse,
        "real_cosine": cosine(real_z, target_z),
        "zero_cosine": cosine(zero_z, target_z),
        "shuffled_cosine": cosine(shuffled_z, target_z),
        "reversed_cosine": cosine(reversed_z, target_z),
        "real_better_than_zero": real_mse < zero_mse,
        "real_better_than_shuffled": real_mse < shuffled_mse,
        "real_better_than_reversed": real_mse < reversed_mse,
        "real_better_than_all_wrong": real_mse < wrong_best,
        "wrong_best_mse": wrong_best,
        "real_margin_vs_wrong_best": wrong_best - real_mse,
        "candidate_pred_variance": sensitivity,
        "candidate_cosine_std": repeated_cos_std,
    }


def predict_candidates(
    model: ActionConditionedJEPA,
    frame_t: torch.Tensor,
    actions: torch.Tensor,
) -> torch.Tensor:
    context_z = model.encode_context(frame_t).expand(actions.shape[0], -1)
    return model.predict_from_latents(context_z, actions)


def predict_sequence_final(
    model: ActionConditionedJEPA,
    frame_seq: torch.Tensor,
    actions: torch.Tensor,
) -> torch.Tensor:
    frame_seq = frame_seq.expand(actions.shape[0], -1, -1, -1, -1)
    pred_z_seq, _, _ = model.forward_sequence(frame_seq, actions)
    return pred_z_seq[:, -1]


def predict_decoder_next(
    model: ActionConditionedJEPA,
    frame_seq: torch.Tensor,
    actions: torch.Tensor,
) -> torch.Tensor:
    frame_seq = frame_seq.expand(actions.shape[0], -1, -1, -1, -1)
    action_blocks = model.actions_to_blocks(actions)
    batch = frame_seq.shape[0]
    steps = frame_seq.shape[1]
    channels = frame_seq.shape[2]
    height = frame_seq.shape[3]
    width = frame_seq.shape[4]
    flat = frame_seq.reshape(batch * steps, channels, height, width)
    context_z = model.encode_context(flat).reshape(batch, steps, model.latent_dim)
    return model.prediction_norm(model.predictor(context_z, action_blocks))


def encode_future_target(model: ActionConditionedJEPA, frame_tk: torch.Tensor) -> torch.Tensor:
    if getattr(model, "target_encoder_mode", "ema") == "online":
        return model.encode_context(frame_tk)
    return model.encode_target(frame_tk)


def resolve_episode_dir(args: argparse.Namespace) -> Path:
    if args.episode_dir is not None:
        return args.episode_dir
    data_dir = args.data_dir or latest_collection(Path("data"))
    episodes_dir = data_dir / "episodes"
    if args.episode_id is not None:
        episode_dir = episodes_dir / args.episode_id
        if not episode_dir.exists():
            raise FileNotFoundError(f"Episode not found: {episode_dir}")
        return episode_dir
    episodes = sorted(path for path in episodes_dir.iterdir() if path.is_dir())
    if not episodes:
        raise FileNotFoundError(f"No episodes found in {episodes_dir}")
    return episodes[-1]


def read_steps(episode_dir: Path) -> list[dict[str, Any]]:
    with (episode_dir / "steps.jsonl").open("r", encoding="utf-8") as f:
        steps = [json.loads(line) for line in f if line.strip()]
    if not steps:
        raise ValueError(f"No steps found in {episode_dir}")
    return steps


def load_frame(path: Path, image_size: int, grayscale: bool) -> torch.Tensor:
    image = Image.open(path).convert("L" if grayscale else "RGB")
    if image_size:
        image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    data = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    channels = 1 if grayscale else 3
    return data.view(image.height, image.width, channels).permute(2, 0, 1).float() / 255.0


def load_frame_stack(
    episode_dir: Path,
    steps: list[dict[str, Any]],
    end_idx: int,
    image_size: int,
    context_frames: int,
    grayscale: bool,
) -> torch.Tensor:
    start_idx = max(0, end_idx - context_frames + 1)
    indices = list(range(start_idx, end_idx + 1))
    while len(indices) < context_frames:
        indices.insert(0, indices[0])
    frames = [
        load_frame(episode_dir / steps[idx]["frame_path"], image_size, grayscale)
        for idx in indices
    ]
    return torch.cat(frames, dim=0)


def load_frame_sequence(
    episode_dir: Path,
    steps: list[dict[str, Any]],
    start_idx: int,
    end_idx: int,
    image_size: int,
    grayscale: bool,
) -> torch.Tensor:
    frames = [
        load_frame(episode_dir / steps[idx]["frame_path"], image_size, grayscale)
        for idx in range(start_idx, end_idx + 1)
    ]
    return torch.stack(frames, dim=0)


def load_skipped_frame_sequence(
    episode_dir: Path,
    steps: list[dict[str, Any]],
    start_idx: int,
    frame_skip: int,
    predict_frame_blocks: int,
    image_size: int,
    grayscale: bool,
) -> torch.Tensor:
    indices = [
        start_idx + block_idx * frame_skip
        for block_idx in range(predict_frame_blocks)
    ]
    frames = [
        load_frame(episode_dir / steps[idx]["frame_path"], image_size, grayscale)
        for idx in indices
    ]
    return torch.stack(frames, dim=0)


def action_sequence(rows: list[dict[str, Any]]) -> torch.Tensor:
    return torch.tensor([action_vector(row) for row in rows], dtype=torch.float32)


def action_vector(row: dict[str, Any]) -> list[float]:
    keys = row["keys"]
    return [
        float(keys["up"]),
        float(keys["down"]),
        float(keys["left"]),
        float(keys["right"]),
    ]


def mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(F.mse_loss(pred, target).detach().cpu())


def cosine(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(F.cosine_similarity(pred, target).detach().cpu())


def summarize(
    rows: list[dict[str, Any]],
    metadata: dict[str, Any],
    episode_dir: Path,
    args: argparse.Namespace,
    horizon: int,
    image_size: int,
    context_frames: int,
    latent_dim: int,
) -> dict[str, Any]:
    def mean(key: str) -> float:
        return sum(float(row[key]) for row in rows) / max(1, len(rows))

    def frac(key: str) -> float:
        return sum(1 for row in rows if row[key]) / max(1, len(rows))

    return {
        "checkpoint": str(args.checkpoint),
        "episode_dir": str(episode_dir),
        "episode_id": metadata.get("episode_id"),
        "episode_status": metadata.get("status"),
        "horizon": horizon,
        "image_size": image_size,
        "context_frames": context_frames,
        "latent_dim": latent_dim,
        "stride": max(1, args.stride),
        "num_points": len(rows),
        "mean_real_mse": mean("real_mse"),
        "mean_zero_mse": mean("zero_mse"),
        "mean_shuffled_mse": mean("shuffled_mse"),
        "mean_reversed_mse": mean("reversed_mse"),
        "mean_real_margin_vs_wrong_best": mean("real_margin_vs_wrong_best"),
        "real_better_than_zero_fraction": frac("real_better_than_zero"),
        "real_better_than_shuffled_fraction": frac("real_better_than_shuffled"),
        "real_better_than_reversed_fraction": frac("real_better_than_reversed"),
        "real_better_than_all_wrong_fraction": frac("real_better_than_all_wrong"),
        "mean_candidate_pred_variance": mean("candidate_pred_variance"),
        "mean_candidate_cosine_std": mean("candidate_cosine_std"),
    }


def print_summary(summary: dict[str, Any]) -> None:
    print("Action-conditioning summary")
    for key, value in summary.items():
        if key in {"checkpoint", "episode_dir"}:
            continue
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")


def print_rows(rows: list[dict[str, Any]], print_every: int) -> None:
    print_every = max(1, print_every)
    print("\nstep, real_mse, zero_mse, shuffled_mse, reversed_mse, margin, pred_var")
    for idx, row in enumerate(rows):
        if idx % print_every != 0 and idx != len(rows) - 1:
            continue
        print(
            f"{row['step']:5d}  "
            f"{row['real_mse']:.6f}  "
            f"{row['zero_mse']:.6f}  "
            f"{row['shuffled_mse']:.6f}  "
            f"{row['reversed_mse']:.6f}  "
            f"{row['real_margin_vs_wrong_best']:+.6f}  "
            f"{row['candidate_pred_variance']:.8f}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
