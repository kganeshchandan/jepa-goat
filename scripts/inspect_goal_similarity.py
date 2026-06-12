#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from jepa_goat_ml.data import latest_collection
from jepa_goat_ml.models import ActionConditionedJEPA, build_model_from_checkpoint
from jepa_goat_ml.utils import append_jsonl, load_checkpoint, resolve_device, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare JEPA frame embeddings across an episode to the final goal frame."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episode-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--episode-id", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--encoder", choices=("context", "target"), default="context")
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    ckpt = load_checkpoint(args.checkpoint, device)
    train_args = ckpt["args"]
    image_size = int(train_args.get("image_size", 128))
    context_frames = int(train_args.get("context_frames", 1))
    horizon = int(train_args.get("horizon", 5))
    latent_dim = int(train_args.get("latent_dim", 128))
    grayscale = bool(train_args.get("grayscale", False))
    episode_dir = resolve_episode_dir(args)

    model = build_model_from_checkpoint(ckpt).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    metadata = json.loads((episode_dir / "episode.json").read_text(encoding="utf-8"))
    steps = read_steps(episode_dir)
    sampled_indices = sample_indices(steps, args.stride, context_frames)
    final_row = steps[-1]
    final_frame = load_frame_stack(
        episode_dir, steps, len(steps) - 1, image_size, context_frames, grayscale
    ).unsqueeze(0).to(device)

    with torch.no_grad():
        goal_z = encode_frame(model, final_frame, args.encoder)
        rows = []
        for idx in sampled_indices:
            row = steps[idx]
            frame = load_frame_stack(
                episode_dir, steps, idx, image_size, context_frames, grayscale
            ).unsqueeze(0).to(device)
            z = encode_frame(model, frame, args.encoder)
            cosine = float(F.cosine_similarity(z, goal_z).detach().cpu())
            rows.append(
                {
                    "episode_id": row["episode_id"],
                    "step": int(row["step"]),
                    "step_fraction": float(row["step"]) / max(1.0, float(final_row["step"])),
                    "cosine_to_goal": cosine,
                    "distance_to_target": float(row["distance_to_target"]),
                    "angle_to_target": float(row["angle_to_target"]),
                    "success": bool(row["success"]),
                    "frame_path": row["frame_path"],
                }
            )

    summary = summarize(
        rows, metadata, episode_dir, args, image_size, context_frames, latent_dim, grayscale
    )
    print_summary(summary)
    print_rows(rows, args.print_every)

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.out_dir / "summary.json", summary)
        curve_path = args.out_dir / "similarity_curve.jsonl"
        if curve_path.exists():
            curve_path.unlink()
        for row in rows:
            append_jsonl(curve_path, row)
        if args.plot:
            plot_path = args.out_dir / "similarity_plot.png"
            write_plot(plot_path, rows, summary)
            print(f"plot: {plot_path}")
        print(f"wrote: {args.out_dir}")
    return 0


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


def sample_steps(steps: list[dict[str, Any]], stride: int) -> list[dict[str, Any]]:
    stride = max(1, stride)
    sampled = steps[::stride]
    if sampled[-1] is not steps[-1]:
        sampled.append(steps[-1])
    return sampled


def sample_indices(steps: list[dict[str, Any]], stride: int, context_frames: int) -> list[int]:
    stride = max(1, stride)
    start = max(0, context_frames - 1)
    indices = list(range(start, len(steps), stride))
    if indices[-1] != len(steps) - 1:
        indices.append(len(steps) - 1)
    return indices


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


def encode_frame(
    model: ActionConditionedJEPA,
    frame: torch.Tensor,
    encoder: str,
) -> torch.Tensor:
    if encoder == "target":
        if getattr(model, "target_encoder_mode", "ema") == "online":
            return model.encode_context(frame)
        return model.encode_target(frame)
    return model.encode_context(frame)


def summarize(
    rows: list[dict[str, Any]],
    metadata: dict[str, Any],
    episode_dir: Path,
    args: argparse.Namespace,
    image_size: int,
    context_frames: int,
    latent_dim: int,
    grayscale: bool,
) -> dict[str, Any]:
    cosines = [row["cosine_to_goal"] for row in rows]
    fractions = [row["step_fraction"] for row in rows]
    distances = [row["distance_to_target"] for row in rows]
    deltas = [b - a for a, b in zip(cosines, cosines[1:])]
    return {
        "checkpoint": str(args.checkpoint),
        "episode_dir": str(episode_dir),
        "episode_id": metadata.get("episode_id"),
        "episode_status": metadata.get("status"),
        "encoder": args.encoder,
        "image_size": image_size,
        "context_frames": context_frames,
        "grayscale": grayscale,
        "latent_dim": latent_dim,
        "stride": max(1, args.stride),
        "num_points": len(rows),
        "initial_cosine": cosines[0],
        "final_cosine": cosines[-1],
        "cosine_gain": cosines[-1] - cosines[0],
        "min_cosine": min(cosines),
        "max_cosine": max(cosines),
        "time_cosine_pearson": pearson(fractions, cosines),
        "distance_cosine_pearson": pearson(distances, cosines),
        "positive_delta_fraction": (
            sum(1 for delta in deltas if delta > 0.0) / max(1, len(deltas))
        ),
        "initial_distance": distances[0],
        "final_distance": distances[-1],
    }


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    x_var = sum((x - x_mean) ** 2 for x in xs)
    y_var = sum((y - y_mean) ** 2 for y in ys)
    if x_var <= 1e-12 or y_var <= 1e-12:
        return 0.0
    cov = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    return cov / math.sqrt(x_var * y_var)


def print_summary(summary: dict[str, Any]) -> None:
    print("Goal similarity summary")
    for key in (
        "episode_id",
        "episode_status",
        "encoder",
        "num_points",
        "initial_cosine",
        "final_cosine",
        "cosine_gain",
        "time_cosine_pearson",
        "distance_cosine_pearson",
        "positive_delta_fraction",
        "initial_distance",
        "final_distance",
    ):
        value = summary[key]
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")


def print_rows(rows: list[dict[str, Any]], print_every: int) -> None:
    print_every = max(1, print_every)
    print("\nstep, frac, cosine, distance, angle")
    for idx, row in enumerate(rows):
        if idx % print_every != 0 and idx != len(rows) - 1:
            continue
        print(
            f"{row['step']:5d}  "
            f"{row['step_fraction']:.3f}  "
            f"{row['cosine_to_goal']:.5f}  "
            f"{row['distance_to_target']:.2f}  "
            f"{row['angle_to_target']:.3f}"
        )


def write_plot(path: Path, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    width, height = 1000, 620
    margin_left, margin_right = 82, 42
    margin_top, margin_bottom = 78, 82
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    bg = (16, 18, 22)
    fg = (230, 234, 240)
    muted = (125, 134, 148)
    grid = (48, 54, 64)
    cosine_color = (80, 190, 255)
    distance_color = (245, 185, 74)

    image = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    title = (
        f"Goal similarity: {summary['episode_id']}  "
        f"r_time={summary['time_cosine_pearson']:.3f}  "
        f"r_dist={summary['distance_cosine_pearson']:.3f}"
    )
    draw.text((margin_left, 26), title, fill=fg, font=font)

    x0, y0 = margin_left, margin_top
    x1, y1 = margin_left + plot_w, margin_top + plot_h
    draw.rectangle((x0, y0, x1, y1), outline=grid)

    for i in range(6):
        frac = i / 5
        x = x0 + frac * plot_w
        y = y1 - frac * plot_h
        draw.line((x, y0, x, y1), fill=grid)
        draw.line((x0, y, x1, y), fill=grid)
        draw.text((x - 10, y1 + 14), f"{frac:.1f}", fill=muted, font=font)
        cosine_label = -1.0 + frac * 2.0
        draw.text((18, y - 5), f"{cosine_label:.1f}", fill=muted, font=font)

    draw.text((width // 2 - 48, height - 38), "episode progress", fill=fg, font=font)
    draw.text((16, margin_top - 24), "cosine", fill=cosine_color, font=font)
    draw.text((width - 190, margin_top - 24), "distance normalized", fill=distance_color, font=font)

    cos_points = []
    dist_points = []
    max_distance = max(row["distance_to_target"] for row in rows) or 1.0
    for row in rows:
        x = x0 + row["step_fraction"] * plot_w
        cosine_y = y1 - ((row["cosine_to_goal"] + 1.0) / 2.0) * plot_h
        dist_norm = row["distance_to_target"] / max_distance
        distance_y = y1 - (1.0 - dist_norm) * plot_h
        cos_points.append((x, cosine_y))
        dist_points.append((x, distance_y))

    if len(cos_points) >= 2:
        draw.line(dist_points, fill=distance_color, width=3)
        draw.line(cos_points, fill=cosine_color, width=3)

    for x, y in cos_points:
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=cosine_color)
    for x, y in dist_points:
        draw.rectangle((x - 2, y - 2, x + 2, y + 2), fill=distance_color)

    legend_y = height - 64
    draw.line((margin_left, legend_y, margin_left + 34, legend_y), fill=cosine_color, width=3)
    draw.text((margin_left + 42, legend_y - 6), "cosine to final goal frame", fill=fg, font=font)
    draw.line((margin_left + 300, legend_y, margin_left + 334, legend_y), fill=distance_color, width=3)
    draw.text(
        (margin_left + 342, legend_y - 6),
        "1 - normalized distance to target",
        fill=fg,
        font=font,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


if __name__ == "__main__":
    raise SystemExit(main())
