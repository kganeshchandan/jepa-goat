from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from .config import GameConfig


def make_run_dir(data_dir: Path, run_id: str | None = None) -> Path:
    run_name = run_id or time.strftime("collection_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
    run_dir = data_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "episodes").mkdir()
    return run_dir


def write_run_metadata(
    run_dir: Path,
    cfg: GameConfig,
    saved_episodes: int = 0,
    attempted_episodes: int = 0,
) -> None:
    payload = {
        "run_id": run_dir.name,
        "updated_at": time.time(),
        "saved_episodes": saved_episodes,
        "attempted_episodes": attempted_episodes,
        "config": asdict(cfg),
        "physics": {
            "time_step": 1.0 / cfg.fps,
            "probe": {
                "radius": cfg.probe_radius,
                "accel": cfg.probe_accel,
                "max_speed": cfg.probe_max_speed,
                "damping_per_frame": cfg.probe_damping,
            },
            "object": {
                "top_width": cfg.object_top_width,
                "top_height": cfg.object_top_height,
                "stem_width": cfg.object_stem_width,
                "stem_height": cfg.object_stem_height,
                "damping_per_frame": cfg.object_damping,
                "angular_damping_per_frame": cfg.object_angular_damping,
                "max_speed": cfg.object_max_speed,
                "max_angular_speed": cfg.object_max_angular_speed,
                "push_transfer": cfg.push_transfer,
                "push_bias": cfg.push_bias,
                "angular_transfer": cfg.angular_transfer,
            },
            "success": {
                "position_tolerance": cfg.target_tolerance,
                "angle_tolerance": cfg.target_angle_tolerance,
            },
            "layout_randomization": {
                "enabled": cfg.randomize_layout,
                "margin": cfg.layout_margin,
                "min_object_target_distance": cfg.min_object_target_distance,
            },
        },
        "api_notes": {
            "model_env": "JepaGoatEnv(cfg).reset(); JepaGoatEnv(cfg).step(Keys(...))",
            "state_factory": "GameState.from_config(cfg)",
            "action_type": "Keys(up/down/left/right)",
            "step_function": "step_world(state, keys, cfg, 1.0 / cfg.fps)",
            "renderer": "render_scene(surface, state, cfg)",
        },
    }
    with (run_dir / "run.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
