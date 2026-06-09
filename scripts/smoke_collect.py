#!/usr/bin/env python
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from jepa_goat_game.config import GameConfig
from jepa_goat_game.physics import step_world
from jepa_goat_game.recorder import EpisodeRecorder
from jepa_goat_game.render import render_scene
from jepa_goat_game.state import GameState, Keys


def main() -> int:
    cfg = GameConfig(max_steps=12)
    dt = 1.0 / cfg.fps
    pygame.init()
    try:
        surface = pygame.display.set_mode((cfg.width, cfg.height))
        state = GameState.from_config(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            with EpisodeRecorder(out_dir, cfg, episode_id="smoke") as recorder:
                for _ in range(cfg.max_steps):
                    keys = Keys(right=True)
                    step_world(state, keys, cfg, dt)
                    render_scene(surface, state, cfg, font=None, show_hud=False)
                    recorder.record_step(surface, state, keys, dt)
                recorder.finalize(state, status="smoke")

            episode_dir = out_dir / "smoke"
            steps = (episode_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()
            frames = list((episode_dir / "frames").glob("*.png"))
            metadata = json.loads((episode_dir / "episode.json").read_text(encoding="utf-8"))
            assert len(steps) == cfg.max_steps
            assert len(frames) == cfg.max_steps
            assert metadata["frame_count"] == cfg.max_steps
            assert metadata["final"]["step"] == cfg.max_steps
        print("smoke_collect ok")
        return 0
    finally:
        pygame.quit()


if __name__ == "__main__":
    raise SystemExit(main())
