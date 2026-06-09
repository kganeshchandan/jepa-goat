#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pygame

from jepa_goat_game.config import GameConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay a collected JEPA GOAT episode.")
    parser.add_argument("episode_dir", type=Path)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--overlay", action="store_true")
    return parser.parse_args()


def load_steps(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> int:
    args = parse_args()
    episode_dir = args.episode_dir
    metadata_path = episode_dir / "episode.json"
    steps_path = episode_dir / "steps.jsonl"
    if not metadata_path.exists() or not steps_path.exists():
        raise SystemExit(f"missing episode files in {episode_dir}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    cfg = GameConfig(**metadata["config"])
    steps = load_steps(steps_path)
    fps = args.fps or cfg.fps

    pygame.init()
    try:
        screen = pygame.display.set_mode((cfg.width, cfg.height))
        pygame.display.set_caption(f"Replay {metadata['episode_id']}")
        clock = pygame.time.Clock()
        font = pygame.font.SysFont("Arial", 18)

        for row in steps:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return 0
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    return 0

            frame_path = row.get("frame_path", "")
            if not frame_path:
                continue
            image_path = episode_dir / frame_path
            image = pygame.image.load(image_path)
            screen.blit(image, (0, 0))
            if args.overlay:
                label = font.render(
                    f"step {row['step']}  action {row['action']}  dist {row['distance_to_target']}",
                    True,
                    cfg.hud_color,
                )
                screen.blit(label, (12, cfg.height - 30))
            pygame.display.flip()
            clock.tick(fps)
        return 0
    finally:
        pygame.quit()


if __name__ == "__main__":
    raise SystemExit(main())
