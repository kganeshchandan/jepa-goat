#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pygame

from jepa_goat_game.config import GameConfig
from jepa_goat_game.physics import step_world
from jepa_goat_game.recorder import EpisodeRecorder
from jepa_goat_game.render import render_scene
from jepa_goat_game.run import make_run_dir, write_run_metadata
from jepa_goat_game.state import GameState, Keys


PANEL_BG = (25, 28, 34)
PANEL_HEIGHT = 96
TRAJECTORY_COLOR = (130, 220, 255)
TEXT = (226, 232, 238)
MUTED = (155, 164, 174)
WARN = (245, 185, 74)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continuously collect human contact-rich probe/T-object interaction segments."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--episode-frames", type=int, default=1800)
    parser.add_argument("--max-episodes", type=int, default=0, help="0 means keep collecting until quit.")
    parser.add_argument("--fps", type=int, default=GameConfig.fps)
    parser.add_argument("--no-save-frames", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--episode-prefix", type=str, default="contact")
    return parser.parse_args()


def pressed_keys() -> Keys:
    keys = pygame.key.get_pressed()
    return Keys(
        up=keys[pygame.K_UP],
        down=keys[pygame.K_DOWN],
        left=keys[pygame.K_LEFT],
        right=keys[pygame.K_RIGHT],
    )


def arrow_key_to_keys(key: int) -> Keys:
    return Keys(
        up=key == pygame.K_UP,
        down=key == pygame.K_DOWN,
        left=key == pygame.K_LEFT,
        right=key == pygame.K_RIGHT,
    )


def make_episode_id(prefix: str, episode_idx: int) -> str:
    return f"{prefix}_{episode_idx:04d}"


def draw_probe_trajectory(screen: pygame.Surface, trajectory: list[tuple[int, int]]) -> None:
    if len(trajectory) >= 2:
        pygame.draw.lines(screen, TRAJECTORY_COLOR, False, trajectory, 2)


def draw_panel(
    screen: pygame.Surface,
    font: pygame.font.Font,
    state: GameState,
    cfg: GameConfig,
    run_dir: Path,
    episode_idx: int,
    saved_episodes: int,
    paused: bool,
    last_status: str,
) -> None:
    panel = pygame.Rect(0, cfg.height, cfg.width, PANEL_HEIGHT)
    pygame.draw.rect(screen, PANEL_BG, panel)
    pygame.draw.line(screen, (55, 62, 72), (0, panel.top), (cfg.width, panel.top), 1)

    mode = "PAUSED" if paused else "RECORDING"
    color = WARN if paused else TEXT
    angle_deg = state.angle_to_target * 57.2958
    lines = [
        f"{mode}  segment {episode_idx + 1}  saved {saved_episodes}  step {state.step_index}/{cfg.max_steps}",
        f"distance {state.distance_to_target:.1f}  angle {angle_deg:.1f}  success {state.success}",
        f"last {last_status}  run {run_dir.name}",
        "Arrows move probe  Space pause  R save/reset  Esc save/quit",
    ]
    for idx, line in enumerate(lines):
        text_color = color if idx == 0 else MUTED
        label = font.render(line, True, text_color)
        screen.blit(label, (14, cfg.height + 8 + idx * 22))


def main() -> int:
    args = parse_args()
    if args.headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    cfg = GameConfig(
        fps=args.fps,
        max_steps=args.episode_frames,
        save_frames=not args.no_save_frames,
    )
    dt = 1.0 / cfg.fps
    run_dir = make_run_dir(args.out_dir, args.run_id)
    episodes_dir = run_dir / "episodes"
    saved_episodes = 0
    attempted_episodes = 0
    write_run_metadata(run_dir, cfg, saved_episodes, attempted_episodes)
    print(f"contact collection run: {run_dir}")
    print(f"segment length: {cfg.max_steps} frames ({cfg.max_steps / cfg.fps:.1f}s)")

    pygame.init()
    try:
        screen = pygame.display.set_mode((cfg.width, cfg.height + PANEL_HEIGHT))
        scene_surface = pygame.Surface((cfg.width, cfg.height))
        pygame.display.set_caption("JEPA GOAT contact collector")
        clock = pygame.time.Clock()
        font = pygame.font.SysFont("Arial", 18)

        state = GameState.from_config(cfg)
        recorder: EpisodeRecorder | None = None
        running = True
        paused = False
        last_status = "started"
        probe_trajectory: list[tuple[int, int]] = []

        def start_segment() -> None:
            nonlocal state, recorder, probe_trajectory, last_status
            state = GameState.from_config(cfg)
            probe_trajectory = [(round(state.probe.pos.x), round(state.probe.pos.y))]
            recorder = EpisodeRecorder(
                episodes_dir,
                cfg,
                save_frames=cfg.save_frames,
                episode_id=make_episode_id(args.episode_prefix, attempted_episodes),
            )
            recorder.__enter__()
            last_status = "recording"
            print(f"segment started: {recorder.episode_path}")

        def finish_segment(status: str) -> None:
            nonlocal recorder, attempted_episodes, saved_episodes, last_status
            if recorder is None:
                return
            episode_path = recorder.episode_path
            recorder.finalize(state, status=status)
            recorder.__exit__(None, None, None)
            saved_episodes += 1
            attempted_episodes += 1
            last_status = status
            write_run_metadata(run_dir, cfg, saved_episodes, attempted_episodes)
            print(
                f"segment saved: {episode_path} status={status} "
                f"steps={state.step_index} success={state.success}"
            )
            recorder = None

        start_segment()

        while running:
            tapped_keys = Keys()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                        last_status = "paused" if paused else "recording"
                    elif event.key == pygame.K_r:
                        finish_segment("manual_reset")
                        if args.max_episodes <= 0 or saved_episodes < args.max_episodes:
                            start_segment()
                    elif event.key in (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT):
                        tapped_keys = tapped_keys.merged(arrow_key_to_keys(event.key))

            if not paused and recorder is not None:
                keys = pressed_keys().merged(tapped_keys)
                step_world(state, keys, cfg, dt)
                probe_trajectory.append((round(state.probe.pos.x), round(state.probe.pos.y)))
                render_scene(scene_surface, state, cfg, font=None, show_hud=False)
                recorder.record_step(scene_surface, state, keys, dt)
            else:
                render_scene(scene_surface, state, cfg, font=None, show_hud=False)

            screen.fill(PANEL_BG)
            screen.blit(scene_surface, (0, 0))
            draw_probe_trajectory(screen, probe_trajectory)
            draw_panel(
                screen,
                font,
                state,
                cfg,
                run_dir,
                attempted_episodes,
                saved_episodes,
                paused,
                last_status,
            )
            pygame.display.flip()

            if recorder is not None and state.step_index >= cfg.max_steps:
                finish_segment("segment_complete")
                if args.max_episodes > 0 and saved_episodes >= args.max_episodes:
                    running = False
                else:
                    start_segment()

            if args.headless and recorder is None:
                running = False

            clock.tick(cfg.fps)

        if recorder is not None:
            finish_segment("quit")
        return 0
    finally:
        pygame.quit()


if __name__ == "__main__":
    raise SystemExit(main())
