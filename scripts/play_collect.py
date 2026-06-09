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


BUTTON_BG = (48, 54, 62)
BUTTON_BG_ACTIVE = (62, 72, 84)
BUTTON_TEXT = (238, 242, 246)
BUTTON_DISABLED = (92, 98, 106)
PANEL_BG = (25, 28, 34)
CONTROL_PANEL_HEIGHT = 92
TRAJECTORY_COLOR = (130, 220, 255)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect human episodes in the T-object task.")
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=GameConfig.max_steps)
    parser.add_argument("--fps", type=int, default=GameConfig.fps)
    parser.add_argument("--no-save-frames", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--auto-start", action="store_true")
    parser.add_argument("--episode-prefix", type=str, default=None)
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


def draw_button(
    screen: pygame.Surface,
    font: pygame.font.Font,
    rect: pygame.Rect,
    label: str,
    enabled: bool = True,
) -> None:
    mouse_pos = pygame.mouse.get_pos()
    hovering = enabled and rect.collidepoint(mouse_pos)
    color = BUTTON_BG_ACTIVE if hovering else BUTTON_BG
    if not enabled:
        color = BUTTON_DISABLED
    pygame.draw.rect(screen, color, rect, border_radius=6)
    pygame.draw.rect(screen, (130, 140, 150), rect, 1, border_radius=6)
    text = font.render(label, True, BUTTON_TEXT)
    screen.blit(text, text.get_rect(center=rect.center))


def draw_controls(
    screen: pygame.Surface,
    font: pygame.font.Font,
    state: GameState,
    cfg: GameConfig,
    recording: bool,
    attempted_episodes: int,
    saved_episodes: int,
    last_status: str,
) -> tuple[pygame.Rect, pygame.Rect]:
    panel = pygame.Rect(0, cfg.height, cfg.width, CONTROL_PANEL_HEIGHT)
    pygame.draw.rect(screen, PANEL_BG, panel)
    pygame.draw.line(screen, (55, 62, 72), (0, panel.top), (cfg.width, panel.top), 1)

    start_rect = pygame.Rect(14, cfg.height + 48, 94, 32)
    reset_rect = pygame.Rect(120, cfg.height + 48, 110, 32)
    draw_button(screen, font, start_rect, "Start", enabled=not recording)
    draw_button(screen, font, reset_rect, "Reset Env", enabled=True)

    mode = "RECORDING" if recording else "READY"
    status = (
        f"{mode}  attempt {attempted_episodes + 1}  saved {saved_episodes}  "
        f"step {state.step_index}/{cfg.max_steps}"
    )
    label = font.render(status, True, cfg.hud_color)
    screen.blit(label, (14, cfg.height + 8))
    if recording:
        angle_deg = state.angle_to_target * 57.2958
        metrics_text = (
            f"distance {state.distance_to_target:.1f}  angle {angle_deg:.1f}  "
            f"last {last_status}"
        )
    else:
        metrics_text = f"press Start to reveal the next scene  last {last_status}"
    metrics = font.render(
        metrics_text,
        True,
        (155, 164, 174),
    )
    screen.blit(metrics, (14, cfg.height + 28))
    hint = font.render("Space start  R reset  Esc quit", True, (155, 164, 174))
    screen.blit(hint, (242, cfg.height + 55))
    return start_rect, reset_rect


def make_episode_id(prefix: str | None, episode_count: int) -> str | None:
    if prefix is None:
        return None
    return f"{prefix}_{episode_count:04d}"


def draw_probe_trajectory(screen: pygame.Surface, trajectory: list[tuple[int, int]]) -> None:
    if len(trajectory) < 2:
        return
    pygame.draw.lines(screen, TRAJECTORY_COLOR, False, trajectory, 2)


def main() -> int:
    args = parse_args()
    if args.headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    cfg = GameConfig(
        fps=args.fps,
        max_steps=args.max_steps,
        save_frames=not args.no_save_frames,
    )
    dt = 1.0 / cfg.fps
    run_dir = make_run_dir(args.out_dir, args.run_id)
    episodes_dir = run_dir / "episodes"
    write_run_metadata(run_dir, cfg)
    print(f"collection run: {run_dir}")

    pygame.init()
    try:
        screen = pygame.display.set_mode((cfg.width, cfg.height + CONTROL_PANEL_HEIGHT))
        scene_surface = pygame.Surface((cfg.width, cfg.height))
        pygame.display.set_caption("JEPA GOAT data collector")
        clock = pygame.time.Clock()
        font = pygame.font.SysFont("Arial", 18)
        state = GameState.from_config(cfg)
        recorder: EpisodeRecorder | None = None
        recording = False
        running = True
        attempted_episodes = 0
        saved_episodes = 0
        last_status = "none"
        probe_trajectory: list[tuple[int, int]] = []
        start_rect = pygame.Rect(14, cfg.height + 48, 94, 32)
        reset_rect = pygame.Rect(120, cfg.height + 48, 110, 32)

        def start_episode() -> None:
            nonlocal recorder, recording, state, attempted_episodes, last_status, probe_trajectory
            if recording:
                return
            state = GameState.from_config(cfg)
            probe_trajectory = [(round(state.probe.pos.x), round(state.probe.pos.y))]
            recorder = EpisodeRecorder(
                episodes_dir,
                cfg,
                save_frames=cfg.save_frames,
                episode_id=make_episode_id(args.episode_prefix, attempted_episodes),
            )
            recorder.__enter__()
            recording = True
            last_status = "recording"
            print(f"episode started: {recorder.episode_path}")

        def finish_episode(status: str) -> None:
            nonlocal recorder, recording, state, attempted_episodes, saved_episodes, last_status
            if recorder is not None:
                episode_path = recorder.episode_path
                if status == "success":
                    recorder.finalize(state, status=status)
                    print(f"episode saved: {episode_path}")
                    print(f"status: {status}, steps: {state.step_index}, success: {state.success}")
                    recorder.__exit__(None, None, None)
                    saved_episodes += 1
                else:
                    recorder.discard()
                    print(f"episode discarded: {episode_path}")
                    print(f"status: {status}, steps: {state.step_index}, success: {state.success}")
                recorder = None
                attempted_episodes += 1
                write_run_metadata(run_dir, cfg, saved_episodes, attempted_episodes)
            recording = False
            last_status = status
            state = GameState.from_config(cfg)

        if args.headless or args.auto_start:
            start_episode()

        while running:
            tapped_keys = Keys()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        start_episode()
                    elif event.key == pygame.K_r:
                        if recording:
                            finish_episode("reset")
                        else:
                            last_status = "reset"
                    elif event.key in (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT):
                        tapped_keys = tapped_keys.merged(arrow_key_to_keys(event.key))
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if start_rect.collidepoint(event.pos):
                        start_episode()
                    elif reset_rect.collidepoint(event.pos):
                        if recording:
                            finish_episode("reset")
                        else:
                            last_status = "reset"

            keys = pressed_keys().merged(tapped_keys) if recording else Keys()
            if recording:
                step_world(state, keys, cfg, dt)
                probe_trajectory.append((round(state.probe.pos.x), round(state.probe.pos.y)))

            if recording:
                render_scene(scene_surface, state, cfg, font=None, show_hud=False)
            else:
                scene_surface.fill(cfg.background_color)
            if recording and recorder is not None:
                recorder.record_step(scene_surface, state, keys, dt)

            screen.fill(PANEL_BG)
            screen.blit(scene_surface, (0, 0))
            draw_probe_trajectory(screen, probe_trajectory if recording else [])
            start_rect, reset_rect = draw_controls(
                screen,
                font,
                state,
                cfg,
                recording,
                attempted_episodes,
                saved_episodes,
                last_status,
            )
            pygame.display.flip()

            if recording and recorder is not None:
                if state.success:
                    finish_episode("success")
                elif state.step_index >= cfg.max_steps:
                    finish_episode("max_steps")
                    if args.headless:
                        running = False

            clock.tick(cfg.fps)

        if recording:
            finish_episode("quit")
        return 0
    finally:
        pygame.quit()


if __name__ == "__main__":
    raise SystemExit(main())
