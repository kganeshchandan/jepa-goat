#!/usr/bin/env python
from __future__ import annotations

import argparse
import math
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pygame

from jepa_goat_game.config import GameConfig
from jepa_goat_game.physics import step_world, t_bounds
from jepa_goat_game.recorder import EpisodeRecorder
from jepa_goat_game.render import render_scene
from jepa_goat_game.run import make_run_dir, write_run_metadata
from jepa_goat_game.state import GameState, Keys, Vec2, rotate_point


PANEL_BG = (25, 28, 34)
TEXT = (226, 232, 238)
MUTED = (155, 164, 174)
TARGET_MARK = (255, 80, 120)
PANEL_HEIGHT = 88


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect offline probe/T-object interactions with a noisy point-seeking controller."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--episode-frames", type=int, default=1800)
    parser.add_argument("--randomize-episode-frames", action="store_true")
    parser.add_argument("--episode-frames-min", type=int, default=500)
    parser.add_argument("--episode-frames-max", type=int, default=1300)
    parser.add_argument("--episode-frames-mean", type=float, default=1000.0)
    parser.add_argument("--episode-frames-std", type=float, default=180.0)
    parser.add_argument("--max-episodes", type=int, default=20)
    parser.add_argument("--fps", type=int, default=GameConfig.fps)
    parser.add_argument("--retarget-seconds", type=float, default=5.0)
    parser.add_argument("--target-sigma-x", type=float, default=12.0)
    parser.add_argument("--target-sigma-y", type=float, default=20.0)
    parser.add_argument("--noise-prob", type=float, default=0.15)
    parser.add_argument("--noise-seconds", type=float, default=0.5)
    parser.add_argument("--deadzone", type=float, default=8.0)
    parser.add_argument("--wall-margin", type=float, default=8.0)
    parser.add_argument("--wall-stuck-seconds", type=float, default=3.0)
    parser.add_argument("--no-wall-stuck-reset", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-save-frames", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--show-controller-target", action="store_true")
    parser.add_argument("--episode-prefix", type=str, default="auto")
    return parser.parse_args()


def make_episode_id(prefix: str, episode_idx: int) -> str:
    return f"{prefix}_{episode_idx:04d}"


def make_or_resume_run_dir(data_dir: Path, run_id: str | None) -> tuple[Path, bool]:
    if run_id is None:
        return make_run_dir(data_dir, run_id), False
    run_dir = data_dir / run_id
    if run_dir.exists():
        (run_dir / "episodes").mkdir(parents=True, exist_ok=True)
        return run_dir, True
    return make_run_dir(data_dir, run_id), False


def existing_episode_progress(episodes_dir: Path, prefix: str) -> tuple[int, int]:
    max_idx = -1
    saved = 0
    for episode_dir in episodes_dir.glob(f"{prefix}_*"):
        if not episode_dir.is_dir():
            continue
        suffix = episode_dir.name.removeprefix(f"{prefix}_")
        if suffix.isdigit():
            max_idx = max(max_idx, int(suffix))
        metadata_path = episode_dir / "episode.json"
        if metadata_path.exists():
            try:
                import json

                status = json.loads(metadata_path.read_text(encoding="utf-8")).get("status")
            except Exception:
                status = None
            if status != "running":
                saved += 1
    return saved, max_idx + 1


def sample_episode_frames(args: argparse.Namespace, rng: random.Random) -> int:
    if not args.randomize_episode_frames:
        return args.episode_frames
    lo = int(args.episode_frames_min)
    hi = int(args.episode_frames_max)
    mean = float(args.episode_frames_mean)
    std = max(1.0, float(args.episode_frames_std))
    for _ in range(100):
        value = round(rng.gauss(mean, std))
        if lo <= value <= hi:
            return int(value)
    return max(lo, min(hi, round(mean)))


def sample_t_local_point(
    cfg: GameConfig,
    rng: random.Random,
    sigma_x: float,
    sigma_y: float,
) -> Vec2:
    total_h = cfg.object_top_height + cfg.object_stem_height
    top_y = -total_h / 2.0
    join_y = top_y + cfg.object_top_height
    bottom_y = total_h / 2.0
    center_y = (top_y + bottom_y) / 2.0

    for _ in range(100):
        point = Vec2(rng.gauss(0.0, sigma_x), rng.gauss(center_y, sigma_y))
        if point_in_t_local(point, cfg):
            return point
    return Vec2(0.0, center_y)


def point_in_t_local(point: Vec2, cfg: GameConfig) -> bool:
    total_h = cfg.object_top_height + cfg.object_stem_height
    top_y = -total_h / 2.0
    join_y = top_y + cfg.object_top_height
    bottom_y = total_h / 2.0
    in_top = (
        top_y <= point.y <= join_y
        and abs(point.x) <= cfg.object_top_width / 2.0
    )
    in_stem = (
        join_y <= point.y <= bottom_y
        and abs(point.x) <= cfg.object_stem_width / 2.0
    )
    return in_top or in_stem


def local_to_world(local: Vec2, state: GameState) -> Vec2:
    rotated = rotate_point(local, state.obj.angle)
    return Vec2(state.obj.pos.x + rotated.x, state.obj.pos.y + rotated.y)


def random_keys(rng: random.Random) -> Keys:
    choices = [
        Keys(),
        Keys(up=True),
        Keys(down=True),
        Keys(left=True),
        Keys(right=True),
        Keys(up=True, left=True),
        Keys(up=True, right=True),
        Keys(down=True, left=True),
        Keys(down=True, right=True),
    ]
    return rng.choice(choices)


def seek_keys(probe: Vec2, target: Vec2, deadzone: float) -> Keys:
    dx = target.x - probe.x
    dy = target.y - probe.y
    return Keys(
        up=dy < -deadzone,
        down=dy > deadzone,
        left=dx < -deadzone,
        right=dx > deadzone,
    )


def object_near_wall(state: GameState, cfg: GameConfig, margin: float) -> bool:
    bounds = t_bounds(state.obj.pos, state.obj.angle, cfg)
    return (
        bounds.left <= margin
        or bounds.right >= cfg.width - margin
        or bounds.top <= margin
        or bounds.bottom >= cfg.height - margin
    )


def draw_panel(
    screen: pygame.Surface,
    font: pygame.font.Font,
    cfg: GameConfig,
    run_dir: Path,
    episode_idx: int,
    saved_episodes: int,
    state: GameState,
    episode_frames: int,
    controller_target: Vec2,
    noise_frames_left: int,
    wall_stuck_count: int,
    wall_stuck_limit: int,
) -> None:
    pygame.draw.rect(screen, PANEL_BG, pygame.Rect(0, cfg.height, cfg.width, PANEL_HEIGHT))
    pygame.draw.line(screen, (55, 62, 72), (0, cfg.height), (cfg.width, cfg.height), 1)
    mode = "noise" if noise_frames_left > 0 else "seek"
    angle_deg = state.angle_to_target * 57.2958
    lines = [
        f"AUTO {mode}  segment {episode_idx + 1}  saved {saved_episodes}  step {state.step_index}/{episode_frames}",
        f"distance {state.distance_to_target:.1f}  angle {angle_deg:.1f}  target ({controller_target.x:.0f},{controller_target.y:.0f})",
        f"wall {wall_stuck_count}/{wall_stuck_limit}  run {run_dir.name}  Esc quit",
    ]
    for idx, line in enumerate(lines):
        label = font.render(line, True, TEXT if idx == 0 else MUTED)
        screen.blit(label, (14, cfg.height + 8 + idx * 22))


def main() -> int:
    args = parse_args()
    if args.headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    rng = random.Random(args.seed)
    cfg = GameConfig(
        fps=args.fps,
        max_steps=args.episode_frames,
        save_frames=not args.no_save_frames,
    )
    dt = 1.0 / cfg.fps
    retarget_frames = max(1, round(args.retarget_seconds * cfg.fps))
    noise_frames = max(1, round(args.noise_seconds * cfg.fps))
    wall_stuck_limit = max(1, round(args.wall_stuck_seconds * cfg.fps))
    run_dir, resumed = make_or_resume_run_dir(args.out_dir, args.run_id)
    episodes_dir = run_dir / "episodes"
    saved_episodes, attempted_episodes = existing_episode_progress(
        episodes_dir,
        args.episode_prefix,
    )
    write_run_metadata(run_dir, cfg, saved_episodes, attempted_episodes)
    print(f"autoprobe collection run: {run_dir}")
    if resumed:
        print(
            f"resuming run: saved={saved_episodes} "
            f"next_episode={make_episode_id(args.episode_prefix, attempted_episodes)}"
        )
    print(
        f"segments={args.max_episodes} frames={cfg.max_steps} "
        f"retarget={retarget_frames} noise_prob={args.noise_prob}"
    )

    pygame.init()
    try:
        flags = 0
        screen = pygame.display.set_mode((cfg.width, cfg.height + PANEL_HEIGHT), flags)
        scene_surface = pygame.Surface((cfg.width, cfg.height))
        pygame.display.set_caption("JEPA GOAT autoprobe collector")
        clock = pygame.time.Clock()
        font = pygame.font.SysFont("Arial", 18)

        state = GameState.from_config(cfg, rng)
        recorder: EpisodeRecorder | None = None
        current_episode_frames = args.episode_frames
        controller_local = sample_t_local_point(
            cfg,
            rng,
            args.target_sigma_x,
            args.target_sigma_y,
        )
        controller_target = local_to_world(controller_local, state)
        noise_keys = Keys()
        noise_frames_left = 0
        wall_stuck_count = 0
        running = True

        def start_segment() -> None:
            nonlocal state, recorder, controller_local, controller_target
            nonlocal noise_frames_left, current_episode_frames, wall_stuck_count
            current_episode_frames = sample_episode_frames(args, rng)
            state = GameState.from_config(cfg, rng)
            controller_local = sample_t_local_point(
                cfg,
                rng,
                args.target_sigma_x,
                args.target_sigma_y,
            )
            controller_target = local_to_world(controller_local, state)
            noise_frames_left = 0
            wall_stuck_count = 0
            recorder = EpisodeRecorder(
                episodes_dir,
                cfg,
                save_frames=cfg.save_frames,
                episode_id=make_episode_id(args.episode_prefix, attempted_episodes),
            )
            recorder.__enter__()
            print(f"segment started: {recorder.episode_path} frames={current_episode_frames}")

        def finish_segment(status: str) -> None:
            nonlocal recorder, attempted_episodes, saved_episodes
            if recorder is None:
                return
            episode_path = recorder.episode_path
            recorder.finalize(state, status=status)
            recorder.__exit__(None, None, None)
            saved_episodes += 1
            attempted_episodes += 1
            write_run_metadata(run_dir, cfg, saved_episodes, attempted_episodes)
            print(
                f"segment saved: {episode_path} status={status} "
                f"steps={state.step_index} success={state.success}"
            )
            recorder = None

        start_segment()

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False

            if recorder is None:
                break

            if state.step_index % retarget_frames == 0:
                controller_local = sample_t_local_point(
                    cfg,
                    rng,
                    args.target_sigma_x,
                    args.target_sigma_y,
                )
            controller_target = local_to_world(controller_local, state)

            if noise_frames_left <= 0 and rng.random() < args.noise_prob:
                noise_keys = random_keys(rng)
                noise_frames_left = noise_frames

            if noise_frames_left > 0:
                keys = noise_keys
                noise_frames_left -= 1
            else:
                keys = seek_keys(state.probe.pos, controller_target, args.deadzone)

            step_world(state, keys, cfg, dt)
            if not args.no_wall_stuck_reset and object_near_wall(state, cfg, args.wall_margin):
                wall_stuck_count += 1
            else:
                wall_stuck_count = 0
            render_scene(scene_surface, state, cfg, font=None, show_hud=False)
            if args.show_controller_target:
                pygame.draw.circle(
                    scene_surface,
                    TARGET_MARK,
                    (round(controller_target.x), round(controller_target.y)),
                    4,
                    1,
                )
            recorder.record_step(scene_surface, state, keys, dt)

            if not args.headless:
                screen.fill(PANEL_BG)
                screen.blit(scene_surface, (0, 0))
                draw_panel(
                    screen,
                    font,
                    cfg,
                    run_dir,
                    attempted_episodes,
                    saved_episodes,
                    state,
                    current_episode_frames,
                    controller_target,
                    noise_frames_left,
                    wall_stuck_count,
                    wall_stuck_limit,
                )
                pygame.display.flip()

            done_status = None
            if wall_stuck_count >= wall_stuck_limit:
                done_status = "wall_stuck"
            elif state.step_index >= current_episode_frames:
                done_status = "segment_complete"

            if done_status is not None:
                finish_segment(done_status)
                if args.max_episodes > 0 and saved_episodes >= args.max_episodes:
                    running = False
                else:
                    start_segment()

            clock.tick(cfg.fps)

        if recorder is not None:
            finish_segment("quit")
        return 0
    finally:
        pygame.quit()


if __name__ == "__main__":
    raise SystemExit(main())
