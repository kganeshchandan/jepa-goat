#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pygame
import torch

from jepa_goat_game.config import GameConfig
from jepa_goat_game.env import JepaGoatEnv
from jepa_goat_game.render import render_scene
from jepa_goat_game.state import Keys
from jepa_goat_ml.data import latest_collection
from jepa_goat_ml.models import build_model_from_checkpoint
from jepa_goat_ml.mpc import (
    build_goal_bank,
    build_synthetic_goal_bank,
    checkpoint_data_dirs,
    choose_action,
    frame_history_stack,
    make_action_candidates,
    select_goal_ranking,
    surface_to_tensor,
)
from jepa_goat_ml.utils import load_checkpoint, resolve_device, set_seed


PANEL_BG = (25, 28, 34)
PANEL_HEIGHT = 104
TEXT = (226, 232, 238)
MUTED = (155, 164, 174)
SUCCESS = (110, 235, 150)
WARN = (245, 185, 74)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Let a trained JEPA checkpoint play with MPC.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--goal-data-dir", type=Path, nargs="+", default=None)
    parser.add_argument("--goal-mode", choices=("synthetic", "demo"), default="synthetic")
    parser.add_argument("--goal-perturb-pos", type=float, default=8.0)
    parser.add_argument("--goal-perturb-angle", type=float, default=0.12)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=GameConfig.fps)
    parser.add_argument("--max-steps", type=int, default=GameConfig.max_steps)
    parser.add_argument("--num-candidates", type=int, default=None)
    parser.add_argument("--goal-top-k", type=int, default=5)
    parser.add_argument("--state-guide-weight", type=float, default=0.003)
    parser.add_argument(
        "--action-repeat-candidates",
        action="store_true",
        help="Use only repeated primitive action sequences instead of repeated plus two-phase candidates.",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--auto-start", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    set_seed(args.seed)
    device = resolve_device(args.device)
    ckpt = load_checkpoint(args.checkpoint, device)
    train_args = ckpt["args"]
    horizon = int(train_args.get("horizon", 5))
    image_size = int(train_args.get("image_size", 128))
    context_frames = int(train_args.get("context_frames", 1))
    grayscale = bool(train_args.get("grayscale", False))
    latent_dim = int(train_args.get("latent_dim", 128))
    goal_dirs = args.goal_data_dir or checkpoint_data_dirs(train_args) or [latest_collection(Path("data"))]

    model = build_model_from_checkpoint(ckpt).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    cfg = GameConfig(fps=args.fps, max_steps=args.max_steps)
    env = JepaGoatEnv(cfg, seed=args.seed)
    action_candidates, action_names = make_action_candidates(
        horizon,
        max_candidates=args.num_candidates,
        include_two_phase=not args.action_repeat_candidates,
    )

    pygame.init()
    try:
        scene_surface = pygame.Surface((cfg.width, cfg.height))
        screen = pygame.display.set_mode((cfg.width, cfg.height + PANEL_HEIGHT))
        pygame.display.set_caption("JEPA GOAT MPC player")
        clock = pygame.time.Clock()
        font = pygame.font.SysFont("Arial", 18)

        print(f"checkpoint: {args.checkpoint}")
        print(f"device: {device}")
        print(
            f"horizon={horizon} image_size={image_size} "
            f"context_frames={context_frames} grayscale={grayscale} latent_dim={latent_dim}"
        )
        print(f"action candidates: {len(action_names)}")
        print(f"goal mode: {args.goal_mode}")
        print(f"state guide weight: {args.state_guide_weight}")
        if args.goal_mode == "demo":
            print(f"goal data: {[str(path) for path in goal_dirs]}")
            demo_goal_bank = build_goal_bank(
                goal_dirs,
                model,
                image_size,
                device,
                max_goals=None,
                context_frames=context_frames,
                grayscale=grayscale,
            )
            print(f"demo goals loaded: {len(demo_goal_bank)}")
        else:
            demo_goal_bank = []

        running = True
        playing = bool(args.auto_start or args.headless)
        selected_goal_idx = 0
        top_goals = make_goals(
            env,
            cfg,
            model,
            image_size,
            device,
            args,
            demo_goal_bank,
            grayscale,
        )
        print(f"active goals: {len(top_goals)}")
        last_action = "none"
        last_score = float("nan")
        last_latent_score = float("nan")
        last_guide_score = float("nan")
        last_top_actions = ()
        last_status = "ready"
        frame_history: list[torch.Tensor] = []

        def reset_episode() -> None:
            nonlocal selected_goal_idx, top_goals, last_action, last_score, last_latent_score
            nonlocal last_guide_score, last_top_actions, last_status, playing, frame_history
            env.reset()
            frame_history = []
            top_goals = make_goals(
                env,
                cfg,
                model,
                image_size,
                device,
                args,
                demo_goal_bank,
                grayscale,
            )
            selected_goal_idx = 0
            last_action = "none"
            last_score = float("nan")
            last_latent_score = float("nan")
            last_guide_score = float("nan")
            last_top_actions = ()
            last_status = "ready"
            playing = bool(args.auto_start or args.headless)

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        playing = not playing
                        last_status = "playing" if playing else "paused"
                    elif event.key == pygame.K_r:
                        reset_episode()
                    elif event.key == pygame.K_g:
                        selected_goal_idx = (selected_goal_idx + 1) % len(top_goals)
                        last_status = f"goal {selected_goal_idx + 1}/{len(top_goals)}"

            render_scene(scene_surface, env.state, cfg, font=None, show_hud=False)
            frame_history.append(surface_to_tensor(scene_surface, image_size, grayscale))
            frame_history = frame_history[-context_frames:]
            if playing and not env.state.success and env.state.step_index < cfg.max_steps:
                frame = frame_history_stack(frame_history, context_frames).unsqueeze(0)
                goal = top_goals[selected_goal_idx]
                decision = choose_action(
                    model,
                    frame,
                    action_candidates,
                    action_names,
                    goal,
                    device,
                    state=env.state,
                    cfg=cfg,
                    state_guide_weight=args.state_guide_weight,
                )
                _, success, done, _ = env.step(decision.keys)
                last_action = decision.action_name
                last_score = decision.score
                last_latent_score = decision.latent_score
                last_guide_score = decision.guide_score
                last_top_actions = decision.top_actions
                if success:
                    last_status = "success"
                    playing = False
                elif done:
                    last_status = "max_steps"
                    playing = False
                else:
                    last_status = "playing"
            elif playing:
                env.step(Keys())

            render_scene(scene_surface, env.state, cfg, font=None, show_hud=False)
            screen.fill(PANEL_BG)
            screen.blit(scene_surface, (0, 0))
            draw_panel(
                screen,
                font,
                env,
                cfg,
                playing,
                last_action,
                last_score,
                last_latent_score,
                last_guide_score,
                last_top_actions,
                last_status,
                top_goals[selected_goal_idx],
                selected_goal_idx,
                len(top_goals),
            )
            pygame.display.flip()

            if args.headless and not playing:
                running = False
            clock.tick(cfg.fps)
        return 0
    finally:
        pygame.quit()


def draw_panel(
    screen: pygame.Surface,
    font: pygame.font.Font,
    env: JepaGoatEnv,
    cfg: GameConfig,
    playing: bool,
    last_action: str,
    last_score: float,
    last_latent_score: float,
    last_guide_score: float,
    last_top_actions: tuple[str, ...],
    last_status: str,
    goal,
    goal_idx: int,
    goal_count: int,
) -> None:
    panel = pygame.Rect(0, cfg.height, cfg.width, PANEL_HEIGHT)
    pygame.draw.rect(screen, PANEL_BG, panel)
    pygame.draw.line(screen, (55, 62, 72), (0, panel.top), (cfg.width, panel.top), 1)

    color = SUCCESS if env.state.success else TEXT
    mode = "PLAYING" if playing else "PAUSED"
    angle_deg = env.state.angle_to_target * 57.2958
    score_text = "nan" if last_score != last_score else f"{last_score:.5f}"
    latent_text = "nan" if last_latent_score != last_latent_score else f"{last_latent_score:.5f}"
    guide_text = "nan" if last_guide_score != last_guide_score else f"{last_guide_score:.3f}"
    top_text = ",".join(last_top_actions) if last_top_actions else "none"
    lines = [
        f"{mode}  status {last_status}  step {env.state.step_index}/{cfg.max_steps}",
        f"distance {env.state.distance_to_target:.1f}  angle {angle_deg:.1f}  action {last_action}",
        f"score {score_text}  latent {latent_text}  guide {guide_text}  top {top_text}",
        f"goal {goal_idx + 1}/{goal_count}  {goal.episode_id}",
        "Space pause/play  R reset  G cycle goal  Esc quit",
    ]
    for idx, line in enumerate(lines):
        line_color = color if idx == 0 else (WARN if idx == 2 else MUTED)
        label = font.render(line, True, line_color)
        screen.blit(label, (14, cfg.height + 8 + idx * 22))


def make_goals(
    env: JepaGoatEnv,
    cfg: GameConfig,
    model: ActionConditionedJEPA,
    image_size: int,
    device: torch.device,
    args: argparse.Namespace,
    demo_goal_bank,
    grayscale: bool,
):
    if args.goal_mode == "demo":
        return select_goal_ranking(demo_goal_bank, env.state, args.goal_top_k)
    goals = build_synthetic_goal_bank(
        env.state,
        cfg,
        model,
        image_size,
        device,
        pos_perturb=args.goal_perturb_pos,
        angle_perturb=args.goal_perturb_angle,
        context_frames=int(getattr(model, "context_frames", 1)),
        grayscale=grayscale,
    )
    return goals[: max(1, min(args.goal_top_k, len(goals)))]


if __name__ == "__main__":
    raise SystemExit(main())
