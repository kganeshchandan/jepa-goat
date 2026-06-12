from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pygame
import torch
import torch.nn.functional as F
from PIL import Image

from jepa_goat_game.config import GameConfig
from jepa_goat_game.physics import step_world
from jepa_goat_game.render import render_scene
from jepa_goat_game.state import Body, GameState, Keys, Vec2
from jepa_goat_ml.models import ActionConditionedJEPA


ACTION_NAMES = (
    "noop",
    "up",
    "down",
    "left",
    "right",
    "up_left",
    "up_right",
    "down_left",
    "down_right",
)


@dataclass(frozen=True)
class GoalEntry:
    episode_id: str
    frame_path: Path
    target_pos: tuple[float, float]
    target_angle: float
    object_pos: tuple[float, float]
    object_angle: float
    distance_to_target: float
    z: torch.Tensor


@dataclass(frozen=True)
class MpcDecision:
    keys: Keys
    action_name: str
    score: float
    latent_score: float
    guide_score: float
    goal: GoalEntry
    goal_rank: int
    top_actions: tuple[str, ...]


def checkpoint_data_dirs(args: dict[str, Any]) -> list[Path]:
    raw = args.get("data_dir")
    if raw is None:
        return []
    if isinstance(raw, list):
        return [Path(path) for path in raw]
    return [Path(str(raw))]


@torch.no_grad()
def build_goal_bank(
    data_dirs: Sequence[Path],
    model: ActionConditionedJEPA,
    image_size: int,
    device: torch.device,
    max_goals: int | None = None,
    context_frames: int = 1,
    grayscale: bool = False,
) -> list[GoalEntry]:
    goals: list[GoalEntry] = []
    for episode_dir in _episode_dirs(data_dirs):
        metadata_path = episode_dir / "episode.json"
        steps_path = episode_dir / "steps.jsonl"
        if not metadata_path.exists() or not steps_path.exists():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("status") != "success":
            continue
        steps = [json.loads(line) for line in steps_path.read_text(encoding="utf-8").splitlines() if line]
        if not steps:
            continue
        final_idx = len(steps) - 1
        final = steps[final_idx]
        rel_frame = final.get("frame_path")
        if not rel_frame:
            continue
        frame_path = episode_dir / rel_frame
        if not frame_path.exists():
            continue
        frame = load_episode_frame_stack(
            episode_dir, steps, final_idx, image_size, context_frames, grayscale
        ).unsqueeze(0).to(device)
        z = encode_goal_frame(model, frame).squeeze(0).detach().cpu()
        goals.append(
            GoalEntry(
                episode_id=str(final["episode_id"]),
                frame_path=frame_path,
                target_pos=tuple(float(v) for v in final["target"]["position"]),
                target_angle=float(final["target"]["rotation"]),
                object_pos=tuple(float(v) for v in final["object"]["position"]),
                object_angle=float(final["object"]["angle"]),
                distance_to_target=float(final["distance_to_target"]),
                z=z,
            )
        )
        if max_goals is not None and len(goals) >= max_goals:
            break
    if not goals:
        raise FileNotFoundError(f"No successful final-frame goals found in {list(data_dirs)}")
    return goals


@torch.no_grad()
def build_synthetic_goal_bank(
    state: GameState,
    cfg: GameConfig,
    model: ActionConditionedJEPA,
    image_size: int,
    device: torch.device,
    pos_perturb: float = 8.0,
    angle_perturb: float = 0.12,
    context_frames: int = 1,
    grayscale: bool = False,
) -> list[GoalEntry]:
    goals: list[GoalEntry] = []
    surface = pygame.Surface((cfg.width, cfg.height))
    offsets = [
        (0.0, 0.0),
        (pos_perturb, 0.0),
        (-pos_perturb, 0.0),
        (0.0, pos_perturb),
        (0.0, -pos_perturb),
        (pos_perturb, pos_perturb),
        (pos_perturb, -pos_perturb),
        (-pos_perturb, pos_perturb),
        (-pos_perturb, -pos_perturb),
    ]
    angle_offsets = [0.0, angle_perturb, -angle_perturb]
    for dx, dy in offsets:
        for dtheta in angle_offsets:
            goal_state = _synthetic_goal_state(state, cfg, dx, dy, dtheta)
            render_scene(surface, goal_state, cfg, font=None, show_hud=False)
            frame = repeat_frame_stack(
                surface_to_tensor(surface, image_size, grayscale), context_frames
            ).unsqueeze(0).to(device)
            z = encode_goal_frame(model, frame).squeeze(0).detach().cpu()
            label = f"synthetic_dx{dx:+.1f}_dy{dy:+.1f}_da{dtheta:+.2f}"
            goals.append(
                GoalEntry(
                    episode_id=label,
                    frame_path=Path(label),
                    target_pos=(goal_state.target_pos.x, goal_state.target_pos.y),
                    target_angle=goal_state.target_angle,
                    object_pos=(goal_state.obj.pos.x, goal_state.obj.pos.y),
                    object_angle=goal_state.obj.angle,
                    distance_to_target=goal_state.distance_to_target,
                    z=z,
                )
            )
    return goals


def select_goal_ranking(
    goals: Sequence[GoalEntry],
    state: GameState,
    top_k: int,
    angle_weight: float = 80.0,
) -> list[GoalEntry]:
    ranked = sorted(
        goals,
        key=lambda goal: _goal_distance(goal, state, angle_weight),
    )
    return ranked[: max(1, min(top_k, len(ranked)))]


def encode_goal_frame(model: ActionConditionedJEPA, frame: torch.Tensor) -> torch.Tensor:
    if getattr(model, "target_encoder_mode", "ema") == "online":
        return model.encode_context(frame)
    return model.encode_target(frame)


def make_action_candidates(
    horizon: int,
    max_candidates: int | None = None,
    include_two_phase: bool = True,
) -> tuple[torch.Tensor, list[str]]:
    primitives = [_primitive_action(name) for name in ACTION_NAMES]
    sequences: list[torch.Tensor] = []
    names: list[str] = []

    for name, primitive in zip(ACTION_NAMES, primitives):
        sequences.append(primitive.repeat(horizon, 1))
        names.append(name)

    if include_two_phase:
        half = max(1, horizon // 2)
        for first_name, first in zip(ACTION_NAMES[1:], primitives[1:]):
            for second_name, second in zip(ACTION_NAMES[1:], primitives[1:]):
                if first_name == second_name:
                    continue
                sequence = torch.empty(horizon, 4, dtype=torch.float32)
                sequence[:half] = first
                sequence[half:] = second
                sequences.append(sequence)
                names.append(f"{first_name}->{second_name}")

    if max_candidates is not None:
        sequences = sequences[:max_candidates]
        names = names[:max_candidates]
    return torch.stack(sequences, dim=0), names


@torch.no_grad()
def choose_action(
    model: ActionConditionedJEPA,
    frame: torch.Tensor,
    action_candidates: torch.Tensor,
    action_names: Sequence[str],
    goal: GoalEntry,
    device: torch.device,
    state: GameState | None = None,
    cfg: GameConfig | None = None,
    state_guide_weight: float = 0.0,
) -> MpcDecision:
    frame = frame.to(device)
    actions = action_candidates.to(device)
    goal_z = goal.z.to(device).unsqueeze(0)

    context_z = model.encode_context(frame)
    context_z = context_z.expand(actions.shape[0], -1)
    pred_z = model.predict_from_latents(context_z, actions)
    latent_scores = F.mse_loss(pred_z, goal_z.expand_as(pred_z), reduction="none").mean(dim=1)
    guide_scores = torch.zeros_like(latent_scores)
    if state is not None and cfg is not None and state_guide_weight > 0.0:
        guide_scores = torch.tensor(
            [_rollout_guide_score(state, cfg, candidate.detach().cpu()) for candidate in actions],
            dtype=latent_scores.dtype,
            device=latent_scores.device,
        )
    scores = latent_scores + state_guide_weight * guide_scores
    best_idx = int(torch.argmin(scores).detach().cpu())
    action_name = action_names[best_idx]
    top_indices = torch.argsort(scores)[:3].detach().cpu().tolist()
    return MpcDecision(
        keys=keys_from_action_tensor(actions[best_idx, 0].detach().cpu()),
        action_name=action_name,
        score=float(scores[best_idx].detach().cpu()),
        latent_score=float(latent_scores[best_idx].detach().cpu()),
        guide_score=float(guide_scores[best_idx].detach().cpu()),
        goal=goal,
        goal_rank=0,
        top_actions=tuple(action_names[idx] for idx in top_indices),
    )


def surface_to_tensor(
    surface: pygame.Surface,
    image_size: int,
    grayscale: bool = False,
) -> torch.Tensor:
    width, height = surface.get_size()
    image = Image.frombytes("RGB", (width, height), pygame.image.tostring(surface, "RGB"))
    if grayscale:
        image = image.convert("L")
    if image_size:
        image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    return _pil_to_tensor(image, grayscale)


def load_image_tensor(path: Path, image_size: int, grayscale: bool = False) -> torch.Tensor:
    image = Image.open(path).convert("L" if grayscale else "RGB")
    if image_size:
        image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    return _pil_to_tensor(image, grayscale)


def repeat_frame_stack(frame: torch.Tensor, context_frames: int) -> torch.Tensor:
    return torch.cat([frame] * max(1, context_frames), dim=0)


def frame_history_stack(frames: Sequence[torch.Tensor], context_frames: int) -> torch.Tensor:
    if not frames:
        raise ValueError("frames must not be empty")
    context_frames = max(1, context_frames)
    selected = list(frames[-context_frames:])
    while len(selected) < context_frames:
        selected.insert(0, selected[0])
    return torch.cat(selected, dim=0)


def load_episode_frame_stack(
    episode_dir: Path,
    steps: list[dict[str, Any]],
    end_idx: int,
    image_size: int,
    context_frames: int,
    grayscale: bool = False,
) -> torch.Tensor:
    start_idx = max(0, end_idx - context_frames + 1)
    indices = list(range(start_idx, end_idx + 1))
    while len(indices) < max(1, context_frames):
        indices.insert(0, indices[0])
    frames = [
        load_image_tensor(episode_dir / steps[idx]["frame_path"], image_size, grayscale)
        for idx in indices
    ]
    return torch.cat(frames, dim=0)


def keys_from_action_tensor(action: torch.Tensor) -> Keys:
    return Keys(
        up=bool(action[0] > 0.5),
        down=bool(action[1] > 0.5),
        left=bool(action[2] > 0.5),
        right=bool(action[3] > 0.5),
    )


def _rollout_guide_score(state: GameState, cfg: GameConfig, actions: torch.Tensor) -> float:
    candidate = deepcopy(state)
    dt = 1.0 / cfg.fps
    for action in actions:
        step_world(candidate, keys_from_action_tensor(action), cfg, dt)
    probe_dx = candidate.probe.pos.x - candidate.obj.pos.x
    probe_dy = candidate.probe.pos.y - candidate.obj.pos.y
    probe_to_object = math.sqrt(probe_dx * probe_dx + probe_dy * probe_dy)
    return (
        candidate.distance_to_target / max(cfg.width, cfg.height)
        + candidate.angle_to_target / math.pi
        + 0.25 * probe_to_object / max(cfg.width, cfg.height)
    )


def _episode_dirs(data_dirs: Sequence[Path]) -> list[Path]:
    episodes: list[Path] = []
    for data_dir in data_dirs:
        episodes_dir = data_dir / "episodes"
        if not episodes_dir.exists():
            continue
        episodes.extend(sorted(path for path in episodes_dir.iterdir() if path.is_dir()))
    return episodes


def _goal_distance(goal: GoalEntry, state: GameState, angle_weight: float) -> float:
    dx = goal.target_pos[0] - state.target_pos.x
    dy = goal.target_pos[1] - state.target_pos.y
    angle = math.atan2(
        math.sin(goal.target_angle - state.target_angle),
        math.cos(goal.target_angle - state.target_angle),
    )
    return math.sqrt(dx * dx + dy * dy) + abs(angle) * angle_weight


def _synthetic_goal_state(
    state: GameState,
    cfg: GameConfig,
    dx: float,
    dy: float,
    dtheta: float,
) -> GameState:
    goal = GameState(
        probe=Body(
            pos=state.probe.pos.copy(),
            vel=Vec2(0.0, 0.0),
            angle=state.probe.angle,
            angular_vel=0.0,
        ),
        obj=Body(
            pos=Vec2(state.target_pos.x + dx, state.target_pos.y + dy),
            vel=Vec2(0.0, 0.0),
            angle=state.target_angle + dtheta,
            angular_vel=0.0,
        ),
        target_pos=state.target_pos.copy(),
        target_angle=state.target_angle,
        step_index=state.step_index,
    )
    goal.update_goal(cfg)
    return goal


def _primitive_action(name: str) -> torch.Tensor:
    values = {
        "noop": (0.0, 0.0, 0.0, 0.0),
        "up": (1.0, 0.0, 0.0, 0.0),
        "down": (0.0, 1.0, 0.0, 0.0),
        "left": (0.0, 0.0, 1.0, 0.0),
        "right": (0.0, 0.0, 0.0, 1.0),
        "up_left": (1.0, 0.0, 1.0, 0.0),
        "up_right": (1.0, 0.0, 0.0, 1.0),
        "down_left": (0.0, 1.0, 1.0, 0.0),
        "down_right": (0.0, 1.0, 0.0, 1.0),
    }[name]
    return torch.tensor(values, dtype=torch.float32)


def _pil_to_tensor(image: Image.Image, grayscale: bool = False) -> torch.Tensor:
    data = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    channels = 1 if grayscale else 3
    return data.view(image.height, image.width, channels).permute(2, 0, 1).float() / 255.0
