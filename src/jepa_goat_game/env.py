from __future__ import annotations

from random import Random

from .config import GameConfig
from .physics import step_world
from .state import GameState, Keys, body_to_dict


class JepaGoatEnv:
    """Small non-Gym API for model-controlled play."""

    def __init__(self, cfg: GameConfig | None = None, seed: int | None = None) -> None:
        self.cfg = cfg or GameConfig()
        self.rng = Random(seed)
        self.state = GameState.from_config(self.cfg, self.rng)

    def reset(self) -> dict[str, object]:
        self.state = GameState.from_config(self.cfg, self.rng)
        return self.observation()

    def step(self, keys: Keys) -> tuple[dict[str, object], bool, bool, dict[str, float]]:
        step_world(self.state, keys, self.cfg, 1.0 / self.cfg.fps)
        done = self.state.success or self.state.step_index >= self.cfg.max_steps
        info = {
            "distance_to_target": self.state.distance_to_target,
            "angle_to_target": self.state.angle_to_target,
        }
        return self.observation(), self.state.success, done, info

    def observation(self) -> dict[str, object]:
        return {
            "step": self.state.step_index,
            "probe": {
                **body_to_dict(self.state.probe),
                "radius": self.cfg.probe_radius,
            },
            "object": body_to_dict(self.state.obj),
            "target": {
                "position": self.state.target_pos.as_list(),
                "angle": round(self.state.target_angle, 6),
                "position_tolerance": self.cfg.target_tolerance,
                "angle_tolerance": self.cfg.target_angle_tolerance,
            },
            "success": self.state.success,
            "distance_to_target": round(self.state.distance_to_target, 4),
            "angle_to_target": round(self.state.angle_to_target, 6),
        }
