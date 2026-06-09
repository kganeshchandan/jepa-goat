from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, sin, sqrt
from random import Random

from .config import GameConfig


@dataclass
class Vec2:
    x: float
    y: float

    def copy(self) -> "Vec2":
        return Vec2(self.x, self.y)

    def as_list(self) -> list[float]:
        return [round(self.x, 4), round(self.y, 4)]


@dataclass
class Body:
    pos: Vec2
    vel: Vec2
    angle: float = 0.0
    angular_vel: float = 0.0


@dataclass
class Keys:
    up: bool = False
    down: bool = False
    left: bool = False
    right: bool = False

    def action_vector(self) -> Vec2:
        ax = float(self.right) - float(self.left)
        ay = float(self.down) - float(self.up)
        length = sqrt(ax * ax + ay * ay)
        if length > 0.0:
            ax /= length
            ay /= length
        return Vec2(ax, ay)

    def as_dict(self) -> dict[str, bool]:
        return {
            "up": self.up,
            "down": self.down,
            "left": self.left,
            "right": self.right,
        }

    def merged(self, other: "Keys") -> "Keys":
        return Keys(
            up=self.up or other.up,
            down=self.down or other.down,
            left=self.left or other.left,
            right=self.right or other.right,
        )


@dataclass
class GameState:
    probe: Body
    obj: Body
    target_pos: Vec2
    target_angle: float
    step_index: int = 0
    success: bool = False
    distance_to_target: float = 0.0
    angle_to_target: float = 0.0

    @classmethod
    def from_config(cls, cfg: GameConfig, rng: Random | None = None) -> "GameState":
        rng = rng or Random()
        probe = Body(Vec2(*cfg.probe_start), Vec2(0.0, 0.0))
        object_pos = Vec2(*cfg.object_start)
        object_angle = cfg.object_start_angle
        target_pos = Vec2(*cfg.target_pos)
        target_angle = cfg.target_angle
        if cfg.randomize_layout:
            object_pos, object_angle, target_pos, target_angle = random_layout(cfg, rng)
        obj = Body(object_pos, Vec2(0.0, 0.0), object_angle, 0.0)
        state = cls(probe=probe, obj=obj, target_pos=target_pos, target_angle=target_angle)
        state.update_goal(cfg)
        return state

    def update_goal(self, cfg: GameConfig) -> None:
        dx = self.obj.pos.x - self.target_pos.x
        dy = self.obj.pos.y - self.target_pos.y
        self.distance_to_target = sqrt(dx * dx + dy * dy)
        self.angle_to_target = abs(wrap_angle(self.obj.angle - self.target_angle))
        self.success = (
            self.distance_to_target <= cfg.target_tolerance
            and self.angle_to_target <= cfg.target_angle_tolerance
        )


def rotate_point(point: Vec2, angle: float) -> Vec2:
    c = cos(angle)
    s = sin(angle)
    return Vec2(point.x * c - point.y * s, point.x * s + point.y * c)


def wrap_angle(angle: float) -> float:
    return atan2(sin(angle), cos(angle))


def random_layout(cfg: GameConfig, rng: Random) -> tuple[Vec2, float, Vec2, float]:
    margin = cfg.layout_margin
    min_dist = cfg.min_object_target_distance

    for _ in range(200):
        object_pos = Vec2(
            rng.uniform(margin + 45.0, cfg.width * 0.58),
            rng.uniform(margin, cfg.height - margin),
        )
        target_pos = Vec2(
            rng.uniform(cfg.width * 0.45, cfg.width - margin),
            rng.uniform(margin, cfg.height - margin),
        )
        dx = object_pos.x - target_pos.x
        dy = object_pos.y - target_pos.y
        probe_dx = object_pos.x - cfg.probe_start[0]
        probe_dy = object_pos.y - cfg.probe_start[1]
        if sqrt(dx * dx + dy * dy) < min_dist:
            continue
        if sqrt(probe_dx * probe_dx + probe_dy * probe_dy) < 85.0:
            continue
        return (
            object_pos,
            rng.uniform(-0.9, 0.9),
            target_pos,
            rng.uniform(-0.65, 0.65),
        )

    return Vec2(*cfg.object_start), cfg.object_start_angle, Vec2(*cfg.target_pos), cfg.target_angle


def body_to_dict(body: Body) -> dict[str, object]:
    return {
        "position": body.pos.as_list(),
        "velocity": body.vel.as_list(),
        "angle": round(body.angle, 6),
        "angular_velocity": round(body.angular_vel, 6),
    }
