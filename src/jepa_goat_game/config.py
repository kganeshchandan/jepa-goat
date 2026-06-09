from __future__ import annotations

from dataclasses import dataclass


Color = tuple[int, int, int]


@dataclass(frozen=True)
class GameConfig:
    width: int = 400
    height: int = 400
    fps: int = 30
    background_color: Color = (0, 0, 0)
    grid_color: Color = (34, 38, 44)
    probe_color: Color = (80, 190, 255)
    object_color: Color = (245, 185, 74)
    target_color: Color = (240, 240, 240)
    hud_color: Color = (210, 215, 220)
    success_color: Color = (110, 235, 150)
    probe_outline_color: Color = (180, 230, 255)
    object_outline_color: Color = (80, 52, 18)

    probe_radius: float = 10.0
    probe_start: tuple[float, float] = (70.0, 210.0)
    probe_accel: float = 360.0
    probe_max_speed: float = 105.0
    probe_damping: float = 0.84

    object_start: tuple[float, float] = (190.0, 210.0)
    object_start_angle: float = 0.18
    object_top_width: float = 82.0
    object_top_height: float = 22.0
    object_stem_width: float = 26.0
    object_stem_height: float = 74.0
    object_damping: float = 0.88
    object_angular_damping: float = 0.86
    object_max_speed: float = 95.0
    object_max_angular_speed: float = 1.6
    push_transfer: float = 0.55
    push_bias: float = 18.0
    angular_transfer: float = 0.018

    target_pos: tuple[float, float] = (320.0, 200.0)
    target_angle: float = 0.0
    target_tolerance: float = 12.0
    target_angle_tolerance: float = 0.18
    target_outline_width: int = 4

    randomize_layout: bool = True
    layout_margin: float = 64.0
    min_object_target_distance: float = 115.0

    max_steps: int = 1800
    save_frames: bool = True
