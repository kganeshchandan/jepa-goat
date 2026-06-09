from __future__ import annotations

import pygame

from .config import GameConfig
from .physics import t_polygon
from .state import GameState, Vec2


def render_scene(
    surface: pygame.Surface,
    state: GameState,
    cfg: GameConfig,
    font: pygame.font.Font | None = None,
    show_hud: bool = True,
) -> None:
    surface.fill(cfg.background_color)
    _draw_target(surface, state, cfg)
    _draw_object(surface, state, cfg)
    _draw_probe(surface, state, cfg)
    if show_hud and font is not None:
        _draw_hud(surface, state, cfg, font)


def _draw_target(surface: pygame.Surface, state: GameState, cfg: GameConfig) -> None:
    points = _pygame_points(t_polygon(state.target_pos, state.target_angle, cfg))
    pygame.draw.polygon(surface, cfg.target_color, points, cfg.target_outline_width)
    pygame.draw.circle(
        surface,
        cfg.target_color,
        (round(state.target_pos.x), round(state.target_pos.y)),
        round(cfg.target_tolerance),
        1,
    )


def _draw_object(surface: pygame.Surface, state: GameState, cfg: GameConfig) -> None:
    points = _pygame_points(t_polygon(state.obj.pos, state.obj.angle, cfg))
    pygame.draw.polygon(surface, cfg.object_color, points)


def _draw_probe(surface: pygame.Surface, state: GameState, cfg: GameConfig) -> None:
    center = (round(state.probe.pos.x), round(state.probe.pos.y))
    pygame.draw.circle(surface, cfg.probe_color, center, round(cfg.probe_radius))


def _draw_hud(
    surface: pygame.Surface,
    state: GameState,
    cfg: GameConfig,
    font: pygame.font.Font,
) -> None:
    angle_deg = state.angle_to_target * 57.2958
    text = f"step {state.step_index}  distance {state.distance_to_target:.1f}  angle {angle_deg:.1f}"
    if state.success:
        text = "success  " + text
        color = cfg.success_color
    else:
        color = cfg.hud_color
    label = font.render(text, True, color)
    surface.blit(label, (12, 10))


def _pygame_points(points: list[Vec2]) -> list[tuple[int, int]]:
    return [(round(point.x), round(point.y)) for point in points]
