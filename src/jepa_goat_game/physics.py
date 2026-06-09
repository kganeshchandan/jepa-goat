from __future__ import annotations

from math import sqrt

import pygame

from .config import GameConfig
from .state import GameState, Keys, Vec2, rotate_point


def t_local_polygon(cfg: GameConfig) -> list[Vec2]:
    total_h = cfg.object_top_height + cfg.object_stem_height
    top_y = -total_h / 2.0
    join_y = top_y + cfg.object_top_height
    bottom_y = total_h / 2.0
    half_top = cfg.object_top_width / 2.0
    half_stem = cfg.object_stem_width / 2.0
    return [
        Vec2(-half_top, top_y),
        Vec2(half_top, top_y),
        Vec2(half_top, join_y),
        Vec2(half_stem, join_y),
        Vec2(half_stem, bottom_y),
        Vec2(-half_stem, bottom_y),
        Vec2(-half_stem, join_y),
        Vec2(-half_top, join_y),
    ]


def t_polygon(pos: Vec2, angle: float, cfg: GameConfig) -> list[Vec2]:
    points = []
    for local in t_local_polygon(cfg):
        rotated = rotate_point(local, angle)
        points.append(Vec2(pos.x + rotated.x, pos.y + rotated.y))
    return points


def t_bounds(pos: Vec2, angle: float, cfg: GameConfig) -> pygame.Rect:
    points = t_polygon(pos, angle, cfg)
    left = min(point.x for point in points)
    right = max(point.x for point in points)
    top = min(point.y for point in points)
    bottom = max(point.y for point in points)
    return pygame.Rect(round(left), round(top), round(right - left), round(bottom - top))


def step_world(state: GameState, keys: Keys, cfg: GameConfig, dt: float) -> None:
    action = keys.action_vector()

    state.probe.vel.x += action.x * cfg.probe_accel * dt
    state.probe.vel.y += action.y * cfg.probe_accel * dt
    _limit_speed(state.probe.vel, cfg.probe_max_speed)

    state.probe.pos.x += state.probe.vel.x * dt
    state.probe.pos.y += state.probe.vel.y * dt
    _clamp_probe(state, cfg)

    state.obj.pos.x += state.obj.vel.x * dt
    state.obj.pos.y += state.obj.vel.y * dt
    state.obj.angle += state.obj.angular_vel * dt
    _clamp_object(state, cfg)

    _resolve_circle_polygon_contact(state, t_polygon(state.obj.pos, state.obj.angle, cfg), cfg, dt)
    _clamp_probe(state, cfg)
    _clamp_object(state, cfg)

    state.probe.vel.x *= cfg.probe_damping
    state.probe.vel.y *= cfg.probe_damping
    state.obj.vel.x *= cfg.object_damping
    state.obj.vel.y *= cfg.object_damping
    state.obj.angular_vel *= cfg.object_angular_damping
    _limit_speed(state.obj.vel, cfg.object_max_speed)
    state.obj.angular_vel = max(
        -cfg.object_max_angular_speed,
        min(cfg.object_max_angular_speed, state.obj.angular_vel),
    )

    state.step_index += 1
    state.update_goal(cfg)


def _resolve_circle_polygon_contact(
    state: GameState,
    polygon: list[Vec2],
    cfg: GameConfig,
    dt: float,
) -> None:
    px, py = state.probe.pos.x, state.probe.pos.y
    closest = _closest_point_on_polygon(Vec2(px, py), polygon)
    dx = px - closest.x
    dy = py - closest.y
    dist_sq = dx * dx + dy * dy
    radius = cfg.probe_radius

    inside = _point_in_polygon(Vec2(px, py), polygon)
    if dist_sq >= radius * radius and not inside:
        return

    if dist_sq <= 1e-8:
        dx = px - state.obj.pos.x
        dy = py - state.obj.pos.y
        length = sqrt(dx * dx + dy * dy) or 1.0
        nx, ny = dx / length, dy / length
        penetration = radius
    else:
        dist = sqrt(dist_sq)
        nx, ny = dx / dist, dy / dist
        penetration = radius + dist if inside else radius - dist

    state.probe.pos.x += nx * penetration
    state.probe.pos.y += ny * penetration

    inward_speed = max(0.0, -(state.probe.vel.x * nx + state.probe.vel.y * ny))
    impulse = inward_speed * cfg.push_transfer + cfg.push_bias
    impulse_x = -nx * impulse
    impulse_y = -ny * impulse
    state.obj.vel.x += impulse_x * dt
    state.obj.vel.y += impulse_y * dt

    lever_x = closest.x - state.obj.pos.x
    lever_y = closest.y - state.obj.pos.y
    torque = lever_x * impulse_y - lever_y * impulse_x
    state.obj.angular_vel += torque * cfg.angular_transfer * dt

    bounce = max(0.0, state.probe.vel.x * nx + state.probe.vel.y * ny)
    state.probe.vel.x -= nx * bounce
    state.probe.vel.y -= ny * bounce


def _clamp_probe(state: GameState, cfg: GameConfig) -> None:
    r = cfg.probe_radius
    if state.probe.pos.x < r:
        state.probe.pos.x = r
        state.probe.vel.x = max(0.0, state.probe.vel.x)
    if state.probe.pos.x > cfg.width - r:
        state.probe.pos.x = cfg.width - r
        state.probe.vel.x = min(0.0, state.probe.vel.x)
    if state.probe.pos.y < r:
        state.probe.pos.y = r
        state.probe.vel.y = max(0.0, state.probe.vel.y)
    if state.probe.pos.y > cfg.height - r:
        state.probe.pos.y = cfg.height - r
        state.probe.vel.y = min(0.0, state.probe.vel.y)


def _clamp_object(state: GameState, cfg: GameConfig) -> None:
    bounds = t_bounds(state.obj.pos, state.obj.angle, cfg)
    dx = dy = 0.0
    if bounds.left < 0:
        dx = -bounds.left
        state.obj.vel.x = max(0.0, state.obj.vel.x)
    elif bounds.right > cfg.width:
        dx = cfg.width - bounds.right
        state.obj.vel.x = min(0.0, state.obj.vel.x)
    if bounds.top < 0:
        dy = -bounds.top
        state.obj.vel.y = max(0.0, state.obj.vel.y)
    elif bounds.bottom > cfg.height:
        dy = cfg.height - bounds.bottom
        state.obj.vel.y = min(0.0, state.obj.vel.y)
    state.obj.pos.x += dx
    state.obj.pos.y += dy
    if dx or dy:
        state.obj.angular_vel *= 0.7


def _closest_point_on_polygon(point: Vec2, polygon: list[Vec2]) -> Vec2:
    best = polygon[0]
    best_dist_sq = float("inf")
    for i, a in enumerate(polygon):
        b = polygon[(i + 1) % len(polygon)]
        candidate = _closest_point_on_segment(point, a, b)
        dx = point.x - candidate.x
        dy = point.y - candidate.y
        dist_sq = dx * dx + dy * dy
        if dist_sq < best_dist_sq:
            best = candidate
            best_dist_sq = dist_sq
    return best


def _closest_point_on_segment(point: Vec2, a: Vec2, b: Vec2) -> Vec2:
    ab_x = b.x - a.x
    ab_y = b.y - a.y
    length_sq = ab_x * ab_x + ab_y * ab_y
    if length_sq <= 1e-8:
        return a.copy()
    t = ((point.x - a.x) * ab_x + (point.y - a.y) * ab_y) / length_sq
    t = max(0.0, min(1.0, t))
    return Vec2(a.x + ab_x * t, a.y + ab_y * t)


def _point_in_polygon(point: Vec2, polygon: list[Vec2]) -> bool:
    inside = False
    j = len(polygon) - 1
    for i, pi in enumerate(polygon):
        pj = polygon[j]
        crosses = (pi.y > point.y) != (pj.y > point.y)
        if crosses:
            x_at_y = (pj.x - pi.x) * (point.y - pi.y) / (pj.y - pi.y) + pi.x
            if point.x < x_at_y:
                inside = not inside
        j = i
    return inside


def _limit_speed(vel: Vec2, max_speed: float) -> None:
    speed = sqrt(vel.x * vel.x + vel.y * vel.y)
    if speed <= max_speed or speed <= 1e-8:
        return
    scale = max_speed / speed
    vel.x *= scale
    vel.y *= scale
