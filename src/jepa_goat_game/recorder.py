from __future__ import annotations

import json
import shutil
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import TextIO

import pygame

from .config import GameConfig
from .state import GameState, Keys, body_to_dict


class EpisodeRecorder:
    def __init__(
        self,
        out_dir: Path,
        cfg: GameConfig,
        save_frames: bool = True,
        episode_id: str | None = None,
    ) -> None:
        self.episode_id = episode_id or time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
        self.root = out_dir / self.episode_id
        self.frames_dir = self.root / "frames"
        self.save_frames = save_frames
        self.cfg = cfg
        self._steps_file: TextIO | None = None
        self.frame_count = 0
        self.started_at = time.time()

    def __enter__(self) -> "EpisodeRecorder":
        self.root.mkdir(parents=True, exist_ok=False)
        if self.save_frames:
            self.frames_dir.mkdir(parents=True, exist_ok=True)
        self._steps_file = (self.root / "steps.jsonl").open("w", encoding="utf-8")
        self._write_episode_metadata(status="running")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._steps_file is not None:
            self._steps_file.close()
            self._steps_file = None

    @property
    def episode_path(self) -> Path:
        return self.root

    def record_step(
        self,
        surface: pygame.Surface,
        state: GameState,
        keys: Keys,
        dt: float,
    ) -> None:
        if self._steps_file is None:
            raise RuntimeError("EpisodeRecorder must be used as a context manager")

        log_step = max(0, state.step_index - 1)
        frame_name = f"frame_{log_step:06d}.png"
        frame_path = self.frames_dir / frame_name
        rel_frame_path = f"frames/{frame_name}"
        if self.save_frames:
            pygame.image.save(surface, frame_path)
        else:
            rel_frame_path = ""

        action = keys.action_vector()
        row = {
            "episode_id": self.episode_id,
            "step": log_step,
            "timestamp": round(time.time(), 6),
            "dt": dt,
            "keys": keys.as_dict(),
            "action": action.as_list(),
            "probe": {
                **body_to_dict(state.probe),
                "radius": self.cfg.probe_radius,
            },
            "object": {
                **body_to_dict(state.obj),
                "geometry": {
                    "top_width": self.cfg.object_top_width,
                    "top_height": self.cfg.object_top_height,
                    "stem_width": self.cfg.object_stem_width,
                    "stem_height": self.cfg.object_stem_height,
                    "rotation": state.obj.angle,
                },
            },
            "target": {
                "position": state.target_pos.as_list(),
                "tolerance": self.cfg.target_tolerance,
                "rotation": state.target_angle,
                "angle_tolerance": self.cfg.target_angle_tolerance,
            },
            "success": state.success,
            "distance_to_target": round(state.distance_to_target, 4),
            "angle_to_target": round(state.angle_to_target, 6),
            "frame_path": rel_frame_path,
        }
        self._steps_file.write(json.dumps(row, separators=(",", ":")) + "\n")
        self._steps_file.flush()
        self.frame_count += int(self.save_frames)

    def finalize(self, state: GameState, status: str) -> None:
        self._write_episode_metadata(status=status, final_state=state)

    def discard(self) -> None:
        if self._steps_file is not None:
            self._steps_file.close()
            self._steps_file = None
        if self.root.exists():
            shutil.rmtree(self.root)

    def _write_episode_metadata(
        self,
        status: str,
        final_state: GameState | None = None,
    ) -> None:
        payload = {
            "episode_id": self.episode_id,
            "status": status,
            "started_at": self.started_at,
            "updated_at": time.time(),
            "frame_count": self.frame_count,
            "config": asdict(self.cfg),
        }
        if final_state is not None:
            payload["final"] = {
                "step": final_state.step_index,
                "success": final_state.success,
                "distance_to_target": round(final_state.distance_to_target, 4),
                "angle_to_target": round(final_state.angle_to_target, 6),
                "probe": body_to_dict(final_state.probe),
                "object": body_to_dict(final_state.obj),
                "target": {
                    "position": final_state.target_pos.as_list(),
                    "rotation": round(final_state.target_angle, 6),
                },
            }
        with (self.root / "episode.json").open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
