from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class FrameEncoder(nn.Module):
    def __init__(self, latent_dim: int = 128, in_channels: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 192, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(192, latent_dim),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.net(frames)


class ActionEncoder(nn.Module):
    def __init__(self, horizon: int, action_dim: int = 2, hidden_dim: int = 128) -> None:
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.gru = nn.GRU(
            input_size=action_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        if actions.shape[-1] != self.action_dim:
            raise ValueError(f"Expected action_dim={self.action_dim}, got shape {tuple(actions.shape)}")
        _, hidden = self.gru(actions)
        return self.proj(hidden[-1])


class JepaPredictor(nn.Module):
    def __init__(self, latent_dim: int = 128, action_hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_hidden_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, latent_dim),
        )

    def forward(self, context_latent: torch.Tensor, action_latent: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([context_latent, action_latent], dim=1))


class ActionConditionedJEPA(nn.Module):
    def __init__(self, horizon: int = 5, latent_dim: int = 128, context_frames: int = 1) -> None:
        super().__init__()
        self.horizon = horizon
        self.latent_dim = latent_dim
        self.context_frames = max(1, context_frames)
        self.action_dim = 2
        self.context_encoder = FrameEncoder(latent_dim, in_channels=3 * self.context_frames)
        self.target_encoder = FrameEncoder(latent_dim, in_channels=3 * self.context_frames)
        self.action_encoder = ActionEncoder(horizon, action_dim=self.action_dim)
        self.predictor = JepaPredictor(latent_dim)
        self.target_encoder.load_state_dict(self.context_encoder.state_dict())
        for param in self.target_encoder.parameters():
            param.requires_grad_(False)

    def forward(self, frame_t: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        context_z = self.context_encoder(frame_t)
        context_z = F.normalize(context_z, dim=1)
        action_z = self.action_encoder(actions)
        delta_z = self.predictor(context_z, action_z)
        return F.normalize(context_z + delta_z, dim=1)

    @torch.no_grad()
    def encode_target(self, frame_tk: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.target_encoder(frame_tk), dim=1)

    def encode_context(self, frame_t: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.context_encoder(frame_t), dim=1)
