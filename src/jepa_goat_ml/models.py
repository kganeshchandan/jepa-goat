from __future__ import annotations

import math

import torch
from torch import nn


def sinusoidal_position_embedding(length: int, dim: int) -> torch.Tensor:
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim)
    )
    embedding = torch.zeros(1, length, dim, dtype=torch.float32)
    embedding[0, :, 0::2] = torch.sin(position * div_term)
    embedding[0, :, 1::2] = torch.cos(position * div_term[: embedding[0, :, 1::2].shape[1]])
    return embedding


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


class ViTFrameEncoder(nn.Module):
    def __init__(
        self,
        latent_dim: int = 128,
        in_channels: int = 1,
        image_size: int = 128,
        patch_size: int = 16,
        depth: int = 4,
        heads: int = 4,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        projection: str = "identity",
    ) -> None:
        super().__init__()
        if projection not in {"identity", "batchnorm"}:
            raise ValueError(
                f"projection must be 'identity' or 'batchnorm', got {projection!r}"
            )
        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size={image_size} must be divisible by patch_size={patch_size}"
            )
        self.latent_dim = latent_dim
        self.in_channels = in_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.projection_type = projection
        self.num_patches = (image_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(
            in_channels,
            latent_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, latent_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, latent_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=heads,
            dim_feedforward=latent_dim * mlp_ratio,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer,
            num_layers=depth,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(latent_dim)
        if projection == "batchnorm":
            self.projection = nn.Sequential(
                nn.Linear(latent_dim, latent_dim),
                nn.BatchNorm1d(latent_dim),
            )
        else:
            self.projection = nn.Identity()
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(frames).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(frames.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos_embed
        tokens = self.blocks(tokens)
        return self.projection(self.norm(tokens[:, 0]))


class ActionTokenPredictor(nn.Module):
    def __init__(
        self,
        horizon: int,
        latent_dim: int = 128,
        action_dim: int = 4,
        action_vocab_size: int = 16,
        depth: int = 4,
        heads: int = 4,
        mlp_ratio: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.action_vocab_size = action_vocab_size
        self.action_embed = nn.Embedding(action_vocab_size, latent_dim)
        self.register_buffer(
            "action_pos_embed",
            sinusoidal_position_embedding(horizon, latent_dim),
        )
        self.type_embed = nn.Parameter(torch.zeros(1, horizon + 1, latent_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=heads,
            dim_feedforward=latent_dim * mlp_ratio,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer,
            num_layers=depth,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(latent_dim)
        self.out = nn.Linear(latent_dim, latent_dim)
        nn.init.trunc_normal_(self.type_embed, std=0.02)

    def forward(self, context_latent: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        if actions.shape[-1] != self.action_dim:
            raise ValueError(
                f"Expected action_dim={self.action_dim}, got shape {tuple(actions.shape)}"
            )
        if actions.shape[1] != self.horizon:
            raise ValueError(
                f"Expected horizon={self.horizon}, got action shape {tuple(actions.shape)}"
            )
        context_token = context_latent.unsqueeze(1)
        action_ids = self.action_ids(actions)
        action_tokens = self.action_embed(action_ids) + self.action_pos_embed
        tokens = torch.cat([context_token, action_tokens], dim=1) + self.type_embed
        tokens = self.blocks(tokens)
        return self.out(self.norm(tokens[:, 0]))

    def action_ids(self, actions: torch.Tensor) -> torch.Tensor:
        bits = (actions > 0.5).to(torch.long)
        weights = torch.tensor([8, 4, 2, 1], dtype=torch.long, device=actions.device)
        return torch.sum(bits * weights, dim=-1).clamp(0, self.action_vocab_size - 1)


class CausalNextLatentPredictor(nn.Module):
    def __init__(
        self,
        horizon: int,
        latent_dim: int = 128,
        action_dim: int = 4,
        action_vocab_size: int = 16,
        depth: int = 4,
        heads: int = 4,
        mlp_ratio: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.action_vocab_size = action_vocab_size
        self.latent_proj = nn.Linear(latent_dim, latent_dim)
        self.action_embed = nn.Embedding(action_vocab_size, latent_dim)
        self.register_buffer(
            "pos_embed",
            sinusoidal_position_embedding(horizon, latent_dim),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=heads,
            dim_feedforward=latent_dim * mlp_ratio,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer,
            num_layers=depth,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(latent_dim)
        self.out = nn.Linear(latent_dim, latent_dim)

    def forward(self, latents: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        if latents.ndim != 3:
            raise ValueError(f"Expected latents [B,H,D], got {tuple(latents.shape)}")
        if actions.shape[-1] != self.action_dim:
            raise ValueError(
                f"Expected action_dim={self.action_dim}, got shape {tuple(actions.shape)}"
            )
        if actions.shape[1] != self.horizon or latents.shape[1] != self.horizon:
            raise ValueError(
                f"Expected horizon={self.horizon}, got latents {tuple(latents.shape)} "
                f"and actions {tuple(actions.shape)}"
            )
        action_ids = self.action_ids(actions)
        tokens = self.latent_proj(latents) + self.action_embed(action_ids) + self.pos_embed
        mask = torch.triu(
            torch.ones(self.horizon, self.horizon, dtype=torch.bool, device=latents.device),
            diagonal=1,
        )
        tokens = self.blocks(tokens, mask=mask)
        return self.out(self.norm(tokens))

    def action_ids(self, actions: torch.Tensor) -> torch.Tensor:
        bits = (actions > 0.5).to(torch.long)
        weights = torch.tensor([8, 4, 2, 1], dtype=torch.long, device=actions.device)
        return torch.sum(bits * weights, dim=-1).clamp(0, self.action_vocab_size - 1)


class DecoderNextLatentPredictor(nn.Module):
    def __init__(
        self,
        num_frame_tokens: int,
        frame_skip: int,
        latent_dim: int = 128,
        action_dim: int = 4,
        action_vocab_size: int = 16,
        depth: int = 4,
        heads: int = 4,
        mlp_ratio: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if num_frame_tokens < 1:
            raise ValueError(f"num_frame_tokens must be >= 1, got {num_frame_tokens}")
        if frame_skip < 1:
            raise ValueError(f"frame_skip must be >= 1, got {frame_skip}")
        self.num_frame_tokens = num_frame_tokens
        self.frame_skip = frame_skip
        self.action_dim = action_dim
        self.action_vocab_size = action_vocab_size
        self.frame_proj = nn.Linear(latent_dim, latent_dim)
        self.action_embed = nn.Embedding(action_vocab_size, latent_dim)
        self.action_norm = nn.LayerNorm(latent_dim)
        self.register_buffer(
            "frame_pos_embed",
            sinusoidal_position_embedding(num_frame_tokens, latent_dim),
        )
        self.register_buffer(
            "action_pos_embed",
            sinusoidal_position_embedding(num_frame_tokens, latent_dim),
        )
        layer = nn.TransformerDecoderLayer(
            d_model=latent_dim,
            nhead=heads,
            dim_feedforward=latent_dim * mlp_ratio,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerDecoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(latent_dim)
        self.out = nn.Linear(latent_dim, latent_dim)

    def forward(self, frame_latents: torch.Tensor, action_blocks: torch.Tensor) -> torch.Tensor:
        return self.forward_sequence(frame_latents, action_blocks)[:, -1]

    def forward_sequence(self, frame_latents: torch.Tensor, action_blocks: torch.Tensor) -> torch.Tensor:
        if frame_latents.ndim != 3:
            raise ValueError(
                f"Expected frame_latents [B,T,D], got {tuple(frame_latents.shape)}"
            )
        if action_blocks.ndim != 4:
            raise ValueError(
                f"Expected action_blocks [B,T,S,A], got {tuple(action_blocks.shape)}"
            )
        if action_blocks.shape[-1] != self.action_dim:
            raise ValueError(
                f"Expected action_dim={self.action_dim}, got shape {tuple(action_blocks.shape)}"
            )
        if frame_latents.shape[1] != self.num_frame_tokens:
            raise ValueError(
                f"Expected {self.num_frame_tokens} frame tokens, got {tuple(frame_latents.shape)}"
            )
        if action_blocks.shape[1] != self.num_frame_tokens or action_blocks.shape[2] != self.frame_skip:
            raise ValueError(
                f"Expected action blocks [B,{self.num_frame_tokens},{self.frame_skip},{self.action_dim}], "
                f"got {tuple(action_blocks.shape)}"
            )

        frame_tokens = self.frame_proj(frame_latents) + self.frame_pos_embed
        action_tokens = self.encode_action_blocks(action_blocks) + self.action_pos_embed
        mask = torch.triu(
            torch.ones(
                self.num_frame_tokens,
                self.num_frame_tokens,
                dtype=torch.bool,
                device=frame_latents.device,
            ),
            diagonal=1,
        )
        decoded = self.blocks(tgt=frame_tokens, memory=action_tokens, tgt_mask=mask)
        return self.out(self.norm(decoded))

    def encode_action_blocks(self, action_blocks: torch.Tensor) -> torch.Tensor:
        action_ids = self.action_ids(action_blocks)
        action_tokens = self.action_embed(action_ids).mean(dim=2)
        return self.action_norm(action_tokens)

    def action_ids(self, actions: torch.Tensor) -> torch.Tensor:
        bits = (actions > 0.5).to(torch.long)
        weights = torch.tensor([8, 4, 2, 1], dtype=torch.long, device=actions.device)
        return torch.sum(bits * weights, dim=-1).clamp(0, self.action_vocab_size - 1)


class TransitionEncoderLatentPredictor(nn.Module):
    def __init__(
        self,
        num_frame_tokens: int,
        frame_skip: int,
        latent_dim: int = 128,
        action_dim: int = 4,
        action_vocab_size: int = 16,
        depth: int = 4,
        heads: int = 4,
        mlp_ratio: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if num_frame_tokens < 1:
            raise ValueError(f"num_frame_tokens must be >= 1, got {num_frame_tokens}")
        if frame_skip < 1:
            raise ValueError(f"frame_skip must be >= 1, got {frame_skip}")
        self.num_frame_tokens = num_frame_tokens
        self.frame_skip = frame_skip
        self.action_dim = action_dim
        self.action_vocab_size = action_vocab_size
        self.frame_proj = nn.Linear(latent_dim, latent_dim)
        self.action_embed = nn.Embedding(action_vocab_size, latent_dim)
        self.action_norm = nn.LayerNorm(latent_dim)
        self.token_norm = nn.LayerNorm(latent_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=heads,
            dim_feedforward=latent_dim * mlp_ratio,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer,
            num_layers=depth,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(latent_dim)
        self.out = nn.Linear(latent_dim, latent_dim)

    def forward(self, frame_latents: torch.Tensor, action_blocks: torch.Tensor) -> torch.Tensor:
        return self.forward_sequence(frame_latents, action_blocks)[:, -1]

    def forward_sequence(self, frame_latents: torch.Tensor, action_blocks: torch.Tensor) -> torch.Tensor:
        if frame_latents.ndim != 3:
            raise ValueError(
                f"Expected frame_latents [B,T,D], got {tuple(frame_latents.shape)}"
            )
        if action_blocks.ndim != 4:
            raise ValueError(
                f"Expected action_blocks [B,T,S,A], got {tuple(action_blocks.shape)}"
            )
        if action_blocks.shape[-1] != self.action_dim:
            raise ValueError(
                f"Expected action_dim={self.action_dim}, got shape {tuple(action_blocks.shape)}"
            )
        if frame_latents.shape[1] != self.num_frame_tokens:
            raise ValueError(
                f"Expected {self.num_frame_tokens} frame tokens, got {tuple(frame_latents.shape)}"
            )
        if action_blocks.shape[1] != self.num_frame_tokens or action_blocks.shape[2] != self.frame_skip:
            raise ValueError(
                f"Expected action blocks [B,{self.num_frame_tokens},{self.frame_skip},{self.action_dim}], "
                f"got {tuple(action_blocks.shape)}"
            )

        tokens = self.token_norm(self.frame_proj(frame_latents) + self.encode_action_blocks(action_blocks))
        mask = torch.triu(
            torch.ones(
                self.num_frame_tokens,
                self.num_frame_tokens,
                dtype=torch.bool,
                device=frame_latents.device,
            ),
            diagonal=1,
        )
        encoded = self.blocks(tokens, mask=mask)
        return self.out(self.norm(encoded))

    def encode_action_blocks(self, action_blocks: torch.Tensor) -> torch.Tensor:
        action_ids = self.action_ids(action_blocks)
        action_tokens = self.action_embed(action_ids).mean(dim=2)
        return self.action_norm(action_tokens)

    def action_ids(self, actions: torch.Tensor) -> torch.Tensor:
        bits = (actions > 0.5).to(torch.long)
        weights = torch.tensor([8, 4, 2, 1], dtype=torch.long, device=actions.device)
        return torch.sum(bits * weights, dim=-1).clamp(0, self.action_vocab_size - 1)


class LeWMAdaLNBlock(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        heads: int,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(latent_dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(
            latent_dim,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(latent_dim, elementwise_affine=False)
        hidden_dim = latent_dim * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.Dropout(dropout),
        )
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(latent_dim, 6 * latent_dim),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        action_cond: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = self.adaLN(action_cond).chunk(6, dim=-1)
        attn_in = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(
            attn_in,
            attn_in,
            attn_in,
            attn_mask=attn_mask,
            need_weights=False,
        )
        x = x + gate_msa * attn_out
        mlp_in = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp * self.mlp(mlp_in)
        return x


class LeWMLatentPredictor(nn.Module):
    def __init__(
        self,
        num_frame_tokens: int,
        frame_skip: int,
        latent_dim: int = 128,
        action_dim: int = 4,
        action_vocab_size: int = 16,
        depth: int = 6,
        heads: int = 4,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        del action_vocab_size
        if num_frame_tokens < 1:
            raise ValueError(f"num_frame_tokens must be >= 1, got {num_frame_tokens}")
        if frame_skip < 1:
            raise ValueError(f"frame_skip must be >= 1, got {frame_skip}")
        self.num_frame_tokens = num_frame_tokens
        self.frame_skip = frame_skip
        self.action_dim = action_dim
        self.frame_proj = nn.Linear(latent_dim, latent_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_frame_tokens, latent_dim))
        self.action_encoder = nn.Sequential(
            nn.Linear(frame_skip * action_dim, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.blocks = nn.ModuleList(
            [
                LeWMAdaLNBlock(
                    latent_dim=latent_dim,
                    heads=heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(latent_dim)
        self.out = nn.Linear(latent_dim, latent_dim)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, frame_latents: torch.Tensor, action_blocks: torch.Tensor) -> torch.Tensor:
        return self.forward_sequence(frame_latents, action_blocks)[:, -1]

    def forward_sequence(self, frame_latents: torch.Tensor, action_blocks: torch.Tensor) -> torch.Tensor:
        if frame_latents.ndim != 3:
            raise ValueError(
                f"Expected frame_latents [B,T,D], got {tuple(frame_latents.shape)}"
            )
        if action_blocks.ndim != 4:
            raise ValueError(
                f"Expected action_blocks [B,T,S,A], got {tuple(action_blocks.shape)}"
            )
        if action_blocks.shape[-1] != self.action_dim:
            raise ValueError(
                f"Expected action_dim={self.action_dim}, got shape {tuple(action_blocks.shape)}"
            )
        if frame_latents.shape[1] != self.num_frame_tokens:
            raise ValueError(
                f"Expected {self.num_frame_tokens} frame tokens, got {tuple(frame_latents.shape)}"
            )
        if action_blocks.shape[1] != self.num_frame_tokens or action_blocks.shape[2] != self.frame_skip:
            raise ValueError(
                f"Expected action blocks [B,{self.num_frame_tokens},{self.frame_skip},{self.action_dim}], "
                f"got {tuple(action_blocks.shape)}"
            )
        action_cond = self.action_encoder(action_blocks.flatten(start_dim=2))
        x = self.frame_proj(frame_latents) + self.pos_embed
        mask = torch.triu(
            torch.ones(
                self.num_frame_tokens,
                self.num_frame_tokens,
                dtype=torch.bool,
                device=frame_latents.device,
            ),
            diagonal=1,
        )
        for block in self.blocks:
            x = block(x, action_cond, attn_mask=mask)
        return self.out(self.norm(x))


class ActionConditionedJEPA(nn.Module):
    def __init__(
        self,
        horizon: int = 15,
        latent_dim: int = 128,
        context_frames: int = 1,
        image_size: int = 128,
        patch_size: int = 16,
        vit_depth: int = 4,
        vit_heads: int = 4,
        predictor_depth: int = 4,
        dropout: float = 0.05,
        encoder_dropout: float = 0.0,
        encoder_projection: str = "identity",
        predictor_dropout: float | None = None,
        action_dim: int = 4,
        action_vocab_size: int = 16,
        grayscale: bool = True,
        prediction_residual: str = "add",
        target_encoder_mode: str = "ema",
        predictor_type: str = "action_tokens",
        frame_skip: int = 1,
        predict_frame_blocks: int | None = None,
    ) -> None:
        super().__init__()
        if predictor_type == "vit":
            predictor_type = "action_tokens"
        if predictor_type not in {
            "action_tokens",
            "causal_next",
            "decoder_next",
            "transition_encoder",
            "lewm",
        }:
            raise ValueError(
                "predictor_type must be 'action_tokens', 'causal_next', "
                f"'decoder_next', 'transition_encoder', or 'lewm', got {predictor_type!r}"
            )
        if prediction_residual not in {"add", "none"}:
            raise ValueError(
                f"prediction_residual must be 'add' or 'none', got {prediction_residual!r}"
            )
        if target_encoder_mode not in {"ema", "online"}:
            raise ValueError(
                f"target_encoder_mode must be 'ema' or 'online', got {target_encoder_mode!r}"
            )
        self.horizon = horizon
        self.latent_dim = latent_dim
        self.context_frames = max(1, context_frames)
        self.image_size = image_size
        self.patch_size = patch_size
        self.vit_depth = vit_depth
        self.vit_heads = vit_heads
        self.predictor_depth = predictor_depth
        self.dropout = dropout
        self.encoder_dropout = encoder_dropout
        self.encoder_projection = encoder_projection
        self.predictor_dropout = dropout if predictor_dropout is None else predictor_dropout
        self.action_dim = action_dim
        self.action_vocab_size = action_vocab_size
        self.grayscale = grayscale
        self.prediction_residual = prediction_residual
        self.target_encoder_mode = target_encoder_mode
        self.predictor_type = predictor_type
        self.frame_skip = frame_skip
        self.predict_frame_blocks = (
            predict_frame_blocks
            if predict_frame_blocks is not None
            else max(1, horizon // max(1, frame_skip))
        )
        self.frame_channels = 1 if self.grayscale else 3

        in_channels = self.frame_channels * self.context_frames
        self.context_encoder = ViTFrameEncoder(
            latent_dim,
            in_channels=in_channels,
            image_size=image_size,
            patch_size=patch_size,
            depth=vit_depth,
            heads=vit_heads,
            dropout=encoder_dropout,
            projection=encoder_projection,
        )
        self.target_encoder = ViTFrameEncoder(
            latent_dim,
            in_channels=in_channels,
            image_size=image_size,
            patch_size=patch_size,
            depth=vit_depth,
            heads=vit_heads,
            dropout=encoder_dropout,
            projection=encoder_projection,
        )
        if predictor_type == "causal_next":
            self.predictor = CausalNextLatentPredictor(
                horizon,
                latent_dim=latent_dim,
                action_dim=action_dim,
                action_vocab_size=action_vocab_size,
                depth=predictor_depth,
                heads=vit_heads,
                dropout=self.predictor_dropout,
            )
        elif predictor_type in {"decoder_next", "transition_encoder", "lewm"}:
            if self.predict_frame_blocks * self.frame_skip != self.horizon:
                raise ValueError(
                    f"{predictor_type} expects horizon == predict_frame_blocks * frame_skip; "
                    f"got horizon={self.horizon}, predict_frame_blocks={self.predict_frame_blocks}, "
                    f"frame_skip={self.frame_skip}"
                )
            predictor_cls = (
                DecoderNextLatentPredictor
                if predictor_type == "decoder_next"
                else LeWMLatentPredictor
                if predictor_type == "lewm"
                else TransitionEncoderLatentPredictor
            )
            self.predictor = predictor_cls(
                self.predict_frame_blocks,
                self.frame_skip,
                latent_dim=latent_dim,
                action_dim=action_dim,
                action_vocab_size=action_vocab_size,
                depth=predictor_depth,
                heads=vit_heads,
                dropout=self.predictor_dropout,
            )
        else:
            self.predictor = ActionTokenPredictor(
                horizon,
                latent_dim=latent_dim,
                action_dim=action_dim,
                action_vocab_size=action_vocab_size,
                depth=predictor_depth,
                heads=vit_heads,
                dropout=self.predictor_dropout,
            )
        self.prediction_norm = nn.LayerNorm(latent_dim, elementwise_affine=False)
        self.target_encoder.load_state_dict(self.context_encoder.state_dict())
        for param in self.target_encoder.parameters():
            param.requires_grad_(False)

    def forward(self, frame_t: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        context_z = self.encode_context(frame_t)
        return self.predict_from_latents(context_z, actions)

    @torch.no_grad()
    def encode_target(self, frame_tk: torch.Tensor) -> torch.Tensor:
        return self.target_encoder(frame_tk)

    def encode_context(self, frame_t: torch.Tensor) -> torch.Tensor:
        return self.context_encoder(frame_t)

    def predict_from_latents(
        self,
        context_latent: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        if self.predictor_type == "causal_next":
            if context_latent.ndim != 2:
                raise ValueError(
                    f"Expected context_latent [B,D], got {tuple(context_latent.shape)}"
                )
            latents = context_latent.unsqueeze(1).expand(-1, actions.shape[1], -1)
            pred_seq = self.predictor(latents, actions)
            return self.prediction_norm(pred_seq[:, -1])
        if self.predictor_type in {"decoder_next", "transition_encoder", "lewm"}:
            if context_latent.ndim != 2:
                raise ValueError(
                    f"Expected context_latent [B,D], got {tuple(context_latent.shape)}"
                )
            action_blocks = self.actions_to_blocks(actions)
            latents = context_latent.unsqueeze(1).expand(
                -1, self.predict_frame_blocks, -1
            )
            pred_z = self.predictor(latents, action_blocks)
            return self.prediction_norm(pred_z)
        delta_z = self.predictor(context_latent, actions)
        if self.prediction_residual == "add":
            pred_z = context_latent + delta_z
        else:
            pred_z = delta_z
        return self.prediction_norm(pred_z)

    def forward_sequence(
        self,
        frame_seq: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.predictor_type != "causal_next":
            raise ValueError("forward_sequence requires predictor_type='causal_next'")
        if frame_seq.ndim != 5:
            raise ValueError(f"Expected frame_seq [B,H+1,C,W,H], got {tuple(frame_seq.shape)}")
        if frame_seq.shape[1] != self.horizon + 1:
            raise ValueError(
                f"Expected {self.horizon + 1} frames, got frame_seq shape {tuple(frame_seq.shape)}"
            )
        batch, steps, channels, height, width = frame_seq.shape
        flat = frame_seq.reshape(batch * steps, channels, height, width)
        encoded = self.encode_context(flat).reshape(batch, steps, self.latent_dim)
        context_z_seq = encoded[:, :-1]
        target_z_seq = encoded[:, 1:]
        pred_z_seq = self.predictor(context_z_seq, actions)
        pred_z_seq = self.prediction_norm(pred_z_seq)
        return pred_z_seq, target_z_seq, context_z_seq

    def forward_skipped_decoder(
        self,
        frame_seq: torch.Tensor,
        action_blocks: torch.Tensor,
        target_frame: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.predictor_type not in {"decoder_next", "transition_encoder", "lewm"}:
            raise ValueError(
                "forward_skipped_decoder requires predictor_type='decoder_next' "
                "'transition_encoder', or 'lewm'"
            )
        if frame_seq.ndim != 5:
            raise ValueError(f"Expected frame_seq [B,T,C,H,W], got {tuple(frame_seq.shape)}")
        if frame_seq.shape[1] != self.predict_frame_blocks:
            raise ValueError(
                f"Expected {self.predict_frame_blocks} frame tokens, got {tuple(frame_seq.shape)}"
            )
        batch, steps, channels, height, width = frame_seq.shape
        flat = frame_seq.reshape(batch * steps, channels, height, width)
        context_z_seq = self.encode_context(flat).reshape(batch, steps, self.latent_dim)
        if target_frame.ndim == 5:
            if target_frame.shape[1] != steps:
                raise ValueError(
                    f"Expected target sequence with {steps} frames, got {tuple(target_frame.shape)}"
                )
            target_flat = target_frame.reshape(batch * steps, channels, height, width)
            target_z = self.encode_context(target_flat).reshape(batch, steps, self.latent_dim)
            pred_z = self.predictor.forward_sequence(context_z_seq, action_blocks)
        elif target_frame.ndim == 4:
            target_z = self.encode_context(target_frame)
            pred_z = self.predictor(context_z_seq, action_blocks)
        else:
            raise ValueError(
                f"Expected target_frame [B,C,H,W] or [B,T,C,H,W], got {tuple(target_frame.shape)}"
            )
        pred_z = self.prediction_norm(pred_z)
        return pred_z, target_z, context_z_seq

    def actions_to_blocks(self, actions: torch.Tensor) -> torch.Tensor:
        if actions.ndim == 4:
            return actions
        if actions.ndim != 3:
            raise ValueError(f"Expected actions [B,H,A] or [B,T,S,A], got {tuple(actions.shape)}")
        expected_horizon = self.predict_frame_blocks * self.frame_skip
        if actions.shape[1] != expected_horizon:
            raise ValueError(
                f"Expected {expected_horizon} raw actions, got {tuple(actions.shape)}"
            )
        return actions.reshape(
            actions.shape[0],
            self.predict_frame_blocks,
            self.frame_skip,
            actions.shape[-1],
        )


def model_kwargs_from_args(args: dict[str, object]) -> dict[str, object]:
    return {
        "horizon": int(args.get("horizon", 15)),
        "latent_dim": int(args.get("latent_dim", 128)),
        "context_frames": int(args.get("context_frames", 1)),
        "image_size": int(args.get("image_size", 128)),
        "patch_size": int(args.get("patch_size", 16)),
        "vit_depth": int(args.get("vit_depth", 4)),
        "vit_heads": int(args.get("vit_heads", 4)),
        "predictor_depth": int(args.get("predictor_depth", 4)),
        "dropout": float(args.get("dropout", 0.05)),
        "encoder_dropout": float(args.get("encoder_dropout", 0.0)),
        "encoder_projection": str(args.get("encoder_projection", "identity")),
        "predictor_dropout": (
            None
            if args.get("predictor_dropout") is None
            else float(args.get("predictor_dropout", 0.05))
        ),
        "action_dim": int(args.get("action_dim", 4)),
        "action_vocab_size": int(args.get("action_vocab_size", 16)),
        "grayscale": bool(args.get("grayscale", True)),
        "prediction_residual": str(args.get("prediction_residual", "add")),
        "target_encoder_mode": str(args.get("target_encoder_mode", "ema")),
        "predictor_type": str(args.get("predictor_type", "action_tokens")),
        "frame_skip": int(args.get("frame_skip", 1)),
        "predict_frame_blocks": (
            None
            if args.get("predict_frame_blocks") is None
            else int(args.get("predict_frame_blocks", 1))
        ),
    }


def build_model_from_args(args: dict[str, object]) -> ActionConditionedJEPA:
    return ActionConditionedJEPA(**model_kwargs_from_args(args))


def build_model_from_checkpoint(ckpt: dict[str, object]) -> ActionConditionedJEPA:
    return build_model_from_args(dict(ckpt["args"]))
