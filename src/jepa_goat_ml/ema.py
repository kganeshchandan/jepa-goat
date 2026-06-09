from __future__ import annotations

import torch
from torch import nn


@torch.no_grad()
def update_ema(target_encoder: nn.Module, context_encoder: nn.Module, momentum: float) -> None:
    for target_param, context_param in zip(
        target_encoder.parameters(),
        context_encoder.parameters(),
        strict=True,
    ):
        target_param.data.mul_(momentum).add_(context_param.data, alpha=1.0 - momentum)
