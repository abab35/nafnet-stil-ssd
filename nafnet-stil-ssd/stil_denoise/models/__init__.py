from __future__ import annotations

from typing import Any

from torch import nn

from .nafnet import NAFNetDenoiser


def build_model(cfg: dict[str, Any]) -> nn.Module:
    cfg = dict(cfg)
    name = cfg.pop("name", "nafnet").lower()
    if name in {"nafnet", "nafnet_denoiser"}:
        return NAFNetDenoiser(**cfg)
    raise ValueError(f"Unknown model name: {name}. This project only includes NAFNet.")


__all__ = ["NAFNetDenoiser", "build_model"]
