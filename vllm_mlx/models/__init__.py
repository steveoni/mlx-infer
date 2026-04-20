"""Models sub-package — public API."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_mlx.models.registry import MODEL_REGISTRY, get_model_class

if TYPE_CHECKING:
    from vllm_mlx.models.base import BaseModel
    from vllm_mlx.models.config import ModelConfig


def create_model(model_config: ModelConfig) -> BaseModel:
    if not model_config.architectures:
        raise ValueError("ModelConfig has no architectures specified.")
    arch = model_config.architectures[0]
    model_cls = get_model_class(arch)
    return model_cls(model_config)


__all__ = ["MODEL_REGISTRY", "get_model_class", "create_model"]
