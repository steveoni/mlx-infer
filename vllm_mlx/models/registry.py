"""Model registry — lazy-import map from HuggingFace architecture strings to classes."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_mlx.models.base import BaseModel

# Map HuggingFace
MODEL_REGISTRY: dict[str, tuple[str, str]] = {
    "Qwen2ForCausalLM":  (".qwen3", "Qwen3ForCausalLM"),
    "Qwen3ForCausalLM":  (".qwen3", "Qwen3ForCausalLM"),
    "LlamaForCausalLM":  (".llama", "LlamaForCausalLM"),
    "MistralForCausalLM": (".llama", "LlamaForCausalLM"),
}


def get_model_class(architecture: str) -> type[BaseModel]:
    """
    Lazy-import and return the model class for a given HF architecture string.

    Raises:
        KeyError: if the architecture is not registered.
    """
    if architecture not in MODEL_REGISTRY:
        supported = list(MODEL_REGISTRY.keys())
        raise KeyError(
            f"Architecture '{architecture}' is not supported. "
            f"Supported architectures: {supported}"
        )
    module_path, class_name = MODEL_REGISTRY[architecture]
    module = importlib.import_module(module_path, package=__package__)
    return getattr(module, class_name)
