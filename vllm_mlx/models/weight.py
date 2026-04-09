"""Weight loader — safetensors → mlx, with auto-quantize support."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlx.core as mx
import mlx.nn as nn

if TYPE_CHECKING:
    from vllm_mlx.config import EngineConfig
    from vllm_mlx.models.config import ModelConfig


def load_weights(
    model: nn.Module,
    model_path: str,
    model_config: ModelConfig,
    engine_config: EngineConfig,
) -> None:
    """
    Load model weights from safetensors files, with optional quantization.

    Steps:
    1. Load raw safetensors weights via mx.load.
    2. Run model.sanitize() if defined (rename/reshape keys).
    3. Apply quantization (pre-quantized model or on-the-fly).
    4. Load weights into model and force eval.
    """
    model_dir = Path(model_path)

    if not model_dir.exists():
        try:
            from huggingface_hub import snapshot_download
            resolved = snapshot_download(model_path, local_files_only=True)
            model_dir = Path(resolved)
        except Exception:
            raise FileNotFoundError(
                f"Model path {model_path} does not exist and could not be "
                "resolved from HuggingFace Hub cache."
            )

    weight_files = sorted(model_dir.glob("*.safetensors"))
    if not weight_files:
        # Fall back to HuggingFace Hub cache structure
        weight_files = sorted(model_dir.rglob("*.safetensors"))
    if not weight_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    weights: dict[str, mx.array] = {}
    for wf in weight_files:
        weights.update(mx.load(str(wf)))

    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)

    # Quantization
    if model_config.is_quantized:
        _apply_quantization(model, weights, model_config.quantization)  # type: ignore[arg-type]
    elif engine_config.quantize:
        nn.quantize(
            model,
            group_size=engine_config.quantize_group_size,
            bits=engine_config.quantize_bits,
        )

    model.load_weights(list(weights.items()), strict=False)
    mx.eval(model.parameters())


def _apply_quantization(
    model: nn.Module,
    weights: dict[str, mx.array],
    quant_config: dict[str, Any],
) -> None:
    """
    Apply quantization only to layers whose weights are actually quantized
    (i.e. have corresponding .scales tensors in the weight file).
    """

    def class_predicate(path: str, module: nn.Module) -> bool:
        if not hasattr(module, "to_quantized"):
            return False
        return f"{path}.scales" in weights

    nn.quantize(
        model,
        group_size=int(quant_config.get("group_size", 64)),
        bits=int(quant_config.get("bits", 4)),
        class_predicate=class_predicate,
    )
