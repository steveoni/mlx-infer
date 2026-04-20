"""Quantization helpers — config parsing and weight transforms."""

from __future__ import annotations

from typing import Any


def detect_quantization(config_dict: dict[str, Any]) -> dict[str, Any] | None:
    """
    Detect quantization config from a raw HuggingFace config dict.

    Handles two formats:
    1. mlx-lm / mlx-community: ``{"quantization": {"bits": 4, "group_size": 64}}``
    2. HuggingFace standard:   ``{"quantization_config": {"bits": 4, "group_size": 64}}``

    Returns:
        Normalized dict ``{"bits": int, "group_size": int, "mode": str}``
        or ``None`` if no quantization is detected.
    """
    raw = config_dict.get("quantization")
    if raw and isinstance(raw, dict) and "bits" in raw:
        return {
            "bits": int(raw.get("bits", 4)),
            "group_size": int(raw.get("group_size", 64)),
            "mode": str(raw.get("mode", "affine")),
        }
    
    qc = config_dict.get("quantization_config")
    if qc and isinstance(qc, dict):
        return {
            "bits": int(qc.get("bits", 4)),
            "group_size": int(qc.get("group_size", 64)),
            "mode": str(qc.get("mode", "affine")),
        }
    return None


def quant_config_to_mlx(quant: dict[str, Any]) -> dict[str, Any]:
    """
    Convert a normalized quantization config dict to kwargs for ``nn.quantize()``.

    Example::
        nn.quantize(model, **quant_config_to_mlx(quant_config))
    """
    return {
        "bits": int(quant.get("bits", 4)),
        "group_size": int(quant.get("group_size", 64)),
        "mode": str(quant.get("mode", "affine")),
    }
