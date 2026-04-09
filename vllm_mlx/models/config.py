"""Normalized ModelConfig parsed from any HuggingFace config."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    """
    Canonical model configuration.

    Parsed from a raw HuggingFace AutoConfig so the rest of the engine
    never has to deal with model-specific attribute names.
    """

    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    vocab_size: int
    intermediate_size: int
    rms_norm_eps: float
    rope_theta: float
    rope_scaling: dict[str, Any] | None
    hidden_act: str
    tie_word_embeddings: bool
    architectures: list[str]
    model_type: str
    max_position_embeddings: int
    quantization: dict[str, Any] | None = None

    @classmethod
    def from_hf(cls, hf_config: Any) -> "ModelConfig":
        """Normalize any HuggingFace config into ModelConfig."""
        cfg = hf_config

        num_heads: int = getattr(cfg, "num_attention_heads", 32)
        num_kv_heads: int = getattr(cfg, "num_key_value_heads", num_heads)
        hidden_size: int = getattr(cfg, "hidden_size", 4096)
        head_dim: int = getattr(cfg, "head_dim", hidden_size // num_heads)

        quantization = _detect_quantization(cfg)
        rope_theta = 10000.0
        if hasattr(cfg, "to_dict"):
            cfg_dict = cfg.to_dict()
            if "rope_parameters" in cfg_dict and isinstance(cfg_dict["rope_parameters"], dict):
                rope_theta = float(cfg_dict["rope_parameters"].get("rope_theta", 10000.0))
            elif "rope_theta" in cfg_dict:
                rope_theta = float(cfg_dict["rope_theta"])
        if rope_theta == 10000.0: 
            rope_theta = float(getattr(cfg, "rope_theta", 10000.0))

        return cls(
            num_layers=getattr(cfg, "num_hidden_layers", 32),
            num_attention_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_size=hidden_size,
            vocab_size=getattr(cfg, "vocab_size", 32000),
            intermediate_size=getattr(cfg, "intermediate_size", 14336),
            rms_norm_eps=getattr(cfg, "rms_norm_eps", 1e-5),
            rope_theta=rope_theta,
            rope_scaling=getattr(cfg, "rope_scaling", None),
            hidden_act=getattr(cfg, "hidden_act", "silu"),
            tie_word_embeddings=getattr(cfg, "tie_word_embeddings", False),
            architectures=getattr(cfg, "architectures", []),
            model_type=getattr(cfg, "model_type", "unknown"),
            max_position_embeddings=getattr(cfg, "max_position_embeddings", 4096),
            quantization=quantization,
        )

    @property
    def is_quantized(self) -> bool:
        return self.quantization is not None


def _detect_quantization(cfg: Any) -> dict[str, Any] | None:
    """Detect quantization config from HuggingFace config object."""
    raw = getattr(cfg, "quantization", None)
    if raw and isinstance(raw, dict) and "bits" in raw:
        return {
            "bits": int(raw.get("bits", 4)),
            "group_size": int(raw.get("group_size", 64)),
            "mode": str(raw.get("mode", "affine")),
        }
   
    qc = getattr(cfg, "quantization_config", None)
    if qc and isinstance(qc, dict):
        return {
            "bits": int(qc.get("bits", 4)),
            "group_size": int(qc.get("group_size", 64)),
            "mode": str(qc.get("mode", "affine")),
        }
    return None
