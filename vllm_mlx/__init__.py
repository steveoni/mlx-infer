"""vLLM-MLX: MLX-native inference engine for Apple Silicon."""

from vllm_mlx.llm import LLM
from vllm_mlx.sampling_params import SamplingParams

__all__ = ["LLM", "SamplingParams"]
__version__ = "0.1.0"
