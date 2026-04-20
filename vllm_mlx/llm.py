"""LLM — thin user-facing wrapper over LLMEngine."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_mlx.config import EngineConfig
from vllm_mlx.sampling_params import SamplingParams

if TYPE_CHECKING:
    pass


class LLM:
    """
    High-level API for offline text generation.

    Example::

        llm = LLM(model="mlx-community/Qwen3-4B-4bit")
        outputs = llm.generate(["Hello, world!"], SamplingParams(temperature=0.8))
        print(outputs[0])

    Speculative decoding::

        llm = LLM(
            model="mlx-community/Qwen3-8B-4bit",
            draft_model="mlx-community/Qwen3-0.6B-4bit",
        )
    """

    def __init__(
        self,
        model: str,
        draft_model: str | None = None,
        num_draft_tokens: int = 3,
        max_num_batched_tokens: int = 4096,
        max_num_seqs: int = 128,
        max_model_len: int = 4096,
        memory_utilization: float = 0.8,
        page_size: int = 256,
        prefix_cache_type: str = "hash",
        quantize: bool = False,
        quantize_bits: int = 4,
        quantize_group_size: int = 64,
        kv_cache_dtype: str = "float16",
    ) -> None:
        config = EngineConfig(
            model=model,
            draft_model=draft_model,
            num_draft_tokens=num_draft_tokens,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            max_model_len=max_model_len,
            memory_utilization=memory_utilization,
            page_size=page_size,
            prefix_cache_type=prefix_cache_type,
            quantize=quantize,
            quantize_bits=quantize_bits,
            quantize_group_size=quantize_group_size,
            kv_cache_dtype=kv_cache_dtype,
        )
        from vllm_mlx.engine.llm_engine import LLMEngine

        self._engine = LLMEngine(config)

    def generate(
        self,
        prompts: list[str],
        sampling_params: SamplingParams | None = None,
    ) -> list[str]:
        """
        Generate completions for a list of prompts.

        Args:
            prompts: List of text prompts.
            sampling_params: Shared sampling config applied to all prompts.
                             Defaults to greedy decoding with max_tokens=64.

        Returns:
            List of generated strings (one per prompt).
        """
        if sampling_params is None:
            sampling_params = SamplingParams()
        return self._engine.generate(prompts, sampling_params)
