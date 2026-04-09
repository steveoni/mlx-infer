"""BaseModel — abstract base class that all model implementations inherit from."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import mlx.core as mx
import mlx.nn as nn

if TYPE_CHECKING:
    from vllm_mlx.engine.model_runner import BatchContext
    from vllm_mlx.kvcache.pool import KVCachePool
    from vllm_mlx.kvcache.simple_cache import SimpleKVCache


class BaseModel(nn.Module, ABC):
    """
    Uniform interface for all causal LM model implementations.

    Concrete subclasses (e.g. Qwen3ForCausalLM, LlamaForCausalLM) must
    implement every abstract method.
    """

    @abstractmethod
    def __call__(
        self,
        input_ids: mx.array,
        positions: mx.array,
        kv_cache_pool: KVCachePool,
        ctx: BatchContext,
    ) -> mx.array:
        """
        Forward pass paged kv cache

        Args:
            input_ids: Token ids [num_tokens] (packed, variable-length).
            positions:  Absolute position indices [num_tokens].
            kv_cache_pool: Shared paged KV cache storage.
            ctx: Per-batch metadata (slot_mapping, block_tables, seq_lens …).

        Returns:
            Hidden states [num_tokens, hidden_size].
        """
        ...

    @abstractmethod
    def simple_forward(
        self,
        input_ids: mx.array,
        cache: SimpleKVCache,
    ) -> mx.array:
        """
        Simple forward pass using a contiguous (non-paged) KV cache.

        Args:
            input_ids: Token ids [num_tokens].
            cache:     SimpleKVCache whose offset tracks how many tokens have
                       already been processed (prompt tokens during prefill,
                       growing by 1 each decode step).

        Returns:
            Hidden states [num_tokens, hidden_size].
        """
        ...

    @abstractmethod
    def compute_logits(self, hidden_states: mx.array) -> mx.array:
        """
        Project hidden states to vocabulary logits.

        Args:
            hidden_states: [num_tokens, hidden_size]

        Returns:
            Logits [num_tokens, vocab_size]
        """
        ...


    @property
    @abstractmethod
    def num_layers(self) -> int:
        """Number of transformer layers."""
        ...

    @property
    @abstractmethod
    def head_dim(self) -> int:
        """Dimension of each attention head."""
        ...

    @property
    @abstractmethod
    def num_kv_heads(self) -> int:
        """Number of KV attention heads (GQA/MQA aware)."""
        ...
