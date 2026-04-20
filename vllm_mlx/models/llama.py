"""LlamaForCausalLM — MLX implementation (also covers Mistral architecture)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mlx.core as mx
import mlx.nn as nn

from vllm_mlx.layers.attention import PagedAttention, simple_attention
from vllm_mlx.models.base import BaseModel

if TYPE_CHECKING:
    from vllm_mlx.engine.model_runner import BatchContext
    from vllm_mlx.kvcache.pool import KVCachePool
    from vllm_mlx.kvcache.simple_cache import SimpleKVCache, SimpleLayerCache
    from vllm_mlx.models.config import ModelConfig


class LlamaMLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class LlamaAttention(nn.Module):
    def __init__(self, config: ModelConfig, layer_id: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

        self.paged_attn = PagedAttention(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            rope_theta=config.rope_theta,
            rope_scaling=config.rope_scaling,
        )

    def __call__(
        self,
        x: mx.array,
        positions: mx.array,
        kv_cache_pool: KVCachePool,
        ctx: BatchContext,
    ) -> mx.array:
        num_tokens, _ = x.shape
        q = self.q_proj(x).reshape(num_tokens, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(num_tokens, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(num_tokens, self.num_kv_heads, self.head_dim)
        out = self.paged_attn(q, k, v, positions, kv_cache_pool, self.layer_id, ctx)
        return self.o_proj(out.reshape(num_tokens, -1))

    def simple_call(
        self,
        x: mx.array,
        layer_cache: SimpleLayerCache,
    ) -> mx.array:
        num_tokens, _ = x.shape
        q = self.q_proj(x).reshape(num_tokens, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(num_tokens, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(num_tokens, self.num_kv_heads, self.head_dim)
        out = simple_attention(
            q, k, v,
            cache=layer_cache,
            offset=layer_cache.seq_len,
            head_dim=self.head_dim,
            rope_theta=self.paged_attn.rope_theta,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
        )
        return self.o_proj(out.reshape(num_tokens, -1))


class LlamaDecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig, layer_id: int) -> None:
        super().__init__()
        self.self_attn = LlamaAttention(config, layer_id)
        self.mlp = LlamaMLP(config)
        self.eps = config.rms_norm_eps
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(
        self,
        h: mx.array,
        positions: mx.array,
        kv_cache_pool: KVCachePool,
        ctx: BatchContext,
    ) -> mx.array:
        residual = h
        h = mx.fast.rms_norm(h, self.input_layernorm.weight, self.eps)
        h = self.self_attn(h, positions, kv_cache_pool, ctx)
        h = residual + h
        residual = h
        h = mx.fast.rms_norm(h, self.post_attention_layernorm.weight, self.eps)
        h = self.mlp(h)
        return residual + h

    def simple_call(
        self,
        h: mx.array,
        layer_cache: SimpleLayerCache,
    ) -> mx.array:
        residual = h
        h = mx.fast.rms_norm(h, self.input_layernorm.weight, self.eps)
        h = self.self_attn.simple_call(h, layer_cache)
        h = residual + h
        residual = h
        h = mx.fast.rms_norm(h, self.post_attention_layernorm.weight, self.eps)
        h = self.mlp(h)
        return residual + h


class LlamaForCausalLM(BaseModel):
    """Llama (and Mistral) causal language model."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [LlamaDecoderLayer(config, i) for i in range(config.num_layers)]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._eps = config.rms_norm_eps

    def __call__(
        self,
        input_ids: mx.array,
        positions: mx.array,
        kv_cache_pool: KVCachePool,
        ctx: BatchContext,
    ) -> mx.array:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, positions, kv_cache_pool, ctx)
        return mx.fast.rms_norm(h, self.norm.weight, self._eps)

    def simple_forward(
        self,
        input_ids: mx.array,
        cache: SimpleKVCache,
    ) -> mx.array:
        h = self.embed_tokens(input_ids)
        for i, layer in enumerate(self.layers):
            h = layer.simple_call(h, cache[i])
        return mx.fast.rms_norm(h, self.norm.weight, self._eps)

    def compute_logits(self, hidden_states: mx.array) -> mx.array:
        if self.config.tie_word_embeddings:
            embed = self.embed_tokens
            if hasattr(embed, "as_linear"):
                return embed.as_linear(hidden_states)
            return hidden_states @ embed.weight.T
        return self.lm_head(hidden_states)

    def sanitize(self, weights: dict) -> dict:
        result = {}
        for k, v in weights.items():
            if "rotary_emb.inv_freq" in k:
                continue
            if k.startswith("model."):
                k = k[len("model."):]
            result[k] = v
        return result

    @property
    def num_layers(self) -> int:
        return self.config.num_layers

    @property
    def head_dim(self) -> int:
        return self.config.head_dim

    @property
    def num_kv_heads(self) -> int:
        return self.config.num_kv_heads
