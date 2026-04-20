"""PagedAttention — gather-then-SDPA attention with paged KV cache."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mlx.core as mx
import mlx.nn as nn

if TYPE_CHECKING:
    from vllm_mlx.engine.model_runner import BatchContext
    from vllm_mlx.kvcache.pool import KVCachePool
    from vllm_mlx.kvcache.simple_cache import SimpleLayerCache


class PagedAttention(nn.Module):
    """
    Attention layer that reads/writes to a paged KV cache.

    Strategy: gather-then-SDPA
    1. Apply RoPE to Q and K.
    2. Scatter-write new K,V into paged pool via slot_mapping.
    3. Gather full K,V for each sequence from its block_table.
    4. Run mx.fast.scaled_dot_product_attention (fused Metal flash attention).
    """

    def __init__(
        self,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_theta: float = 10000.0,
        rope_scaling: dict | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.scale = math.sqrt(1.0 / head_dim)

    def __call__(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        positions: mx.array,
        kv_cache_pool: KVCachePool,
        layer_id: int,
        ctx: BatchContext,
    ) -> mx.array:
        q, k = _apply_rope_with_positions(
            q, k, positions, self.head_dim, self.rope_theta
        )
        kv_cache_pool.store(k, v, ctx.slot_mapping, layer_id)
        if ctx.is_prefill:
            return self._prefill_attention(q, k, v, ctx, kv_cache_pool, layer_id)
        elif ctx.is_spec_verify:
            return self._spec_verify_attention(q, kv_cache_pool, layer_id, ctx)
        else:
            return self._decode_attention(q, kv_cache_pool, layer_id, ctx)


    def _prefill_attention(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        ctx: BatchContext,
        kv_cache_pool: KVCachePool,
        layer_id: int,
    ) -> mx.array:
        outputs: list[mx.array] = []
        offset = 0
        split_lens = ctx.new_token_lens if ctx.new_token_lens else ctx.seq_lens

        for i, (new_len, full_len) in enumerate(zip(split_lens, ctx.seq_lens)):
            q_seq = q[offset : offset + new_len]
            n_cached = full_len - new_len

            if n_cached > 0:
                k_full = kv_cache_pool.gather_k(ctx.block_tables[i], full_len, layer_id)
                v_full = kv_cache_pool.gather_v(ctx.block_tables[i], full_len, layer_id)

                repeat = self.num_heads // self.num_kv_heads
                if repeat > 1:
                    k_full = mx.repeat(k_full, repeat, axis=1)
                    v_full = mx.repeat(v_full, repeat, axis=1)

                q_b = q_seq.transpose(1, 0, 2)[None]
                k_b = k_full.transpose(1, 0, 2)[None]
                v_b = v_full.transpose(1, 0, 2)[None]

                mask = _spec_verify_causal_mask(new_len, full_len, n_cached, q_seq.dtype)
            else:
                # No cache hit: new tokens only, standard causal mask.
                k_seq = k[offset : offset + new_len]
                v_seq = v[offset : offset + new_len]

                repeat = self.num_heads // self.num_kv_heads
                if repeat > 1:
                    k_seq = mx.repeat(k_seq, repeat, axis=1)
                    v_seq = mx.repeat(v_seq, repeat, axis=1)

                q_b = q_seq.transpose(1, 0, 2)[None]
                k_b = k_seq.transpose(1, 0, 2)[None]
                v_b = v_seq.transpose(1, 0, 2)[None]
                mask = _causal_mask(new_len, new_len, q_seq.dtype)

            out = mx.fast.scaled_dot_product_attention(
                q_b, k_b, v_b, scale=self.scale, mask=mask
            )
            outputs.append(out[0].transpose(1, 0, 2))
            offset += new_len

        return mx.concatenate(outputs, axis=0)


    def _decode_attention(
        self,
        q: mx.array,
        kv_cache_pool: KVCachePool,
        layer_id: int,
        ctx: BatchContext,
    ) -> mx.array:
        max_seq_len = max(ctx.seq_lens)
        k_list: list[mx.array] = []
        v_list: list[mx.array] = []
        for block_table, seq_len in zip(ctx.block_tables, ctx.seq_lens):
            k_seq = kv_cache_pool.gather_k(block_table, seq_len, layer_id)
            v_seq = kv_cache_pool.gather_v(block_table, seq_len, layer_id)
            if seq_len < max_seq_len:
                pad = mx.zeros(
                    (max_seq_len - seq_len, self.num_kv_heads, self.head_dim),
                    dtype=k_seq.dtype,
                )
                k_seq = mx.concatenate([k_seq, pad], axis=0)
                v_seq = mx.concatenate([v_seq, pad], axis=0)
            k_list.append(k_seq)
            v_list.append(v_seq)

        k_batch = mx.stack(k_list, axis=0).transpose(0, 2, 1, 3)
        v_batch = mx.stack(v_list, axis=0).transpose(0, 2, 1, 3)

        repeat = self.num_heads // self.num_kv_heads
        if repeat > 1:
            k_batch = mx.repeat(k_batch, repeat, axis=1)
            v_batch = mx.repeat(v_batch, repeat, axis=1)

        q_batch = q[:, None, :, :].transpose(0, 2, 1, 3)
        mask = _padding_mask(ctx.seq_lens, max_seq_len, q.dtype)

        out = mx.fast.scaled_dot_product_attention(
            q_batch, k_batch, v_batch, scale=self.scale, mask=mask
        )
        return out.transpose(0, 2, 1, 3)[:, 0, :, :]


    def _spec_verify_attention(
        self,
        q: mx.array,
        kv_cache_pool: KVCachePool,
        layer_id: int,
        ctx: BatchContext,
    ) -> mx.array:
        outputs: list[mx.array] = []
        q_offset = 0

        for i, (block_table, seq_len, n_new) in enumerate(
            zip(ctx.block_tables, ctx.seq_lens, ctx.new_token_lens)
        ):
            k_full = kv_cache_pool.gather_k(block_table, seq_len, layer_id)
            v_full = kv_cache_pool.gather_v(block_table, seq_len, layer_id)

            q_seq = q[q_offset : q_offset + n_new]
            q_offset += n_new

            q_b = q_seq.transpose(1, 0, 2)[None]
            k_b = k_full.transpose(1, 0, 2)[None]
            v_b = v_full.transpose(1, 0, 2)[None]

            repeat = self.num_heads // self.num_kv_heads
            if repeat > 1:
                k_b = mx.repeat(k_b, repeat, axis=1)
                v_b = mx.repeat(v_b, repeat, axis=1)

            n_cached = seq_len - n_new
            mask = _spec_verify_causal_mask(n_new, seq_len, n_cached, q_seq.dtype)

            out = mx.fast.scaled_dot_product_attention(
                q_b, k_b, v_b, scale=self.scale, mask=mask
            )
            out = out[0].transpose(1, 0, 2)
            outputs.append(out)

        return mx.concatenate(outputs, axis=0)



def _apply_rope_with_positions(
    q: mx.array, 
    k: mx.array, 
    positions: mx.array,
    head_dim: int,
    rope_theta: float,
) -> tuple[mx.array, mx.array]:
   
    num_tokens = q.shape[0]
    pos_list = positions.tolist()

    # Fast path: all tokens form a single contiguous block starting at pos_list[0]
    if num_tokens == 1 or (
        pos_list[-1] - pos_list[0] == num_tokens - 1
        and pos_list[0] == min(pos_list)
    ):
        offset = int(pos_list[0])
        q_transposed = q.transpose(1, 0, 2)[None]
        k_transposed = k.transpose(1, 0, 2)[None]
        
        q_rot = mx.fast.rope(
            q_transposed, head_dim, traditional=False,
            base=rope_theta, scale=1.0, offset=offset,
        )[0].transpose(1, 0, 2)
        
        k_rot = mx.fast.rope(
            k_transposed, head_dim, traditional=False,
            base=rope_theta, scale=1.0, offset=offset,
        )[0].transpose(1, 0, 2)
        
        return q_rot, k_rot

    # General path: apply per-token (handles decode batches with mixed positions)
    q_parts: list[mx.array] = []
    k_parts: list[mx.array] = []
    for i, pos in enumerate(pos_list):
        q_i = q[i : i + 1].transpose(1, 0, 2)[None]
        k_i = k[i : i + 1].transpose(1, 0, 2)[None]
        
        q_parts.append(mx.fast.rope(
            q_i, head_dim, traditional=False,
            base=rope_theta, scale=1.0, offset=int(pos),
        )[0].transpose(1, 0, 2))
        
        k_parts.append(mx.fast.rope(
            k_i, head_dim, traditional=False,
            base=rope_theta, scale=1.0, offset=int(pos),
        )[0].transpose(1, 0, 2))
        
    return mx.concatenate(q_parts, axis=0), mx.concatenate(k_parts, axis=0)



def _causal_mask(q_len: int, kv_len: int, dtype: mx.Dtype) -> mx.array:
    mask = mx.triu(mx.full((q_len, kv_len), float("-inf"), dtype=dtype), k=1)
    return mask[None, None]


def _spec_verify_causal_mask(
    n_new: int, seq_len: int, n_cached: int, dtype: mx.Dtype
) -> mx.array:
    mask = mx.zeros((n_new, seq_len), dtype=dtype)
    if n_new > 1:
        causal_block = mx.triu(
            mx.full((n_new, n_new), float("-inf"), dtype=dtype), k=1
        )
        left = mx.zeros((n_new, n_cached), dtype=dtype)
        mask = mx.concatenate([left, causal_block], axis=1)

    return mask[None, None]


def _padding_mask(seq_lens: list[int], max_len: int, dtype: mx.Dtype) -> mx.array:
    rows = []
    for seq_len in seq_lens:
        row = mx.concatenate([
            mx.zeros((seq_len,), dtype=dtype),
            mx.full((max_len - seq_len,), float("-inf"), dtype=dtype),
        ])
        rows.append(row)
    mask = mx.stack(rows, axis=0)
    return mask[:, None, None, :]




def simple_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    cache: SimpleLayerCache,
    offset: int,
    head_dim: int,
    rope_theta: float,
    num_heads: int,
    num_kv_heads: int,
) -> mx.array:
    T = q.shape[0]
    scale = math.sqrt(1.0 / head_dim)

    q_transposed = q.transpose(1, 0, 2)[None]
    k_transposed = k.transpose(1, 0, 2)[None]
    
    q_rot = mx.fast.rope(
        q_transposed, head_dim, traditional=False, base=rope_theta, scale=1.0, offset=offset,
    )[0].transpose(1, 0, 2)
    
    k_rot = mx.fast.rope(
        k_transposed, head_dim, traditional=False, base=rope_theta, scale=1.0, offset=offset,
    )[0].transpose(1, 0, 2)

    full_k, full_v = cache.update(k_rot, v)
    S = full_k.shape[0]

    repeat = num_heads // num_kv_heads
    if repeat > 1:
        full_k = mx.repeat(full_k, repeat, axis=1)
        full_v = mx.repeat(full_v, repeat, axis=1)

    q_b = q_rot.transpose(1, 0, 2)[None]
    k_b = full_k.transpose(1, 0, 2)[None]
    v_b = full_v.transpose(1, 0, 2)[None]

    mask = _causal_mask_for_simple(T, S, q_rot.dtype)

    out = mx.fast.scaled_dot_product_attention(
        q_b, k_b, v_b, scale=scale, mask=mask
    )
    return out[0].transpose(1, 0, 2)


def _causal_mask_for_simple(q_len: int, kv_len: int, dtype: mx.Dtype) -> mx.array:
    row_idx = mx.arange(q_len)[:, None]
    col_idx = mx.arange(kv_len)[None, :]
    causal = col_idx > (kv_len - q_len + row_idx)
    mask = mx.where(causal, mx.full((q_len, kv_len), float("-inf"), dtype=dtype),
                    mx.zeros((q_len, kv_len), dtype=dtype))
    return mask[None, None]
