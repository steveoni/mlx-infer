"""Speculative decoding — draft → verify → accept/reject pipeline."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mlx.core as mx
import mlx.nn as nn

if TYPE_CHECKING:
    from vllm_mlx.engine.sequence import Sequence
    from vllm_mlx.kvcache.pool import KVCachePool
    from vllm_mlx.layers.sampler import Sampler



def speculative_generate_step(
    seqs: list[Sequence],
    target_model: nn.Module,
    draft_model: nn.Module,
    target_cache: KVCachePool,
    draft_cache: KVCachePool,
    num_draft_tokens: int,
    sampler: Sampler,
) -> dict[int, list[int]]:
    results: dict[int, list[int]] = {}

    for seq in seqs:
        accepted = _spec_step_single(
            seq=seq,
            target_model=target_model,
            draft_model=draft_model,
            target_cache=target_cache,
            draft_cache=draft_cache,
            num_draft_tokens=num_draft_tokens,
            sampler=sampler,
        )
        results[seq.seq_id] = accepted

    return results



def _warmup_draft_kv(
    seq: Sequence,
    draft_model: nn.Module,
    draft_cache: KVCachePool,
    base_pos: int,
) -> None:
    from vllm_mlx.engine.model_runner import BatchContext
    all_ids = seq.all_token_ids
    prefill_ids = all_ids[:base_pos]

    if not prefill_ids:
        return  # nothing to warm up

    page_size = draft_cache.page_size
    positions = list(range(base_pos))
    slot_mapping = [_slot(seq.draft_block_table, p, page_size) for p in positions]

    ctx = BatchContext(
        input_ids=mx.array(prefill_ids, dtype=mx.uint32),
        positions=mx.array(positions, dtype=mx.uint32),
        slot_mapping=mx.array(slot_mapping, dtype=mx.uint32),
        block_tables=[seq.draft_block_table],
        seq_lens=[base_pos],
        temperatures=mx.array([0.0], dtype=mx.float32),
        top_ks=[-1],
        top_ps=[1.0],
        is_prefill=True,
        new_token_lens=[base_pos],
    )
    hidden = draft_model(ctx.input_ids, ctx.positions, draft_cache, ctx)
    mx.eval(hidden)


def _spec_step_single(
    seq: Sequence,
    target_model: nn.Module,
    draft_model: nn.Module,
    target_cache: KVCachePool,
    draft_cache: KVCachePool,
    num_draft_tokens: int,
    sampler: Sampler,
) -> list[int]:
    from vllm_mlx.engine.model_runner import BatchContext

    base_pos = seq.total_len - 1
    if not seq.draft_kv_filled:
        _warmup_draft_kv(seq, draft_model, draft_cache, base_pos)
        seq.draft_kv_filled = True

    draft_tokens: list[int] = []
    current_token = seq.last_token
    current_pos = base_pos

    for _ in range(num_draft_tokens):
        input_ids = mx.array([current_token], dtype=mx.uint32)
        positions = mx.array([current_pos], dtype=mx.uint32)
        slot = _slot(seq.draft_block_table, current_pos, draft_cache.page_size)
        ctx = BatchContext(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=mx.array([slot], dtype=mx.uint32),
            block_tables=[seq.draft_block_table],
            seq_lens=[current_pos + 1],
            temperatures=mx.array([0.0], dtype=mx.float32),
            top_ks=[-1],
            top_ps=[1.0],
            is_prefill=False,
            new_token_lens=[1],
        )
        hidden = draft_model(input_ids, positions, draft_cache, ctx)
        logits = draft_model.compute_logits(hidden)
        mx.eval(logits)
        token = int(mx.argmax(logits[0], axis=-1).item())
        draft_tokens.append(token)
        current_token = token
        current_pos += 1

    verify_tokens = [seq.last_token] + draft_tokens
    verify_positions = list(range(base_pos, base_pos + len(verify_tokens)))

    input_ids_v = mx.array(verify_tokens, dtype=mx.uint32)
    positions_v = mx.array(verify_positions, dtype=mx.uint32)
    slot_mapping_v = mx.array(
        [_slot(seq.block_table, p, target_cache.page_size) for p in verify_positions],
        dtype=mx.uint32,
    )
    ctx_v = BatchContext(
        input_ids=input_ids_v,
        positions=positions_v,
        slot_mapping=slot_mapping_v,
        block_tables=[seq.block_table],
        seq_lens=[verify_positions[-1] + 1],
        temperatures=mx.array([seq.temperature], dtype=mx.float32),
        top_ks=[seq.top_k],
        top_ps=[seq.top_p],
        is_prefill=False,
        is_spec_verify=True,
        new_token_lens=[len(verify_tokens)],
    )
    hidden_v = target_model(input_ids_v, positions_v, target_cache, ctx_v)
    logits_v = target_model.compute_logits(hidden_v)
    mx.eval(logits_v)

    accepted: list[int] = []

    for i, draft_tok in enumerate(draft_tokens):
        target_tok = int(mx.argmax(logits_v[i], axis=-1).item())
        if target_tok == draft_tok:
            accepted.append(draft_tok)
        else:
            accepted.append(target_tok)
            break

    if len(accepted) == num_draft_tokens:
        bonus = int(mx.argmax(logits_v[num_draft_tokens], axis=-1).item())
        accepted.append(bonus)

    new_seq_len = base_pos + len(accepted)

    _trim_block_table(seq.block_table, new_seq_len, target_cache.page_size)
    _trim_block_table(seq.draft_block_table, new_seq_len, draft_cache.page_size)

    return accepted


def _slot(block_table: list[int], pos: int, page_size: int) -> int:
    page_idx = block_table[pos // page_size]
    offset = pos % page_size
    return page_idx * page_size + offset


def _trim_block_table(block_table: list[int], new_seq_len: int, page_size: int) -> None:
    num_pages_needed = math.ceil(new_seq_len / page_size) if new_seq_len > 0 else 0
    del block_table[num_pages_needed:]


def pages_to_free_after_trim(
    block_table: list[int],
    new_seq_len: int,
    page_size: int,
) -> list[int]:
    num_pages_needed = math.ceil(new_seq_len / page_size) if new_seq_len > 0 else 0
    return block_table[num_pages_needed:]
