"""ModelRunner — forward pass, KV cache allocation, batch metadata preparation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import mlx.core as mx
import mlx.nn as nn

from vllm_mlx.layers.sampler import Sampler
from vllm_mlx.models import create_model
from vllm_mlx.models.weight import load_weights
from vllm_mlx.kvcache.pool import KVCachePool

if TYPE_CHECKING:
    from vllm_mlx.config import EngineConfig
    from vllm_mlx.models.config import ModelConfig
    from vllm_mlx.engine.sequence import Sequence


@dataclass
class BatchContext:
    input_ids: mx.array
    positions: mx.array 
    slot_mapping: mx.array
    block_tables: list[list[int]]
    seq_lens: list[int]
    temperatures: mx.array
    top_ks: list[int]
    top_ps: list[float]
    is_prefill: bool = True
    new_token_lens: list[int] = field(default_factory=list)
    is_spec_verify: bool = False


class ModelRunner:
    """
    Manages the forward pass for target (and optional draft) model.

    Responsibilities:
    - Load model weights (with quantization support).
    - Allocate KV cache pools.
    - Prepare BatchContext from a list of Sequences.
    - Execute model forward + sampling.
    - Execute speculative decoding pipeline (optional).
    """

    def __init__(self, config: EngineConfig, model_config: ModelConfig) -> None:
        self.config = config
        self.model_config = model_config

        self.model = create_model(model_config)
        load_weights(self.model, config.model, model_config, config)

        self.draft_model: nn.Module | None = None
        self.draft_model_config: ModelConfig | None = None  # type: ignore[assignment]
        if config.draft_model:
            from vllm_mlx.utils.hf_utils import load_hf_config
            from vllm_mlx.models.config import ModelConfig as MC

            draft_hf_config = load_hf_config(config.draft_model)
            self.draft_model_config = MC.from_hf(draft_hf_config)
            self.draft_model = create_model(self.draft_model_config)
            load_weights(self.draft_model, config.draft_model, self.draft_model_config, config)

        # KV cache pools
        self.kv_cache_pool = self._allocate_kv_cache(config, model_config)
        if self.draft_model is not None and self.draft_model_config is not None:
            self.draft_kv_cache_pool: KVCachePool | None = self._allocate_kv_cache(
                config, self.draft_model_config
            )
        else:
            self.draft_kv_cache_pool = None

        self.sampler = Sampler()
        self._compiled_model_forward = self._model_forward_fn
        self._compiled_sampler = mx.compile(self._sampler_fn)


    def _allocate_kv_cache(self, config: EngineConfig, mc: ModelConfig) -> KVCachePool:
        import mlx.core as mx

        kv_dtype = mx.float16 if config.kv_cache_dtype == "float16" else mx.bfloat16
        kv_dtype_bytes = 2  # float16 / bfloat16 are both 2 bytes

        try:
            try:
                active = mx.get_active_memory()
                peak = mx.get_peak_memory()
            except AttributeError:
                active = mx.metal.get_active_memory()  # type: ignore[attr-defined]
                peak = mx.metal.get_peak_memory()      # type: ignore[attr-defined]
            used = max(active, peak)

            # Read actual device RAM from Metal
            device_ram = getattr(mx.metal, "device_info", lambda: {})().get(
                "memory_size", 0
            )
            if device_ram <= 0:
                device_ram = int(8 * 1024**3)

            total_budget = int(device_ram * config.memory_utilization)
            available = max(total_budget - used - int(2 * 1024**3), int(512 * 1024**2))
        except Exception:
            available = int(2 * 1024**3 * config.memory_utilization)

        bytes_per_page = (
            2  # K and V
            * mc.num_layers
            * config.page_size
            * mc.num_kv_heads
            * mc.head_dim
            * kv_dtype_bytes
        )
        num_pages = max(16, available // bytes_per_page)

        return KVCachePool(
            num_layers=mc.num_layers,
            num_pages=num_pages,
            page_size=config.page_size,
            num_kv_heads=mc.num_kv_heads,
            head_dim=mc.head_dim,
            dtype=kv_dtype,
        )


    def prepare_prefill(self, seqs: list[Sequence]) -> BatchContext:
        input_ids_list: list[int] = []
        positions_list: list[int] = []
        slot_mapping_list: list[int] = []
        seq_lens: list[int] = []
        new_token_lens: list[int] = []

        for seq in seqs:
            start = seq.num_cached_tokens
            tokens = seq.token_ids[start:]
            new_tokens = len(tokens)
            input_ids_list.extend(tokens)
            positions_list.extend(range(start, seq.prompt_len))
            for pos in range(start, seq.prompt_len):
                page_idx = seq.block_table[pos // self.config.page_size]
                within_page = pos % self.config.page_size
                slot_mapping_list.append(page_idx * self.config.page_size + within_page)
            seq_lens.append(seq.prompt_len)
            new_token_lens.append(new_tokens)

        temperatures = mx.array([s.temperature for s in seqs], dtype=mx.float32)
        return BatchContext(
            input_ids=mx.array(input_ids_list, dtype=mx.uint32),
            positions=mx.array(positions_list, dtype=mx.uint32),
            slot_mapping=mx.array(slot_mapping_list, dtype=mx.uint32),
            block_tables=[seq.block_table for seq in seqs],
            seq_lens=seq_lens,
            new_token_lens=new_token_lens,
            temperatures=temperatures,
            top_ks=[s.top_k for s in seqs],
            top_ps=[s.top_p for s in seqs],
            is_prefill=True,
        )

    def prepare_decode(self, seqs: list[Sequence]) -> BatchContext:
        input_ids_list: list[int] = []
        positions_list: list[int] = []
        slot_mapping_list: list[int] = []
        seq_lens: list[int] = []

        for seq in seqs:
            pos = seq.total_len - 1
            input_ids_list.append(seq.last_token)
            positions_list.append(pos)
            page_idx = seq.block_table[pos // self.config.page_size]
            within_page = pos % self.config.page_size
            slot_mapping_list.append(page_idx * self.config.page_size + within_page)
            seq_lens.append(seq.total_len)

        temperatures = mx.array([s.temperature for s in seqs], dtype=mx.float32)
        return BatchContext(
            input_ids=mx.array(input_ids_list, dtype=mx.uint32),
            positions=mx.array(positions_list, dtype=mx.uint32),
            slot_mapping=mx.array(slot_mapping_list, dtype=mx.uint32),
            block_tables=[seq.block_table for seq in seqs],
            seq_lens=seq_lens,
            new_token_lens=[1] * len(seqs),
            temperatures=temperatures,
            top_ks=[s.top_k for s in seqs],
            top_ps=[s.top_p for s in seqs],
            is_prefill=False,
        )

    def _model_forward_fn(
        self,
        input_ids: mx.array,
        positions: mx.array,
        kv_cache_pool: KVCachePool,
        ctx: BatchContext,
    ) -> mx.array:
        return self.model(input_ids, positions, kv_cache_pool, ctx)

    def _sampler_fn(
        self,
        logits: mx.array,
        temperatures: mx.array,
        top_ks: list[int],
        top_ps: list[float],
    ) -> mx.array:
        """Compiled sampling function."""
        return self.sampler(logits, temperatures, top_ks, top_ps)

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        ctx = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        hidden = self._compiled_model_forward(ctx.input_ids, ctx.positions, self.kv_cache_pool, ctx)

        if is_prefill:
            last_indices: list[int] = []
            offset = 0
            for ntl in ctx.new_token_lens:
                last_indices.append(offset + ntl - 1)
                offset += ntl
            hidden = hidden[mx.array(last_indices)]

        logits = self.model.compute_logits(hidden)
        tokens = self._compiled_sampler(logits, ctx.temperatures, ctx.top_ks, ctx.top_ps)
        mx.eval(tokens)
        return tokens.tolist()

    def run_speculative(self, seqs: list[Sequence]) -> dict[int, list[int]]:
        assert self.draft_model is not None and self.draft_kv_cache_pool is not None, (
            "draft_model must be configured to use speculative decoding"
        )
        from vllm_mlx.speculative.spec_decode import speculative_generate_step

        return speculative_generate_step(
            seqs=seqs,
            target_model=self.model,
            draft_model=self.draft_model,
            target_cache=self.kv_cache_pool,
            draft_cache=self.draft_kv_cache_pool,
            num_draft_tokens=self.config.num_draft_tokens,
            sampler=self.sampler,
        )
