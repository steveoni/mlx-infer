"""LLMEngine — tokenizer + scheduler + model_runner orchestrator."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import mlx.core as mx

from vllm_mlx.config import EngineConfig
from vllm_mlx.engine.block_manager import BlockManager, DraftBlockManager, _alloc_draft_pages
from vllm_mlx.engine.model_runner import ModelRunner
from vllm_mlx.engine.scheduler import Scheduler
from vllm_mlx.engine.sequence import Sequence, SequenceStatus
from vllm_mlx.models.config import ModelConfig
from vllm_mlx.sampling_params import SamplingParams
from vllm_mlx.utils.hf_utils import load_hf_config as _load_hf_config
from vllm_mlx.utils.hf_utils import load_tokenizer as _load_tokenizer

if TYPE_CHECKING:
    pass


class LLMEngine:
    """
    Core engine: tokenizer + scheduler + model runner.
    """

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.tokenizer = _load_tokenizer(config.tokenizer or config.model)
        hf_config = _load_hf_config(config.model)
        self.model_config = ModelConfig.from_hf(hf_config)
        self.model_runner = ModelRunner(config, self.model_config)
        config.num_kvcache_blocks = self.model_runner.kv_cache_pool.num_pages

        self.block_manager = BlockManager(
            num_pages=config.num_kvcache_blocks,
            page_size=config.page_size,
            cache_type=config.prefix_cache_type,
        )
        self.scheduler = Scheduler(config, self.block_manager)

        self.draft_block_manager: DraftBlockManager | None = None
        if config.draft_model and self.model_runner.draft_kv_cache_pool is not None:
            self.draft_block_manager = DraftBlockManager(
                num_pages=self.model_runner.draft_kv_cache_pool.num_pages,
                page_size=config.page_size,
            )

        self.eos_token_id: int = (
            self.tokenizer.eos_token_id
            if self.tokenizer.eos_token_id is not None
            else 0
        )

    def add_request(self, prompt: str, sampling_params: SamplingParams) -> Sequence:
        token_ids = self.tokenizer.encode(prompt)
        seq = Sequence(token_ids=token_ids, sampling_params=sampling_params)
        self.scheduler.add_sequence(seq)
        return seq

    def step(self) -> list[tuple[int, list[int]]]:
        if self.config.draft_model:
            seqs, is_prefill = self.scheduler.schedule(reserve_slots=False)
            if not seqs:
                return []
            if is_prefill:
                new_tokens = self.model_runner.run(seqs, is_prefill=True)
                self.scheduler.postprocess(seqs, new_tokens, self.eos_token_id)
                return [(seq.seq_id, [tok]) for seq, tok in zip(seqs, new_tokens)]
            else:
                return self._step_speculative(seqs)
        else:
            seqs, is_prefill = self.scheduler.schedule()
            if not seqs:
                return []
            new_tokens = self.model_runner.run(seqs, is_prefill)
            self.scheduler.postprocess(seqs, new_tokens, self.eos_token_id)
            return [(seq.seq_id, [tok]) for seq, tok in zip(seqs, new_tokens)]

    def _step_speculative(self, seqs: list[Sequence]) -> list[tuple[int, list[int]]]:
        assert self.draft_block_manager is not None
        from vllm_mlx.speculative.spec_decode import pages_to_free_after_trim
        n = self.config.num_draft_tokens
        for seq in seqs:
            self.block_manager.may_append_multi(seq, n + 1)
            if not seq.draft_kv_filled:
                ctx_len = seq.total_len - 1
                if ctx_len > 0:
                    _alloc_draft_pages(seq, self.draft_block_manager, ctx_len + n)
                else:
                    self.draft_block_manager.may_append_multi(seq, n)
            else:
                self.draft_block_manager.may_append_multi(seq, n)

        target_pages_before: dict[int, list[int]] = {
            seq.seq_id: list(seq.block_table) for seq in seqs
        }
        draft_pages_before: dict[int, list[int]] = {
            seq.seq_id: list(seq.draft_block_table) for seq in seqs
        }

        token_map = self.model_runner.run_speculative(seqs)

        results: list[tuple[int, list[int]]] = []
        for seq in seqs:
            accepted = token_map.get(seq.seq_id, [])
            new_seq_len = (seq.total_len - 1) + len(accepted)
            target_freed = pages_to_free_after_trim(
                target_pages_before[seq.seq_id], new_seq_len, self.config.page_size
            )
            draft_freed = pages_to_free_after_trim(
                draft_pages_before[seq.seq_id], new_seq_len, self.config.page_size
            )
            if target_freed:
                self.block_manager.return_pages(target_freed)
            if draft_freed:
                self.draft_block_manager.return_pages(draft_freed)

            for tok in accepted:
                seq.append_token(tok)

            if seq.is_finished(self.eos_token_id):
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.draft_block_manager.deallocate(seq)
                self.scheduler.running.remove(seq)

            results.append((seq.seq_id, accepted))

        return results

    def generate(self, prompts: list[str], sampling_params: SamplingParams) -> list[str]:
        seqs = [self.add_request(p, sampling_params) for p in prompts]

        while self.scheduler.has_unfinished:
            self.step()

        outputs: list[str] = []
        for seq in seqs:
            text = self.tokenizer.decode(seq.output_token_ids, skip_special_tokens=True)
            outputs.append(text)
        return outputs

    def simple_generate(
        self,
        prompts: list[str],
        sampling_params: SamplingParams,
    ) -> list[str]:
        from vllm_mlx.kvcache.simple_cache import SimpleKVCache

        outputs: list[str] = []
        for prompt in prompts:
            token_ids: list[int] = self.tokenizer.encode(prompt)
            cache = SimpleKVCache(self.model_config.num_layers)

            # Prefill
            input_ids = mx.array(token_ids, dtype=mx.uint32)
            hidden = self.model_runner.model.simple_forward(input_ids, cache)
            logits = self.model_runner.model.compute_logits(hidden[-1:])  # [1, vocab]
            mx.eval(logits)

            generated: list[int] = []
            next_token_id = int(mx.argmax(logits[0]).item())
            generated.append(next_token_id)

            # Decode
            for _ in range(sampling_params.max_tokens - 1):
                if not sampling_params.ignore_eos and next_token_id == self.eos_token_id:
                    break
                next_ids = mx.array([next_token_id], dtype=mx.uint32)
                hidden = self.model_runner.model.simple_forward(next_ids, cache)
                logits = self.model_runner.model.compute_logits(hidden)

                if sampling_params.is_greedy:
                    next_token_id = int(mx.argmax(logits[0]).item())
                else:
                    temps = mx.array([sampling_params.temperature], dtype=mx.float32)
                    sampled = self.model_runner.sampler(
                        logits,
                        temps,
                        [sampling_params.top_k],
                        [sampling_params.top_p],
                    )
                    mx.eval(sampled)
                    next_token_id = int(sampled[0].item())

                generated.append(next_token_id)

            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            outputs.append(text)
        return outputs
