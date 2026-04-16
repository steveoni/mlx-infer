"""Scheduler — prefill/decode scheduling and preemption."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

from vllm_mlx.engine.sequence import Sequence, SequenceStatus

if TYPE_CHECKING:
    from vllm_mlx.config import EngineConfig
    from vllm_mlx.engine.block_manager import BlockManager


class Scheduler:
    """
    Decides which sequences to run each step.

    Strategy (same as nano-vllm):
    1. Try to prefill as many waiting sequences as possible given token budget.
    2. If no waiting sequences, decode all running sequences.
    3. If memory is tight, preempt (swap out) running sequences to make room.
    """

    def __init__(self, config: EngineConfig, block_manager: BlockManager) -> None:
        self.config = config
        self.block_manager = block_manager

        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def add_sequence(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def schedule(self, reserve_slots: bool = True) -> tuple[list[Sequence], bool]:
        # Prefill
        if self.waiting:
            scheduled: list[Sequence] = []
            token_budget = self.config.max_num_batched_tokens

            while self.waiting and token_budget > 0:
                seq = self.waiting[0]
                num_new_tokens = seq.prompt_len - seq.num_cached_tokens
                if num_new_tokens > token_budget:
                    break
                if not self.block_manager.can_allocate(seq):
                    break
                self.waiting.popleft()
                self.block_manager.allocate(seq)
                seq.status = SequenceStatus.RUNNING
                scheduled.append(seq)
                token_budget -= num_new_tokens

            if scheduled:
                self.running.extend(scheduled)
                return scheduled, True

        # Decode
        if not self.running:
            return [], False

        can_decode: list[Sequence] = []
        for seq in self.running:
            if self.block_manager.can_append(seq):
                can_decode.append(seq)
            else:
                # Preempt
                seq.status = SequenceStatus.PREEMPTED
                self.block_manager.deallocate(seq)
                self.waiting.appendleft(seq)

        self.running = deque(can_decode)
        if reserve_slots:
            for seq in can_decode:
                self.block_manager.may_append(seq) 

        return list(self.running), False

    def postprocess(self, seqs: list[Sequence], new_token_ids: list[int], eos_token_id: int) -> None:
        """Append new tokens and remove finished sequences."""
        finished = []
        for seq, token_id in zip(seqs, new_token_ids):
            seq.append_token(token_id)
            if seq.is_finished(eos_token_id):
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
                finished.append(seq)

    @property
    def has_unfinished(self) -> bool:
        return bool(self.waiting) or bool(self.running)
