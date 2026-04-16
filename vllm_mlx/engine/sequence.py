"""Sequence — per-request state tracking."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from enum import Enum, auto

from vllm_mlx.sampling_params import SamplingParams

_counter = itertools.count()


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()
    PREEMPTED = auto()


@dataclass
class Sequence:
    """Tracks all state for a single in-flight generation request."""

    token_ids: list[int]
    sampling_params: SamplingParams

    seq_id: int = field(default_factory=lambda: next(_counter))
    block_table: list[int] = field(default_factory=list)
    num_cached_tokens: int = 0
    cached_pages: list[int] = field(default_factory=list)
    draft_block_table: list[int] = field(default_factory=list)
    draft_kv_filled: bool = False
    status: SequenceStatus = SequenceStatus.WAITING
    output_token_ids: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.token_ids = list(self.token_ids)

    @property
    def prompt_len(self) -> int:
        return len(self.token_ids)

    @property
    def total_len(self) -> int:
        return len(self.token_ids) + len(self.output_token_ids)

    @property
    def last_token(self) -> int:
        if self.output_token_ids:
            return self.output_token_ids[-1]
        return self.token_ids[-1]

    @property
    def all_token_ids(self) -> list[int]:
        return self.token_ids + self.output_token_ids

    @property
    def temperature(self) -> float:
        return self.sampling_params.temperature

    @property
    def top_k(self) -> int:
        return self.sampling_params.top_k

    @property
    def top_p(self) -> float:
        return self.sampling_params.top_p

    @property
    def max_tokens(self) -> int:
        return self.sampling_params.max_tokens


    def append_token(self, token_id: int) -> None:
        self.output_token_ids.append(token_id)

    def is_finished(self, eos_token_id: int) -> bool:
        if not self.output_token_ids:
            return False
        if self.sampling_params.ignore_eos:
            return len(self.output_token_ids) >= self.max_tokens
        return (
            self.output_token_ids[-1] == eos_token_id
            or len(self.output_token_ids) >= self.max_tokens
        )

    def __repr__(self) -> str:
        return (
            f"Sequence(seq_id={self.seq_id}, "
            f"status={self.status.name}, "
            f"prompt_len={self.prompt_len}, "
            f"output_len={len(self.output_token_ids)})"
        )
