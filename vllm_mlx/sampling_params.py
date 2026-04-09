from dataclasses import dataclass


@dataclass
class SamplingParams:
    """Sampling configuration for a single generation request."""

    temperature: float = 0.0
    top_k: int = -1
    top_p: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        assert self.temperature >= 0.0, "temperature must be >= 0"
        assert self.top_k == -1 or self.top_k > 0, "top_k must be -1 (disabled) or > 0"
        assert 0.0 < self.top_p <= 1.0, "top_p must be in (0, 1]"
        assert self.max_tokens > 0, "max_tokens must be > 0"

    @property
    def is_greedy(self) -> bool:
        return self.temperature < 1e-8
