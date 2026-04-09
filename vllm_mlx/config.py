from dataclasses import dataclass, field


@dataclass
class EngineConfig:
    # models path - HF tagret and draft models and tokenizer
    model: str
    draft_model: str | None = None
    tokenizer: str | None = None

    # speculative decoding- token per draft step
    num_draft_tokens: int = 3

    max_num_batched_tokens: int = 4096 
    max_num_seqs: int = 128
    max_model_len: int = 4096

    memory_utilization: float = 0.8 

    page_size: int = 256
    kv_cache_dtype: str = "float16"

    prefix_cache_type: str = "hash"

    quantize: bool = False
    quantize_bits: int = 4  # 2 | 3 | 4 | 8
    quantize_group_size: int = 64 # 32 | 64 | 128

    num_kvcache_blocks: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        assert self.memory_utilization > 0 and self.memory_utilization <= 1.0, (
            "memory_utilization must be in (0, 1]"
        )
        assert self.page_size > 0 and (self.page_size & (self.page_size - 1)) == 0, (
            "page_size must be a power of 2"
        )
        assert self.kv_cache_dtype in ("float16", "bfloat16"), (
            "kv_cache_dtype must be 'float16' or 'bfloat16'"
        )
        assert self.prefix_cache_type in ("hash", "radix", "naive"), (
            "prefix_cache_type must be 'hash', 'radix', or 'naive'"
        )
        assert self.quantize_bits in (2, 3, 4, 8), (
            "quantize_bits must be one of 2, 3, 4, 8"
        )
