"""KVCache sub-package — factory + registry."""

from __future__ import annotations

from vllm_mlx.kvcache.base import BasePrefixCache, InsertResult, MatchResult
from vllm_mlx.kvcache.hash_cache import HashPrefixCache
from vllm_mlx.kvcache.naive_cache import NaivePrefixCache
from vllm_mlx.kvcache.radix_cache import RadixPrefixCache
from vllm_mlx.kvcache.simple_cache import SimpleKVCache, SimpleLayerCache

CACHE_REGISTRY: dict[str, type[BasePrefixCache]] = {
    "naive": NaivePrefixCache,
    "hash": HashPrefixCache,
    "radix": RadixPrefixCache,
}


def create_prefix_cache(cache_type: str, page_size: int) -> BasePrefixCache:
    """
    Instantiate a prefix cache by name.

    Args:
        cache_type: One of "naive", "hash", "radix".
        page_size:  KV cache page size (tokens per block).

    Returns:
        An instance of the requested BasePrefixCache implementation.
    """
    if cache_type not in CACHE_REGISTRY:
        raise ValueError(
            f"Unknown prefix cache type '{cache_type}'. "
            f"Choose from: {list(CACHE_REGISTRY.keys())}"
        )
    cls = CACHE_REGISTRY[cache_type]
    if cache_type == "naive":
        return cls()  # type: ignore[call-arg]
    return cls(page_size)  # type: ignore[call-arg]


__all__ = [
    "BasePrefixCache",
    "MatchResult",
    "InsertResult",
    "NaivePrefixCache",
    "HashPrefixCache",
    "RadixPrefixCache",
    "CACHE_REGISTRY",
    "create_prefix_cache",
    "SimpleKVCache",
    "SimpleLayerCache",
]
