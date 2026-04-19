"""KV Cache ABCs — BaseCacheHandle and BasePrefixCache."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class MatchResult:
    """Result returned by BasePrefixCache.match_prefix()."""
    cached_len: int
    _matched_pages: list[int] = field(default_factory=list)

    def get_matched_page_indices(self) -> list[int]:
        return list(self._matched_pages)


@dataclass
class InsertResult:
    """Result returned by BasePrefixCache.insert_prefix()."""
    inserted: bool = True


class BasePrefixCache(ABC):
    """
    Abstract prefix cache strategy.

    Implementations:
    - NaivePrefixCache   — no sharing, allocate fresh pages every time
    - HashPrefixCache    — xxhash block-level matching (nano-vllm style)
    - RadixPrefixCache   — radix tree with LRU eviction (mini-sglang style)
    """

    @abstractmethod
    def match_prefix(self, token_ids: list[int]) -> MatchResult:
        """
        Find the longest cached prefix matching the given token sequence.

        Returns a MatchResult with:
        - cached_len: number of tokens in the matched prefix
        - matched_pages: page indices that can be reused directly
        """
        ...

    @abstractmethod
    def insert_prefix(self, token_ids: list[int], page_indices: list[int]) -> InsertResult:
        """
        Record that these tokens are stored at these page indices.
        Called after a sequence finishes to make its KV cache available for reuse.
        """
        ...

    @abstractmethod
    def evict(self, num_pages: int) -> list[int]:
        """
        Free at least num_pages pages from the cache.
        Returns the freed page indices so BlockManager can reclaim them.
        """
        ...

    def evict_unreferenced(self, page_indices: list[int]) -> list[int]:
        """
        Return pages from page_indices that are NOT held by any cache entry.
        Default implementation: return all pages (no caching).
        """
        return list(page_indices)

    def release(self, page_index: int) -> None:
        """
        Decrement the reference count for a previously matched page.

        Called by BlockManager when a sequence that reused a cached prefix is
        deallocated, allowing those pages to be evicted if memory pressure
        demands it.  Default implementation is a no-op (NaivePrefixCache has
        nothing to release).
        """
