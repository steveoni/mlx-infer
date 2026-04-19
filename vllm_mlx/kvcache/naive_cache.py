from __future__ import annotations

from vllm_mlx.kvcache.base import BasePrefixCache, InsertResult, MatchResult


class NaivePrefixCache(BasePrefixCache):
    """
    Baseline cache: never reuses KV pages across requests.

    Useful for:
    - Correctness testing (no caching logic to debug).
    - Workloads with no repeated prefixes.
    """

    def match_prefix(self, token_ids: list[int]) -> MatchResult:
        # Always a cache miss
        return MatchResult(cached_len=0, _matched_pages=[])

    def insert_prefix(self, token_ids: list[int], page_indices: list[int]) -> InsertResult:
        # Nothing to record
        return InsertResult(inserted=False)

    def evict(self, num_pages: int) -> list[int]:
        # Nothing to evict (no pages are held by this cache)
        return []

    def evict_unreferenced(self, page_indices: list[int]) -> list[int]:
        # All pages are free immediately — no caching
        return list(page_indices)
