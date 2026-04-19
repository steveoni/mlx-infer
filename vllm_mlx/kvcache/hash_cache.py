"""HashPrefixCache — xxhash block-level prefix matching (nano-vllm style)."""

from __future__ import annotations

from collections import OrderedDict

import xxhash

from vllm_mlx.kvcache.base import BasePrefixCache, InsertResult, MatchResult


def _hash_tokens(token_ids: tuple[int, ...], prev_hash: int = 0) -> int:
    """Compute a chained xxhash for a block of tokens."""
    h = xxhash.xxh64()
    h.update(prev_hash.to_bytes(8, "little"))
    h.update(b"".join(t.to_bytes(4, "little") for t in token_ids))
    return h.intdigest()


class HashPrefixCache(BasePrefixCache):
    """
    Block-level prefix cache using chained xxhash.

    Each full page of tokens is hashed (chaining in the previous block's hash
    for positional uniqueness). A cache hit occurs when every prefix block
    matches the stored hash.

    Eviction is LRU (OrderedDict — oldest entry is at the front).
    """

    def __init__(self, page_size: int) -> None:
        self.page_size = page_size
        self._cache: OrderedDict[int, int] = OrderedDict()
        self._tokens: dict[int, tuple[int, ...]] = {}
        self._ref_counts: dict[int, int] = {}


    def match_prefix(self, token_ids: list[int]) -> MatchResult:
        matched_pages: list[int] = []
        prev_hash = 0
        offset = 0

        while offset + self.page_size <= len(token_ids):
            block = tuple(token_ids[offset : offset + self.page_size])
            h = _hash_tokens(block, prev_hash)
            if h not in self._cache:
                break
            page_idx = self._cache[h]
            matched_pages.append(page_idx)
            self._ref_counts[page_idx] = self._ref_counts.get(page_idx, 0) + 1
            self._cache.move_to_end(h)
            prev_hash = h
            offset += self.page_size

        return MatchResult(cached_len=offset, _matched_pages=matched_pages)

    def insert_prefix(self, token_ids: list[int], page_indices: list[int]) -> InsertResult:
        prev_hash = 0
        inserted = False
        for i, page_idx in enumerate(page_indices):
            start = i * self.page_size
            end = start + self.page_size
            if end > len(token_ids):
                break  
            block = tuple(token_ids[start:end])
            h = _hash_tokens(block, prev_hash)
            if h not in self._cache:
                self._cache[h] = page_idx
                self._tokens[h] = block
                inserted = True
            else:
                self._cache.move_to_end(h)
            prev_hash = h
        return InsertResult(inserted=inserted)

    def evict(self, num_pages: int) -> list[int]:
        """
        Free up to num_pages pages, evicting the LRU unreferenced entries first.
        Returns the freed page indices.
        """
        freed: list[int] = []
        for h in list(self._cache.keys()):
            if len(freed) >= num_pages:
                break
            page_idx = self._cache[h]
            if self._ref_counts.get(page_idx, 0) > 0:
                continue
            del self._cache[h]
            self._tokens.pop(h, None)
            self._ref_counts.pop(page_idx, None)
            freed.append(page_idx)
        return freed

    def evict_unreferenced(self, page_indices: list[int]) -> list[int]:
        """Return pages that are not currently pinned by any match."""
        
        cached_pages = set(self._cache.values())
        return [p for p in page_indices if p not in cached_pages]

    def release(self, page_index: int) -> None:
        if page_index in self._ref_counts:
            self._ref_counts[page_index] = max(0, self._ref_counts[page_index] - 1)
