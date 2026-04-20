"""Block managers for KV cache page allocation."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_mlx.engine.sequence import Sequence


class BlockManager:
    """
    Manages KV cache page (block) allocation.

    Tracks a free-page pool and delegates prefix matching to a pluggable
    BasePrefixCache implementation.
    """

    def __init__(self, num_pages: int, page_size: int, cache_type: str) -> None:
        from collections import deque

        self.page_size = page_size
        self.free_pages: deque[int] = deque(range(num_pages))
        from vllm_mlx.kvcache import create_prefix_cache
        self.prefix_cache = create_prefix_cache(cache_type, page_size)


    def _pages_needed(self, seq: Sequence) -> int:
        import math
        return math.ceil(seq.prompt_len / self.page_size)

    def can_allocate(self, seq: Sequence) -> bool:
        import math
        total_pages = math.ceil(seq.prompt_len / self.page_size)
        already_held = len(seq.block_table)
        fresh_needed = max(0, total_pages - already_held)
        return len(self.free_pages) >= fresh_needed

    def can_append(self, seq: Sequence) -> bool:
        pos = seq.total_len - 1
        page_needed = pos // self.page_size
        if page_needed < len(seq.block_table):
            return True
        return len(self.free_pages) >= 1

    def may_append(self, seq: Sequence) -> None:
        pos = seq.total_len - 1
        page_needed = pos // self.page_size
        if page_needed >= len(seq.block_table):
            seq.block_table.append(self.free_pages.popleft())

    def may_append_multi(self, seq: Sequence, n: int) -> None:
        for offset in range(n):
            pos = (seq.total_len - 1) + offset
            page_needed = pos // self.page_size
            while page_needed >= len(seq.block_table):
                seq.block_table.append(self.free_pages.popleft())

    def return_pages(self, pages: list[int]) -> None:
        self.free_pages.extend(pages)

    def allocate(self, seq: Sequence) -> None:
        match = self.prefix_cache.match_prefix(seq.token_ids)
        cached_pages = match.get_matched_page_indices()
        seq.num_cached_tokens = match.cached_len
        seq.block_table = list(cached_pages)
        seq.cached_pages = list(cached_pages)
        import math
        total_pages = math.ceil(seq.prompt_len / self.page_size)
        needed = total_pages - len(cached_pages)
        
        if needed > len(self.free_pages):
            shortage_tokens = (needed - len(self.free_pages)) * self.page_size
            freed_pages = self.prefix_cache.evict(shortage_tokens)
            self.free_pages.extend(freed_pages)
        
        for _ in range(needed):
            seq.block_table.append(self.free_pages.popleft())

    def deallocate(self, seq: Sequence) -> None:
        if seq.output_token_ids:
            self.prefix_cache.insert_prefix(seq.all_token_ids, seq.block_table)

        for page_idx in seq.cached_pages:
            self.prefix_cache.release(page_idx)
        seq.cached_pages = []

        pages_to_free = self.prefix_cache.evict_unreferenced(seq.block_table)
        self.free_pages.extend(pages_to_free)
        seq.block_table = []


class DraftBlockManager:
    """
    Simple page allocator for the draft model's KV cache.

    Unlike the target BlockManager, the draft model has no prefix cache
    (drafts are ephemeral — we always start fresh each decode step).
    Pages are just allocated sequentially and freed after each speculative step.
    """

    def __init__(self, num_pages: int, page_size: int) -> None:
        from collections import deque
        self.page_size = page_size
        self._free: deque[int] = deque(range(num_pages))

    def can_append_multi(self, seq: Sequence, n: int) -> bool:
        import math
        current_pages = len(seq.draft_block_table)
        end_pos = (seq.total_len - 1) + (n - 1)
        pages_needed = math.ceil((end_pos + 1) / self.page_size)
        fresh_needed = max(0, pages_needed - current_pages)
        return len(self._free) >= fresh_needed

    def may_append_multi(self, seq: Sequence, n: int) -> None:
        for offset in range(n):
            pos = (seq.total_len - 1) + offset
            page_needed = pos // self.page_size
            while page_needed >= len(seq.draft_block_table):
                seq.draft_block_table.append(self._free.popleft())

    def return_pages(self, pages: list[int]) -> None:
        self._free.extend(pages)

    def deallocate(self, seq: Sequence) -> None:
        self._free.extend(seq.draft_block_table)
        seq.draft_block_table = []


def _alloc_draft_pages(seq: Sequence, dbm: DraftBlockManager, n_total: int) -> None:
    page_size = dbm.page_size
    pages_needed = (n_total + page_size - 1) // page_size
    while len(seq.draft_block_table) < pages_needed:
        seq.draft_block_table.append(dbm._free.popleft())
