"""RadixPrefixCache — radix tree with LRU eviction (mini-sglang style)."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

from vllm_mlx.kvcache.base import BasePrefixCache, InsertResult, MatchResult

_tick = itertools.count()


@dataclass
class RadixNode:
    """A node in the radix tree."""

    token_ids: list[int] = field(default_factory=list)
    page_indices: list[int] = field(default_factory=list)
    children: dict[int, RadixNode] = field(default_factory=dict)
    parent: RadixNode | None = None
    ref_count: int = 0
    timestamp: int = field(default_factory=lambda: next(_tick))

    def is_leaf(self) -> bool:
        return len(self.children) == 0


class RadixPrefixCache(BasePrefixCache):
    """
    Radix-tree prefix cache with LRU eviction.

    Each edge in the tree represents a run of one or more token ids and the
    corresponding KV cache page indices. The tree is walked token-by-token to
    find the longest matching prefix.

    Eviction uses a min-heap on timestamps (LRU = oldest timestamp = lowest value).
    Only leaf nodes with ref_count == 0 are eligible for eviction.
    """

    def __init__(self, page_size: int) -> None:
        self.page_size = page_size
        self.root = RadixNode()
        self.root.ref_count = 1


    def match_prefix(self, token_ids: list[int]) -> MatchResult:
        node = self.root
        matched_pages: list[int] = []
        matched_len = 0
        remaining = list(token_ids)

        while remaining:
            first = remaining[0]
            if first not in node.children:
                break
            child = node.children[first]
            edge = child.token_ids

            common = 0
            for t_edge, t_rem in zip(edge, remaining):
                if t_edge != t_rem:
                    break
                common += 1

            if common == 0:
                break

            full_pages_in_common = common // self.page_size
            matched_pages.extend(child.page_indices[:full_pages_in_common])
            matched_len += common
            remaining = remaining[common:]

            if common < len(edge):
                break

            child.ref_count += 1
            child.timestamp = next(_tick)
            node = child

        full_pages = matched_len // self.page_size
        matched_len = full_pages * self.page_size
        matched_pages = matched_pages[:full_pages]

        return MatchResult(cached_len=matched_len, _matched_pages=matched_pages)

    def insert_prefix(self, token_ids: list[int], page_indices: list[int]) -> InsertResult:
        node = self.root
        remaining_tokens = list(token_ids)
        remaining_pages = list(page_indices)

        while remaining_tokens:
            first = remaining_tokens[0]
            if first not in node.children:
                # Create new leaf node
                child = RadixNode(
                    token_ids=remaining_tokens,
                    page_indices=remaining_pages,
                    parent=node,
                )
                node.children[first] = child
                return InsertResult(inserted=True)

            child = node.children[first]
            edge = child.token_ids

            common = 0
            for t_edge, t_rem in zip(edge, remaining_tokens):
                if t_edge != t_rem:
                    break
                common += 1

            if common == len(edge):
                remaining_tokens = remaining_tokens[common:]
                remaining_pages = remaining_pages[common // self.page_size:]
                node = child
            else:
                self._split_node(child, common)
                new_child = RadixNode(
                    token_ids=remaining_tokens[common:],
                    page_indices=remaining_pages[common // self.page_size:],
                    parent=child,
                )
                child.children[remaining_tokens[common]] = new_child
                return InsertResult(inserted=True)

        return InsertResult(inserted=False)

    def evict(self, num_pages: int) -> list[int]:
        freed_pages: list[int] = []
        heap: list[tuple[int, RadixNode]] = []

        def _collect_leaves(node: RadixNode) -> None:
            if node.is_leaf() and node.ref_count == 0 and node is not self.root:
                heapq.heappush(heap, (node.timestamp, node))
            for child in node.children.values():
                _collect_leaves(child)

        _collect_leaves(self.root)

        while heap and len(freed_pages) < num_pages:
            _, node = heapq.heappop(heap)
            if node.ref_count != 0:
                continue
            freed_pages.extend(node.page_indices)
            if node.parent is not None:
                first = node.token_ids[0]
                node.parent.children.pop(first, None)
                parent = node.parent
                if parent.is_leaf() and parent.ref_count == 0 and parent is not self.root:
                    heapq.heappush(heap, (parent.timestamp, parent))

        return freed_pages

    def evict_unreferenced(self, page_indices: list[int]) -> list[int]:
        """Pages not cached in the tree can be returned immediately."""
        all_cached = self._collect_all_pages()
        return [p for p in page_indices if p not in all_cached]

    def release(self, page_index: int) -> None:
        stack = [self.root]
        while stack:
            node = stack.pop()
            if page_index in node.page_indices and node.ref_count > 0:
                node.ref_count -= 1
            stack.extend(node.children.values())


    def _split_node(self, node: RadixNode, pos: int) -> None:
        """
        Split node's edge at position `pos`.
        Before: parent → [tok0..tokN, pages0..N]
        After:  parent → [tok0..tokPos-1, pages0..] → [tokPos..tokN, pages..]
        """
        suffix_node = RadixNode(
            token_ids=node.token_ids[pos:],
            page_indices=node.page_indices[pos // self.page_size:],
            parent=node,
            ref_count=node.ref_count,
            timestamp=node.timestamp,
        )
        suffix_node.children = node.children

        node.token_ids = node.token_ids[:pos]
        node.page_indices = node.page_indices[: pos // self.page_size]
        node.children = {suffix_node.token_ids[0]: suffix_node}

    def _collect_all_pages(self) -> set[int]:
        pages: set[int] = set()
        stack = [self.root]
        while stack:
            node = stack.pop()
            pages.update(node.page_indices)
            stack.extend(node.children.values())
        return pages
