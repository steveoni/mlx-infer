from __future__ import annotations

import mlx.core as mx


class KVCachePool:
    """
    Physical paged KV cache storage.

    Layout::
        k_data: [num_layers, num_pages, page_size, num_kv_heads, head_dim]
        v_data: [num_layers, num_pages, page_size, num_kv_heads, head_dim]

    Each "page" holds page_size token slots. A sequence's block_table is a list
    of page indices. Slots within a page are addressed by
    ``flat_slot = page_index * page_size + within_page_offset``.
    """

    def __init__(
        self,
        num_layers: int,
        num_pages: int,
        page_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: mx.Dtype = mx.float16,
    ) -> None:
        self.num_layers = num_layers
        self.num_pages = num_pages
        self.page_size = page_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype

        # Allocate the backing tensors — these live in unified Apple Silicon memory.
        # Shape: [layers, pages, page_size, kv_heads, head_dim]
        shape = (num_layers, num_pages, page_size, num_kv_heads, head_dim)
        self.k_data: mx.array = mx.zeros(shape, dtype=dtype)
        self.v_data: mx.array = mx.zeros(shape, dtype=dtype)
        mx.eval(self.k_data, self.v_data)

   
    def store(
        self,
        k: mx.array,           # [num_tokens, num_kv_heads, head_dim]
        v: mx.array,           # [num_tokens, num_kv_heads, head_dim]
        slot_mapping: mx.array,  # [num_tokens]  flat slot indices
        layer_id: int,
    ) -> None:
        """Scatter-write K,V tokens into cache slots."""
        page_indices = slot_mapping // self.page_size
        offsets = slot_mapping % self.page_size

        # MLX in-place scatter via index assignment
        self.k_data[layer_id, page_indices, offsets] = k
        self.v_data[layer_id, page_indices, offsets] = v


    def gather_k(
        self, block_table: list[int], seq_len: int, layer_id: int
    ) -> mx.array:
        """
        Gather K cache for one sequence.

        Returns:
            [seq_len, num_kv_heads, head_dim]
        """
        blocks = mx.array(block_table, dtype=mx.uint32)
        pages = self.k_data[layer_id][blocks]         # [num_blocks, page_size, H, D]
        flat = pages.reshape(-1, self.num_kv_heads, self.head_dim)
        return flat[:seq_len]

    def gather_v(
        self, block_table: list[int], seq_len: int, layer_id: int
    ) -> mx.array:
        """
        Gather V cache for one sequence.

        Returns:
            [seq_len, num_kv_heads, head_dim]
        """
        blocks = mx.array(block_table, dtype=mx.uint32)
        pages = self.v_data[layer_id][blocks]
        flat = pages.reshape(-1, self.num_kv_heads, self.head_dim)
        return flat[:seq_len]


    def __repr__(self) -> str:
        total_gb = (
            2  # K + V
            * self.num_layers
            * self.num_pages
            * self.page_size
            * self.num_kv_heads
            * self.head_dim
            * 2  # bytes for float16
            / 1024**3
        )
        return (
            f"KVCachePool(layers={self.num_layers}, pages={self.num_pages}, "
            f"page_size={self.page_size}, kv_heads={self.num_kv_heads}, "
            f"head_dim={self.head_dim}, ~{total_gb:.2f} GB)"
        )
