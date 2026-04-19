from __future__ import annotations

import mlx.core as mx


class SimpleLayerCache:
    """KV cache for a single transformer layer."""

    def __init__(self) -> None:
        self.keys: mx.array | None = None
        self.values: mx.array | None = None

    @property
    def seq_len(self) -> int:
        if self.keys is None:
            return 0
        return self.keys.shape[0]

    def update(
        self,
        new_k: mx.array,
        new_v: mx.array,
    ) -> tuple[mx.array, mx.array]:
        """Append new_k/new_v and return the full accumulated K, V."""
        if self.keys is None:
            self.keys = new_k
            self.values = new_v
        else:
            self.keys = mx.concatenate([self.keys, new_k], axis=0)
            self.values = mx.concatenate([self.values, new_v], axis=0)
        return self.keys, self.values


class SimpleKVCache:
    """
    Full KV cache for all layers of a model.

    Usage::

        cache = SimpleKVCache(num_layers=model.num_layers)
        # prefill
        hidden = model.simple_forward(input_ids, cache)
        # decode loop
        while not done:
            hidden = model.simple_forward(next_token_ids, cache)
    """

    def __init__(self, num_layers: int) -> None:
        self.num_layers = num_layers
        self.layers: list[SimpleLayerCache] = [
            SimpleLayerCache() for _ in range(num_layers)
        ]

    @property
    def offset(self) -> int:
        """Number of tokens already in cache (same across all layers)."""
        return self.layers[0].seq_len

    def reset(self) -> None:
        """Clear all cached keys/values (start a new sequence)."""
        for layer in self.layers:
            layer.keys = None
            layer.values = None

    def __getitem__(self, layer_id: int) -> SimpleLayerCache:
        return self.layers[layer_id]
