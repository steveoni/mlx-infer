from __future__ import annotations

import mlx.core as mx


class Sampler:
    """
    Samples next tokens from logits given per-sequence sampling parameters.

    Supports:
    - Greedy (temperature=0): fast argmax path, no softmax needed.
    - Temperature scaling.
    - Top-k truncation.
    - Top-p (nucleus) truncation.
    - Gumbel-max trick for categorical sampling without explicit softmax.
    """

    def __call__(
        self,
        logits: mx.array,
        temperatures: mx.array,
        top_ks: list[int] | None = None,
        top_ps: list[float] | None = None,
    ) -> mx.array:
        greedy_mask = temperatures < 1e-8
        safe_temps = mx.where(greedy_mask, mx.ones_like(temperatures), temperatures)
        scaled_logits = logits / safe_temps[:, None]

        if top_ks is not None:
            scaled_logits = _apply_top_k(scaled_logits, top_ks)

        if top_ps is not None:
            scaled_logits = _apply_top_p(scaled_logits, top_ps)

        noise = mx.random.uniform(shape=scaled_logits.shape)
        sampled = mx.argmax(scaled_logits - mx.log(-mx.log(noise + 1e-10)), axis=-1)
        greedy_tokens = mx.argmax(logits, axis=-1)
        return mx.where(greedy_mask, greedy_tokens, sampled)


def _apply_top_k(logits: mx.array, top_ks: list[int]) -> mx.array:
    result = []
    for i, k in enumerate(top_ks):
        if k <= 0 or k >= logits.shape[-1]:
            result.append(logits[i])
            continue
        row = logits[i]
        sorted_row = mx.sort(row)[::-1]
        threshold = sorted_row[k - 1]
        result.append(mx.where(row >= threshold, row, mx.full(row.shape, float("-inf"), dtype=row.dtype)))
    return mx.stack(result, axis=0)


def _apply_top_p(logits: mx.array, top_ps: list[float]) -> mx.array:
    result = []
    for i, p in enumerate(top_ps):
        if p >= 1.0:
            result.append(logits[i])
            continue
        row = logits[i]
        probs = mx.softmax(row, axis=-1)
        sorted_indices = mx.argsort(probs)[::-1]
        sorted_probs = probs[sorted_indices]
        cumulative = mx.cumsum(sorted_probs, axis=0)
        remove_mask_sorted = (cumulative - sorted_probs) >= p
        rank_of = mx.argsort(sorted_indices)
        remove_mask = remove_mask_sorted[rank_of]
        filtered = mx.where(remove_mask, mx.full(row.shape, float("-inf"), dtype=row.dtype), row)
        result.append(filtered)
    return mx.stack(result, axis=0)
