from __future__ import annotations


def get_available_memory_bytes() -> int:
    """
    Estimate available unified memory for KV cache allocation.

    Returns bytes available after subtracting current active memory usage.
    Falls back to a conservative 4 GB if Metal is not available.
    """
    try:
        import mlx.core as mx

        active = mx.metal.get_active_memory()
        peak = mx.metal.get_peak_memory()
        used = max(active, peak)

        # Attempt to read total memory from Metal device info
        # mlx doesn't expose total RAM directly; we use a heuristic:
        # If used < 8 GB, assume at least 16 GB device (M-series minimum for serious use).
        if used < 8 * 1024**3:
            total_estimate = 16 * 1024**3
        else:
            total_estimate = 32 * 1024**3

        return max(int(total_estimate - used), int(2 * 1024**3))
    except Exception:
        return int(4 * 1024**3)


def set_memory_limit(limit_bytes: int) -> None:
    """Set the MLX Metal memory limit (caps GPU memory usage)."""
    try:
        import mlx.core as mx
        mx.metal.set_memory_limit(limit_bytes)
    except Exception:
        pass


def set_cache_limit(limit_bytes: int) -> None:
    """Set the MLX Metal cache limit (controls memory returned to OS)."""
    try:
        import mlx.core as mx
        mx.metal.set_cache_limit(limit_bytes)
    except Exception:
        pass


def log_memory_usage(label: str = "") -> None:
    """Print current and peak Metal memory usage."""
    try:
        import mlx.core as mx

        active_mb = mx.metal.get_active_memory() / 1024**2
        peak_mb = mx.metal.get_peak_memory() / 1024**2
        prefix = f"[{label}] " if label else ""
        print(f"{prefix}MLX Metal memory — active: {active_mb:.1f} MB, peak: {peak_mb:.1f} MB")
    except Exception:
        pass
