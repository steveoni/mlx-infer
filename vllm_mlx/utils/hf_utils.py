from __future__ import annotations

import re


# Known MLX-community name prefix → canonical HF org mapping
_ORG_MAP: dict[str, str] = {
    "qwen": "Qwen",
    "llama": "meta-llama",
    "mistral": "mistralai",
    "gemma": "google",
    "phi": "microsoft",
    "deepseek": "deepseek-ai",
}

# Quantisation / format suffixes to strip when deriving the base model name
_QUANT_SUFFIX_RE = re.compile(
    r"[-_](?:4bit|8bit|2bit|3bit|GPTQ|AWQ|GGUF|exl2).*$", re.IGNORECASE
)


def derive_base_repo(model_id: str) -> str | None:
    """Heuristically derive the original upstream HF repo from an MLX fork.

    Examples
    --------
    >>> derive_base_repo("mlx-community/Qwen3-0.6B")
    'Qwen/Qwen3-0.6B'
    >>> derive_base_repo("mlx-community/Qwen3-4B-4bit")
    'Qwen/Qwen3-4B'
    >>> derive_base_repo("mlx-community/Llama-3.1-8B-4bit")
    'meta-llama/Llama-3.1-8B'
    """
    name = model_id.split("/")[-1]
    name = _QUANT_SUFFIX_RE.sub("", name)

    lower = name.lower()
    for key, org in _ORG_MAP.items():
        if lower.startswith(key):
            return f"{org}/{name}"


    parts = model_id.split("/")
    if len(parts) == 2 and parts[0] == "mlx-community":
        return name
    return None


def load_tokenizer(model_path: str):
    """Load a HuggingFace tokenizer, falling back to the base upstream repo.

    Parameters
    ----------
    model_path:
        A local path or HuggingFace repo ID (e.g. ``mlx-community/Qwen3-0.6B``).

    Returns
    -------
    A ``PreTrainedTokenizer`` / ``PreTrainedTokenizerFast`` instance.
    """
    from transformers import AutoTokenizer  # type: ignore[import-untyped]

    try:
        return AutoTokenizer.from_pretrained(model_path)
    except (ValueError, OSError):
        pass

    fallback = derive_base_repo(model_path)
    if fallback and fallback != model_path:
        try:
            tok = AutoTokenizer.from_pretrained(fallback)
            print(f"  [info] tokenizer loaded from fallback: {fallback}")
            return tok
        except (ValueError, OSError):
            pass

    raise RuntimeError(
        f"Could not load a tokenizer from '{model_path}'. "
        "Pass an explicit tokenizer path via EngineConfig(tokenizer=...)."
    )


def load_hf_config(model_path: str):
    """Load a HuggingFace AutoConfig, falling back to the base upstream repo.

    Parameters
    ----------
    model_path:
        A local path or HuggingFace repo ID.

    Returns
    -------
    A ``PretrainedConfig`` instance.
    """
    from transformers import AutoConfig  # type: ignore[import-untyped]

    try:
        return AutoConfig.from_pretrained(model_path)
    except (ValueError, OSError):
        pass

    fallback = derive_base_repo(model_path)
    if fallback and fallback != model_path:
        try:
            cfg = AutoConfig.from_pretrained(fallback)
            print(f"  [info] model config loaded from fallback: {fallback}")
            return cfg
        except (ValueError, OSError):
            pass

    raise RuntimeError(
        f"Could not load a model config from '{model_path}'. "
        "The repo may lack a valid config.json with a 'model_type' key."
    )
