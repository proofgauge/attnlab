"""attnlab: CPU-only Transformer attention, RoPE, KV-cache and FlashAttention research simulator."""

from attnlab.attention import (
    apply_rope,
    attention_entropy,
    build_mask,
    effective_span,
    flash_attention,
    kv_cache_bytes,
    multi_head_attention,
    scaled_dot_product_attention,
)
from attnlab.presets import PRESET_ORDER, PRESETS, Preset, analyze, get_preset, list_presets

__version__ = "1.0.0"

__all__ = [
    "PRESETS",
    "PRESET_ORDER",
    "Preset",
    "__version__",
    "analyze",
    "apply_rope",
    "attention_entropy",
    "build_mask",
    "effective_span",
    "flash_attention",
    "get_preset",
    "kv_cache_bytes",
    "list_presets",
    "multi_head_attention",
    "scaled_dot_product_attention",
]
