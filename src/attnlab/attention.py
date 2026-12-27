"""Transformer attention core: scaled dot-product attention, GQA, RoPE, KV-cache and FlashAttention."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import chain

import numpy as np

NEG = -np.inf


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    # An empty row has no valid probability distribution. Use the zero
    # vector so it contributes nothing to the output, even for Nq > Nk.
    e = np.exp(x - np.where(np.isneginf(m), 0.0, m))
    total = np.sum(e, axis=axis, keepdims=True)
    return np.divide(e, total, out=np.zeros_like(e), where=total > 0)


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _inputs(q, k, v, mask, temperature, *, single_head=False):
    # Upcast *before* the dot product. Narrow integer and fp16 matrix
    # multiplication can overflow before the softmax ever sees the logits.
    q, k, v = (np.asarray(x, dtype=np.float64) for x in (q, k, v))
    if any(x.ndim < 2 or 0 in x.shape or not np.isfinite(x).all() for x in (q, k, v)):
        raise ValueError("q, k, v must be nonempty finite matrices or batches of matrices")
    if single_head and any(x.ndim != 2 for x in (q, k, v)):
        raise ValueError("flash_attention expects a single head (2D matrices)")
    if k.shape[-1] != q.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("q and k need matching feature widths, k and v need matching lengths")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    batch = np.broadcast_shapes(q.shape[:-2], k.shape[:-2], v.shape[:-2])
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype != np.bool_:
            raise ValueError("expected a boolean mask with True for allowed keys")
        mask = np.broadcast_to(mask, (*batch, q.shape[-2], k.shape[-2]))
    return q, k, v, mask


def _validate_pattern(causal: bool, window: int | None, sinks: int) -> None:
    if not isinstance(causal, (bool, np.bool_)):
        raise ValueError("causal must be boolean")
    if window is not None:
        _positive_int(window, "window")
    if isinstance(sinks, bool) or not isinstance(sinks, (int, np.integer)) or sinks < 0:
        raise ValueError("sinks must be a nonnegative integer")


def _allowed(qi, ki, causal, window, sinks):
    """Mask at absolute query and key positions, including offset decode blocks."""
    if window is None:
        return ki <= qi if causal else np.ones((qi.size, ki.size), dtype=bool)
    allowed = np.abs(qi - ki) < window
    if sinks:
        allowed |= ki < sinks
    if causal:
        allowed &= ki <= qi
    return allowed


def build_mask(
    n_q: int,
    n_k: int,
    causal: bool = False,
    window: int | None = None,
    sinks: int = 0,
) -> np.ndarray | None:
    """Boolean mask, True = attention allowed. Queries are aligned to the end of the key axis."""
    n_q = _positive_int(n_q, "n_q")
    n_k = _positive_int(n_k, "n_k")
    _validate_pattern(causal, window, sinks)
    if not causal and window is None and sinks == 0:
        return None
    qi = np.arange(n_q)[:, None] + (n_k - n_q)
    ki = np.arange(n_k)[None, :]
    return _allowed(qi, ki, causal, window, sinks)


def causal_mask(n: int) -> np.ndarray:
    return build_mask(n, n, causal=True)


def sliding_window_mask(n: int, window: int, sinks: int = 0, causal: bool = True) -> np.ndarray:
    m = build_mask(n, n, causal=causal, window=window, sinks=sinks)
    return np.ones((n, n), dtype=bool) if m is None else m


def scaled_dot_product_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask: np.ndarray | None = None,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact attention: softmax(Q K^T / (sqrt(d_k) * T) + M) V.

    q: (..., Nq, d), k: (..., Nk, d), v: (..., Nk, dv). Boolean True allows
    a key. Rows with no allowed keys have zero output and zero weights.
    """
    q, k, v, mask = _inputs(q, k, v, mask, temperature)
    d = q.shape[-1]
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) / (np.sqrt(d) * temperature)
    if mask is not None:
        scores = np.where(mask, scores, NEG)
    w = softmax(scores, axis=-1)
    return np.matmul(w, v), w


def repeat_kv(x: np.ndarray, n_rep: int) -> np.ndarray:
    """Expand (Hkv, N, d) KV heads to (Hkv * n_rep, N, d) with the GQA grouping layout."""
    return x if n_rep == 1 else np.repeat(x, n_rep, axis=0)


def multi_head_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask: np.ndarray | None = None,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-head / GQA / MQA attention. q: (H, N, d); k, v: (Hkv, N, d) with H % Hkv == 0."""
    if any(x.ndim != 3 or x.shape[0] == 0 for x in (q, k, v)) or k.shape[0] != v.shape[0]:
        raise ValueError("expected 3D heads with the same positive head count for k and v")
    h, hkv = q.shape[0], k.shape[0]
    if h % hkv != 0:
        raise ValueError("number of query heads must be a multiple of KV heads")
    rep = h // hkv
    return scaled_dot_product_attention(
        q, repeat_kv(k, rep), repeat_kv(v, rep), mask=mask, temperature=temperature
    )


# --------------------------------------------------------------------------------------------
# Rotary position embeddings
# --------------------------------------------------------------------------------------------


def rope_inv_freq(d: int, base: float = 10000.0) -> np.ndarray:
    return base ** (-np.arange(0, d, 2, dtype=np.float64) / d)


def ntk_base(base: float, scale: float, d: int) -> float:
    """NTK-aware base scaling: base' = base * s ** (d / (d - 2))."""
    return base if scale <= 1.0 else base * scale ** (d / (d - 2))


def yarn_inv_freq(
    d: int,
    base: float,
    scale: float,
    orig_ctx: int = 4096,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> np.ndarray:
    """YaRN: keep high-frequency dims (extrapolation), interpolate low-frequency dims, ramp between."""
    freqs = rope_inv_freq(d, base)
    if scale <= 1.0:
        return freqs

    def corr_dim(rotations: float) -> float:
        return d * np.log(orig_ctx / (rotations * 2 * np.pi)) / (2 * np.log(base))

    low = max(np.floor(corr_dim(beta_fast)), 0.0)
    high = min(np.ceil(corr_dim(beta_slow)), d - 1.0)
    high = max(high, low + 0.001)
    pair = np.arange(d // 2, dtype=np.float64)
    ramp = np.clip((pair - low) / (high - low), 0.0, 1.0)
    keep = 1.0 - ramp  # 1 = keep original frequency (high-frequency / local dims)
    return freqs * keep + (freqs / scale) * (1.0 - keep)


def apply_rope(x: np.ndarray, positions: np.ndarray, inv_freq: np.ndarray) -> np.ndarray:
    """Rotate pairs (x[..., 2i], x[..., 2i+1]) by positions * inv_freq[i]. x: (..., N, d)."""
    ang = np.outer(np.asarray(positions, dtype=np.float64), inv_freq)
    cos, sin = np.cos(ang), np.sin(ang)
    while cos.ndim < x.ndim:
        cos, sin = cos[None], sin[None]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty(x.shape, dtype=np.float64)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


def rope_kernel(d: int, distances: np.ndarray, inv_freq: np.ndarray) -> np.ndarray:
    """RoPE positional kernel: mean_i cos(delta * theta_i), the score of identical q/k at distance delta."""
    return np.mean(np.cos(np.outer(np.asarray(distances, dtype=np.float64), inv_freq)), axis=-1)


def rope_decay_envelope(kernel: np.ndarray, span: int = 48) -> np.ndarray:
    """Running-max envelope of |kernel| (long-term decay curve)."""
    a = np.abs(kernel)
    out = np.empty_like(a)
    for i in range(len(a)):
        out[i] = a[max(0, i - span) : i + span + 1].max()
    return out


# --------------------------------------------------------------------------------------------
# FlashAttention
# --------------------------------------------------------------------------------------------


@dataclass
class FlashStats:
    tiles: list[tuple[int, int, int, int, bool]] = field(default_factory=list)
    block_q: int = 32
    block_k: int = 32
    sram_bytes: int = 0
    standard_hbm_bytes: int = 0
    flash_hbm_bytes: int = 0
    skipped_tiles: int = 0
    computed_tiles: int = 0

    @property
    def reduction(self) -> float:
        return self.standard_hbm_bytes / max(self.flash_hbm_bytes, 1)


def _key_blocks(q_start, q_stop, n_keys, block, causal, window, sinks):
    """Candidate key blocks for a half-open range of absolute query positions.

    The union is a sink prefix plus a contiguous local band. Align to blocks
    and remove overlap so a key is never processed twice.
    """
    end = max(0, min(n_keys, q_stop)) if causal else n_keys
    if window is None:
        return range(0, end, block)
    radius = int(window) - 1
    prefix = min(end, int(sinks))
    start = max(0, q_start - radius)
    stop = min(end, q_stop + radius)
    first_local = max((prefix + block - 1) // block, start // block) * block
    return chain(range(0, prefix, block), range(first_local, stop, block))


def flash_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask: np.ndarray | None = None,
    block_q: int = 32,
    block_k: int = 32,
    temperature: float = 1.0,
    dtype_bytes: int = 2,
    *,
    return_weights: bool = True,
    record_tiles: bool = True,
    causal: bool = False,
    window: int | None = None,
    sinks: int = 0,
) -> tuple[np.ndarray, np.ndarray | None, FlashStats]:
    """Tiled online softmax for one query/key/value head.

    q: (Nq, d), k: (Nk, d), v: (Nk, dv). A boolean True allows a key.
    Return (output, weights or None, stats). Disable both optional
    diagnostics to avoid storing a score matrix and the tile trace.
    Specify causal, window and sinks to generate a mask per tile without
    allocating build_mask(Nq, Nk). An explicit mask further restricts keys.
    HBM and SRAM counters model the kernel, excluding diagnostics.
    """
    _validate_pattern(causal, window, sinks)
    block_q = _positive_int(block_q, "block_q")
    block_k = _positive_int(block_k, "block_k")
    dtype_bytes = _positive_int(dtype_bytes, "dtype_bytes")
    q, k, v, mask = _inputs(q, k, v, mask, temperature, single_head=True)
    n, d = q.shape
    nk, dv = v.shape
    scale = 1.0 / (np.sqrt(d) * temperature)
    out = np.zeros((n, dv))
    weights = np.full((n, nk), -np.inf) if return_weights else None
    stats = FlashStats(block_q=block_q, block_k=block_k)
    streamed_keys = 0
    pattern = causal or window is not None
    all_blocks = range(0, nk, block_k)
    for i0 in range(0, n, block_q):
        i1 = min(n, i0 + block_q)
        qi = q[i0:i1]
        m = np.full(i1 - i0, -np.inf)
        ell = np.zeros(i1 - i0)
        acc = np.zeros((i1 - i0, dv))
        q_start, q_stop = i0 + nk - n, i1 + nk - n
        if pattern:
            positions = np.arange(q_start, q_stop)[:, None]
        if pattern and not record_tiles:
            blocks = _key_blocks(q_start, q_stop, nk, block_k, causal, window, sinks)
        else:
            blocks = all_blocks
        visited = 0
        for j0 in blocks:
            visited += 1
            j1 = min(nk, j0 + block_k)
            allowed = None if mask is None else mask[i0:i1, j0:j1]
            if pattern:
                local = _allowed(positions, np.arange(j0, j1)[None, :], causal, window, sinks)
                allowed = local if allowed is None else local & allowed
            skip = allowed is not None and not bool(allowed.any())
            if record_tiles:
                stats.tiles.append((i0, i1, j0, j1, skip))
            if skip:
                stats.skipped_tiles += 1
                continue

            stats.computed_tiles += 1
            streamed_keys += j1 - j0
            scores = qi @ k[j0:j1].T * scale
            if allowed is not None:
                scores[~allowed] = -np.inf
            if weights is not None:
                weights[i0:i1, j0:j1] = scores

            # Some rows may see their first valid key several tiles later.
            # Keep m=-inf for such rows, but never subtract (-inf) from itself.
            m_new = np.maximum(m, scores.max(axis=1))
            shift = np.where(np.isneginf(m_new), 0.0, m_new)
            p = np.exp(scores - shift[:, None])
            alpha = np.exp(m - shift)
            ell = alpha * ell + p.sum(axis=1)
            acc = alpha[:, None] * acc + p @ v[j0:j1]
            m = m_new

        stats.skipped_tiles += len(all_blocks) - visited
        denom = np.where(ell > 0, ell, 1.0)[:, None]
        out[i0:i1] = acc / denom
        if weights is not None:
            # Normalize once, without repeatedly rescaling previous tiles.
            rows = weights[i0:i1]
            rows -= np.where(np.isneginf(m), 0.0, m)[:, None]
            np.exp(rows, out=rows)
            rows /= denom

    # One read of Q, one write of O, and only the K/V rows actually
    # streamed for each query block (including short edge tiles).
    stats.sram_bytes = (block_q * d + block_k * (d + dv) + block_q * block_k) * dtype_bytes
    stats.standard_hbm_bytes = ((n + nk) * (d + dv) + 4 * n * nk) * dtype_bytes
    stats.flash_hbm_bytes = (n + streamed_keys) * (d + dv) * dtype_bytes
    return out, weights, stats


def hbm_traffic_curve(
    lengths: np.ndarray, d: int, sram_elems: int = 100_000, dtype_bytes: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Standard vs FlashAttention HBM I/O (bytes). Flash re-reads K,V once per Q block of M/(4d) rows."""
    lengths = np.asarray(lengths, dtype=np.float64)
    std = (4 * lengths * d + 4 * lengths**2) * dtype_bytes
    bq = max(1, sram_elems // (4 * d))
    flash = (2 * lengths * d + 2 * np.ceil(lengths / bq) * lengths * d) * dtype_bytes
    return std, flash


# --------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------


def attention_entropy(w: np.ndarray) -> np.ndarray:
    """Shannon entropy (nats) per query row. w: (..., Nq, Nk)."""
    p = np.clip(np.asarray(w, dtype=np.float64), 1e-300, 1.0)
    return -np.sum(w * np.log(p), axis=-1)


def effective_span(w: np.ndarray, mass: float = 0.9) -> float:
    """Mean key count covering a fraction of each row's represented mass."""
    if not 0 < mass <= 1:
        raise ValueError("mass must lie in (0, 1]")
    w = np.asarray(w)
    if w.ndim == 0 or w.size == 0 or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("weights must be nonempty, finite and nonnegative")
    if mass == 1:
        return float(np.mean(np.count_nonzero(w, axis=-1)))
    # fp16 cumulative sums can stop growing even for a uniform row of 4096
    # tokens. Use float64 and compare with the row total after quantization.
    s = np.sort(w, axis=-1)[..., ::-1]
    c = np.cumsum(s, axis=-1, dtype=np.float64)
    total = c[..., -1:]
    threshold = total * max(0.0, mass - 1e-12)
    counts = np.argmax(c >= threshold, axis=-1) + 1
    return float(np.mean(np.where(total[..., 0] == 0, 0, counts)))


def kv_cache_bytes(
    seq_len: float,
    n_layers: int,
    n_kv_heads: int,
    d_head: int,
    batch: int = 1,
    dtype_bytes: int = 2,
) -> float:
    """KV-cache footprint: 2 (K and V) * B * L * N * Hkv * d * bytes."""
    return 2.0 * batch * n_layers * seq_len * n_kv_heads * d_head * dtype_bytes
