"""Transformer attention core: scaled dot-product attention, GQA, RoPE, KV-cache and FlashAttention."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NEG = -1.0e30


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def build_mask(
    n_q: int,
    n_k: int,
    causal: bool = False,
    window: int | None = None,
    sinks: int = 0,
) -> np.ndarray | None:
    """Boolean mask, True = attention allowed. Queries are aligned to the end of the key axis."""
    if not causal and not window and sinks <= 0:
        return None
    qi = np.arange(n_q)[:, None] + (n_k - n_q)
    ki = np.arange(n_k)[None, :]
    allowed = np.ones((n_q, n_k), dtype=bool)
    if causal:
        allowed &= ki <= qi
    if window:
        allowed &= (qi - ki) < window
    if sinks > 0:
        allowed |= (ki < sinks) & ((ki <= qi) | (not causal))
    return allowed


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

    q: (..., Nq, d), k/v: (..., Nk, d). Returns (output, attention weights).
    """
    d = q.shape[-1]
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) / (np.sqrt(d) * max(temperature, 1e-6))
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

    @property
    def reduction(self) -> float:
        return self.standard_hbm_bytes / max(self.flash_hbm_bytes, 1)


def flash_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask: np.ndarray | None = None,
    block_q: int = 32,
    block_k: int = 32,
    temperature: float = 1.0,
    dtype_bytes: int = 2,
) -> tuple[np.ndarray, np.ndarray, FlashStats]:
    """Block-tiled FlashAttention with online softmax (Dao et al., 2022).

    q/k/v: (N, d). Returns (output, reconstructed attention weights, stats).
    Fully masked tiles (e.g. above the causal diagonal) are skipped, as in causal FlashAttention.
    """
    n, d = q.shape
    nk = k.shape[0]
    scale = 1.0 / (np.sqrt(d) * max(temperature, 1e-6))
    out = np.zeros((n, d))
    weights = np.zeros((n, nk))
    stats = FlashStats(block_q=block_q, block_k=block_k)
    for i0 in range(0, n, block_q):
        i1 = min(n, i0 + block_q)
        qi = q[i0:i1]
        m = np.full(i1 - i0, -np.inf)
        ell = np.zeros(i1 - i0)
        acc = np.zeros((i1 - i0, d))
        blocks: list[list] = []
        for j0 in range(0, nk, block_k):
            j1 = min(nk, j0 + block_k)
            s = qi @ k[j0:j1].T * scale
            if mask is not None:
                mb = mask[i0:i1, j0:j1]
                if not mb.any():
                    stats.tiles.append((i0, i1, j0, j1, True))
                    stats.skipped_tiles += 1
                    continue
                s = np.where(mb, s, -np.inf)
            stats.tiles.append((i0, i1, j0, j1, False))
            m_new = np.maximum(m, s.max(axis=1))
            p = np.exp(s - m_new[:, None])
            alpha = np.where(np.isneginf(m), 0.0, np.exp(np.minimum(m - m_new, 0.0)))
            ell = alpha * ell + p.sum(axis=1)
            acc = alpha[:, None] * acc + p @ v[j0:j1]
            for b in blocks:
                b[2] = b[2] * alpha[:, None]
            blocks.append([j0, j1, p])
            m = m_new
        out[i0:i1] = acc / ell[:, None]
        for b0, b1, pb in blocks:
            weights[i0:i1, b0:b1] = pb / ell[:, None]
    stats.sram_bytes = int((block_q * d + 2 * block_k * d + block_q * block_k) * dtype_bytes)
    stats.standard_hbm_bytes = int((4 * n * d + 4 * n * nk) * dtype_bytes)
    n_kt = int(np.ceil(nk / block_k))
    computed = len(stats.tiles) - stats.skipped_tiles
    kv_passes = computed / max(n_kt, 1)  # number of times K,V are streamed from HBM
    stats.flash_hbm_bytes = int((2 * n * d + 2 * kv_passes * nk * d) * dtype_bytes)
    return out, weights, stats


def hbm_traffic_curve(
    lengths: np.ndarray, d: int, sram_elems: int = 100_000, dtype_bytes: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Standard vs FlashAttention HBM I/O (bytes). Flash re-reads K,V once per Q block of M/(4d) rows."""
    lengths = np.asarray(lengths, dtype=np.float64)
    std = (4 * lengths * d + 4 * lengths**2) * dtype_bytes
    bq = max(16.0, sram_elems / (4.0 * d))
    flash = (2 * lengths * d + 2 * np.ceil(lengths / bq) * lengths * d) * dtype_bytes
    return std, flash


# --------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------


def attention_entropy(w: np.ndarray) -> np.ndarray:
    """Shannon entropy (nats) per query row. w: (..., Nq, Nk)."""
    p = np.clip(w, 1e-300, 1.0)
    return -np.sum(w * np.log(p), axis=-1)


def effective_span(w: np.ndarray, mass: float = 0.9) -> float:
    """Mean number of keys needed to cover the given mass of each query's attention."""
    s = np.sort(w, axis=-1)[..., ::-1]
    c = np.cumsum(s, axis=-1)
    counts = np.argmax(c >= mass - 1e-12, axis=-1) + 1
    return float(np.mean(counts))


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
