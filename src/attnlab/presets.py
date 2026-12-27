"""Declarative table of the six iconic Transformer research presets and their synthetic inputs."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from attnlab.attention import (
    apply_rope,
    attention_entropy,
    build_mask,
    effective_span,
    flash_attention,
    hbm_traffic_curve,
    kv_cache_bytes,
    multi_head_attention,
    ntk_base,
    rope_decay_envelope,
    rope_inv_freq,
    rope_kernel,
    scaled_dot_product_attention,
    yarn_inv_freq,
)


@dataclass(frozen=True)
class Preset:
    preset_id: str
    title: str
    subtitle: str
    kind: str  # heads | rope | flash | gqa | window | vit
    seq_len: int
    n_heads: int
    n_kv_heads: int
    d_head: int
    n_layers: int = 32
    temperature: float = 1.0
    window: int = 0
    sinks: int = 0
    seed: int = 7
    extra: dict = field(default_factory=dict)


PRESETS: dict[str, Preset] = {
    p.preset_id: p
    for p in [
        Preset(
            "causal-gpt-heads",
            "Causal GPT Heads",
            "Induction, previous-token and attention-sink heads in a causal decoder",
            "heads",
            seq_len=64,
            n_heads=4,
            n_kv_heads=4,
            d_head=32,
            n_layers=12,
        ),
        Preset(
            "rope-long-context",
            "RoPE Long-Context Decay",
            "Relative-distance rotation decay from 4K to 128K with NTK / YaRN scaling",
            "rope",
            seq_len=128,
            n_heads=32,
            n_kv_heads=8,
            d_head=64,
            extra={"train_ctx": 4096, "target_ctx": 131072, "base": 10000.0},
        ),
        Preset(
            "flash-tiling-sram",
            "FlashAttention SRAM Tiling",
            "Compare tiled online softmax with dense attention and estimate HBM traffic",
            "flash",
            seq_len=2048,
            n_heads=16,
            n_kv_heads=16,
            d_head=64,
            extra={"block": 256},
        ),
        Preset(
            "gqa-kv-compression",
            "GQA KV-Cache Compression",
            "KV-cache scaling with separate, grouped and shared key/value heads",
            "gqa",
            seq_len=96,
            n_heads=32,
            n_kv_heads=4,
            d_head=128,
            n_layers=32,
        ),
        Preset(
            "sliding-window-sink",
            "Sliding Window + Attention Sink",
            "Compare allowed pairs for full causal and windowed attention with sinks",
            "window",
            seq_len=128,
            n_heads=8,
            n_kv_heads=8,
            d_head=64,
            window=16,
            sinks=4,
        ),
        Preset(
            "bidirectional-vit-patch",
            "Vision Transformer Patches",
            "2D bidirectional patch attention with global semantic clustering",
            "vit",
            seq_len=196,
            n_heads=6,
            n_kv_heads=6,
            d_head=48,
            n_layers=12,
            extra={"grid": 14},
        ),
    ]
}
PRESET_ORDER: tuple[str, ...] = tuple(PRESETS)


def get_preset(preset_id: str) -> Preset:
    if preset_id not in PRESETS:
        raise KeyError(f"unknown preset {preset_id!r}; choose from {', '.join(PRESET_ORDER)}")
    return PRESETS[preset_id]


def list_presets() -> list[Preset]:
    return [PRESETS[k] for k in PRESET_ORDER]


# --------------------------------------------------------------------------------------------
# Synthetic inputs
# --------------------------------------------------------------------------------------------


def _unit_codes(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    c = rng.standard_normal((n, d))
    return c / np.linalg.norm(c, axis=1, keepdims=True)


def gpt_heads(p: Preset, seq_len: int, n_heads: int, temperature: float):
    """Construct Q/K/V whose heads realise previous-token, induction, sink and local patterns."""
    rng = np.random.default_rng(p.seed)
    n, d = seq_len, p.d_head
    vocab = max(6, n // 5)
    motif_len = max(8, n // 3)
    motif = rng.integers(0, vocab, size=motif_len)
    tokens = np.concatenate([motif, motif, rng.integers(0, vocab, size=n)])[:n]
    # force the classic "A B ... A -> B" induction pattern to be visible
    tok_codes = _unit_codes(rng, vocab, d)
    pos_codes = _unit_codes(rng, n + 1, d)
    gain = 9.0
    qs, ks = [], []
    head_names = []
    for h in range(n_heads):
        kind = ["previous-token", "induction", "attention-sink", "local"][h % 4]
        head_names.append(kind if h < 4 else f"{kind}-{h // 4 + 1}")
        noise_q = 0.25 * rng.standard_normal((n, d))
        noise_k = 0.25 * rng.standard_normal((n, d))
        if kind == "previous-token":
            q = pos_codes[np.maximum(np.arange(n) - 1, 0)] * gain
            k = pos_codes[np.arange(n)] * gain
        elif kind == "induction":
            prev = np.concatenate([[vocab - 1], tokens[:-1]])
            q = tok_codes[tokens] * gain
            k = tok_codes[prev] * gain
        elif kind == "attention-sink":
            q = np.tile(pos_codes[n], (n, 1)) * gain * 0.55
            k = 0.6 * rng.standard_normal((n, d))
            k[0] = pos_codes[n] * gain * 1.1
            k[1] = pos_codes[n] * gain * 0.5
        else:
            # smooth band: nearby positions share correlated codes
            smooth = np.copy(pos_codes)
            for j in range(1, n + 1):
                lo, hi = max(0, j - 2), min(n + 1, j + 3)
                smooth[j] = pos_codes[lo:hi].mean(axis=0)
            smooth /= np.linalg.norm(smooth, axis=1, keepdims=True)
            q = smooth[np.arange(n)] * gain * 0.55
            k = smooth[np.arange(n)] * gain * 0.55
        qs.append(q + noise_q)
        ks.append(k + noise_k)
    q = np.stack(qs)
    k = np.stack(ks)
    v = rng.standard_normal((n_heads, n, d))
    mask = build_mask(n, n, causal=True)
    _, w = multi_head_attention(q, k, v, mask=mask, temperature=temperature)
    return w, tokens, head_names


def vit_scene(grid: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic image (grid*8 px) with sky, sun, hills and a foreground object; returns image + patch labels."""
    rng = np.random.default_rng(seed)
    px = grid * 8
    yy, xx = np.mgrid[0:px, 0:px] / px
    img = np.zeros((px, px, 3))
    sky = np.array([0.25, 0.45, 0.85])
    hill = np.array([0.20, 0.55, 0.30])
    sun = np.array([1.0, 0.85, 0.35])
    obj = np.array([0.90, 0.25, 0.30])
    img[:] = sky * (1.0 - 0.35 * yy[..., None])
    labels_px = np.zeros((px, px), dtype=int)
    hills = yy > 0.62 + 0.06 * np.sin(xx * 9.0)
    img[hills] = hill
    labels_px[hills] = 1
    sunm = (xx - 0.78) ** 2 + (yy - 0.22) ** 2 < 0.09**2
    img[sunm] = sun
    labels_px[sunm] = 2
    objm = ((xx - 0.34) / 0.13) ** 2 + ((yy - 0.66) / 0.2) ** 2 < 1.0
    img[objm] = obj
    labels_px[objm] = 3
    img += 0.02 * rng.standard_normal(img.shape)
    img = np.clip(img, 0, 1)
    labels = np.zeros((grid, grid), dtype=int)
    for r in range(grid):
        for c in range(grid):
            block = labels_px[r * 8 : (r + 1) * 8, c * 8 : (c + 1) * 8]
            labels[r, c] = np.bincount(block.ravel(), minlength=4).argmax()
    return img, labels


def vit_attention(p: Preset, grid: int, n_heads: int, temperature: float):
    rng = np.random.default_rng(p.seed)
    img, labels = vit_scene(grid, p.seed)
    n, d = grid * grid, p.d_head
    lab = labels.ravel()
    sem = _unit_codes(rng, 4, d)
    rr, cc = np.mgrid[0:grid, 0:grid]
    pos = np.stack([rr.ravel(), cc.ravel()], axis=1) / grid
    x = np.zeros((n, d))
    x[:, :4] = pos @ rng.standard_normal((2, 4)) * 1.5
    x[:, 4:] = sem[lab][:, 4:] * 2.2 + 0.35 * rng.standard_normal((n, d - 4))
    heads = []
    kinds = []
    for h in range(n_heads):
        wq = np.eye(d) + 0.15 * rng.standard_normal((d, d))
        wk = np.eye(d) + 0.15 * rng.standard_normal((d, d))
        if h % 3 == 1:  # spatial locality head: emphasise position channels
            wq = wq.copy()
            wk = wk.copy()
            wq[4:] *= 0.15
            wk[4:] *= 0.15
            wq[:4] *= 6.0
            wk[:4] *= 6.0
        q = x @ wq * 2.4
        k = x @ wk * 2.4
        v = x
        _, w = scaled_dot_product_attention(q, k, v, temperature=temperature)
        heads.append(w)
        kinds.append("spatial-local" if h % 3 == 1 else "semantic-global")
    return img, labels, np.stack(heads), kinds


# --------------------------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------------------------


@dataclass
class Analysis:
    preset: Preset
    seq_len: int
    n_heads: int
    temperature: float
    window: int
    data: dict
    metrics: dict

    def telemetry(self) -> dict:
        out = {
            "preset": self.preset.preset_id,
            "title": self.preset.title,
            "seq_len": self.seq_len,
            "heads": self.n_heads,
            "kv_heads": self.preset.n_kv_heads,
            "d_head": self.preset.d_head,
            "temperature": self.temperature,
        }
        out.update(self.metrics)
        return out


def _fmt_bytes_mb(b: float) -> float:
    return b / 1024**2


def _group_size(heads: int, limit: int) -> int:
    """Largest equal-size grouping without padding up to the preset target."""
    return next(k for k in range(min(heads, limit), 0, -1) if heads % k == 0)


def analyze(
    preset_id: str,
    seq_len: int | None = None,
    heads: int | None = None,
    temperature: float | None = None,
    window: int | None = None,
) -> Analysis:
    p = get_preset(preset_id)
    n = p.seq_len if seq_len is None else int(seq_len)
    h = p.n_heads if heads is None else int(heads)
    t = float(temperature if temperature is not None else p.temperature)
    win = (p.window or 16) if window is None else int(window)
    if n < 1 or h < 1 or win < 1:
        raise ValueError("sequence length, heads and window must be positive")
    if not np.isfinite(t) or t <= 0:
        raise ValueError("temperature must be finite and positive")
    data: dict = {}
    m: dict = {}

    if p.kind == "heads":
        n = max(16, min(n, 160))
        w, tokens, names = gpt_heads(p, n, h, t)
        ent = attention_entropy(w).mean(axis=1)
        data.update(weights=w, tokens=tokens, head_names=names, head_entropy=ent)
        m.update(
            attention_entropy_nats=round(float(ent.mean()), 4),
            effective_context_span=round(effective_span(w), 2),
            induction_score=round(_induction_score(w, tokens, names), 4),
            sink_mass_first_token=round(float(w[:, 1:, 0].mean()), 4),
        )
        kv_heads = h
    elif p.kind == "rope":
        d = p.d_head
        base = p.extra["base"]
        train = p.extra["train_ctx"]
        target = p.extra["target_ctx"]
        scale = target / train
        dist = np.union1d(np.geomspace(1, target, 420).astype(int), [train, target])
        variants = {
            "RoPE base 10k (trained 4K)": rope_inv_freq(d, base),
            f"NTK-aware (base {ntk_base(base, scale, d):.0f})": rope_inv_freq(d, ntk_base(base, scale, d)),
            f"YaRN x{scale:.0f}": yarn_inv_freq(d, base, scale, orig_ctx=train),
        }
        curves = {k: rope_kernel(d, dist, f) for k, f in variants.items()}
        envs = {k: rope_decay_envelope(c, span=6) for k, c in curves.items()}
        # 2D rotation visual: angle of the fastest and a mid-frequency pair
        freqs = rope_inv_freq(d, base)
        pos = np.arange(0, min(n, 128))
        vec = np.zeros((len(pos), d))
        vec[:, 0] = 1.0
        vec[:, 1] = 0.0
        mid = 8
        vec[:, 2 * mid] = 1.0
        rot = apply_rope(vec, pos, freqs)
        data.update(distances=dist, curves=curves, envelopes=envs, rotated=rot, mid=mid, train=train, target=target)
        at = {c: int(np.searchsorted(dist, c)) for c in (train, target)}
        m.update(
            rope_base=base,
            scale_factor=scale,
            kernel_at_4k_base=round(float(curves["RoPE base 10k (trained 4K)"][at[train]]), 4),
            kernel_at_128k_yarn=round(float(list(curves.values())[2][at[target]]), 4),
            # No attention distribution is sampled in the RoPE preset.
            uniform_entropy_bound_nats=round(float(np.log(n)), 4),
            attention_entropy_nats=None,
            effective_context_span=None,
        )
        kv_heads = h // _group_size(h, p.n_heads // p.n_kv_heads)
    elif p.kind == "flash":
        n = max(64, min(n, 2048))
        rng = np.random.default_rng(p.seed)
        d = p.d_head
        q = rng.standard_normal((n, d))
        k = rng.standard_normal((n, d))
        v = rng.standard_normal((n, d))
        mask = build_mask(n, n, causal=True)
        block = int(p.extra["block"])
        o_std, w_std = scaled_dot_product_attention(q, k, v, mask=mask, temperature=t)
        o_fl, w_fl, st = flash_attention(q, k, v, mask=mask, block_q=block, block_k=block, temperature=t)
        err = float(max(np.max(np.abs(o_std - o_fl)), np.max(np.abs(w_std - w_fl))))
        lengths = np.union1d(np.geomspace(256, 131072, 60).astype(int), [8192])
        std_io, fl_io = hbm_traffic_curve(lengths, d)
        data.update(weights=w_std, flash_weights=w_fl, stats=st, lengths=lengths, std_io=std_io, flash_io=fl_io, err_map=np.abs(w_std - w_fl))
        i8k = int(np.searchsorted(lengths, 8192))
        m.update(
            flash_max_abs_error=float(f"{err:.3e}"),
            flash_tiles_computed=st.computed_tiles,
            flash_tiles_skipped_causal=st.skipped_tiles,
            sram_tile_kib=round(st.sram_bytes / 1024, 2),
            standard_hbm_mib=round(st.standard_hbm_bytes / 1024**2, 3),
            flash_hbm_mib=round(st.flash_hbm_bytes / 1024**2, 3),
            hbm_io_reduction_ratio=round(st.reduction, 2),
            hbm_io_reduction_at_8k=round(float(std_io[i8k] / fl_io[i8k]), 2),
            attention_entropy_nats=round(float(attention_entropy(w_std).mean()), 4),
            effective_context_span=round(effective_span(w_std), 2),
        )
        kv_heads = h
    elif p.kind == "gqa":
        n = max(16, min(n, 192))
        rng = np.random.default_rng(p.seed)
        hq = h
        group = _group_size(hq, 8)
        kv_heads = hq // group
        d = p.d_head
        mha = f"MHA ({hq} KV heads)"
        gqa = f"GQA {group}:1 ({kv_heads} KV heads)"
        mqa = "MQA (1 KV head)"
        kv_groups = {mha: hq, gqa: kv_heads, mqa: 1}
        q = rng.standard_normal((hq, n, d))
        maps = {}
        for name, hkv in kv_groups.items():
            k = rng.standard_normal((hkv, n, d))
            v = rng.standard_normal((hkv, n, d))
            _, w = multi_head_attention(q, k, v, mask=build_mask(n, n, causal=True), temperature=t)
            maps[name] = w
        lengths = np.unique(np.geomspace(512, 131072, 80).astype(int))
        mem = {
            name: kv_cache_bytes(lengths, p.n_layers, hkv, d) / 1024**3 for name, hkv in kv_groups.items()
        }
        data.update(maps=maps, kv_groups=kv_groups, lengths=lengths, mem_gib=mem, q_heads=hq)
        at128 = -1
        m.update(
            kv_cache_gib_mha_128k=round(float(mem[mha][at128]), 2),
            kv_cache_gib_gqa_128k=round(float(mem[gqa][at128]), 2),
            kv_cache_gib_mqa_128k=round(float(mem[mqa][at128]), 2),
            gqa_compression_vs_mha=group,
            attention_entropy_nats=round(float(attention_entropy(maps[gqa]).mean()), 4),
            effective_context_span=round(effective_span(maps[gqa]), 2),
        )
    elif p.kind == "window":
        n = max(32, min(n, 256))
        win = min(win, n)
        rng = np.random.default_rng(p.seed)
        d = p.d_head
        sinks = p.sinks
        q = rng.standard_normal((h, n, d)) * 1.3
        k = rng.standard_normal((h, n, d)) * 1.3
        k[:, :sinks] += 2.4 * q[:, :sinks].mean(axis=1, keepdims=True) / max(
            np.linalg.norm(q[:, :sinks].mean(axis=1)), 1e-9
        ) * np.sqrt(d)
        v = rng.standard_normal((h, n, d))
        _, w_full = multi_head_attention(q, k, v, mask=build_mask(n, n, causal=True), temperature=t)
        mask = build_mask(n, n, causal=True, window=win, sinks=sinks)
        _, w = multi_head_attention(q, k, v, mask=mask, temperature=t)
        lengths = np.unique(np.geomspace(512, 1_048_576, 60).astype(int))
        data.update(weights=w, full=w_full, mask=mask, sinks=sinks, lengths=lengths)
        allowed = float(mask.mean())
        m.update(
            window=win,
            sink_tokens=sinks,
            attention_density=round(allowed, 4),
            allowed_pairs=int(mask.sum()),
            causal_pairs=n * (n + 1) // 2,
            compute_saving_vs_full=round((n * (n + 1) // 2) / int(mask.sum()), 2),
            sink_mass=round(float(w[:, n // 2 :, :sinks].sum(axis=-1).mean()), 4),
            streaming_cache_tokens=min(n, win + sinks),
            streaming_cache_bytes=int(kv_cache_bytes(min(n, win + sinks), p.n_layers, h, d)),
            attention_entropy_nats=round(float(attention_entropy(w).mean()), 4),
            effective_context_span=round(effective_span(w), 2),
        )
        kv_heads = h
    else:  # vit
        grid = int(round(np.sqrt(n)))
        grid = max(6, min(grid, 20))
        n = grid * grid
        img, labels, w, kinds = vit_attention(p, grid, h, t)
        data.update(image=img, labels=labels, weights=w, grid=grid, head_kinds=kinds)
        # semantic clustering: fraction of attention mass on patches of the same class
        lab = labels.ravel()
        same = lab[:, None] == lab[None, :]
        sem_heads = [i for i, kd in enumerate(kinds) if kd == "semantic-global"]
        cluster = float(np.mean([np.where(same, w[i], 0.0).sum(axis=1).mean() for i in sem_heads]))
        baseline = float(same.mean())
        m.update(
            grid=f"{grid}x{grid}",
            patches=n,
            same_class_attention_mass=round(cluster, 4),
            same_class_baseline=round(baseline, 4),
            clustering_lift=round(cluster / max(baseline, 1e-9), 2),
            attention_entropy_nats=round(float(attention_entropy(w).mean()), 4),
            effective_context_span=round(effective_span(w), 2),
        )
        kv_heads = h

    kv = kv_cache_bytes(n, p.n_layers, kv_heads, p.d_head)
    m["kv_cache_bytes"] = int(kv)
    # Preserve the original keys for readers of v1 telemetry (binary MiB).
    m["kv_cache_unit"] = "MiB"
    m["kv_cache_mb"] = round(_fmt_bytes_mb(kv), 4)
    m["kv_cache_mb_at_128k"] = round(_fmt_bytes_mb(kv_cache_bytes(131072, p.n_layers, kv_heads, p.d_head)), 1)
    if "flash_max_abs_error" not in m:
        m["flash_max_abs_error"] = None
    actual = replace(p, n_heads=h, n_kv_heads=kv_heads, seq_len=n, temperature=t)
    return Analysis(actual, n, h, t, win, data, m)


def _induction_score(w: np.ndarray, tokens: np.ndarray, names: list[str]) -> float:
    """Mean attention that induction heads place on the token following an earlier occurrence."""
    n = len(tokens)
    idx = [i for i, nm in enumerate(names) if nm.startswith("induction")]
    if not idx:
        return 0.0
    scores = []
    for i in range(2, n):
        targets = [j + 1 for j in range(i - 1) if tokens[j] == tokens[i] and j + 1 < i]
        if targets:
            scores.append(float(w[idx][:, i, targets].sum(axis=-1).mean()))
    return float(np.mean(scores)) if scores else 0.0
