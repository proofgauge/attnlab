"""Dark ML-research renderer: glowing attention maps, tiling diagrams, RoPE curves and telemetry."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from attnlab._delivery import staged
from attnlab.presets import PRESET_ORDER, Analysis, analyze, get_preset

BG = (5, 6, 11)
PANEL = (10, 12, 20)
BORDER = (38, 44, 64)
TEXT = (228, 236, 250)
MUTED = (128, 140, 166)
CYAN = (60, 230, 255)
AMBER = (255, 170, 70)
MAGENTA = (255, 90, 190)
LIME = (140, 255, 120)
VIOLET = (160, 120, 255)
MASKED = (9, 10, 17)

_FONT_DIRS = [Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts/truetype/liberation")]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = ["DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"] if bold else ["DejaVuSans.ttf", "LiberationSans-Regular.ttf"]
    for d in _FONT_DIRS:
        for n in names:
            p = d / n
            if p.exists():
                return ImageFont.truetype(str(p), size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


_STOPS = np.array(
    [
        [6, 7, 16],
        [22, 16, 64],
        [62, 22, 120],
        [140, 32, 140],
        [222, 70, 110],
        [255, 150, 70],
        [255, 236, 170],
    ],
    dtype=np.float64,
)


def colormap(x: np.ndarray) -> np.ndarray:
    """Inferno-like dark colormap. x in [0, 1] -> uint8 RGB."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    pos = x * (len(_STOPS) - 1)
    i = np.minimum(pos.astype(int), len(_STOPS) - 2)
    f = (pos - i)[..., None]
    rgb = _STOPS[i] * (1 - f) + _STOPS[i + 1] * f
    return rgb.astype(np.uint8)


def heat(w: np.ndarray, gamma: float = 0.45, mask: np.ndarray | None = None, glow: float = 0.0) -> Image.Image:
    """Scale visible values only. Keep masked cells dark even beside bright keys."""
    values = np.clip(w, 0, None)
    hidden = None if mask is None else np.logical_not(mask)
    if hidden is not None:
        values[hidden] = 0
    peak = values.max()
    values = (values / (peak if peak > 0 else 1.0)) ** gamma
    rgb = colormap(values)
    if hidden is not None:
        rgb[hidden] = MASKED
    img = Image.fromarray(rgb, "RGB")
    if glow > 0:
        g = img.filter(ImageFilter.GaussianBlur(glow))
        img = Image.blend(img, ImageChops.add(img, g), 0.55)
        if hidden is not None:
            img.paste(MASKED, (0, 0, *img.size), Image.fromarray(hidden))
    return img


def paste_fit(canvas: Image.Image, img: Image.Image, box: tuple[int, int, int, int], resample=Image.Resampling.NEAREST) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    s = min(bw / img.width, bh / img.height)
    nw, nh = max(1, int(img.width * s)), max(1, int(img.height * s))
    img = img.resize((nw, nh), resample)
    px, py = x0 + (bw - nw) // 2, y0 + (bh - nh) // 2
    canvas.paste(img, (px, py))
    ImageDraw.Draw(canvas).rectangle([px - 1, py - 1, px + nw, py + nh], outline=BORDER)
    return px, py, px + nw, py + nh


def text(d: ImageDraw.ImageDraw, xy, s, size=12, fill=TEXT, bold=False, anchor="la"):
    d.text(xy, s, font=font(size, bold), fill=fill, anchor=anchor)


def fmt_err(e) -> str:
    return "n/a" if e is None else f"{e:.1e}"


# --------------------------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------------------------


def _tick(v: float) -> str:
    av = abs(v)
    if av >= 1e6 or (0 < av < 1e-3):
        e = int(math.floor(math.log10(av)))
        m = v / 10**e
        return f"{m:.0f}e{e}" if abs(m - round(m)) < 0.05 else f"{m:.1f}e{e}"
    if av >= 100:
        return f"{v:.0f}"
    return f"{v:.3g}"


def chart(
    size: tuple[int, int],
    series: list[tuple[str, np.ndarray, np.ndarray, tuple[int, int, int]]],
    xlabel: str,
    ylabel: str,
    logx: bool = False,
    logy: bool = False,
    vlines: list[tuple[float, str]] | None = None,
    title: str | None = None,
    ylim: tuple[float, float] | None = None,
    index_ticks: bool = False,
) -> Image.Image:
    w, h = size
    img = Image.new("RGB", size, PANEL)
    d = ImageDraw.Draw(img)
    left, right, top, bot = 66, 20, 26 if title else 12, 34
    side_legend = title is None and w >= 650
    if side_legend:
        right = 190
    if h < top + bot + 24:
        top, bot = min(top, 6), min(bot, 14)
        title = None
    if h < 44:
        top, bot = 2, 4
    if w < 140:
        left = 8
    pw, ph = max(1, w - left - right), max(1, h - top - bot)
    xs = np.concatenate([s[1] for s in series])
    ys = np.concatenate([s[2] for s in series])
    tx = (lambda v: np.log10(np.maximum(v, 1e-12))) if logx else (lambda v: v)
    ty = (lambda v: np.log10(np.maximum(v, 1e-12))) if logy else (lambda v: v)
    x0, x1 = float(tx(xs.min())), float(tx(xs.max()))
    if ylim:
        y0, y1 = float(ty(ylim[0])), float(ty(ylim[1]))
    else:
        y0, y1 = float(ty(ys.min())), float(ty(ys.max()))
        pad = 0.08 * (y1 - y0 + 1e-9)
        y0, y1 = y0 - pad, y1 + pad
    if x1 <= x0:
        x1 = x0 + 1
    if y1 <= y0:
        y1 = y0 + 1

    def X(v):
        return left + (tx(np.asarray(v, dtype=float)) - x0) / (x1 - x0) * pw

    def Y(v):
        return top + ph - (ty(np.asarray(v, dtype=float)) - y0) / (y1 - y0) * ph

    # grid
    if title:
        title = f"{title}  [{ylabel}]"
        text(d, (left, 6), title, 12, TEXT, bold=True)
    for k in range(5):
        gy = top + ph * k / 4
        d.line([left, gy, left + pw, gy], fill=(24, 28, 42))
        val = y1 - (y1 - y0) * k / 4
        lab = _tick(10**val) if logy else _tick(val)
        text(d, (left - 6, gy), lab, 10, MUTED, anchor="rm")
    for k in range(5):
        gx = left + pw * k / 4
        val = x0 + (x1 - x0) * k / 4
        raw = 10**val if logx else val
        if index_ticks:
            raw = round(raw)
            gx = float(X(raw))
        d.line([gx, top, gx, top + ph], fill=(24, 28, 42))
        lab = f"{raw / 1024:.0f}K" if raw >= 1024 else f"{raw:.3g}"
        text(d, (gx, top + ph + 4), lab, 10, MUTED, anchor="ma")
    d.rectangle([left, top, left + pw, top + ph], outline=BORDER)
    if vlines:
        for vx, lab in vlines:
            if xs.min() <= vx <= xs.max():
                gx = float(X(vx))
                for yy in range(top, top + ph, 6):
                    d.line([gx, yy, gx, min(yy + 3, top + ph)], fill=(90, 100, 130))
                if gx > left + pw - 40:
                    text(d, (gx - 3, top + 3), lab, 10, MUTED, anchor="ra")
                else:
                    text(d, (gx + 3, top + 3), lab, 10, MUTED)
    for _name, sx, sy, col in series:
        pts = list(zip(X(sx).tolist(), Y(np.clip(sy, 10**y0 if logy else -1e30, None)).tolist(), strict=True))
        if len(pts) > 1:
            glow = Image.new("RGB", size, (0, 0, 0))
            gd = ImageDraw.Draw(glow)
            gd.line(pts, fill=tuple(c // 2 for c in col), width=5)
            glow = glow.filter(ImageFilter.GaussianBlur(3))
            img = Image.fromarray(np.clip(np.asarray(img, int) + np.asarray(glow, int), 0, 255).astype(np.uint8))
            d = ImageDraw.Draw(img)
            d.line(pts, fill=col, width=2)
    # legend
    lx, ly = (w - right + 18, top + 6) if side_legend else (left + 10, top + 8)
    for name, _, _, col in series:
        d.line([lx, ly + 6, lx + 18, ly + 6], fill=col, width=3)
        text(d, (lx + 24, ly), name, 11, TEXT)
        ly += 15
    text(d, (left + pw / 2, h - 6), xlabel, 11, MUTED, anchor="ms")
    if side_legend:
        text(d, (lx, h - 6), ylabel, 11, MUTED, anchor="ls")
    return img


# --------------------------------------------------------------------------------------------
# Preset panels
# --------------------------------------------------------------------------------------------


def _heads_panel(a: Analysis, size, progress: float | None):
    w, h = size
    img = Image.new("RGB", size, BG)
    d = ImageDraw.Draw(img)
    W = a.data["weights"]
    names = a.data["head_names"]
    nh = W.shape[0]
    cols = 2 if nh <= 4 else math.ceil(math.sqrt(nh))
    rows = math.ceil(nh / cols)
    cw, ch = w / cols, h / rows
    n = W.shape[-1]
    upto = n if progress is None else max(1, int(round(progress * n)))
    for i in range(nh):
        r, c = divmod(i, cols)
        x0, y0 = int(c * cw) + 8, int(r * ch) + 20
        x1, y1 = int((c + 1) * cw) - 8, int((r + 1) * ch) - 6
        m = W[i]
        vis_mask = np.tril(np.ones_like(m, dtype=bool))
        if upto < n:
            vis_mask[upto:] = False
        hm = heat(m, gamma=0.5, mask=vis_mask, glow=1.2)
        paste_fit(img, hm, (x0, y0, x1, y1))
        text(d, (x0, y0 - 16), f"H{i}  {names[i]}", 12, CYAN if i % 2 == 0 else AMBER, bold=True)
    return img


def _rope_panel(a: Analysis, size, progress: float | None):
    w, h = size
    dist = a.data["distances"]
    cols = [CYAN, AMBER, LIME]
    if progress is not None:
        cut = max(3, int(progress * len(dist)))
        dist_c = dist[:cut]
    else:
        dist_c = dist
    series = []
    for (name, env), col in zip(a.data["envelopes"].items(), cols, strict=True):
        series.append((name, dist_c.astype(float), env[: len(dist_c)], col))
    left_w = int(w * 0.74)
    ch = chart(
        (left_w, h),
        series,
        "relative distance  (query - key)",
        "|RoPE kernel| envelope",
        logx=True,
        vlines=[(4096, "4K train"), (32768, "32K"), (131072, "128K")],
        ylim=(0.0, 1.05),
        title="Long-term decay of rotary attention scores",
    )
    img = Image.new("RGB", size, BG)
    img.paste(ch, (0, 0))
    d = ImageDraw.Draw(img)
    # rotation dials
    rx0 = left_w + 6
    d.rectangle([rx0, 0, w - 1, h - 1], fill=PANEL, outline=BORDER)
    text(d, ((rx0 + w) // 2, h - 8), "RoPE pair rotations", 11, TEXT, bold=True, anchor="ms")
    rot = a.data["rotated"]
    mid = a.data["mid"]
    cx = (rx0 + w) // 2
    for k, (pair, lab, col) in enumerate([(0, "pair 0 (fast)", CYAN), (mid, f"pair {mid} (mid)", MAGENTA)]):
        cy = 60 + k * (h // 2 - 10)
        R = min((w - left_w) // 2 - 18, h // 4 - 26)
        R = max(R, 20)
        d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=BORDER, width=2)
        pts = []
        step = max(1, len(rot) // 64)
        for p in range(0, len(rot), step):
            vx, vy = rot[p, 2 * pair], rot[p, 2 * pair + 1]
            pts.append((cx + vx * R * 0.92, cy - vy * R * 0.92))
        for j, (px, py) in enumerate(pts):
            t = j / max(len(pts) - 1, 1)
            c = tuple(int(col[q] * (0.35 + 0.65 * t)) for q in range(3))
            rr = 2 + 2 * t
            d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=c)
        if pts:
            d.line([cx, cy, pts[-1][0], pts[-1][1]], fill=col, width=2)
        text(d, (cx, cy + R + 6), lab, 11, col, anchor="ma")
    return img


def _flash_panel(a: Analysis, size, progress: float | None):
    w, h = size
    img = Image.new("RGB", size, BG)
    d = ImageDraw.Draw(img)
    W = a.data["weights"]
    st = a.data["stats"]
    n = W.shape[0]
    tiles = st.tiles
    done = len(tiles) if progress is None else int(round(progress * len(tiles)))
    left_w = int(w * 0.56)
    side = min(left_w - 50, h - 44)
    x0, y0 = 40, 26
    base = np.tril(np.ones((n, n), dtype=bool))
    shown = np.zeros((n, n))
    computed = np.zeros((n, n), dtype=bool)
    active = None
    for t_i, (i0, i1, j0, j1, skipped) in enumerate(tiles):
        if t_i < done and not skipped:
            shown[i0:i1, j0:j1] = W[i0:i1, j0:j1]
            computed[i0:i1, j0:j1] = True
        if t_i == done - 1:
            active = (i0, i1, j0, j1, skipped)
    hm = heat(shown, gamma=0.45, mask=base, glow=1.0)
    arr = np.asarray(hm).copy()
    pend = base & ~computed
    arr[pend] = np.array([16, 18, 30], dtype=np.uint8)
    hm = Image.fromarray(arr).resize((side, side), Image.Resampling.NEAREST)
    img.paste(hm, (x0, y0))
    sx = side / n
    for t_i, (i0, i1, j0, j1, skipped) in enumerate(tiles):
        bx0, by0 = x0 + j0 * sx, y0 + i0 * sx
        bx1, by1 = x0 + j1 * sx - 1, y0 + i1 * sx - 1
        if skipped:
            col = (50, 40, 60) if t_i < done else (30, 32, 46)
        else:
            col = (70, 90, 130) if t_i < done else (36, 42, 62)
        d.rectangle([bx0, by0, max(bx0, bx1), max(by0, by1)], outline=col)
    if active is not None:
        i0, i1, j0, j1, skipped = active
        d.rectangle(
            [x0 + j0 * sx, y0 + i0 * sx, x0 + max(j0 * sx, j1 * sx - 1), y0 + max(i0 * sx, i1 * sx - 1)],
            outline=AMBER if not skipped else MAGENTA, width=3,
        )
    d.rectangle([x0 - 1, y0 - 1, x0 + side, y0 + side], outline=BORDER)
    text(d, (x0, 8), f"Q x K^T tiles  {st.block_q}x{st.block_k}  (amber = active)", 11, TEXT, bold=True)
    text(d, (x0 + side / 2, y0 + side + 4), "key index", 10, MUTED, anchor="ma")
    text(d, (x0 - 26, y0 + side / 2), "query", 10, MUTED, anchor="mm")
    # right: error map + IO bars
    rx0 = left_w + 10
    rw = w - rx0 - 10
    err = a.data["err_map"]
    eh = int((h - 60) * 0.5)
    eside = min(rw, eh)
    e = err / max(err.max(), 1e-300)
    eimg = Image.fromarray(colormap(np.sqrt(e) * 0.6)).resize((eside, eside), Image.Resampling.NEAREST)
    img.paste(eimg, (rx0, 26))
    d.rectangle([rx0 - 1, 25, rx0 + eside, 26 + eside], outline=BORDER)
    text(d, (rx0, 8), f"|Flash - Standard|   max {a.metrics['flash_max_abs_error']:.1e}", 11, LIME, bold=True)
    # memory bars
    by = 26 + eside + 26
    text(d, (rx0, by - 16), "HBM traffic per head (fp16)", 11, TEXT, bold=True)
    std_b, fl_b = st.standard_hbm_bytes, st.flash_hbm_bytes
    bw = max(1, rw - 140)
    for k, (lab, val, col) in enumerate([("Standard", std_b, MAGENTA), ("Flash", fl_b, CYAN), ("SRAM tile", st.sram_bytes, AMBER)]):
        yy = by + k * 20
        ln = int(bw * val / max(std_b, st.sram_bytes))
        d.rectangle([rx0 + 62, yy, rx0 + 62 + max(ln, 2), yy + 13], fill=col)
        text(d, (rx0, yy), lab, 10, MUTED)
        text(d, (rx0 + 66 + max(ln, 2), yy), f"{val / 1024:.0f} KiB", 10, TEXT)
    text(d, (rx0, by + 64), f"causal {st.reduction:.2f}x @N={n}   dense {a.metrics['hbm_io_reduction_at_8k']:.1f}x @8K", 11, AMBER, bold=True)
    return img


def _gqa_panel(a: Analysis, size, progress: float | None):
    w, h = size
    img = Image.new("RGB", size, BG)
    d = ImageDraw.Draw(img)
    maps = a.data["maps"]
    names = list(maps)
    cols = [MAGENTA, CYAN, LIME]
    top_h = int(h * 0.46)
    cw = w / 3
    for i, nm in enumerate(names):
        W = maps[nm]
        # Compare the same query head across all three layouts.
        m = W[0]
        hm = heat(m, gamma=0.4, mask=np.tril(np.ones_like(m, dtype=bool)), glow=1.0)
        x0 = int(i * cw) + 8
        paste_fit(img, hm, (x0, 22, int((i + 1) * cw) - 8, top_h - 4))
        text(d, (x0, 6), nm, 11, cols[i], bold=True)
    lengths = a.data["lengths"].astype(float)
    if progress is not None:
        cut = max(3, int(progress * len(lengths)))
        lengths_c = lengths[:cut]
    else:
        lengths_c = lengths
    series = [(nm.split(" (")[0], lengths_c, a.data["mem_gib"][nm][: len(lengths_c)], cols[i]) for i, nm in enumerate(names)]
    ch = chart(
        (w, h - top_h),
        series,
        "sequence length (tokens)",
        "KV cache (GiB)",
        logx=True,
        logy=True,
        vlines=[(131072, "128K")],
        title=f"KV-cache footprint, {a.preset.n_layers} layers, fp16, batch 1",
    )
    img.paste(ch, (0, top_h))
    return img


def _window_panel(a: Analysis, size, progress: float | None):
    w, h = size
    img = Image.new("RGB", size, BG)
    d = ImageDraw.Draw(img)
    W = a.data["weights"]
    mask = a.data["mask"]
    n = W.shape[-1]
    mean = W.mean(axis=0)
    upto = n if progress is None else max(2, int(round(progress * n)))
    vis = mask.copy()
    if upto < n:
        vis[upto:] = False
    left_w = int(w * 0.55)
    side = min(left_w - 40, h - 44)
    hm = heat(mean, gamma=0.45, mask=vis, glow=1.0)
    box = paste_fit(img, hm, (34, 26, 34 + side, 26 + side))
    bx0, _, bx1, by1 = box
    sx = (bx1 - bx0) / n
    sinks = a.data["sinks"]
    # Keep the annotation outside the data rectangle, including for a narrow sink band.
    end = bx0 + round(sinks * sx)
    d.line([bx0, by1 + 8, end - 1, by1 + 8], fill=AMBER, width=2)
    text(d, (end + 5, by1 + 8), f"sink keys 0–{sinks - 1}", 10, AMBER, anchor="lm")
    text(d, (bx1, by1 + 8), "rows = queries   columns = keys", 10, MUTED, anchor="rm")
    text(d, (34, 8), f"window W={a.window}, sinks={sinks}  (mean over {W.shape[0]} heads)", 11, TEXT, bold=True)
    pairs = f"{a.metrics['allowed_pairs']:,} of {a.metrics['causal_pairs']:,} causal pairs"
    text(d, (left_w - 12, 8), pairs, 11, CYAN, bold=True, anchor="ra")
    # right: per-query receptive field + memory
    rx0 = left_w + 8
    rw = w - rx0 - 8
    lengths = a.data["lengths"].astype(float)
    # At query i the union of local and sink keys has min(i+1, window+sinks) entries.
    full = lengths * (lengths + 1) / 2
    span = np.minimum(lengths, a.window + sinks)
    sw = span * lengths - span * (span - 1) / 2
    cut = len(lengths) if progress is None else max(3, int(progress * len(lengths)))
    ch = chart(
        (rw, h),
        [
            ("Full causal  O(N^2)", lengths[:cut], full[:cut], MAGENTA),
            ("Window+sink  O(N W)", lengths[:cut], sw[:cut], CYAN),
        ],
        "sequence length",
        "allowed query-key pairs",
        logx=True,
        logy=True,
        title="Scaling",
    )
    img.paste(ch, (rx0, 0))
    return img


def _vit_panel(a: Analysis, size, progress: float | None, query: int | None = None):
    w, h = size
    img = Image.new("RGB", size, BG)
    d = ImageDraw.Draw(img)
    g = a.data["grid"]
    W = a.data["weights"]
    kinds = a.data["head_kinds"]
    labels = a.data["labels"]
    sem = [i for i, k in enumerate(kinds) if k == "semantic-global"]
    loc = [i for i, k in enumerate(kinds) if k == "spatial-local"]
    sem_map = W[sem].mean(axis=0) if sem else W.mean(axis=0)
    loc_map = W[loc].mean(axis=0) if loc else np.zeros_like(sem_map)
    if query is None:
        cand = np.argwhere(labels == 3)
        if len(cand) == 0:
            cand = np.argwhere(labels == 2)
        qr, qc = cand[len(cand) // 2] if len(cand) else (g // 2, g // 2)
        query = int(qr * g + qc)
    if progress is not None:
        query = int(progress * (g * g - 1))
    pic = Image.fromarray((a.data["image"] * 255).astype(np.uint8))
    cell_w = w / 3
    side = int(min(cell_w - 24, h - 50))
    panels = []
    p0 = pic.resize((side, side), Image.Resampling.LANCZOS)
    panels.append(("input patches", p0))
    for name, M, gam in [("semantic heads", sem_map, 0.5), ("spatial-local heads" if loc else "no local head", loc_map, 0.5)]:
        att = M[query].reshape(g, g)
        hm = heat(att, gamma=gam, glow=1.5).resize((side, side), Image.Resampling.BICUBIC)
        over = Image.blend(pic.resize((side, side), Image.Resampling.LANCZOS), hm, 0.72)
        panels.append((name, over))
    for i, (name, p) in enumerate(panels):
        x0 = int(i * cell_w + (cell_w - side) / 2)
        y0 = 26
        img.paste(p, (x0, y0))
        dd = ImageDraw.Draw(img)
        ps = side / g
        for k in range(g + 1):
            if i == 0:
                gc = (150, 170, 210)
                dd.line([x0 + k * ps, y0, x0 + k * ps, y0 + side], fill=gc)
                dd.line([x0, y0 + k * ps, x0 + side, y0 + k * ps], fill=gc)
        qr, qc = divmod(query, g)
        dd.rectangle([x0 + qc * ps, y0 + qr * ps, x0 + (qc + 1) * ps, y0 + (qr + 1) * ps], outline=LIME, width=3)
        dd.rectangle([x0 - 1, y0 - 1, x0 + side, y0 + side], outline=BORDER)
        text(dd, (x0, 8), name, 12, [TEXT, CYAN, AMBER][i], bold=True)
    text(d, (w // 2, h - 8), f"query patch #{query} (green) - attention rolls out to same-class patches across the image", 11, MUTED, anchor="ms")
    return img


_PANELS = {
    "heads": _heads_panel,
    "rope": _rope_panel,
    "flash": _flash_panel,
    "gqa": _gqa_panel,
    "window": _window_panel,
    "vit": _vit_panel,
}


# --------------------------------------------------------------------------------------------
# Composition
# --------------------------------------------------------------------------------------------


def _hud_items(a: Analysis) -> list[tuple[str, str]]:
    m = a.metrics
    items = [("HEADS", str(a.n_heads)), ("SEQ LEN", str(a.seq_len)), ("D_K", str(a.preset.d_head))]
    if m["attention_entropy_nats"] is None:
        items.append(("MAX ENTROPY", f"{m['uniform_entropy_bound_nats']:.2f} nats"))
    else:
        items.append(("ENTROPY", f"{m['attention_entropy_nats']:.2f} nats"))
    if a.preset.kind == "window":
        items.append(("STREAM KV", f"{m['streaming_cache_bytes'] / 1024**2:.2f} MiB"))
    else:
        items.append(("KV-CACHE", f"{m['kv_cache_mb']:.2f} MiB"))
    if a.preset.kind == "flash":
        items.append(("FLASH ERR", fmt_err(m["flash_max_abs_error"])))
    elif a.preset.kind == "window":
        items.append(("WINDOW", str(a.window)))
    elif a.preset.kind == "gqa":
        items.append(("KV HEADS", " / ".join(map(str, a.data["kv_groups"].values()))))
    elif a.preset.kind == "rope":
        items.append(("SCALE", f"x{m['scale_factor']:.0f}"))
    else:
        items.append(("SPAN", f"{m['effective_context_span']:.1f}"))
    return items


def _telemetry_series(a: Analysis) -> list[tuple[str, np.ndarray, tuple[int, int, int], str]]:
    """Bottom strip: three traces relevant to the preset."""
    p = a.preset
    out = []
    if p.kind == "heads":
        W = a.data["weights"]
        n = W.shape[-1]
        x = np.arange(n)
        for i in range(min(W.shape[0], 4)):
            out.append((f"H{i} entropy", attention_rows(W[i]), [CYAN, AMBER, MAGENTA, LIME][i], ""))
        return [(nm, np.stack([x, y], axis=1), c, "query position") for nm, y, c, _ in out]
    if p.kind == "rope":
        dist = a.data["distances"].astype(float)
        for (nm, c), col in zip(a.data["curves"].items(), [CYAN, AMBER, LIME], strict=True):
            out.append((nm.split(" (")[0], np.stack([dist, c], axis=1), col, ""))
        return out
    if p.kind == "flash":
        L = a.data["lengths"].astype(float)
        out.append(("standard HBM", np.stack([L, a.data["std_io"] / 1024**2], axis=1), MAGENTA, ""))
        out.append(("Flash HBM", np.stack([L, a.data["flash_io"] / 1024**2], axis=1), CYAN, ""))
        return out
    if p.kind == "gqa":
        positions = np.arange(a.seq_len)
        for (name, weights), color in zip(
            a.data["maps"].items(), [MAGENTA, CYAN, LIME], strict=True
        ):
            entropy = attention_rows(weights).mean(axis=0)
            out.append((name.split(" (")[0], np.column_stack((positions, entropy)), color, ""))
        return out
    if p.kind == "window":
        W = a.data["weights"]
        n = W.shape[-1]
        x = np.arange(n)
        mean = W.mean(axis=0)
        sinks = a.data["sinks"]
        out.append(("sink mass", np.stack([x, mean[:, :sinks].sum(axis=1)], axis=1), AMBER, ""))
        entropy = attention_rows(mean)
        scaled = entropy / max(entropy.max(), 1e-9)
        out.append(("map entropy / peak", np.stack([x, scaled], axis=1), CYAN, ""))
        return out
    W = a.data["weights"]
    g = a.data["grid"]
    lab = a.data["labels"].ravel()
    same = lab[:, None] == lab[None, :]
    x = np.arange(g * g)
    for i in range(min(W.shape[0], 3)):
        frac = np.where(same, W[i], 0.0).sum(axis=1)
        out.append((f"H{i} same-class mass", np.stack([x, frac], axis=1), [CYAN, AMBER, LIME][i], ""))
    return out


def attention_rows(w: np.ndarray) -> np.ndarray:
    from attnlab.attention import attention_entropy

    return attention_entropy(w)


def _strip(a: Analysis, size: tuple[int, int]) -> Image.Image:
    w, h = size
    series = _telemetry_series(a)
    logx = a.preset.kind in ("rope", "flash")
    logy = a.preset.kind == "flash"
    tuples = [(nm, s[:, 0], s[:, 1], c) for nm, s, c, _ in series]
    xlabel = {
        "heads": "query position",
        "rope": "relative distance",
        "flash": "sequence length",
        "gqa": "query position",
        "window": "query position",
        "vit": "patch index",
    }[a.preset.kind]
    ylabel = {
        "heads": "entropy (nats)",
        "rope": "RoPE kernel",
        "flash": "HBM MiB",
        "gqa": "mean entropy (nats)",
        "window": "fraction",
        "vit": "mass",
    }[a.preset.kind]
    return chart(
        (w, h), tuples, xlabel, ylabel, logx=logx, logy=logy,
        index_ticks=a.preset.kind in {"heads", "window", "vit", "gqa"},
        ylim=(0.0, 1.0) if a.preset.kind in {"window", "vit"} else None,
    )


def compose_panel(a: Analysis, width: int = 960, height: int = 540, progress: float | None = None, header: bool = True) -> Image.Image:
    if width < 1 or height < 1:
        raise ValueError("image dimensions must be positive")
    if width < 960 or height < 540:
        scale = max(960 / width, 540 / height)
        # Keep the layout legible at thumbnail sizes without allocating a
        # huge canvas for extremely wide or tall custom aspect ratios.
        frame = compose_panel(a, min(1920, round(width * scale)), min(1080, round(height * scale)), progress, header)
        return frame.resize((width, height), Image.Resampling.LANCZOS)
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)
    s = min(width / 960.0, height / 540.0)
    head_h = int(46 * s) if header else 0
    strip_h = int(118 * s)
    body_h = height - head_h - strip_h
    body = _PANELS[a.preset.kind](a, (width, body_h), progress)
    img.paste(body, (0, head_h))
    img.paste(_strip(a, (width, strip_h)), (0, head_h + body_h))
    if header:
        d.rectangle([0, 0, width, head_h], fill=(8, 9, 16))
        d.line([0, head_h - 1, width, head_h - 1], fill=BORDER)
        text(d, (int(14 * s), int(7 * s)), "attnlab", int(15 * s), CYAN, bold=True)
        text(d, (int(88 * s), int(9 * s)), a.preset.title, int(13 * s), TEXT, bold=True)
        text(d, (int(14 * s), int(27 * s)), a.preset.subtitle, int(10 * s), MUTED)
        items = _hud_items(a)
        x = width - int(12 * s)
        for lab, val in reversed(items):
            f_val = font(int(12 * s), True)
            f_lab = font(int(8 * s))
            tw = max(d.textlength(val, font=f_val), d.textlength(lab, font=f_lab))
            d.text((x, int(24 * s)), val, font=f_val, fill=AMBER, anchor="ra")
            d.text((x, int(8 * s)), lab, font=f_lab, fill=MUTED, anchor="ra")
            x -= int(tw + 18 * s)
    d.line([0, head_h + body_h, width, head_h + body_h], fill=BORDER)
    return img


def render_frame(preset_id: str, width: int = 960, height: int = 540, **kw) -> tuple[Image.Image, Analysis]:
    a = analyze(preset_id, **kw)
    return compose_panel(a, width, height), a


def render_proof_sheet(width: int = 1920, height: int = 1200) -> Image.Image:
    if width < 1 or height < 1:
        raise ValueError("sheet dimensions must be positive")
    if width < 1920 or height < 1200:
        return render_proof_sheet(max(width, 1920), max(height, 1200)).resize(
            (width, height), Image.Resampling.LANCZOS
        )
    sheet = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(sheet)
    top = 64
    text(d, (28, 14), "attnlab v1.0.0", 26, CYAN, bold=True)
    text(d, (250, 22), "Transformer Attention  |  RoPE  |  KV-Cache  |  FlashAttention Tiling   -   CPU NumPy research simulator", 17, TEXT)
    text(d, (width - 28, 24), "proofgauge  -  AI Foundation Research", 15, MUTED, anchor="ra")
    cw, ch = width // 3, (height - top) // 2
    for i, pid in enumerate(PRESET_ORDER):
        r, c = divmod(i, 3)
        a = analyze(pid)
        panel = compose_panel(a, cw - 16, ch - 16)
        x, y = c * cw + 8, top + r * ch + 8
        sheet.paste(panel, (x, y))
        d.rectangle([x - 1, y - 1, x + panel.width, y + panel.height], outline=BORDER, width=2)
    return sheet


def _gif_delays(count: int, seconds: float) -> list[int]:
    """Round cumulative times on the GIF clock so rounding error cannot accumulate."""
    ticks = max(1, round(100 * seconds))
    if count < 1 or ticks < count or ticks > 65535 * count:
        raise ValueError("GIF duration must fit the available frames in centiseconds")
    stops = [(i * ticks + count // 2) // count for i in range(count + 1)]
    return [(b - a) * 10 for a, b in zip(stops[:-1], stops[1:], strict=True)]


def render_demo_gif(
    out: str | Path,
    width: int = 480,
    height: int = 270,
    fps: int = 10,
    seconds: float = 6.0,
) -> Path:
    """FlashAttention tiles sweeping across Q x K^T, then causal GPT heads forming token by token."""
    if not 1 <= fps <= 100 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("GIF needs 1 to 100 fps and positive, finite seconds")
    n_frames = max(1, int(round(fps * seconds)))
    half = n_frames // 2
    flash = analyze("flash-tiling-sram")
    heads = analyze("causal-gpt-heads")
    frames = []
    for f in range(n_frames):
        if f < half:
            prog = min(1.0, (f + 1) / max(1, half - 2))
            im = compose_panel(flash, width, height, progress=prog)
        else:
            prog = min(1.0, (f - half + 1) / max(1, n_frames - half - 2))
            im = compose_panel(heads, width, height, progress=prog)
        frames.append(im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    out = Path(out)
    delays = _gif_delays(len(frames), seconds)
    with staged(out) as files:
        frames[0].save(
            files[out],
            save_all=True,
            append_images=frames[1:],
            duration=delays,
            loop=0,
            optimize=True,
        )
    return out


def preset_title(preset_id: str) -> str:
    return get_preset(preset_id).title
