"""Test suite for attnlab."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image

from attnlab import __version__
from attnlab.attention import (
    apply_rope,
    attention_entropy,
    build_mask,
    causal_mask,
    effective_span,
    flash_attention,
    kv_cache_bytes,
    multi_head_attention,
    ntk_base,
    rope_inv_freq,
    scaled_dot_product_attention,
    sliding_window_mask,
    softmax,
    yarn_inv_freq,
)
from attnlab.cli import main
from attnlab.presets import PRESET_ORDER, analyze, get_preset, list_presets
from attnlab.renderer import compose_panel, render_demo_gif, render_proof_sheet
from attnlab.studio import build_studio_html, make_handler, parse_params


def _qkv(n=96, d=32, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d)), rng.standard_normal((n, d)), rng.standard_normal((n, d))


def test_version():
    assert __version__ == "1.0.0"


def test_softmax_rows_sum_to_one():
    x = np.random.default_rng(1).standard_normal((5, 9)) * 10
    s = softmax(x)
    np.testing.assert_allclose(s.sum(axis=-1), 1.0)
    assert np.all(s > 0)


def test_attention_rows_sum_to_one_and_matches_formula():
    q, k, v = _qkv()
    out, w = scaled_dot_product_attention(q, k, v)
    np.testing.assert_allclose(w.sum(axis=-1), 1.0, atol=1e-12)
    s = q @ k.T / np.sqrt(q.shape[-1])
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    np.testing.assert_allclose(w, e / e.sum(axis=-1, keepdims=True), atol=1e-12)
    np.testing.assert_allclose(out, w @ v, atol=1e-12)


def test_temperature_flattens_attention():
    q, k, v = _qkv()
    _, w_cold = scaled_dot_product_attention(q, k, v, temperature=0.3)
    _, w_hot = scaled_dot_product_attention(q, k, v, temperature=3.0)
    assert attention_entropy(w_hot).mean() > attention_entropy(w_cold).mean()


def test_causal_mask_strictly_zero_above_diagonal():
    q, k, v = _qkv(n=40)
    _, w = scaled_dot_product_attention(q, k, v, mask=causal_mask(40))
    assert np.all(w[np.triu_indices(40, k=1)] == 0.0)
    np.testing.assert_allclose(w.sum(axis=-1), 1.0)
    m = causal_mask(40)
    assert not m[0, 1] and m[5, 5] and m[9, 2]


def test_sliding_window_and_sinks():
    m = sliding_window_mask(50, window=8, sinks=3)
    assert m[40, 33] and not m[40, 32]
    assert m[40, 0] and m[40, 2] and not m[40, 3]
    assert not m[2, 10]
    assert build_mask(10, 10) is None


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("block", [(16, 16), (32, 24), (7, 13)])
def test_flash_matches_standard(causal, block):
    q, k, v = _qkv(n=100, d=48, seed=3)
    mask = causal_mask(100) if causal else None
    o_std, w_std = scaled_dot_product_attention(q, k, v, mask=mask)
    o_fl, w_fl, st = flash_attention(q, k, v, mask=mask, block_q=block[0], block_k=block[1])
    assert np.max(np.abs(o_std - o_fl)) < 1e-6
    assert np.max(np.abs(w_std - w_fl)) < 1e-6
    assert st.sram_bytes > 0
    if causal:
        assert st.skipped_tiles > 0


def test_flash_window_sink_mask():
    q, k, v = _qkv(n=80, seed=5)
    mask = sliding_window_mask(80, 12, sinks=2)
    o_std, _ = scaled_dot_product_attention(q, k, v, mask=mask)
    o_fl, _, _ = flash_attention(q, k, v, mask=mask, block_q=10, block_k=10)
    assert np.max(np.abs(o_std - o_fl)) < 1e-6


def test_gqa_reduces_kv_cache_vs_mha():
    mha = kv_cache_bytes(131072, 32, 32, 128)
    gqa = kv_cache_bytes(131072, 32, 4, 128)
    mqa = kv_cache_bytes(131072, 32, 1, 128)
    assert gqa * 8 == mha and mqa * 32 == mha
    assert mha == 64 * 1024**3


def test_gqa_and_mqa_attention_shapes():
    rng = np.random.default_rng(2)
    q = rng.standard_normal((8, 30, 16))
    for hkv in (8, 2, 1):
        k = rng.standard_normal((hkv, 30, 16))
        out, w = multi_head_attention(q, k, k, mask=causal_mask(30))
        assert out.shape == (8, 30, 16) and w.shape == (8, 30, 30)
        np.testing.assert_allclose(w.sum(-1), 1.0)
    with pytest.raises(ValueError):
        multi_head_attention(q, rng.standard_normal((3, 30, 16)), rng.standard_normal((3, 30, 16)))


def test_rope_preserves_norm():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((3, 64, 32))
    pos = np.arange(64) * 37
    for freqs in (rope_inv_freq(32), yarn_inv_freq(32, 10000.0, 32.0)):
        y = apply_rope(x, pos, freqs)
        np.testing.assert_allclose(np.linalg.norm(y, axis=-1), np.linalg.norm(x, axis=-1), atol=1e-10)


def test_rope_relative_property():
    rng = np.random.default_rng(6)
    q, k = rng.standard_normal(32), rng.standard_normal(32)
    f = rope_inv_freq(32)
    a = apply_rope(q[None], np.array([10.0]), f) @ apply_rope(k[None], np.array([4.0]), f).T
    b = apply_rope(q[None], np.array([110.0]), f) @ apply_rope(k[None], np.array([104.0]), f).T
    np.testing.assert_allclose(a, b, atol=1e-9)


def test_rope_scaling_variants():
    assert ntk_base(10000.0, 1.0, 64) == 10000.0
    assert ntk_base(10000.0, 32.0, 64) > 10000.0
    base = rope_inv_freq(64)
    yarn = yarn_inv_freq(64, 10000.0, 32.0)
    np.testing.assert_allclose(yarn[0], base[0])  # highest frequency kept
    assert yarn[-1] < base[-1]  # lowest frequency interpolated


def test_effective_span():
    w = np.zeros((2, 10))
    w[:, 0] = 1.0
    assert effective_span(w) == 1.0
    assert effective_span(np.full((2, 10), 0.1)) == 9.0


def test_six_presets():
    assert len(PRESET_ORDER) == 6
    assert [p.preset_id for p in list_presets()] == list(PRESET_ORDER)
    with pytest.raises(KeyError):
        get_preset("nope")


@pytest.mark.parametrize("pid", PRESET_ORDER)
def test_analyze_presets(pid):
    a = analyze(pid)
    t = a.telemetry()
    json.dumps(t)
    assert t["preset"] == pid
    if pid == "rope-long-context":
        assert t["attention_entropy_nats"] is None
        assert t["uniform_entropy_bound_nats"] == round(float(np.log(a.seq_len)), 4)
    else:
        assert t["attention_entropy_nats"] >= 0
    assert t["kv_cache_mb"] > 0


def test_preset_specific_metrics():
    f = analyze("flash-tiling-sram").metrics
    assert f["flash_max_abs_error"] < 1e-6
    assert f["hbm_io_reduction_ratio"] >= 8.0
    g = analyze("causal-gpt-heads")
    assert g.metrics["induction_score"] > 0.5
    assert np.all(g.data["weights"][:, np.triu_indices(g.seq_len, 1)[0], np.triu_indices(g.seq_len, 1)[1]] == 0)
    s = analyze("sliding-window-sink", window=8)
    assert s.metrics["window"] == 8
    assert s.metrics["attention_density"] < 0.3
    v = analyze("bidirectional-vit-patch").metrics
    assert v["same_class_attention_mass"] > v["same_class_baseline"]
    gq = analyze("gqa-kv-compression").metrics
    assert gq["kv_cache_gib_mha_128k"] > gq["kv_cache_gib_gqa_128k"] > gq["kv_cache_gib_mqa_128k"]


def test_overrides_change_results():
    a = analyze("sliding-window-sink", seq_len=64, heads=4, temperature=2.0, window=4)
    assert a.seq_len == 64 and a.n_heads == 4 and a.temperature == 2.0 and a.window == 4


@pytest.mark.parametrize("pid", PRESET_ORDER)
def test_render_panels(pid):
    img = compose_panel(analyze(pid), 640, 360)
    assert img.size == (640, 360)
    assert np.asarray(img).std() > 5


def test_proof_sheet(tmp_path):
    out = tmp_path / "sheet.png"
    assert main(["sheet", "--out", str(out), "--width", "960", "--height", "600"]) == 0
    with Image.open(out) as im:
        assert im.size == (960, 600)
    assert render_proof_sheet(480, 300).size == (480, 300)


def test_demo_gif(tmp_path):
    out = render_demo_gif(tmp_path / "demo.gif", seconds=1.0)
    with Image.open(out) as im:
        assert im.size == (480, 270)
        assert im.n_frames > 3
    assert out.stat().st_size < 8 * 1024 * 1024


def test_cli_list_analyze_render(tmp_path, capsys):
    assert main(["list"]) == 0
    assert "flash-tiling-sram" in capsys.readouterr().out
    j = tmp_path / "t.json"
    assert main(["analyze", "--preset", "gqa-kv-compression", "--json", str(j)]) == 0
    data = json.loads(j.read_text())
    assert data["preset"] == "gqa-kv-compression"
    png = tmp_path / "r.png"
    assert main(["render", "--preset", "sliding-window-sink", "--window", "6", "--out", str(png), "--width", "480", "--height", "270"]) == 0
    with Image.open(png) as im:
        assert im.size == (480, 270)


def test_cli_bad_preset():
    with pytest.raises(SystemExit):
        main(["analyze", "--preset", "missing"])


def test_studio_params_and_html():
    html = build_studio_html()
    for s in ("Sequence Length", "Heads", "Temperature", "Window Size", "Export PNG", "Export JSON"):
        assert s in html
    p = parse_params({"preset": ["nope"], "seq_len": ["99999"], "temperature": ["abc"]})
    assert p["preset_id"] == "causal-gpt-heads" and p["seq_len"] == 2048 and p["temperature"] is None


def test_studio_server_endpoints():
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert b"ATTNLAB STUDIO" in urllib.request.urlopen(base + "/").read()
        png = urllib.request.urlopen(base + "/api/render?preset=rope-long-context").read()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        tele = json.loads(urllib.request.urlopen(base + "/api/telemetry?preset=flash-tiling-sram&seq_len=256").read())
        assert tele["flash_max_abs_error"] < 1e-6
        presets = json.loads(urllib.request.urlopen(base + "/api/presets").read())
        assert len(presets) == 6
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/missing")
    finally:
        server.shutdown()
        server.server_close()
