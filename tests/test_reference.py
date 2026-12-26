"""Checks against analytic identities and independent scalar calculations."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from attnlab import (
    analyze,
    attention_entropy,
    build_mask,
    effective_span,
    flash_attention,
    scaled_dot_product_attention,
)
from attnlab.cli import main
from attnlab.renderer import _hud_items, compose_panel
from attnlab.studio import get_result, parse_params
from attnlab.verify import scalar_reference, verify


@pytest.mark.parametrize("block", [(1, 1), (2, 3), (13, 5), (32, 64)])
@pytest.mark.parametrize("shape", [(1, 9), (8, 3), (25, 27)])
def test_ragged_blocks_and_empty_rows(block, shape):
    rng = np.random.default_rng(25)
    n, nk = shape
    q = rng.normal(size=(n, 4))
    k = rng.normal(size=(nk, 4))
    v = rng.normal(size=(nk, 7))
    mask = rng.random(shape) < 0.3
    mask[0, :] = False
    if n > 1:
        mask[1, :] = False
        mask[1, -1] = True
    ref = scalar_reference(q, k, v, mask, 0.32)
    with np.errstate(invalid="raise", divide="raise"):
        regular = scaled_dot_product_attention(q, k, v, mask, temperature=0.32)
        tiled = flash_attention(q, k, v, mask, *block, temperature=0.32)
        light, weights, stats = flash_attention(
            q, k, v, mask, *block, temperature=0.32, return_weights=False, record_tiles=False
        )
    for result in (regular, tiled):
        np.testing.assert_allclose(result[0], ref[0], atol=1e-12)
        np.testing.assert_allclose(result[1], ref[1], atol=1e-12)
        np.testing.assert_allclose(result[1].sum(-1), mask.any(axis=1), atol=1e-12)
        assert not result[1][~mask].any()
    np.testing.assert_allclose(light, ref[0], atol=1e-12)
    assert weights is None and stats.tiles == []
    assert stats.computed_tiles + stats.skipped_tiles == len(tiled[2].tiles)
    assert stats.flash_hbm_bytes == tiled[2].flash_hbm_bytes


def test_rectangular_hbm_counts_the_short_key_tile():
    q, k, v = np.ones((3, 2)), np.ones((5, 2)), np.ones((5, 4))
    mask = np.zeros((3, 5), dtype=bool)
    mask[:2, -1] = True
    mask[-1, :3] = True
    _, _, stats = flash_attention(q, k, v, mask, block_q=2, block_k=3)
    # The first block streams 2 K/V rows (including the partially masked
    # one), and the second streams 3. Each K/V or Q/O row is 6 fp16 values.
    assert (stats.skipped_tiles, stats.computed_tiles) == (2, 2)
    assert stats.flash_hbm_bytes == (3 + 2 + 3) * 6 * 2
    assert stats.standard_hbm_bytes == ((3 + 5) * 6 + 4 * 3 * 5) * 2


def test_bottom_right_causal_alignment_and_zero_mass():
    allowed = build_mask(4, 2, causal=True)
    np.testing.assert_array_equal(allowed, [[0, 0], [0, 0], [1, 0], [1, 1]])
    q, k, v = np.zeros((4, 2)), np.zeros((2, 2)), np.array([[2, 4], [6, 8]])
    for fn in (flash_attention, scaled_dot_product_attention):
        out, weights = fn(q, k, v, allowed)[:2]
        np.testing.assert_array_equal(out, [[0, 0], [0, 0], [2, 4], [4, 6]])
        assert effective_span(weights[:2]) == 0.0
        assert not attention_entropy(weights.astype("float32")[:2]).any()


def test_local_bidirectional_mask_is_symmetric():
    mask = build_mask(6, 6, window=2)
    assert np.array_equal(mask, mask.T)
    np.testing.assert_array_equal(mask[2], [0, 1, 1, 1, 0, 0])
    assert build_mask(6, 6, window=2, sinks=1)[-1, 0]


@pytest.mark.parametrize("fn", [scaled_dot_product_attention, flash_attention])
def test_dtype_mask_and_validation(fn):
    a = np.ones((3, 4), dtype=np.float16) * 1024
    m = np.array([True, False, False])
    out, weights = fn(a, a, a, mask=m)[:2]
    assert np.isfinite(out).all() and weights[:, 0].sum() == 3
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="temperature"):
            fn(a, a, a, temperature=bad)
    with pytest.raises(ValueError, match="boolean"):
        fn(a, a, a, mask=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="matching"):
        fn(a, a, a[:1])
    with pytest.raises(ValueError, match="finite"):
        fn(a, a, np.full_like(a, np.nan))


@pytest.mark.parametrize("bad", [{"block_q": 0}, {"block_k": -1}, {"dtype_bytes": 1.5}])
def test_bad_tiles_fail_early(bad):
    x = np.ones((2, 2))
    with pytest.raises(ValueError):
        flash_attention(x, x, x, **bad)


@pytest.mark.parametrize("heads,kv", [(1, 1), (7, 1), (12, 2), (16, 2), (18, 3), (32, 4)])
def test_reported_heads_are_the_ones_used(heads, kv):
    a = analyze("gqa-kv-compression", heads=heads, seq_len=24)
    t = a.telemetry()
    assert t["heads"] == a.data["q_heads"] == heads
    assert all(m.shape == (heads, 24, 24) for m in a.data["maps"].values())
    assert list(a.data["kv_groups"].values()) == [heads, kv, 1]
    assert t["kv_heads"] == kv
    assert t["kv_cache_bytes"] == 2 * 24 * 32 * kv * 128 * 2
    assert t["kv_cache_gib_gqa_128k"] == 2 * kv
    assert dict(_hud_items(a))["KV HEADS"] == f"{heads} / {kv} / 1"


def test_full_window_and_sample_locations():
    m = analyze("sliding-window-sink", seq_len=48, window=48).metrics
    assert m["streaming_cache_tokens"] == 48
    assert m["allowed_pairs"] == m["causal_pairs"] == 1176
    assert m["compute_saving_vs_full"] == 1
    a = analyze("rope-long-context")
    assert 4096 in a.data["distances"]
    expected = np.cos(4096 * 10000 ** (-np.arange(0, 64, 2) / 64)).mean()
    assert a.metrics["kernel_at_4k_base"] == round(float(expected), 4)
    a = analyze("flash-tiling-sram", seq_len=257)
    assert 8192 in a.data["lengths"]
    assert compose_panel(a).size == (960, 540)


def test_studio_simultaneous_requests_share_result():
    p = parse_params(
        {
            "preset": ["gqa-kv-compression"],
            "heads": ["12"],
            "temperature": ["nan"],
            "window": ["inf"],
        }
    )
    assert p["temperature"] is None and p["window"] is None
    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(get_result, [p, p])
    assert first is second
    assert first.telemetry()["kv_heads"] == 2


def test_verification_report(tmp_path, capsys):
    report = tmp_path / "example.json"
    assert main(["verify", "--seed", "42", "--json", str(report)]) == 0
    data = json.loads(report.read_text())
    assert data == json.loads(capsys.readouterr().out) == verify(42)
    assert data["passed"] is True and len(data["cases"]) == 18
    assert all(0 <= v <= 1e-10 for c in data["cases"] for v in c["max_abs_errors"].values())


def test_verification_fails_on_nonfinite_output(monkeypatch, capsys):
    def broken(q, k, v, *_args):
        return np.full((len(q), v.shape[1]), np.nan), np.zeros((len(q), len(k)))

    monkeypatch.setattr("attnlab.verify.scaled_dot_product_attention", broken)
    assert main(["verify"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert not data["passed"] and data["cases"][0]["max_abs_errors"]["dense_output"] is None


@pytest.mark.parametrize("arg", ["--temperature", "--seq-len", "--heads", "--window"])
def test_invalid_cli_parameters(arg):
    with pytest.raises(SystemExit) as err:
        main(["analyze", arg, "0"])
    assert err.value.code == 2


def test_query_entropy_plot_uses_the_simulated_maps():
    from attnlab.renderer import _telemetry_series

    a = analyze("gqa-kv-compression", heads=12, seq_len=32)
    series = _telemetry_series(a)
    for (_, points, _, _), w in zip(series, a.data["maps"].values(), strict=True):
        np.testing.assert_array_equal(points[:, 0], np.arange(32))
        np.testing.assert_allclose(points[:, 1], attention_entropy(w).mean(axis=0))


def test_short_gif_with_two_frames_per_half(tmp_path):
    from PIL import Image

    from attnlab.renderer import render_demo_gif

    path = render_demo_gif(tmp_path / "short.gif", fps=4, seconds=1)
    with Image.open(path) as im:
        assert im.size == (480, 270)
        assert im.n_frames >= 2
