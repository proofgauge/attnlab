"""Windowed attention without an N by N mask, including offset queries."""

import json
import math

import numpy as np
import pytest

import attnlab.attention as core
from attnlab import analyze, flash_attention
from attnlab.cli import main
from attnlab.renderer import _hud_items
from attnlab.verify import scalar_reference


def _reference_mask(n, nk, causal, window, sinks):
    allowed = np.zeros((n, nk), dtype=bool)
    for i in range(n):
        pos = i + nk - n
        for j in range(nk):
            if causal and j > pos:
                continue
            allowed[i, j] = j < sinks or window is None or abs(pos - j) < window
    return allowed


@pytest.mark.parametrize("n,nk", [(1, 47), (17, 5), (21, 29), (41, 41)])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("window,sinks", [(None, 0), (1, 0), (3, 2), (4, 15), (55, 99)])
def test_mask_tile_stats_and_explicit_restrictions(n, nk, causal, window, sinks):
    rng = np.random.default_rng(33)
    q, k, v = rng.normal(size=(n, 7)), rng.normal(size=(nk, 7)), rng.normal(size=(nk, 3))
    extra = rng.random(nk) > 0.3
    before = extra.copy()
    mask = _reference_mask(n, nk, causal, window, sinks) & extra
    expected, weights = scalar_reference(q, k, v, mask, 0.5)
    options = dict(block_q=4, block_k=7, temperature=0.5)
    pattern = dict(causal=causal, window=window, sinks=sinks)
    _, _, explicit = flash_attention(q, k, v, mask=mask, **options)
    out, w, traced = flash_attention(q, k, v, mask=extra, **pattern, **options)
    assert traced == explicit
    assert np.array_equal(extra, before)
    np.testing.assert_allclose(out, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(w, weights, atol=1e-12, rtol=0)
    output, missed, stats = flash_attention(
        q, k, v, mask=extra, **pattern, **options, return_weights=False, record_tiles=False
    )
    assert missed is None
    explicit.tiles.clear()
    assert explicit == stats
    np.testing.assert_allclose(output, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("kwargs", [{"window": 0}, {"window": 1.25}, {"sinks": -1},
                                    {"sinks": True}, {"causal": "false"}])
def test_bad_pattern(kwargs):
    a = np.ones((1, 3))
    with pytest.raises(ValueError):
        flash_attention(a, a, a, **kwargs)
    with pytest.raises(ValueError):
        core.build_mask(1, 1, **kwargs)


def test_only_intersecting_blocks_visited(monkeypatch):
    n, block = 4097, 32
    observed = []
    original = core._allowed

    def spy(qi, ki, *args):
        assert qi.size <= block and ki.size <= block
        observed.append((qi[0, 0], ki[0, 0]))
        return original(qi, ki, *args)

    monkeypatch.setattr(core, "_allowed", spy)
    a = np.ones((n, 6))
    output, w, stats = flash_attention(a, a, a, window=7, sinks=3, causal=True,
                                        return_weights=False, record_tiles=False)
    assert w is None and stats.tiles == []
    count = math.ceil(n / block)
    assert len(observed) == len(set(observed)) == stats.computed_tiles == 3 * count - 3
    assert stats.computed_tiles + stats.skipped_tiles == count**2
    np.testing.assert_allclose(output, 1.0, atol=1e-12, rtol=0)


def test_selected_stream_rows_in_cli_report(tmp_path, capsys):
    path = tmp_path / "reports" / "run.json"
    assert main(["verify", "--stream-length", "8193", "--json", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] and report == json.loads(path.read_text())
    stream = report["stream"]
    assert stream["checked_rows"][-1] == 8192
    assert stream["max_abs_error"] < 1e-12
    assert stream["computed_tiles"] + stream["skipped_tiles"] == 257 * 129
    assert stream["dense_mask_bytes"] == 8193**2


def test_stream_check_finds_nonfinite_unsampled_row(monkeypatch, capsys):
    def broken(q, k, v, **kwargs):
        result = flash_attention(q, k, v, **kwargs)
        if len(q) == 123:
            result[0][75, 0] = np.nan
        return result

    monkeypatch.setattr("attnlab.verify.flash_attention", broken)
    assert main(["verify", "--stream-length", "123"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["passed"] and report["stream"]["max_abs_error"] is None


@pytest.mark.parametrize("length", ["0", "-1", "131073"])
def test_stream_limit_before_report(length, tmp_path):
    dest = tmp_path / "current.json"
    dest.write_bytes(b"known")
    with pytest.raises(SystemExit, match="2"):
        main(["verify", "--stream-length", length, "--json", str(dest)])
    assert dest.read_bytes() == b"known"


def test_window_cache_bytes_and_hud():
    result = analyze("sliding-window-sink", seq_len=128, heads=8, window=16)
    m = result.telemetry()
    assert m["kv_cache_bytes"] == 8 * 1024**2
    assert m["streaming_cache_bytes"] == 20 * 8 * 64 * 32 * 2 * 2
    assert dict(_hud_items(result))["STREAM KV"] == "1.25 MiB"


def test_report_cannot_replace_render(tmp_path):
    path = tmp_path / "render.png"
    path.write_bytes(b"previous")
    with pytest.raises(SystemExit, match="2"):
        main(["render", "--out", str(path), "--json", str(path)])
    assert path.read_bytes() == b"previous"


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("n", [100, 1000, 4096])
def test_span_of_uniform_low_precision_keys(dtype, n):
    w = np.full((1, n), 1 / n, dtype=dtype)
    assert core.effective_span(w) == math.ceil(n * 0.9)
    assert core.effective_span(w, mass=1.0) == n
    w[0, ::2] = 0
    assert core.effective_span(w, mass=1.0) == n // 2


def test_full_span_counts_small_nonzero_tail():
    assert core.effective_span(np.array([[1.0, 1e-20, 0]]), mass=1) == 2
