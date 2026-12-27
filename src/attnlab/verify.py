"""Small, deterministic comparisons against a row-by-row scalar implementation."""

from __future__ import annotations

import math

import numpy as np

from attnlab.attention import build_mask, flash_attention, scaled_dot_product_attention


def scalar_reference(q, k, v, mask, temperature):
    """Compute each row from its allowed keys with Python's math module."""
    weights = np.zeros((len(q), len(k)))
    output = np.zeros((len(q), v.shape[1]))
    for i, row in enumerate(q.tolist()):
        keys = [j for j in range(len(k)) if mask is None or mask[i, j]]
        if not keys:
            continue
        scores = [
            math.fsum(a * b for a, b in zip(row, k[j].tolist(), strict=True))
            / (math.sqrt(len(row)) * temperature)
            for j in keys
        ]
        peak = max(scores)
        coeffs = [math.exp(x - peak) for x in scores]
        total = math.fsum(coeffs)
        for j, coeff in zip(keys, coeffs, strict=True):
            weights[i, j] = coeff / total
        for col in range(v.shape[1]):
            output[i, col] = math.fsum(weights[i, j] * v[j, col] for j in keys)
    return output, weights


def _error(actual, expected):
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        return None
    return float(np.max(np.abs(actual - expected)))


MAX_STREAM_LENGTH = 131_072


def _window_check(seed: int, length: int, tolerance: float) -> dict:
    """Compare a long causal stream with scalar rows at mask and tile boundaries."""
    if not 1 <= length <= MAX_STREAM_LENGTH:
        raise ValueError(f"stream length must be between 1 and {MAX_STREAM_LENGTH}")
    window, sinks, temperature = 17, 4, 0.625
    rng = np.random.default_rng(seed)
    q, k, v = (rng.standard_normal((length, 16)) for _ in range(3))
    actual, weights, stats = flash_attention(
        q, k, v, block_q=32, block_k=64, temperature=temperature,
        causal=True, window=window, sinks=sinks, return_weights=False, record_tiles=False,
    )

    # Enumerate allowed keys independently. No mask or full score matrix here.
    near_edges = {0, 3, 4, 16, 17, 20, 21, 31, 32, 63, 64, length // 2, length - 1}
    rows = sorted(i for i in near_edges if i < length)
    reference = []
    for i in rows:
        keys = [j for j in range(i + 1) if j < sinks or i - j < window]
        row, _ = scalar_reference(q[i:i + 1], k[keys], v[keys], None, temperature)
        reference.append(row[0])
    error = _error(actual[rows], np.asarray(reference)) if np.isfinite(actual).all() else None
    return {
        "length": length,
        "causal": True,
        "window": window,
        "sinks": sinks,
        "temperature": temperature,
        "checked_rows": rows,
        "max_abs_error": error,
        "computed_tiles": stats.computed_tiles,
        "skipped_tiles": stats.skipped_tiles,
        "dense_mask_bytes": length**2 * np.dtype(bool).itemsize,
        "passed": error is not None and error <= tolerance and weights is None and not stats.tiles,
    }


def verify(seed: int = 7, *, stream_length: int | None = None) -> dict:
    """Compare output and weights, including the output-only tiled path."""
    rng = np.random.default_rng(seed)
    tolerance = 1e-10
    checks = []
    sparse = rng.random((13, 17)) > 0.7
    sparse[0] = False
    sparse[1, :12] = False
    sparse[1, -1] = True
    for label, nq, nk, mask in (
        ("dense", 7, 9, None),
        ("cached-decode", 1, 23, build_mask(1, 23, causal=True)),
        ("leading-empty", 11, 5, build_mask(11, 5, causal=True)),
        ("window-sinks", 13, 17, build_mask(13, 17, causal=True, window=3, sinks=2)),
        ("partial-tiles", 13, 17, sparse),
        ("empty", 6, 4, np.zeros((6, 4), dtype=bool)),
    ):
        q = rng.standard_normal((nq, 8))
        k = rng.standard_normal((nk, 8))
        v = rng.standard_normal((nk, 3))
        for temperature in (0.125, 1.0, 4.0):
            output, weights = scalar_reference(q, k, v, mask, temperature)
            dense = scaled_dot_product_attention(q, k, v, mask, temperature)
            kwargs = dict(mask=mask, temperature=temperature, block_q=4, block_k=5)
            tiled = flash_attention(q, k, v, **kwargs)
            streamed, _, _ = flash_attention(
                q, k, v, return_weights=False, record_tiles=False, **kwargs
            )
            errors = {
                "dense_output": _error(dense[0], output),
                "dense_weights": _error(dense[1], weights),
                "tiled_output": _error(tiled[0], output),
                "tiled_weights": _error(tiled[1], weights),
                "output_only": _error(streamed, output),
            }
            checks.append(
                {
                    "case": label,
                    "temperature": temperature,
                    "max_abs_errors": errors,
                    "passed": all(err is not None and err <= tolerance for err in errors.values()),
                }
            )
    report = {
        "seed": seed,
        "tolerance": tolerance,
        "cases": checks,
        "passed": all(c["passed"] for c in checks),
    }
    if stream_length is not None:
        report["stream"] = _window_check(seed, stream_length, tolerance)
        report["passed"] = report["passed"] and report["stream"]["passed"]
    return report
