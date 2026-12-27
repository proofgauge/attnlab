# attnlab

Explore **Transformer attention** on a CPU. Compare dense attention with a tiled online softmax, inspect rotary embeddings and estimate how grouped heads affect KV-cache memory. All six examples use synthetic inputs. No model download or GPU is required.

## Check the calculations

From a checkout with Python 3.11 or newer, run the comparisons before opening the visualizations.

```sh
python -m pip install -e ".[dev]"
attnlab verify --seed 7 --json verification.json
python -m pytest -W error
ruff check .
```

`verify` compares dense, tiled and output-only paths with a scalar implementation using Python’s `math.fsum`. The 18 comparisons cover three temperatures and six input patterns, including early rows with no allowed keys and partially filled tiles. A nonfinite result or maximum absolute error above `1e-10` returns status 1. Each JSON entry includes per-output errors, so a failed comparison can be inspected separately. These small cases check numerical correctness. They do not measure hardware throughput.

![Tiled and causal attention demo from v1.0](docs/demo.gif)

- Exact attention softmax(Q K^T / sqrt(d_k) + M) V with multi-head, GQA / MQA, causal, sliding-window and attention-sink masks.
- RoPE pair rotations with long-context decay curves and NTK-aware / YaRN frequency scaling from 4K to 128K context.
- FlashAttention-style tiling with online softmax, optional reconstruction of attention weights and analytical SRAM and HBM estimates.
- Diagnostics: attention entropy, effective context span (90% mass), KV-cache footprint (MiB / GiB at any sequence length) and Flash vs standard HBM I/O reduction.
- Dark ML-research renderer with glowing attention maps, tile diagrams, decay curves, a telemetry strip and a compact HUD.

## Check a long sliding window

```sh
attnlab verify --seed 7 --stream-length 131072 --json reports/stream.json
```

This optional check adds one synthetic head of width 16 with a causal
window of 17 and four sink keys. It computes every output, checks all rows
for finite values and compares selected rows to an independent scalar sum.
The report lists the checked indices, maximum absolute error and tile counts.
The comparison uses the same `1e-10` tolerance as the small tests. The CLI
accepts 1 to 131,072 positions. The full boolean mask alone would occupy
16 GiB at the upper end. `dense_mask_bytes` estimates this hypothetical
allocation. It does not measure peak memory.

For your own arrays, pass the pattern directly instead of constructing a
dense mask first.

```python
from attnlab import flash_attention
import numpy as np

rng = np.random.default_rng(7)
q, k, v = (rng.standard_normal((4096, 16)) for _ in range(3))
out, weights, stats = flash_attention(
    q, k, v, causal=True, window=17, sinks=4, block_q=32, block_k=64,
    return_weights=False, record_tiles=False,
)
assert weights is None and not stats.tiles
print(out.shape, stats.computed_tiles, stats.skipped_tiles)
```

With both diagnostics off, only blocks intersecting the window or sink
prefix are visited. An additional boolean `mask` can further restrict the
allowed pairs. Tiling preserves the bottom-right alignment for unequal
query and key lengths. Q, K, V and the complete output still reside in
memory. Enabling weights or a full trace can restore quadratic storage.

The sliding-window panel keeps its dense visual comparison. Its
`streaming_cache_bytes` and **STREAM KV** estimate the retained KV state
after eviction. At the defaults this is 20 tokens or 1.25 MiB, compared
with 128 tokens or 8 MiB for the unbounded `kv_cache_bytes` value.
`effective_span` uses the fraction of mass represented in each row and
accumulates in float64, including when given fp16 weights.

## Presets

| Preset | What it shows |
| --- | --- |
| `causal-gpt-heads` | Causal decoder heads: previous-token, induction, attention-sink and local band patterns |
| `rope-long-context` | RoPE relative-distance decay, base 10k vs NTK-aware vs YaRN x32, with pair-rotation dials |
| `flash-tiling-sram` | 256x256 FlashAttention tiles over a 2048-token causal matrix, error map and HBM traffic bars (12x reduction) |
| `gqa-kv-compression` | MHA vs GQA (8:1) vs MQA KV-cache scaling up to 128K tokens |
| `sliding-window-sink` | Sliding window plus initial sink tokens with exact counts of allowed causal pairs |
| `bidirectional-vit-patch` | 14x14 Vision-Transformer patch attention with global semantic clustering |

![Examples from the original v1.0 release](docs/proof-sheet.png)

The example images above are from v1.0. Rebuild the panels with the commands below for the current metrics and layout.

## Install

```bash
pip install git+https://github.com/proofgauge/attnlab
```

## CLI

```bash
attnlab list
attnlab analyze --preset flash-tiling-sram --json flash.json
attnlab render --preset sliding-window-sink --window 8 --out window.png
attnlab sheet --out examples/proof-sheet.png
attnlab demo --out examples/demo.gif
attnlab studio --port 8765
```

Overrides for `analyze` / `render`: `--seq-len`, `--heads`, `--temperature`, `--window`.

### Read a small window heatmap

Export the picture and the counts for a 32-by-32 example.

```sh
attnlab render --preset sliding-window-sink --seq-len 32 --heads 2 --window 3 \
  --out examples/window.png --json examples/window.json
python -m pytest tests/test_heatmap_exports.py
```

Rows are queries and columns are keys, both starting at zero. The amber
bar marks the first four keys. Each query can also use its current key and
the previous two. A key in both groups counts once, and future keys stay
hidden. The first seven rows contain 1 through 7 visible cells. Each of
the remaining 25 rows contains 7. That gives **203 allowed pairs out of
528 causal pairs**, leaving 821 masked cells in the full square.

The map averages the two heads and scales colors against the largest
visible weight. The glow is decorative. Masked cells keep RGB (9, 10, 17)
in the full-size PNG, and the sink label sits outside the matrix. Read
the JSON counts when resizing or compressing the image, since resampling
can mix neighboring colors. The bottom strip plots the mass on the four
sink keys and the map's row entropy divided by its peak. The chart to the
right illustrates how pair counts scale at longer sequence lengths.

## Studio

`attnlab studio` serves a dark local console on `http://127.0.0.1:8765` with a preset selector, sliders for **Sequence Length**, **Heads**, **Temperature** and **Window Size**, live telemetry JSON, and one-click **PNG** and **JSON** export.

In **Vision Transformer Patches**, the **Patch Grid** slider changes the
side length. One right-arrow press takes a 14 × 14 grid to 15 × 15. The
preview, download URLs and JSON all use 225 patches. To reproduce that
selection on the command line, use `--seq-len 225`. In **Sliding Window +
Attention Sink**, shortening the sequence also caps the window size.

Both exports keep Studio open with the current sliders and preview. For
example, **Sliding Window + Attention Sink** suggests
`attnlab-sliding-window-sink.png` and `attnlab-sliding-window-sink.json`.
Your browser may rename a file if a copy already exists. Editing a control
clears both links and filenames until the preview and telemetry are ready.
If analysis fails, adjust the settings and choose **Analyze** to retry.

## Python API

```python
import numpy as np
from attnlab import analyze, flash_attention, scaled_dot_product_attention

rng = np.random.default_rng(0)
q, k, v = (rng.standard_normal((256, 64)) for _ in range(3))
out_std, _ = scaled_dot_product_attention(q, k, v)
out_flash, _, stats = flash_attention(q, k, v, block_q=64, block_k=64)
print(np.max(np.abs(out_std - out_flash)), stats.reduction)

# Keep the output without the NxN diagnostic matrix or the per-tile trace.
output, weights, stats = flash_attention(q, k, v, return_weights=False, record_tiles=False)
assert weights is None and not stats.tiles
np.testing.assert_allclose(output, out_std, atol=1e-10)

print(analyze("gqa-kv-compression", heads=12).telemetry())
```

## Reading the output

- **Masks.** Boolean `True` allows a key. Query rows align with the end of the key sequence. For four queries and two keys, the first two causal rows have no valid keys. They return zero weights, output, entropy and span. A window of `W` includes the current position and up to `W-1` neighbors on each permitted side. Initial sink keys respect causality.
- **Grouped heads.** In the GQA example, the number of query heads per KV head is the largest divisor of the requested head count up to eight. With 12 query heads this yields six queries per KV head and two KV heads. At 131,072 tokens with 32 layers, width 128, fp16 and batch one, the MHA, grouped and single-head caches use **24, 4 and 2 GiB** respectively. The bottom graph shows mean attention entropy per query on synthetic inputs. It cannot predict trained-model quality.
- **Traffic.** For query length `N`, key length `K`, combined query and value width `D` and element size `b`, the dense estimate is `b × ((N+K)D + 4NK)` bytes. Tiled traffic is `b × (N+S)D` where `S` counts the K/V rows read across all active tiles. A partially masked tile reads all its rows. The displayed SRAM estimate counts Q, K, V and one score tile at the configured precision. It excludes accumulators, normalization state and diagnostic arrays. The 8K curve models dense attention. The preset's measured tile coverage uses a causal mask.
- **Sequence length.** The visualization presets bound the size of the matrix they display. The ViT example uses a square grid of patches. Use `seq_len` in JSON to check the actual length. The window comparison counts allowed pairs in the mask. Its NumPy implementation still forms a dense matrix.

### Changes from v1.0

Use positive, finite temperatures and boolean masks. `flash_attention` still returns three values by default. `kv_cache_bytes` gives the exact byte count. For compatibility, `kv_cache_mb` and `kv_cache_mb_at_128k` still use binary MiB. `kv_heads` now follows the active configuration. In the RoPE-only preset, `attention_entropy_nats` and `effective_context_span` are `null` because no attention distribution is sampled. `uniform_entropy_bound_nats` reports the theoretical upper bound. Kernel values are evaluated at the exact labeled distances.

## License

MIT

### Checking Studio menus

To test the native menu colors, form labels and preview at eight window widths,
start Studio on loopback and pass its printed URL to the test. Run this from
the repository root with Node.js, Playwright and its Chromium browser installed
for testing. The test changes the patch grid with the keyboard, checks both
suggested filenames and compares the downloaded window image and JSON with
the displayed results. It also checks that the page and settings survive each
download.

```sh
node tests/check-studio.cjs http://127.0.0.1:8765/
```

Set `STUDIO_BROWSER` to `webkit` or `firefox` to use that Playwright browser.
With Node.js on your path, `python -m pytest tests/test_download_links.py`
checks attachment headers and runs the embedded script with simulated
responses, including a late result and a failed request. This test uses no
network or browser.

## Saving images and reports

Use separate filenames for the image and its optional JSON report. On
`render` and `analyze`, `--json` rejects image extensions recognized by Pillow
to protect a previous slide from an accidental overwrite. The CLI checks
both destinations before drawing. It rejects directories, links and overlapping
paths. It creates missing parent directories and writes temporary files beside
each destination. An interrupted image write leaves the previous file intact.

With both outputs enabled, the CLI publishes the report last. If that replacement
fails, it tries to restore the previous image or remove the new one. A failed
restore leaves the backup at the path shown in the error. Allow space for the
new files and a copy of the existing image. The two replacements are separate
filesystem operations. Avoid concurrent writers. A power loss can interrupt the pair.

GIF previews distribute delays across the available frames in 10 ms increments.
For example, a one-second preview at 24 fps uses 40 ms and 50 ms delays for
a total of 1,000 ms. Identical consecutive frames may be combined. A viewer
can impose its own minimum delay. The accepted rate is 1 to 100 fps.

Run the focused checks with `python -m pytest -q tests/test_render_delivery.py tests/test_gif_schedule.py`.
