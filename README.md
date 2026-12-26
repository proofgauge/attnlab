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

## Studio

`attnlab studio` serves a dark local console on `http://127.0.0.1:8765` with a preset selector, sliders for **Sequence Length**, **Heads**, **Temperature** and **Window Size**, live telemetry JSON, and one-click **PNG** and **JSON** export.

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
