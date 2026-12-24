# attnlab

CPU-only, MIT-licensed **Transformer attention research simulator**: scaled dot-product self-attention, Rotary Position Embeddings (RoPE), KV-cache memory and FlashAttention online-softmax tiling, in pure Python + NumPy.

![demo](docs/demo.gif)

- Exact attention softmax(Q K^T / sqrt(d_k) + M) V with multi-head, GQA / MQA, causal, sliding-window and attention-sink masks.
- RoPE pair rotations with long-context decay curves and NTK-aware / YaRN frequency scaling from 4K to 128K context.
- FlashAttention block tiling with online softmax, verified against standard attention (max error < 1e-6), with SRAM tile footprint and HBM traffic accounting.
- Diagnostics: attention entropy, effective context span (90% mass), KV-cache footprint (MB / GiB at any sequence length) and Flash vs standard HBM I/O reduction.
- Dark ML-research renderer with glowing attention maps, tile diagrams, decay curves, a telemetry strip and a compact HUD.

## Presets

| Preset | What it shows |
| --- | --- |
| `causal-gpt-heads` | Causal decoder heads: previous-token, induction, attention-sink and local band patterns |
| `rope-long-context` | RoPE relative-distance decay, base 10k vs NTK-aware vs YaRN x32, with pair-rotation dials |
| `flash-tiling-sram` | 256x256 FlashAttention tiles over a 2048-token causal matrix, error map and HBM traffic bars (12x reduction) |
| `gqa-kv-compression` | MHA vs GQA (8:1) vs MQA KV-cache scaling up to 128K tokens |
| `sliding-window-sink` | Sliding window plus initial sink tokens with bounded O(N W) compute |
| `bidirectional-vit-patch` | 14x14 Vision-Transformer patch attention with global semantic clustering |

![proof sheet](docs/proof-sheet.png)

## Install

```bash
pip install git+https://github.com/proofgauge/attnlab
```

## CLI

```bash
attnlab list
attnlab analyze --preset flash-tiling-sram --json flash.json
attnlab render --preset sliding-window-sink --window 8 --out window.png
attnlab sheet --out docs/proof-sheet.png
attnlab demo --out docs/demo.gif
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

print(analyze("gqa-kv-compression").telemetry())
```

## Notes on the models

Inputs are synthetic constructions designed to expose each mechanism (for example induction heads built from repeated motifs, or ViT patches with class-based semantic codes). They are illustrations of the mechanisms, not weights from a trained checkpoint. HBM traffic figures are analytical fp16 estimates: standard attention writes and re-reads the N x N score and probability matrices, while FlashAttention streams K and V once per query block.

## License

MIT
