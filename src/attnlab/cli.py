"""Command-line interface for attnlab."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image

from attnlab._delivery import staged
from attnlab.presets import PRESET_ORDER, analyze, list_presets
from attnlab.renderer import render_demo_gif, render_frame, render_proof_sheet
from attnlab.studio import serve_studio
from attnlab.verify import MAX_STREAM_LENGTH, verify


def _add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", default="causal-gpt-heads", choices=PRESET_ORDER, help="Preset ID")
    p.add_argument("--seq-len", type=int, default=None, help="Sequence length override")
    p.add_argument("--heads", type=int, default=None, help="Number of query heads")
    p.add_argument("--temperature", type=float, default=None, help="Softmax temperature")
    p.add_argument("--window", type=int, default=None, help="Sliding-window size")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="attnlab", description="Transformer attention, RoPE, KV-cache and FlashAttention simulator")
    parser.add_argument("--version", action="version", version="attnlab 1.0.0")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List all available presets")
    check = sub.add_parser("verify", help="Compare dense and tiled results with a scalar reference")
    check.add_argument("--seed", type=int, default=7, help="Nonnegative seed for synthetic inputs")
    check.add_argument(
        "--stream-length", type=int,
        help=f"also check selected rows of a causal window with sinks (1–{MAX_STREAM_LENGTH} tokens)",
    )
    check.add_argument("--json", help="Also save the full verification report")
    p_an = sub.add_parser("analyze", help="Run a preset and print telemetry JSON")
    _add_args(p_an)
    p_an.add_argument("--json", default=None, help="Optional path to write telemetry JSON")
    p_ren = sub.add_parser("render", help="Render a single preset panel to PNG")
    _add_args(p_ren)
    p_ren.add_argument("--out", default="attnlab.png", help="Output PNG path")
    p_ren.add_argument("--width", type=int, default=960)
    p_ren.add_argument("--height", type=int, default=540)
    p_ren.add_argument("--json", default=None, help="Optional path to write telemetry JSON")
    p_sh = sub.add_parser("sheet", help="Render the 3x2 six-preset proof sheet")
    p_sh.add_argument("--out", default="docs/proof-sheet.png")
    p_sh.add_argument("--width", type=int, default=1920)
    p_sh.add_argument("--height", type=int, default=1200)
    p_demo = sub.add_parser("demo", help="Render the animated demo GIF")
    p_demo.add_argument("--out", default="docs/demo.gif")
    p_demo.add_argument("--width", type=int, default=480)
    p_demo.add_argument("--height", type=int, default=270)
    p_demo.add_argument("--fps", type=int, default=10)
    p_demo.add_argument("--seconds", type=float, default=6.0)
    p_st = sub.add_parser("studio", help="Launch the local dark-mode web studio")
    p_st.add_argument("--host", default="127.0.0.1")
    p_st.add_argument("--port", type=int, default=8765)
    return parser


def _kw(args) -> dict:
    return {"seq_len": args.seq_len, "heads": args.heads, "temperature": args.temperature, "window": args.window}


def _save_report(path: str, text: str) -> None:
    dest = Path(path)
    with staged(dest) as files:
        files[dest].write_text(text + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args, parser)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


def _run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.command == "verify":
        if args.seed < 0:
            parser.error("seed must be nonnegative")
        if args.stream_length is not None and not 1 <= args.stream_length <= MAX_STREAM_LENGTH:
            parser.error(f"--stream-length must be between 1 and {MAX_STREAM_LENGTH}")
        report = verify(args.seed, stream_length=args.stream_length)
        text = json.dumps(report, indent=2, allow_nan=False)
        if args.json:
            _save_report(args.json, text)
        print(text)
        return 0 if report["passed"] else 1
    if args.command in ("analyze", "render"):
        if args.json is not None:
            suffix = Path(args.json).suffix.lower()
            if not args.json or (suffix and suffix != ".json" and suffix in Image.registered_extensions()):
                parser.error("--json needs a report filename, such as metrics.json")
        for key, value in _kw(args).items():
            if value is not None and (value <= 0 or not math.isfinite(value)):
                parser.error(f"--{key.replace('_', '-')} must be finite and positive")
    if args.command == "list":
        for s in list_presets():
            print(f"{s.preset_id:<26} N={s.seq_len:<5} H={s.n_heads:<3} {s.title} - {s.subtitle}")
        return 0
    if args.command == "analyze":
        text = json.dumps(analyze(args.preset, **_kw(args)).telemetry(), indent=2, allow_nan=False)
        if args.json:
            _save_report(args.json, text)
        print(text)
        return 0
    if args.command == "render":
        out = Path(args.out)
        report = Path(args.json) if args.json else None
        with staged(out, report) as files:
            img, res = render_frame(args.preset, width=args.width, height=args.height, **_kw(args))
            img.save(files[out])
            if report is not None:
                payload = json.dumps(res.telemetry(), indent=2, allow_nan=False)
                files[report].write_text(payload + "\n", encoding="utf-8")
        print(f"wrote {out}")
        return 0
    if args.command == "sheet":
        out = Path(args.out)
        with staged(out) as files:
            render_proof_sheet(args.width, args.height).save(files[out])
        print(f"wrote {out}")
        return 0
    if args.command == "demo":
        out = render_demo_gif(args.out, width=args.width, height=args.height, fps=args.fps, seconds=args.seconds)
        print(f"wrote {out}")
        return 0
    if args.command == "studio":
        serve_studio(args.host, args.port)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
