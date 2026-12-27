"""Zero-dependency dark-mode local web studio for attnlab."""

from __future__ import annotations

import io
import json
import math
import threading
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from attnlab.presets import PRESET_ORDER, analyze, list_presets
from attnlab.renderer import compose_panel

_CACHE: OrderedDict[tuple, object] = OrderedDict()
_LOCK = threading.Lock()


def _num(qs: dict, key: str, cast, lo, hi):
    if key not in qs or qs[key][0] == "":
        return None
    try:
        v = cast(float(qs[key][0]))
    except (ValueError, OverflowError):
        return None
    return max(lo, min(hi, v)) if math.isfinite(v) else None


def parse_params(qs: dict) -> dict:
    preset = qs.get("preset", ["causal-gpt-heads"])[0]
    if preset not in PRESET_ORDER:
        preset = "causal-gpt-heads"
    return {
        "preset_id": preset,
        "seq_len": _num(qs, "seq_len", int, 16, 2048),
        "heads": _num(qs, "heads", int, 1, 32),
        "temperature": _num(qs, "temperature", float, 0.1, 5.0),
        "window": _num(qs, "window", int, 1, 256),
    }


def get_result(p: dict):
    key = (p["preset_id"], p["seq_len"], p["heads"], p["temperature"], p["window"])
    with _LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
        # Rendering and telemetry arrive in parallel for the same input.
        # Serialize cache misses to avoid duplicate large attention maps.
        res = analyze(**p)
        _CACHE[key] = res
        while len(_CACHE) > 2:
            _CACHE.popitem(last=False)
        return res


def build_studio_html() -> str:
    options = "\n".join(
        f'<option value="{s.preset_id}">{s.title} ({s.preset_id})</option>' for s in list_presets()
    )
    defaults = {
        s.preset_id: {
            "seq_len": s.seq_len,
            "kind": s.kind,
            "heads": s.n_heads,
            "temperature": s.temperature,
            "window": s.window or 16,
        }
        for s in list_presets()
    }
    return (
        """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>attnlab studio</title>
<style>
:root { color-scheme: dark; }
 :root { --bg:#05060b; --panel:#0a0c14; --border:#262c40; --text:#e4ecfa; --muted:#808ca6; --accent:#3ce6ff; --amber:#ffaa46; }
 * { box-sizing:border-box; }
 body { margin:0; font-family: ui-monospace, Menlo, monospace; background:var(--bg); color:var(--text); }
 header { padding:14px 22px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; }
 header h1 { margin:0; font-size:16px; letter-spacing:.1em; } header span { color:var(--accent); font-size:12px; }
 main { display:grid; grid-template-columns:300px 1fr; gap:16px; padding:16px 22px; max-width:1460px; margin:0 auto; }
 .panel { min-width:0; background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; }
 label { display:flex; justify-content:space-between; font-size:12px; color:var(--muted); margin-top:14px; }
 label strong { color:var(--accent); }
 select, input[type=range] { width:100%; margin-top:6px; }
 select { background:#06070d; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:7px; }
 input[type=range] { accent-color: var(--amber); }
 .row { display:flex; gap:8px; }
 button, a.btn { margin-top:14px; flex:1; text-align:center; padding:9px; background:#10162a; color:var(--accent); border:1px solid var(--accent); border-radius:6px; cursor:pointer; font-family:inherit; font-weight:bold; text-decoration:none; font-size:12px; }
 .preview img { width:100%; border-radius:8px; border:1px solid var(--border); display:block; background:#000; }
 #status { font-size:11px; color:var(--muted); margin-top:10px; }
 pre { font-size:11px; color:var(--muted); white-space:pre-wrap; max-height:260px; overflow:auto; }
 a.btn[aria-disabled=true] { opacity:.5; pointer-events:none; }
 pre { overflow-wrap:anywhere; }
 @media (max-width:760px) {
   main { grid-template-columns:minmax(0,1fr); padding:12px; }
   header span { display:none; }
   pre { max-height:125px; }
 }
</style></head><body>
<header><h1>ATTNLAB STUDIO</h1><span>Self-Attention &middot; RoPE &middot; KV-Cache &middot; FlashAttention Tiling</span></header>
<main>
 <section class="panel">
  <label for="preset">Preset</label>
  <select id="preset">"""
        + options
        + """</select>
  <label for="seq_len"><span id="seq_label">Sequence Length</span><strong id="v_seq_len"></strong></label>
  <input id="seq_len" type="range" min="16" max="2048" step="1"/>
  <label for="heads">Heads <strong id="v_heads"></strong></label>
  <input id="heads" type="range" min="1" max="32" step="1"/>
  <label for="temperature">Temperature <strong id="v_temperature"></strong></label>
  <input id="temperature" type="range" min="0.1" max="5" step="0.1"/>
  <label for="window">Window Size <strong id="v_window"></strong></label>
  <input id="window" type="range" min="1" max="256" step="1"/>
  <div class="row"><button id="run">Analyze</button></div>
  <div class="row"><a class="btn" id="png" aria-disabled="true">Export PNG</a><a class="btn" id="json" aria-disabled="true">Export JSON</a></div>
  <div id="status" role="status">Ready.</div>
  <pre id="tele"></pre>
 </section>
 <section class="panel preview"><img id="view" alt="attnlab preview"/></section>
</main>
<script>
const D = """
        + json.dumps(defaults)
        + """;
const $ = (id) => document.getElementById(id);
const K = ["seq_len","heads","temperature","window"];
function isGrid() { return D[$("preset").value].kind === "vit"; }
function sync() {
  const size = Number($("seq_len").value);
  const win = $("window");
  win.max = win.disabled ? 256 : size;
  if (Number(win.value) > Number(win.max)) win.value = win.max;
  for (const k of K) $("v_"+k).textContent = $(k).disabled ? "Not used" : $(k).value;
  if (isGrid()) {
    $("v_seq_len").textContent = size + " × " + size + " = " + size * size;
    $("seq_len").setAttribute("aria-valuetext", size + " by " + size + " patches");
  } else {
    $("seq_len").removeAttribute("aria-valuetext");
  }
}
function query() {
  const o = {preset:$("preset").value};
  for (const k of K) if (!$(k).disabled) o[k] = $(k).value;
  // The patch slider moves one whole grid side at a time. All URLs use token counts.
  if (isGrid()) o.seq_len = Number(o.seq_len) ** 2;
  return new URLSearchParams(o).toString();
}
function loadDefaults() {
  const d = D[$("preset").value];
  const limits = { heads:[16,160], flash:[64,2048], window:[32,256], gqa:[16,192], vit:[6,20] };
  [$("seq_len").min, $("seq_len").max] = limits[d.kind] || [16,2048];
  $("seq_label").textContent = isGrid() ? "Patch Grid" : "Sequence Length";
  $("window").disabled = d.kind !== "window";
  $("temperature").disabled = d.kind === "rope";
  for (const k of K) $(k).value = d[k];
  if (isGrid()) $("seq_len").value = Math.sqrt(d.seq_len);
  sync();
}
let revision = 0;
function disableExports() {
  for (const k of ["png", "json"]) {
    $(k).removeAttribute("href");
    $(k).removeAttribute("download");
    $(k).setAttribute("aria-disabled", "true");
  }
}
function invalidate() {
  revision++;
  disableExports();
  $("status").textContent = "Parameters changed. Release the slider to update.";
}
async function run() {
  sync();
  invalidate();
  const request = revision;
  const preset = $("preset").value;
  $("status").textContent = "Computing attention on CPU...";
  const q = query(), t0 = performance.now();
  const img = new Image();
  img.alt = $("preset").selectedOptions[0].textContent;
  img.src = "/api/render?" + q;
  try {
    const [data] = await Promise.all([
      fetch("/api/telemetry?" + q).then(r => {
        if (!r.ok) throw new Error("No telemetry");
        return r.json();
      }),
      img.decode()
    ]);
    if (request !== revision) return;
    img.id = "view";
    $("view").replaceWith(img);
    $("tele").textContent = JSON.stringify(data, null, 1);
    $("seq_len").value = isGrid() ? Math.sqrt(data.seq_len) : data.seq_len;
    if (data.window) $("window").value = data.window;
    sync();
    $("png").href = "/api/render?download=1&" + q;
    $("json").href = "/api/telemetry?download=1&" + q;
    for (const k of ["png", "json"]) {
      $(k).setAttribute("download", "attnlab-" + preset + "." + k);
      $(k).removeAttribute("aria-disabled");
    }
    $("status").textContent = "Done in " + ((performance.now()-t0)/1000).toFixed(1) + " s";
  } catch {
    if (request !== revision) return;
    disableExports();
    $("status").textContent = "Analysis failed. Adjust the settings and retry.";
    $("view").removeAttribute("src");
    $("tele").textContent = "";
  }
}
$("preset").onchange = () => { loadDefaults(); run(); };
for (const k of K) { $(k).oninput = () => { invalidate(); sync(); }; $(k).onchange = run; }
$("run").onclick = run;
loadDefaults(); run();
</script></body></html>"""
    )


def make_handler():
    html_bytes = build_studio_html().encode("utf-8")

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args) -> None:  # quiet
            pass

        def _send(self, body: bytes, ctype: str, filename: str | None = None) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html"):
                self._send(html_bytes, "text/html; charset=utf-8")
                return
            if parsed.path in ("/api/render", "/api/telemetry", "/api/analyze"):
                p = parse_params(qs)
                res = get_result(p)
                if parsed.path == "/api/render":
                    img = compose_panel(res, 960, 540)
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    name = f"attnlab-{p['preset_id']}.png" if "download" in qs else None
                    self._send(buf.getvalue(), "image/png", name)
                    return
                body = json.dumps(res.telemetry(), indent=2, allow_nan=False).encode("utf-8")
                name = f"attnlab-{p['preset_id']}.json" if "download" in qs else None
                self._send(body, "application/json", name)
                return
            if parsed.path == "/api/presets":
                self._send(json.dumps(list(PRESET_ORDER)).encode(), "application/json")
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return StudioHandler


def serve_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = ThreadingHTTPServer((host, port), make_handler())
    print(f"attnlab studio listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
