"""Studio attachment names and link lifetime, without a browser or server."""

import io
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from PIL import Image

from attnlab import studio


@pytest.mark.parametrize(("route", "ext"), [("render", "png"), ("telemetry", "json")])
def test_studio_attachment_names(monkeypatch, route, ext):
    monkeypatch.setattr(studio, "get_result", lambda _: SimpleNamespace(telemetry=dict))
    monkeypatch.setattr(studio, "compose_panel", lambda *_: Image.new("RGB", (1, 1)))
    handler = studio.make_handler()
    for preset in studio.PRESET_ORDER:
        request = object.__new__(handler)
        request.path = f"/api/{route}?download=1&preset={preset}"
        request.request_version = "HTTP/1.1"
        request.requestline = f"GET {request.path} HTTP/1.1"
        request.command = "GET"
        request.wfile = io.BytesIO()
        request.do_GET()
        headers = request.wfile.getvalue().split(b"\r\n\r\n", 1)[0].decode("ascii")
        expected = f'Content-Disposition: attachment; filename="attnlab-{preset}.{ext}"'
        assert expected in headers.split("\r\n")


def test_actual_studio_script_clears_and_restores_both_downloads():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required to run the embedded Studio script")
    script = studio.build_studio_html().split("<script>", 1)[1].split("</script>", 1)[0]
    probe = r"""
const assert = require("node:assert/strict");
const elements = {}, pending = [];
class Element {
  setAttribute(name, value) { this[name] = String(value); }
  removeAttribute(name) { delete this[name]; }
  replaceWith(image) { elements.view = image; }
  decode() { return Promise.resolve(); }
}
const get = id => elements[id] ??= new Element();
const preset = get("preset");
preset.value = "causal-gpt-heads";
preset.selectedOptions = [{textContent: "Example"}];
require("node:vm").runInNewContext(require("node:fs").readFileSync(0, "utf8"), {
  document: {getElementById: get}, Image: Element, URLSearchParams,
  performance: {now: () => 0},
  fetch: url => new Promise(resolve => pending.push({url, resolve})),
});
function disabled() {
  for (const ext of ["png", "json"]) {
    assert.equal(get(ext).href, undefined);
    assert.equal(get(ext).download, undefined);
    assert.equal(get(ext)["aria-disabled"], "true");
  }
}
function ready() {
  const query = get("view").src.split("?")[1];
  assert.equal(new URLSearchParams(query).get("preset"), preset.value);
  for (const [ext, route] of [["png", "render"], ["json", "telemetry"]]) {
    assert.equal(get(ext).href, "/api/" + route + "?download=1&" + query);
    assert.equal(get(ext).download, "attnlab-" + preset.value + "." + ext);
    assert.equal(get(ext)["aria-disabled"], undefined);
  }
}
async function finish(request, ok = true) {
  const params = new URLSearchParams(request.url.split("?")[1]);
  request.resolve({ok, json: () => ({seq_len: Number(params.get("seq_len"))})});
  await new Promise(resolve => setImmediate(resolve));
}
(async () => {
  disabled();
  await finish(pending.shift());
  ready();
  preset.value = "bidirectional-vit-patch";
  preset.onchange();
  disabled();
  const stale = pending.shift();
  preset.value = "sliding-window-sink";
  preset.onchange();
  await finish(pending.shift());
  ready();
  await finish(stale);
  ready();
  get("seq_len").value = "32";
  get("seq_len").oninput();
  disabled();
  get("seq_len").onchange();
  disabled();
  await finish(pending.shift(), false);
  assert.match(get("status").textContent, /failed/);
  disabled();
  get("run").onclick();
  await finish(pending.shift());
  ready();
  assert.match(get("json").href, /[?&]seq_len=32&/);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    subprocess.run([node, "-e", probe], input=script, text=True, check=True, timeout=30)
