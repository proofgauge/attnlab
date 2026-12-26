// Run this against a local Studio with Playwright installed for testing.
const assert = require("node:assert/strict");
const { chromium, firefox, webkit } = require("playwright");

async function main() {
  const root = new URL(process.argv[2]);
  assert.equal(root.protocol, "http:");
  assert.equal(root.hostname, "127.0.0.1");
  const engine = process.env.STUDIO_BROWSER || "chromium";
  const type = { chromium, firefox, webkit }[engine];
  assert.ok([chromium, firefox, webkit].includes(type), "Unsupported STUDIO_BROWSER");
  const browser = await type.launch(type === chromium ? { executablePath: process.env.CHROMIUM_PATH } : {});
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(60000);
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", route =>
      new URL(route.request().url()).origin === root.origin ? route.continue() : route.abort());
    await page.goto(root.href, { waitUntil: "domcontentloaded" });
    await page.waitForFunction(() => [...document.images].some(i => i.complete && i.naturalWidth > 0));
    for (const width of [1280, 900, 800, 768, 420, 390, 360, 320]) {
      await page.setViewportSize({ width, height: 760 });
      await page.waitForFunction(w => innerWidth === w, width);
      await page.evaluate(() => new Promise(resolve =>
        requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const view = await page.evaluate(() => {
        const fields = [...document.querySelectorAll("input:not([type=hidden]),textarea,select")];
        const missing = fields.filter(el => {
          const named = [...el.labels].some(label =>
            label.control === el && label.textContent.trim() !== "");
          return !named && !el.getAttribute("aria-label")?.trim();
        });
        const controls = [...fields, ...document.querySelectorAll("button, a[href]")];
        const outside = controls.filter(el => {
          const r = el.getBoundingClientRect();
          return r.width > 0 && (r.left < -2 || r.right > innerWidth + 2);
        });
        return {
          pageWidth: document.documentElement.scrollWidth,
          preview: Math.max(...[...document.images].map(i => i.clientWidth)),
          count: fields.length,
          unlabeled: missing.map(el => el.id),
          outside: outside.map(el => el.id || el.textContent.trim()),
        };
      });
      assert.ok(view.count > 0);
      assert.deepEqual(view.unlabeled, [], "Fields need an accessible name");
      assert.deepEqual(view.outside, [], "Controls must fit at " + width + " px");
      assert.equal(view.pageWidth, width);
      assert.ok(view.preview >= Math.min(200, width * 0.6), JSON.stringify(view));
    }
    assert.deepEqual(errors, []);
    const schemes = await page.locator("select").evaluateAll(fields =>
      fields.map(field => getComputedStyle(field).colorScheme));
    assert.ok(schemes.length > 0, "Expected a native menu");
    assert.ok(schemes.every(s => s.split(" ").includes("dark")),
      "Use a dark native menu background with the light Studio text");
    console.log("Studio passed at eight widths");
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
