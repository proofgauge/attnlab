// Run this against a local Studio with Playwright installed for testing.
const assert = require("node:assert/strict");
const { chromium, firefox, webkit } = require("playwright");

function studioState(page) {
  return page.evaluate(() => ({
    url: location.href,
    preview: document.querySelector("#view").src,
    telemetry: document.querySelector("#tele").textContent,
    fields: [...document.querySelectorAll("select, input")].map(el => [el.id, el.value, el.disabled]),
  }));
}

async function download(page, id, expectedName) {
  const before = await studioState(page);
  assert.equal(await page.locator(id).getAttribute("download"), expectedName);
  const [file] = await Promise.all([page.waitForEvent("download"), page.locator(id).click()]);
  assert.equal(file.suggestedFilename(), expectedName);
  const stream = await file.createReadStream();
  const chunks = [];
  for await (const chunk of stream) chunks.push(chunk);
  assert.deepEqual(await studioState(page), before, expectedName + " changed the Studio page or settings");
  return Buffer.concat(chunks);
}

async function checkMatrix(page, root) {
  await page.locator("#preset").selectOption("bidirectional-vit-patch");
  const length = page.locator("#seq_len");
  assert.equal(await length.inputValue(), "14");
  await length.press("ArrowRight");
  await page.waitForFunction(() => document.querySelector("#json").hasAttribute("href") &&
    JSON.parse(document.querySelector("#tele").textContent).seq_len === 225);
  assert.equal(await page.locator("#v_seq_len").textContent(), "15 × 15 = 225");
  const grid = new URL(await page.locator("#json").getAttribute("href"), root);
  assert.equal(grid.searchParams.get("seq_len"), "225");
  assert.equal(grid.searchParams.has("window"), false);
  for (const ext of ["png", "json"]) {
    assert.equal(await page.locator("#" + ext).getAttribute("download"), "attnlab-bidirectional-vit-patch." + ext);
  }

  await page.locator("#preset").selectOption("sliding-window-sink");
  const disabled = await page.evaluate(() => {
    for (const [id, value] of [["seq_len", 32], ["heads", 2], ["window", 3]]) {
      const input = document.getElementById(id);
      input.value = value;
      input.dispatchEvent(new Event("input", { bubbles: true }));
    }
    return ["png", "json"].every(id => {
      const link = document.getElementById(id);
      return !link.hasAttribute("href") && !link.hasAttribute("download") &&
        link.getAttribute("aria-disabled") === "true";
    });
  });
  assert.ok(disabled, "Changing a slider must invalidate both downloads");
  assert.equal(await page.locator("#window").getAttribute("max"), "32");
  await page.locator("#run").click();
  await page.waitForFunction(() => document.querySelector("#json").hasAttribute("href"));
  const shown = JSON.parse(await page.locator("#tele").textContent());
  assert.equal(shown.seq_len, 32);
  assert.equal(shown.window, 3);
  assert.equal(shown.heads, 2);
  assert.equal(shown.allowed_pairs, 203);
  assert.equal(shown.causal_pairs, 528);
  const preview = new URL(await page.locator("#view").getAttribute("src"), root);
  for (const id of ["#png", "#json"]) {
    const target = new URL(await page.locator(id).getAttribute("href"), root);
    assert.equal(target.searchParams.get("download"), "1");
    target.searchParams.delete("download");
    assert.equal(target.search, preview.search);
  }
  const report = JSON.parse((await download(page, "#json", "attnlab-sliding-window-sink.json")).toString("utf8"));
  assert.deepEqual(report, shown);
  const png = await download(page, "#png", "attnlab-sliding-window-sink.png");
  assert.equal(png.readUInt32BE(16), 960);
  assert.equal(png.readUInt32BE(20), 540);
  // Compare the decoded download against every pixel of the displayed image.
  const match = await page.evaluate(async encoded => {
    const image = new Image();
    image.src = "data:image/png;base64," + encoded;
    await image.decode();
    const canvas = document.createElement("canvas");
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    const ctx = canvas.getContext("2d", {willReadFrequently:true});
    function pixels(source) {
      ctx.drawImage(source, 0, 0);
      return ctx.getImageData(0, 0, canvas.width, canvas.height).data;
    }
    const wanted = pixels(document.querySelector("#view"));
    return pixels(image).every((v, i) => v === wanted[i]);
  }, png.toString("base64"));
  assert.ok(match, "Preview and exported PNG differ");
}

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
    await checkMatrix(page, root);
    assert.deepEqual(errors, []);
    const schemes = await page.locator("select").evaluateAll(fields =>
      fields.map(field => getComputedStyle(field).colorScheme));
    assert.ok(schemes.length > 0, "Expected a native menu");
    assert.ok(schemes.every(s => s.split(" ").includes("dark")),
      "Use a dark native menu background with the light Studio text");
    console.log(engine + " Studio passed at eight widths with matching PNG and JSON exports");
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
