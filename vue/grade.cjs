const fs = require("node:fs");
const { chromium } = require("playwright");

async function grade(html) {
  const browser = await chromium.launch({ args: ["--disable-dev-shm-usage"] });
  try {
    const context = await browser.newContext({ serviceWorkers: "block" });
    const vue = fs.readFileSync(require.resolve("vue/dist/vue.global.js"));
    await context.route("**/*", async (route) => {
      const url = route.request().url();
      if (url === "https://task.invalid/") {
        await route.fulfill({ contentType: "text/html", body: html });
      } else if (/^https:\/\/(unpkg\.com\/vue@3|cdn\.jsdelivr\.net\/npm\/vue@3)(?:\.[\d.]+)?\/dist\/vue\.global(?:\.prod)?\.js(?:\?.*)?$/.test(url)) {
        await route.fulfill({ contentType: "text/javascript", body: vue });
      } else {
        await route.abort();
      }
    });
    const page = await context.newPage();
    page.setDefaultTimeout(1800);
    await page.goto("https://task.invalid/", { waitUntil: "domcontentloaded", timeout: 4500 });
    const root = page.locator("#app").first();
    const field = root.locator('input:not([type]), input[type="text"], textarea').first();
    const button = root.locator("button").first();
    const checks = {
      app: await root.count() > 0,
      input: await field.count() > 0 && await field.isVisible(),
      button: await button.count() > 0 && await button.isVisible(),
      firstItem: false,
      secondItem: false,
      preservesFirst: false,
    };
    if (checks.input && checks.button) {
      for (const [key, text] of [["firstItem", "blue marker"], ["secondItem", "red marker"]]) {
        try {
          await field.fill(text);
          await button.click();
          await root.getByText(text, { exact: false }).last().waitFor({ state: "visible" });
          checks[key] = true;
        } catch (err) {
          if (err.name !== "TimeoutError") throw err;
        }
      }
      checks.preservesFirst = checks.secondItem && checks.firstItem &&
        await root.getByText("blue marker", { exact: false }).last().isVisible();
    }
    return checks;
  } finally {
    await browser.close();
  }
}

(async () => {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  const { html } = JSON.parse(Buffer.concat(chunks));
  const result = await grade(html);
  process.stdout.write(JSON.stringify(result));
})().catch((error) => { console.error(error.message); process.exitCode = 1; });
