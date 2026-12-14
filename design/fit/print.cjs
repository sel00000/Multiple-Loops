const assert = require("node:assert/strict");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright-core");

(async () => {
  const output = path.resolve(process.argv[2] || "results/fit");
  const browser = await chromium.launch({ executablePath: process.env.CHROME, headless: true });
  try {
    const page = await browser.newPage();
    await page.goto(pathToFileURL(path.join(output, "report.html")).href);
    await page.evaluate(() => document.fonts.ready);
    assert.equal(await page.locator("img").count(), 4);
    assert.ok(await page.locator("img").evaluateAll(imgs =>
      imgs.every(img => img.naturalWidth > 0 && img.alt.length > 0)
    ));
    assert.equal(await page.locator("details tbody tr").count(), 50);
    await page.locator("summary").click();
    for (const width of [360, 768, 1280]) {
      await page.setViewportSize({ width, height: 900 });
      assert.ok(await page.evaluate(() =>
        document.documentElement.scrollWidth <= window.innerWidth + 1
      ), `screen layout overflow at ${width}px`);
    }
    await page.emulateMedia({ media: "print" });
    const layout = await page.locator("article").evaluateAll(pages =>
      pages.map(p => {
        const footer = p.querySelector("footer");
        return {
          gap: footer.getBoundingClientRect().top -
            footer.previousElementSibling.getBoundingClientRect().bottom,
          overflow: [...p.querySelectorAll("h1,h2,h3,p,td,th,figure,div,li")]
            .filter(e => e.scrollWidth > e.clientWidth + 1)
            .map(e => e.textContent.trim().slice(0, 30)),
        };
      })
    );
    console.log(layout);
    assert.equal(layout.length, 2);
    assert.ok(layout.every(s => s.gap > 6 && !s.overflow.length));
    await page.pdf({
      path: path.join(output, "report.pdf"),
      printBackground: true,
      preferCSSPageSize: true,
      tagged: true,
      outline: true,
    });
  } finally {
    await browser.close();
  }
})().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
