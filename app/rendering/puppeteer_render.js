const fs = require("fs");
const puppeteer = require("puppeteer");

async function main() {
  const [htmlPath, outputPath] = process.argv.slice(2);
  if (!htmlPath || !outputPath) {
    throw new Error("Usage: node puppeteer_render.js input.html output.png");
  }
  const browser = await puppeteer.launch({
    headless: "new",
    args: ["--no-sandbox", "--disable-setuid-sandbox"],
  });
  const page = await browser.newPage();
  await page.setViewport({ width: 1080, height: 1350, deviceScaleFactor: 1 });
  const html = fs.readFileSync(htmlPath, "utf8");
  await page.setContent(html, { waitUntil: "networkidle0" });
  await page.screenshot({ path: outputPath, type: "png", clip: { x: 0, y: 0, width: 1080, height: 1350 } });
  await browser.close();
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
