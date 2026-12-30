// Rasterize the framework logos used in the benchmark charts to 128 px PNGs
// with a transparent background.
//
//   cd /tmp/shot && node /home/claude/polis-harness/bench/logos/make_logos.mjs
//
// Needs a Node folder with puppeteer-core and @sparticuz/chromium installed
// (run it from that folder so the imports resolve). Sources: the MIT-licensed
// @lobehub/icons-static-svg package in studio/node_modules (the logos
// themselves are trademarks of their owners; see NOTICE.md). Polis's owl,
// studio/public/glaux.png, is resized by bench/logos/make_logos.py instead.
import chromium from "@sparticuz/chromium";
import puppeteer from "puppeteer-core";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, "..", "..");
const icons = path.join(repo, "studio", "node_modules", "@lobehub", "icons-static-svg", "icons");
const SIZE = 128;
const LOGOS = {
  langgraph: "langgraph-color.svg",
  autogen: "microsoft-color.svg",   // AutoGen is a Microsoft project
  crewai: "crewai-color.svg",
  agents: "openai.svg",             // OpenAI Agents SDK
};

const browser = await puppeteer.launch({ executablePath: await chromium.executablePath(), args: chromium.args,
                                         headless: true });
const page = await browser.newPage();
await page.setViewport({ width: SIZE, height: SIZE, deviceScaleFactor: 1 });
for (const [name, file] of Object.entries(LOGOS)) {
  let svg = readFileSync(path.join(icons, file), "utf8");
  svg = svg.replace(/height="1em"/, `height="${SIZE}"`).replace(/width="1em"/, `width="${SIZE}"`);
  // monochrome icons use currentColor: draw them in near-black
  const html = `<html><body style="margin:0;background:transparent;color:#191919">${svg}</body></html>`;
  await page.setContent(html, { waitUntil: "load" });
  const out = path.join(here, `${name}.png`);
  await page.screenshot({ path: out, omitBackground: true, clip: { x: 0, y: 0, width: SIZE, height: SIZE } });
  console.log("wrote", out);
}
await browser.close();
