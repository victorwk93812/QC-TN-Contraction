// report_figs.mjs — export slide figures for the report as PNGs, straight from the built deck (nothing is redrawn).
//   node export/report_figs.mjs            → ../report/figures/<name>.png
// Requires the deck to be served:  python3 tools/serve.py 8001  (from slides/); PORT=<n> for another port.
// Each entry: [section id, selector of the figure inside it, file name]. The figure is drawn by the deck's own
// renderer from its trace (data/<id>.json), so a figure in the report shows what the slide shows.
// Rerun after a trace or a renderer changes, then rebuild the report (cd ../report && latexmk).
import { chromium } from "playwright";
import fs from "node:fs";

//   node export/report_figs.mjs beyond_    only the figures whose name contains an argument (leaves the other PNGs alone)
const ALL = [
  ["rp6", '[data-fig="forest"]', "repro_labels_forest"],            // deck slide 56, trace R6
  ["rp8", '[data-fig="copies"]', "repro_identical_plans"],          // deck slide 58, trace R8
  ["bx3", '[data-fig="breakeven"]', "beyond_break_even"],           // deck slide 62, trace X2
  ["bx4", '[data-fig="sizetrend"]', "beyond_saving_by_size"],       // deck slide 63, trace X3
  ["bx5", '[data-fig="pipeline"]', "beyond_pipeline"],              // deck slide 64, trace X4
  ["bx6", '[data-fig="predscatter"]', "beyond_predicted_measured"], // deck slide 65, trace X5
  ["bn1", '[data-fig="records"]', "beyond_records"],                // deck slide 67, trace X7
  ["bn2", '[data-fig="noiseladder"]', "beyond_noise"],              // deck slide 68, trace X8
  ["bn3", '[data-fig="limits"]', "beyond_limits"],                  // deck slide 69, trace X9
  ["bl1", '[data-fig="picks"]', "beyond_picks"],                    // deck slide 70, trace X10
  ["bl2", '[data-fig="byn"]', "beyond_by_n"],                       // deck slide 71, trace X11
  ["bl3", '[data-fig="recipe"]', "beyond_recipe"],                  // deck slide 72, trace X12
  ["lc1", '[data-fig="funnel"]', "beyond_large_range"],             // deck slide 73, trace X13
  ["lc2", '[data-fig="breakevens"]', "beyond_large_break_even"],    // deck slide 74, trace X14
  ["lc3", '[data-fig="savings"]', "beyond_large_savings"],          // deck slide 75, trace X15
  ["lcg", '[data-fig="gateorder"]', "beyond_large_gate_order"],     // deck slide 76, trace X19
  ["lc4", '[data-fig="lcscatter"]', "beyond_large_model"],          // deck slide 77, trace X16
  ["b7", '[data-fig="draws"]', "beyond_large_draws"],               // backup B7, trace X17
];
const only = process.argv.slice(2);
const FIGS = only.length ? ALL.filter(([, , name]) => only.some((a) => name.includes(a))) : ALL;
const out = "../report/figures";
fs.mkdirSync(out, { recursive: true });

const browser = await chromium.launch({ executablePath: "/usr/bin/chromium" });
const page = await browser.newPage({ viewport: { width: 1600, height: 900 }, deviceScaleFactor: 3 });
await page.goto(`http://localhost:${process.env.PORT || 8001}/deck/index.html`, { waitUntil: "networkidle" });
await page.waitForFunction(() => document.body.dataset.deckReady === "1", null, { timeout: 30000 });
for (const [id, sel, name] of FIGS) {
  await page.evaluate((id) => { const i = Reveal.getIndices(document.getElementById(id)); Reveal.slide(i.h, i.v, -1); }, id);
  await page.waitForTimeout(500);
  const fig = page.locator(`#${id} ${sel} svg`).first();
  await fig.screenshot({ path: `${out}/${name}.png` });
  const box = await fig.boundingBox();
  console.log(`${out}/${name}.png  (${id}, ${Math.round(box.width)}×${Math.round(box.height)} css px at 3×)`);
}
await browser.close();
