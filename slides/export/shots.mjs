// shots.mjs — step through the deck and save one PNG per fragment state, for review by eye.
//   node export/shots.mjs                 all slides, every fragment state
//   node export/shots.mjs 2 5 --last      deck slides 2..5, first and last state only
// Slide numbers are the deck's own (the "h.v" number shown on each slide), so s56-f01.png is deck slide 56. A Manim
// clip under a slide (press ↓) is saved as e.g. s36v2-f00.png and doesn't shift the numbers after it.
//   node export/shots.mjs progress --last   another deck (deck/progress.html) → export/out/shots-progress/
// Requires the deck to be served:  python3 tools/serve.py 8001  (from slides/); PORT=<n> for another port
import { chromium } from "playwright";
import fs from "node:fs";

const args = process.argv.slice(2);
const lastOnly = args.includes("--last");
const nums = args.filter((a) => /^\d+$/.test(a)).map(Number);
const from = nums[0] || 1, to = nums[1] || nums[0] || 9999;
const deck = args.find((a) => /^[a-z][\w-]*$/.test(a)) || "index";      // a deck name; the talk deck by default
const out = deck === "index" ? "export/out/shots" : `export/out/shots-${deck}`;
fs.mkdirSync(out, { recursive: true });

const browser = await chromium.launch({ executablePath: "/usr/bin/chromium" });
const page = await browser.newPage({ viewport: { width: 1600, height: 900 } });
const errors = [];
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
page.on("pageerror", (e) => errors.push(String(e)));
await page.goto(`http://localhost:${process.env.PORT || 8001}/deck/${deck}.html`, { waitUntil: "networkidle" });
await page.waitForFunction(() => document.body.dataset.deckReady === "1", null, { timeout: 30000 });
await page.waitForTimeout(500);

const n = await page.evaluate(() => Reveal.getSlides().length);
const report = [];
for (let h = 0; h < n; h++) {
  const at = await page.evaluate((h) => Reveal.getIndices(Reveal.getSlides()[h]), h);   // {h, v}: h + 1 is the deck number
  if (at.h + 1 < from || at.h + 1 > to) continue;
  const label = `${String(at.h + 1).padStart(2, "0")}${at.v ? `v${at.v + 1}` : ""}`;
  const nf = await page.evaluate((h) => Reveal.getSlides()[h].querySelectorAll(".fragment").length, h);
  const states = lastOnly ? [...new Set([-1, nf - 1])] : Array.from({ length: nf + 1 }, (_, i) => i - 1);
  for (const f of states) {
    await page.evaluate(([h, f]) => { const i = Reveal.getIndices(Reveal.getSlides()[h]); Reveal.slide(i.h, i.v, f); }, [h, f]);
    await page.waitForTimeout(f === states[0] ? 800 : 250);              // the first state waits out the slide transition
    const file = `${out}/s${label}-f${String(f + 1).padStart(2, "0")}.png`;
    await page.screenshot({ path: file });
    report.push(file);
  }
  // overflow check: content taller than the slide or wider than it
  const ov = await page.evaluate((h) => {
    const s = Reveal.getSlides()[h];
    // smallest text on the slide, in screen pixels (speaker notes, the act label and hidden elements aside)
    const scale = s.getBoundingClientRect().width / s.offsetWidth;
    let small = 1e9;
    const walk = document.createTreeWalker(s, NodeFilter.SHOW_TEXT);
    for (let n = walk.nextNode(); n; n = walk.nextNode()) {
      const p = n.parentElement;
      if (!n.textContent.trim() || p.closest("aside, .act-label, .katex")) continue;
      const svg = p.closest("svg"), k = svg ? svg.getBoundingClientRect().width / (svg.viewBox.baseVal.width || 1) : scale;
      small = Math.min(small, parseFloat(getComputedStyle(p).fontSize) * k);
    }
    return { h: s.scrollHeight, w: s.scrollWidth, missing: s.querySelectorAll(".bind-missing").length, small: Math.round(small * 10) / 10 };
  }, h);
  if (ov.h > 900 || ov.w > 1600 || ov.missing) console.log(`slide ${label}: height ${ov.h}, width ${ov.w}, missing binds ${ov.missing}`);
  if (args.includes("--min-text")) console.log(`slide ${label}: smallest text ${ov.small} px`);
}
console.log(`${report.length} screenshots in ${out}`);
if (errors.length) console.log("console errors:\n" + [...new Set(errors)].join("\n"));
await browser.close();
