/* arc.js — the talk's narrative arc (F00) drawn from data/F00.json.
 * <div data-fig="arc" data-trace="F00"></div>   step k lights group k (I, II, III, deep dives, IV, reproduction, V).
 * data-static: no steps (roadmap shown whole).
 * One column per act, in the trace's order; the deep dives share one column. A box shows the act's label, title,
 * slide range and, where the trace has them, its minutes. */
(function (global) {
  "use strict";
  const { el, text, svgFor } = global.SVG;
  global.Figs = global.Figs || {};
  global.Figs.arc = (box, trace, d) => {
    const acts = trace.acts, W = 1500, H = 420;
    const svg = svgFor(box, 0, 0, W, H, "narrative arc of the talk");
    svg.classList.add("arc-svg");
    const defs = el("defs", {}, svg);
    const mid = `arrowhead-${Math.random().toString(36).slice(2, 8)}`;      // unique per instance (the arc is on two slides)
    const mk = el("marker", { id: mid, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 z", fill: "var(--muted-2)" }, mk);
    const isDD = (a) => a.id.startsWith("DD");
    const dds = acts.filter(isDD);
    const cols = [];                                  // an act, or null for the deep-dive column
    acts.forEach((a) => { if (!isDD(a)) cols.push(a); else if (!cols.includes(null)) cols.push(null); });
    const gap = 32, bw = (W - 20 - gap * (cols.length - 1)) / cols.length;
    cols.forEach((a, c) => {
      const x = 10 + c * (bw + gap);
      if (a) {
        const g = el("g", { "data-lit": a.group }, svg);
        el("rect", { x, y: 100, width: bw, height: 210, rx: 12, class: "s-box" }, g);
        text(g, x + 14, 136, a.label, "act-num");
        wrap(g, a.title, x + 14, 170, bw - 26, "act-title");
        text(g, x + 14, a.minutes == null ? 298 : 276, `slides ${a.first}–${a.last}`, "act-meta");
        if (a.minutes != null) text(g, x + 14, 298, `${a.minutes} min`, "act-meta");
      } else {
        dds.forEach((dd, i) => {
          const g = el("g", { "data-lit": dd.group }, svg);
          const y = 5 + i * 103;
          el("rect", { x, y, width: bw, height: 94, rx: 10, class: "s-box" }, g);
          text(g, x + 12, y + 30, dd.label, "act-num");
          wrap(g, dd.title.split(":")[0], x + 12, y + 58, bw - 20, "act-meta");
        });
      }
      if (c < cols.length - 1) el("line", { x1: x + bw + 5, y1: 205, x2: x + bw + gap - 5, y2: 205, class: "arrow", "marker-end": `url(#${mid})` }, svg);
    });
    function wrap(g, str, x, y, w, cls) {
      const words = str.split(" "); let line = "", yy = y;
      words.forEach((wd) => {
        const t = line ? `${line} ${wd}` : wd;
        if (t.length * (cls === "act-title" ? 12.5 : 10.5) > w && line) { text(g, x, yy, line, cls); line = wd; yy += 25; } else line = t;
      });
      if (line) text(g, x, yy, line, cls);
    }
    return global.Figs.lit(box, null, d);
  };
})(window);
