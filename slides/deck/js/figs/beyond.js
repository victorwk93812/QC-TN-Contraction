/* beyond.js — renderers for the "beyond the paper" section (traces X1–X6, traces/fig_beyond.py).
   Every number drawn is read from the trace; the renderers only place it. */
(function (global) {
  "use strict";
  const { el, text, svgFor } = global.SVG;
  global.Figs = global.Figs || {};
  const mid = { "dominant-baseline": "central" };

  /* A base with a raised exponent (2 to the 36) or a lowered index (h with index 3), as two tspans. The font's own
     super- and subscript digits come from two different blocks and differ in size, so they aren't used. */
  function scripted(parent, x, y, base, script, cls, attrs, raise) {
    const t = el("text", Object.assign({ x, y, class: cls }, attrs || {}), parent);
    el("tspan", {}, t).textContent = base;
    el("tspan", { dy: raise ? -8 : 5, "font-size": "0.7em" }, t).textContent = script;
    return t;
  }

  /* <div data-fig="budget" data-trace="X1"></div>
     Three bars on one time axis: planning with all seven generators (one segment per generator, its median),
     one contraction of the MinFill plan, and what the best of seven saves per contraction. */
  global.Figs.budget = (box, t) => {
    const W = 1000, H = 560, m = { l: 12, r: 130 }, top = 56, barH = 84, max = 35;
    const svg = svgFor(box, 0, 0, W, H, "Planning time of the seven generators against one contraction");
    const x = (v) => m.l + (W - m.l - m.r) * v / max;
    const gA = el("g", { class: "c-axis" }, svg);
    [0, 10, 20, 30].forEach((v) => {
      el("line", { x1: x(v), y1: top - 10, x2: x(v), y2: H - 84, class: "c-grid" }, gA);
      text(gA, x(v), H - 56, `${v} s`, "c-tick", { "text-anchor": "middle" });
    });
    // planning: one segment per generator
    text(svg, m.l, top - 22, "Planning: the seven generators, one after another", "c-name", { fill: "var(--ink)" });
    let acc = 0;
    t.generators.forEach((g) => {
      const x0 = x(acc), x1 = x(acc + g.median_s);
      el("rect", { x: x0, y: top, width: Math.max(1, x1 - x0), height: barH, class: `bx-seg${g.median_s >= t.limit_s ? " is-limit" : ""}` }, svg);
      if (x1 - x0 > 90) {
        text(svg, (x0 + x1) / 2, top + 30, g.name, "c-tick", { "text-anchor": "middle", fill: "var(--ink)", ...mid });
        text(svg, (x0 + x1) / 2, top + 58, `${g.median_txt} s`, "c-tick", { "text-anchor": "middle", ...mid });
      }
      acc += g.median_s;
    });
    text(svg, x(acc) + 12, top + barH / 2, `${t.seq.median_txt} s`, "c-name", { fill: "var(--ink)", ...mid });
    const small = t.generators.filter((g) => x(g.median_s) - x(0) <= 90).map((g) => `${g.name} ${g.median_txt} s`);
    text(svg, m.l, top + barH + 30, `The four thin segments: ${small.slice(0, 2).join(", ")},`, "c-tick");
    text(svg, m.l, top + barH + 56, `${small.slice(2).join(", ")}`, "c-tick");
    // one contraction, and the saving, on the same axis
    const rows = [
      ["One contraction of the MinFill plan", t.t_mf.median_s, `${t.t_mf.median_txt} s`, "bx-contract"],
      ["What the best of seven saves per contraction", t.oracle.saving_median_s, `${t.oracle.saving_median_ms_txt} ms`, "bx-saving"],
    ];
    rows.forEach(([name, v, label, cls], i) => {
      const y = top + barH + 122 + i * 96;
      text(svg, m.l, y - 16, name, "c-name", { fill: "var(--ink)" });
      el("rect", { x: x(0), y, width: Math.max(2, x(v) - x(0)), height: 36, class: cls }, svg);
      text(svg, x(v) + 14, y + 18, label, "c-name", { fill: "var(--ink)", ...mid });
    });
    text(svg, m.l, H - 14, "Seconds, medians over the circuits. All three bars are on one scale.", "c-tick");
    return { length: 0, render() {} };
  };

  /* <div data-fig="breakeven" data-trace="X2"></div>
     One row per strategy, grouped: the benchmark's break-even number of repeats on a log axis. */
  global.Figs.breakeven = (box, t) => {
    const W = 1000, rowH = 40, headH = 40, top = 30, ax = { l: 372, r: 880 }, lo = 10, hi = 3000;
    const groups = [...new Set(t.rows.map((r) => r.group))];
    const yEnd = top + groups.length * headH + t.rows.length * rowH + 4;
    const H = yEnd + 62;
    const svg = svgFor(box, 0, 0, W, H, "Break-even repeats of each strategy against plain MinFill");
    const x = (v) => ax.l + (ax.r - ax.l) * (Math.log10(v) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo));
    const gA = el("g", { class: "c-axis" }, svg);
    [10, 100, 1000].forEach((v) => {
      el("line", { x1: x(v), y1: top, x2: x(v), y2: yEnd, class: "c-grid" }, gA);
      text(gA, x(v), yEnd + 24, v.toLocaleString("en-US"), "c-tick", { "text-anchor": "middle" });
    });
    let y = top;
    groups.forEach((g) => {
      text(svg, 0, y + headH / 2 + 4, t.groups[g], "c-label", { "font-weight": 600, ...mid, class: `c-label bx-g-${g}` });
      y += headH;
      t.rows.filter((r) => r.group === g).forEach((r) => {
        const yc = y + rowH / 2;
        text(svg, 16, yc, r.label, "c-tick", { fill: "var(--ink)", ...mid });
        el("line", { x1: ax.l, y1: yc, x2: x(r.nstar_total), y2: yc, class: `bx-stem bx-${g}` }, svg);
        el("circle", { cx: x(r.nstar_total), cy: yc, r: 8, class: `bx-dot bx-${g}` }, svg);
        text(svg, x(r.nstar_total) + 16, yc, r.nstar_txt, "c-name", { fill: "var(--ink)", ...mid });
        y += rowH;
      });
    });
    text(svg, (ax.l + ax.r) / 2, H - 8, "contractions of every circuit before the strategy is ahead of MinFill alone (log scale)", "c-tick", { "text-anchor": "middle" });
    return { length: 0, render() {} };
  };

  /* <div data-fig="sizetrend" data-trace="X3"></div>
     One dot per circuit: the best plan's relative saving against the flops of the circuit's MinFill plan.
     Bin edges as dashed lines, each bin's median as a bar with its value, the noise floor as a band. */
  global.Figs.sizetrend = (box, t) => {
    const W = 1000, H = 640, m = { l: 86, r: 24, t: 24, b: 84 }, xlo = 5, xhi = 42;
    const svg = svgFor(box, 0, 0, W, H, "Saving of the best plan against the flops of the MinFill plan");
    const X = (v) => m.l + (W - m.l - m.r) * (v - xlo) / (xhi - xlo);
    const Y = (v) => H - m.b - (H - m.t - m.b) * v;
    const gA = el("g", { class: "c-axis" }, svg);
    el("line", { x1: m.l, y1: Y(0), x2: W - m.r, y2: Y(0) }, gA);
    el("line", { x1: m.l, y1: m.t, x2: m.l, y2: Y(0) }, gA);
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
      el("line", { x1: m.l, y1: Y(v), x2: W - m.r, y2: Y(v), class: "c-grid" }, gA);
      text(gA, m.l - 10, Y(v), `${v * 100}%`, "c-tick", { "text-anchor": "end", ...mid });
    });
    const edges = t.bins.map((b) => b.lo).filter((v) => v != null);
    [10, 20, ...edges].forEach((v) => {
      el("line", { x1: X(v), y1: Y(0), x2: X(v), y2: Y(0) + 6 }, gA);
      scripted(gA, X(v), Y(0) + 30, "2", v, "c-tick", { "text-anchor": "middle" }, true);
    });
    edges.forEach((v) => el("line", { x1: X(v), y1: m.t, x2: X(v), y2: Y(0), class: "bx-edge" }, svg));
    el("rect", { x: m.l, y: Y(t.noise.floor), width: W - m.l - m.r, height: Y(0) - Y(t.noise.floor), class: "bx-noise" }, svg);
    t.points.forEach(([px, py]) => el("circle", { cx: X(px), cy: Y(py), r: 5, class: "bx-pt" }, svg));
    t.bins.forEach((b) => {
      const x0 = X(b.lo == null ? xlo : b.lo), x1 = X(b.hi == null ? xhi : b.hi);
      el("line", { x1: x0 + 3, y1: Y(b.rel_median), x2: x1 - 3, y2: Y(b.rel_median), class: "bx-median" }, svg);
      text(svg, (x0 + x1) / 2, Y(b.rel_median) - 12, `${b.rel_median_txt}%`, "c-name bx-medlabel", { "text-anchor": "middle" });
    });
    text(svg, (m.l + W - m.r) / 2, H - 14, "flops of the circuit's MinFill plan, hyperindex form", "c-label", { "text-anchor": "middle" });
    text(svg, 20, (m.t + Y(0)) / 2, "saving of the best plan", "c-label", { "text-anchor": "middle", transform: `rotate(-90 20 ${(m.t + Y(0)) / 2})` });
    return { length: 0, render() {} };
  };

  /* <div data-fig="pipeline" data-trace="X4"></div>
     The cost model's two-stage recursion on the trace's illustrative steps: a host lane (the calls) and a
     device lane (the work they issue), with the host's end, the prediction and the plain sum marked. */
  global.Figs.pipeline = (box, t) => {
    const toy = t.toy, W = 760, H = 372, m = { l: 84, r: 50 }, max = toy.additive + 1, yHost = 84, yDev = 176, bh = 48;
    const svg = svgFor(box, 0, 0, W, H, "Host and device timelines of a plan: the device finishes step k at max(F(k-1), H(k)) + w(k)");
    const x = (v) => m.l + (W - m.l - m.r) * v / max;
    text(svg, 0, 22, "An illustration: six steps, arbitrary time units.", "c-tick");
    text(svg, 0, 48, "Steps 3 and 4 keep the device busy while the host goes on issuing.", "c-tick");
    [["host", yHost], ["device", yDev]].forEach(([name, y]) => {
      text(svg, 0, y + bh / 2, name, "c-label", { "font-weight": 600, ...mid });
      el("line", { x1: m.l, y1: y + bh + 2, x2: W - m.r, y2: y + bh + 2, class: "bx-lane" }, svg);
    });
    toy.steps.forEach((s) => {
      [["host", yHost, "h"], ["device", yDev, "w"]].forEach(([key, y, letter]) => {
        const [a, b] = s[key];
        el("rect", { x: x(a) + 1, y, width: x(b) - x(a) - 2, height: bh, rx: 5, class: `bx-${key}` }, svg);
        scripted(svg, (x(a) + x(b)) / 2, y + bh / 2, letter, s.k, "c-tick", { "text-anchor": "middle", fill: "var(--ink)", ...mid }, false);
      });
      // a step is issued when the host is done with it; the device starts it then, or when it gets free
      el("path", { d: `M${x(s.host[1])},${yHost + bh + 2} L${x(s.host[1])},${yDev - 14} L${x(s.device[0])},${yDev - 14} L${x(s.device[0])},${yDev - 2}`, class: `bx-issue${s.waits ? " is-wait" : ""}` }, svg);
    });
    const marks = [[toy.host_end, "host done", "bx-mark"], [toy.pipeline, "prediction", "bx-mark is-pred"], [toy.additive, "plain sum", "bx-mark"]];
    marks.forEach(([v, name, cls]) => {
      el("line", { x1: x(v), y1: yHost - 14, x2: x(v), y2: yDev + bh + 20, class: cls }, svg);
      text(svg, x(v), yDev + bh + 44, name, cls.includes("is-pred") ? "c-name" : "c-tick", { "text-anchor": "middle", fill: "var(--ink)" });
      text(svg, x(v), yDev + bh + 68, String(v), "c-tick", { "text-anchor": "middle" });
    });
    text(svg, 0, H - 10, "Dashed connector: the step waits for the device.", "c-tick");
    return { length: 0, render() {} };
  };

  /* <div data-fig="predscatter" data-trace="X5"></div>
     Two log-log panels (dense, hyperindex): predicted against measured seconds per plan, the diagonal and ±10%. */
  global.Figs.predscatter = (box, t) => {
    const W = 1000, H = 520, pw = 400, gapW = 96, m = { l: 84, t: 62, b: 76 };
    const svg = svgFor(box, 0, 0, W, H, "Predicted against measured seconds per plan, dense and hyperindex");
    const lo = Math.log10(t.axis.lo), hi = Math.log10(t.axis.hi), ph = H - m.t - m.b;
    const unit = (e) => (e >= 0 ? `${Math.pow(10, e)} s` : `${Math.pow(10, e + 3)} ms`);
    const band = t.within_pct / 100;
    Object.keys(t.panels).forEach((key, i) => {
      const p = t.panels[key], x0 = m.l + i * (pw + gapW);
      const X = (v) => x0 + pw * (Math.log10(v) - lo) / (hi - lo);
      const Y = (v) => m.t + ph - ph * (Math.log10(v) - lo) / (hi - lo);
      const gA = el("g", { class: "c-axis" }, svg);
      el("rect", { x: x0, y: m.t, width: pw, height: ph, class: "bx-frame" }, gA);
      for (let e = lo; e <= hi; e++) {
        const v = Math.pow(10, e);
        el("line", { x1: X(v), y1: m.t, x2: X(v), y2: m.t + ph, class: "c-grid" }, gA);
        el("line", { x1: x0, y1: Y(v), x2: x0 + pw, y2: Y(v), class: "c-grid" }, gA);
        text(gA, X(v), m.t + ph + 26, unit(e), "c-tick", { "text-anchor": "middle" });
        if (e > lo) text(gA, x0 - 10, Y(v), unit(e), "c-tick", { "text-anchor": "end", ...mid });
      }
      // the lines predicted = (1 ± band) × measured, clipped to the panel
      [1 - band, 1 + band].forEach((f) => el("line", { x1: X(t.axis.lo / Math.min(f, 1)), y1: Y(t.axis.lo * Math.max(f, 1)), x2: X(t.axis.hi / Math.max(f, 1)), y2: Y(t.axis.hi * Math.min(f, 1)), class: "bx-band" }, svg));
      el("line", { x1: X(t.axis.lo), y1: Y(t.axis.lo), x2: X(t.axis.hi), y2: Y(t.axis.hi), class: "bx-diag" }, svg);
      p.points.forEach(([mx, py]) => el("circle", { cx: X(mx), cy: Y(py), r: 4.5, class: `bx-pt bx-${key}` }, svg));
      text(svg, x0, m.t - 36, `${p.name}: ${p.plans} plans`, "c-name", { fill: "var(--ink)" });
      text(svg, x0, m.t - 12, `median error ${p.median_txt}%, ${p.within_10_txt}% within ${t.within_pct}%`, "c-tick");
      text(svg, x0 + pw / 2, H - 12, "measured (mean of the repeats)", "c-label", { "text-anchor": "middle" });
    });
    text(svg, 20, m.t + ph / 2, "predicted", "c-label", { "text-anchor": "middle", transform: `rotate(-90 20 ${m.t + ph / 2})` });
    return { length: 0, render() {} };
  };
})(window);
