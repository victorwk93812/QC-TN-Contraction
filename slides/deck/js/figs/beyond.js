/* beyond.js — renderers for the "beyond the paper" section (traces X1–X19, traces/fig_beyond.py).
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

  /* <div data-fig="records" data-trace="X7"></div>
     The benchmark's three record types as boxes, each with how many there are and what it carries; an arrow from
     a record to the record it names by hash. */
  global.Figs.records = (box, t) => {
    const W = 1000, H = 400, bw = 300, gap = 50, top = 30, bh = 300;
    const svg = svgFor(box, 0, 0, W, H, "The benchmark's records: network, plan and timing, linked by content hashes");
    const defs = el("defs", {}, svg);
    const mk = el("marker", { id: "bx-rec-arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 8, markerHeight: 8, orient: "auto" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 z", fill: "var(--ink-2)" }, mk);
    const count = { network: `${t.networks} networks`, plan: `${t.plan_records.toLocaleString("en-US")} plan records`, timing: `${t.timings.toLocaleString("en-US")} timings` };
    const xOf = {};
    t.records.forEach((r, i) => {
      const x = i * (bw + gap);
      xOf[r.name] = x;
      el("rect", { x, y: top, width: bw, height: bh, rx: 12, class: "bx-rec" }, svg);
      text(svg, x + 18, top + 38, r.name, "c-name bx-rec-name");
      text(svg, x + 18, top + 66, r.per, "c-tick");
      text(svg, x + 18, top + 100, count[r.name], "c-name", { fill: "var(--ink)" });
      r.fields.forEach((f, k) => text(svg, x + 18, top + 140 + k * 30, f, "c-tick", { fill: k === 0 && i > 0 ? "var(--accent-ink)" : "var(--ink)" }));
    });
    t.links.forEach((l) => {      // from the first field of the later record back to the earlier record
      const x1 = xOf[l.from], x0 = xOf[l.to] + bw, y = top + 134;
      el("line", { x1: x1 - 3, y1: y, x2: x0 + 6, y2: y, class: "bx-rec-link", "marker-end": "url(#bx-rec-arrow)" }, svg);
      text(svg, (x0 + x1) / 2, y - 12, "hash", "c-tick", { "text-anchor": "middle" });
    });
    text(svg, 0, H - 22, `${t.distinct_plans.toLocaleString("en-US")} distinct plans: two runs that give the same steps share a hash and are timed once.`, "c-tick");
    return { length: 0, render() {} };
  };

  /* <div data-fig="noiseladder" data-trace="X8"></div>
     One row per level of noise: a bar from 0 to the 95th percentile of the difference between two numbers that
     should be equal, a tick at the median, and the resolution as a vertical line. */
  global.Figs.noiseladder = (box, t, opt = {}) => {   // data-caption="off" (the progress deck): no line under the axis
    const W = 1000, rowH = 62, top = 58, ax = { l: 16, r: 760 }, max = 0.10;
    const H = top + t.levels.length * rowH + 64;
    const svg = svgFor(box, 0, 0, W, H, "Noise by level: median and 95th percentile of the difference between equal measurements");
    const x = (v) => ax.l + (ax.r - ax.l) * v / max;
    const yEnd = top + t.levels.length * rowH;
    const gA = el("g", { class: "c-axis" }, svg);
    [0, 0.02, 0.04, 0.06, 0.08, 0.10].forEach((v) => {
      el("line", { x1: x(v), y1: top - 8, x2: x(v), y2: yEnd, class: "c-grid" }, gA);
      text(gA, x(v), yEnd + 24, `${Math.round(v * 100)}%`, "c-tick", { "text-anchor": "middle" });
    });
    text(svg, 800, top - 18, "median", "c-tick", { "font-weight": 600 });
    text(svg, 900, top - 18, "95th pct", "c-tick", { "font-weight": 600 });
    t.levels.forEach((l, i) => {
      const y = top + i * rowH;
      text(svg, ax.l, y + 18, l.label, "c-tick", { fill: "var(--ink)" });
      el("rect", { x: x(0), y: y + 28, width: Math.max(2, x(l.p95) - x(0)), height: 20, class: `bx-noisebar${l.level.startsWith("sessions") ? " is-session" : ""}` }, svg);
      el("line", { x1: x(l.median), y1: y + 24, x2: x(l.median), y2: y + 52, class: "bx-noisemed" }, svg);
      text(svg, 800, y + 38, `${l.median_txt}%`, "c-tick", { fill: "var(--ink)", ...mid });
      text(svg, 900, y + 38, `${l.p95_txt}%`, "c-name", { fill: "var(--ink)", ...mid });
    });
    // the resolution: a mark across each bar (a full-height line would run through the row labels)
    t.levels.forEach((l, i) => el("line", { x1: x(t.resolution), y1: top + i * rowH + 22, x2: x(t.resolution), y2: top + i * rowH + 54, class: "bx-resline" }, svg));
    el("line", { x1: x(t.resolution), y1: top - 30, x2: x(t.resolution), y2: top - 6, class: "bx-resline" }, svg);
    text(svg, x(t.resolution) + 8, top - 18, `resolution: ${t.resolution_txt}%`, "c-name", { style: "fill: var(--accent-ink)" });
    if (opt.caption !== "off") text(svg, ax.l, H - 10, "Difference between two 50-run means that should be equal. Bar: up to the 95th percentile. Tick: the median.", "c-tick");
    return { length: 0, render() {} };
  };

  /* <div data-fig="limits" data-trace="X9"></div>
     Per anytime solver and time limit, the networks split into: the plan it gives at 10 s, another plan of its
     own, MinFill's plan (no decomposition in time). Text columns: plans too large to run, and the contraction
     time against the 10 s plans. */
  global.Figs.limits = (box, t) => {
    const W = 1000, rowH = 34, groupH = 34, top = 50, ax = { l: 190, r: 690 };
    const solvers = [...new Set(t.rows.map((r) => r.solver))];
    const H = top + solvers.length * (groupH + 3 * rowH) + 70;
    const svg = svgFor(box, 0, 0, W, H, "What each anytime solver returns at 10 s, 1 s and 0.1 s");
    const x = (v) => ax.l + (ax.r - ax.l) * v / t.networks;
    text(svg, 718, top - 16, "too large", "c-tick", { "font-weight": 600 });
    text(svg, 838, top - 16, "time against 10 s", "c-tick", { "font-weight": 600 });
    let y = top;
    solvers.forEach((s) => {
      const rows = t.rows.filter((r) => r.solver === s);
      text(svg, 0, y + groupH / 2 + 4, rows[0].name, "c-label", { "font-weight": 600, fill: "var(--ink)", ...mid });
      y += groupH;
      rows.forEach((r) => {
        const yc = y + rowH / 2;
        text(svg, 120, yc, r.limit_txt, "c-tick", { fill: "var(--ink)", ...mid });
        let acc = 0;
        [["same", r.same], ["differs", r.differs], ["fallback", r.fallback + r.no_plan]].forEach(([k, n]) => {
          if (n > 0) {
            el("rect", { x: x(acc), y: yc - 11, width: x(acc + n) - x(acc), height: 22, class: `bx-lim bx-lim-${k}` }, svg);
            if (x(acc + n) - x(acc) > 44) text(svg, (x(acc) + x(acc + n)) / 2, yc, String(n), "c-tick", { "text-anchor": "middle", style: `fill: ${k === "same" ? "#fff" : "var(--ink)"}`, ...mid });
          }
          acc += n;
        });
        text(svg, 718, yc, String(r.too_large), "c-tick", { fill: "var(--ink)", ...mid });
        text(svg, 838, yc, r.total_pct_txt ? `${r.total_pct_txt}%` : "reference", "c-tick", { fill: r.total_pct_txt ? "var(--ink)" : "var(--ink-2)", ...mid });
        y += rowH;
      });
    });
    const ly = H - 18, items = [["same", "the plan it gives at 10 s"], ["differs", "another plan of its own"], ["fallback", "MinFill's plan: no answer in time"]];
    let lx = 0;
    items.forEach(([k, name]) => {
      el("rect", { x: lx, y: ly - 10, width: 26, height: 20, class: `bx-lim bx-lim-${k}` }, svg);
      text(svg, lx + 34, ly, name, "c-tick", { ...mid });
      lx += 34 + name.length * 10.2 + 30;
    });
    return { length: 0, render() {} };
  };

  /* <div data-fig="picks" data-trace="X10"></div>
     One bar per predictor: the share of circuits on which the plan it picks is within the resolution of the
     fastest plan; a dashed line at what a second timing of the same plans reaches. Mean regret as a text column. */
  global.Figs.picks = (box, t, opt = {}) => {
    // options (the progress deck): data-rows="key,key" keeps those rows of the trace, in that order; data-regret="off"
    // drops the regret column, gives its width to the bars and heads the remaining column "share of circuits";
    // data-caption="short" says what the axis is in fewer words, "off" drops the line under the axis
    const rows = opt.rows ? opt.rows.split(",").map((k) => t.rows.find((r) => r.key === k.trim())) : t.rows;
    const regret = opt.regret !== "off", caption = opt.caption !== "off", colX = regret ? 730 : 838;
    const W = 1000, rowH = 62, top = 56, ax = { l: 16, r: colX - 30 };
    const H = top + rows.length * rowH + (caption ? 62 : 36);
    const svg = svgFor(box, 0, 0, W, H, "Share of circuits where the picked plan is within the resolution of the fastest");
    const x = (v) => ax.l + (ax.r - ax.l) * v;
    const yEnd = top + rows.length * rowH;
    const gA = el("g", { class: "c-axis" }, svg);
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
      el("line", { x1: x(v), y1: top - 6, x2: x(v), y2: yEnd, class: "c-grid" }, gA);
      text(gA, x(v), yEnd + 24, `${v * 100}%`, "c-tick", { "text-anchor": "middle" });
    });
    text(svg, colX, top - 16, regret ? "pick within" : "share of circuits", "c-tick", { "font-weight": 600 });
    if (regret) text(svg, 880, top - 16, "mean regret", "c-tick", { "font-weight": 600 });
    rows.forEach((r, i) => {
      const y = top + i * rowH;
      text(svg, ax.l, y + 18, r.held_out ? `${r.label}: ${r.held_out}` : r.label, "c-tick", { fill: "var(--ink)" });
      el("rect", { x: x(0), y: y + 26, width: x(r.within) - x(0), height: 22, class: `bx-pick bx-pick-${r.predictor}` }, svg);
      text(svg, colX, y + 37, `${r.within_txt}%`, "c-name", { fill: "var(--ink)", ...mid });
      if (regret) text(svg, 880, y + 37, `${r.regret_txt}%`, "c-tick", { fill: "var(--ink)", ...mid });
    });
    el("line", { x1: x(t.ceiling.within), y1: top - 28, x2: x(t.ceiling.within), y2: yEnd, class: "bx-resline" }, svg);
    text(svg, x(t.ceiling.within) - 8, top - 16, `a second timing of the same plans: ${t.ceiling.within_txt}%`, "c-tick", { "text-anchor": "end", style: "fill: var(--accent-ink)" });
    if (caption) text(svg, ax.l, H - 10, opt.caption === "short" ? `Circuits where the pick is within ${t.resolution_txt}% of the fastest plan (of ${t.circuits})`
      : `Circuits on which the picked plan is within ${t.resolution_txt}% of the fastest plan (${t.circuits} circuits).`, "c-tick");
    return { length: 0, render() {} };
  };

  /* <div data-fig="byn" data-trace="X11"></div>
     Total time over MinFill's against the number of contractions, both on log axes; one line per strategy,
     the bound dashed, MinFill alone as the line at 1. */
  global.Figs.byn = (box, t, opt = {}) => {   // data-series="key,key" (the progress deck): draw only those strategies
    const W = 1000, H = 560, m = { l: 86, r: 30, t: 24, b: 150 }, ylo = 0.6, yhi = 120;
    const svg = svgFor(box, 0, 0, W, H, "Total time relative to MinFill alone against the number of contractions");
    const X = (n) => m.l + (W - m.l - m.r) * Math.log10(n) / Math.log10(t.ns[t.ns.length - 1]);
    const Y = (v) => H - m.b - (H - m.t - m.b) * (Math.log10(v) - Math.log10(ylo)) / (Math.log10(yhi) - Math.log10(ylo));
    const gA = el("g", { class: "c-axis" }, svg);
    el("line", { x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b }, gA);
    el("line", { x1: m.l, y1: m.t, x2: m.l, y2: H - m.b }, gA);
    t.ns.forEach((n, i) => {
      el("line", { x1: X(n), y1: m.t, x2: X(n), y2: H - m.b, class: "c-grid" }, gA);
      text(gA, X(n), H - m.b + 26, t.n_txt[i], "c-tick", { "text-anchor": "middle" });
    });
    [1, 2, 5, 10, 20, 50, 100].forEach((v) => {
      el("line", { x1: m.l, y1: Y(v), x2: W - m.r, y2: Y(v), class: v === 1 ? "c-zero" : "c-grid" }, gA);
      text(gA, m.l - 10, Y(v), `${v}×`, "c-tick", { "text-anchor": "end", ...mid });
    });
    text(gA, (m.l + W - m.r) / 2, H - m.b + 56, "contractions of every circuit", "c-label", { "text-anchor": "middle" });
    text(gA, 20, (m.t + H - m.b) / 2, "total time over MinFill alone", "c-label", { "text-anchor": "middle", transform: `rotate(-90 20 ${(m.t + H - m.b) / 2})` });
    const keep = opt.series ? opt.series.split(",").map((k) => k.trim()) : null;
    const drawn = t.series.filter((s) => s.key !== "minfill" && (!keep || keep.includes(s.key)));
    drawn.forEach((s) => {
      const g = el("g", { class: `bx-line bx-line-${s.key}` }, svg);
      el("polyline", { points: s.points.map((p) => `${X(p.n)},${Y(p.ratio)}`).join(" ") }, g);
      s.points.forEach((p) => el("circle", { cx: X(p.n), cy: Y(p.ratio), r: 5 }, g));
    });
    drawn.forEach((s, i) => {
      const ly = H - 70 + (i % 2) * 28, lx = i < 2 ? 0 : 500;
      const g = el("g", { class: `bx-line bx-line-${s.key}` }, svg);
      el("polyline", { points: `${lx},${ly} ${lx + 40},${ly}` }, g);
      el("circle", { cx: lx + 20, cy: ly, r: 5 }, g);
      text(svg, lx + 50, ly, s.short, "c-tick", { ...mid });
    });
    return { length: 0, render() {} };
  };

  /* <div data-fig="recipe" data-trace="X12"></div>
     Per bin of the MinFill plan's flops: the share of the MinFill time saved by MinFill + FlowCutter at 1 s and by
     all seven generators (two bars), each with its break-even repeats. */
  global.Figs.recipe = (box, t) => {
    const W = 1000, rowH = 78, top = 44, ax = { l: 150, r: 720 };
    const H = top + t.bins.length * rowH + 76;
    const svg = svgFor(box, 0, 0, W, H, "Saving and break-even by the flops of the MinFill plan: one fast extra generator against all seven");
    const x = (v) => ax.l + (ax.r - ax.l) * v;
    const yEnd = top + t.bins.length * rowH;
    const gA = el("g", { class: "c-axis" }, svg);
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
      el("line", { x1: x(v), y1: top - 6, x2: x(v), y2: yEnd, class: "c-grid" }, gA);
      text(gA, x(v), yEnd + 24, `${v * 100}%`, "c-tick", { "text-anchor": "middle" });
    });
    text(svg, 0, top - 16, "flops, circuits", "c-tick", { "font-weight": 600 });
    text(svg, 760, top - 16, "saved", "c-tick", { "font-weight": 600 });
    text(svg, 860, top - 16, "break-even", "c-tick", { "font-weight": 600 });
    t.bins.forEach((b, i) => {
      const y = top + i * rowH;
      const label = b.lo == null ? ["below 2", b.hi] : b.hi == null ? ["above 2", b.lo] : null;
      if (label) scripted(svg, 0, y + 26, label[0], label[1], "c-tick", { fill: "var(--ink)" }, true);
      else {
        const tt = el("text", { x: 0, y: y + 26, class: "c-tick", fill: "var(--ink)" }, svg);
        [["2", 0, "1em"], [b.lo, -8, "0.7em"], [" to 2", 8, "1em"], [b.hi, -8, "0.7em"]].forEach(([s, dy, fs]) => { el("tspan", { dy, "font-size": fs }, tt).textContent = s; });
      }
      text(svg, 0, y + 52, `${b.circuits} circuits`, "c-tick");
      [["fc1", 12], ["all7", 40]].forEach(([k, dy]) => {
        el("rect", { x: x(0), y: y + dy, width: Math.max(2, x(b[k].saving) - x(0)), height: 22, class: `bx-rcp bx-rcp-${k}` }, svg);
        text(svg, 760, y + dy + 11, `${b[k].saving_txt}%`, "c-tick", { fill: "var(--ink)", ...mid });
        text(svg, 860, y + dy + 11, b[k].nstar_txt, k === "fc1" ? "c-name" : "c-tick", { fill: "var(--ink)", ...mid });
      });
    });
    const ly = H - 18;
    [["fc1", "MinFill + FlowCutter at 1 s", 0], ["all7", "all seven generators", 420]].forEach(([k, name, lx]) => {
      el("rect", { x: lx, y: ly - 10, width: 26, height: 20, class: `bx-rcp bx-rcp-${k}` }, svg);
      text(svg, lx + 34, ly, name, "c-tick", { ...mid });
    });
    return { length: 0, render() {} };
  };

  /* <div data-fig="funnel" data-trace="X13"></div>
     From the networks swept to the reference set: one bar per step, lengths in proportion to the counts. */
  global.Figs.funnel = (box, t) => {
    const W = 1000, rowH = 92, top = 20, ax = { l: 16, r: 800 };
    const H = top + t.steps.length * rowH;
    const svg = svgFor(box, 0, 0, W, H, "From the networks swept to the reference set");
    const max = t.steps[0].n;
    t.steps.forEach((s, i) => {
      const y = top + i * rowH, w = Math.max(3, (ax.r - ax.l) * s.n / max);
      text(svg, ax.l, y + 18, s.label, "c-tick", { style: "fill: var(--ink)" });
      el("rect", { x: ax.l, y: y + 30, width: w, height: 30, class: `bx-fun${s.key === "reference" ? " is-reference" : ""}` }, svg);
      text(svg, ax.l + w + 12, y + 45, s.n_txt, "c-name", { style: "fill: var(--ink)", ...mid });
    });
    return { length: 0, render() {} };
  };

  /* <div data-fig="breakevens" data-trace="X14"></div>
     Break-even per network, sorted, one line per strategy on a log axis; the networks without a saving sit in a band
     above the axis ("never"); a mark at the right gives each strategy's break-even for the set as one job. */
  global.Figs.breakevens = (box, t) => {
    const W = 1000, H = 580, m = { l: 86, r: 170, t: 86, b: 132 }, band = 26;
    const svg = svgFor(box, 0, 0, W, H, "Break-even per network, sorted, for three strategies");
    const lo = Math.log10(t.axis.lo), hi = Math.log10(t.axis.hi);
    const X = (rank) => m.l + (W - m.l - m.r) * (rank - 0.5) / t.circuits;
    const Y = (v) => H - m.b - (H - m.t - m.b) * (Math.log10(v) - lo) / (hi - lo);
    const gA = el("g", { class: "c-axis" }, svg);
    el("line", { x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b }, gA);
    el("line", { x1: m.l, y1: m.t, x2: m.l, y2: H - m.b }, gA);
    t.axis.ticks.forEach((v) => {
      el("line", { x1: m.l, y1: Y(v), x2: W - m.r, y2: Y(v), class: v === 1 ? "c-zero" : "c-grid" }, gA);
      text(gA, m.l - 10, Y(v), v.toLocaleString("en-US"), "c-tick", { "text-anchor": "end", ...mid });
    });
    [10, 20, 30, 40].forEach((r) => text(gA, X(r), H - m.b + 26, String(r), "c-tick", { "text-anchor": "middle" }));
    text(gA, (m.l + W - m.r) / 2, H - m.b + 56, "networks of the reference set, each strategy sorted by its break-even", "c-label", { "text-anchor": "middle" });
    text(gA, 20, (m.t + H - m.b) / 2, "contractions to break even", "c-label", { "text-anchor": "middle", transform: `rotate(-90 20 ${(m.t + H - m.b) / 2})` });
    text(svg, m.l - 10, 18 + band, "never", "c-tick", { "text-anchor": "end", ...mid });
    t.series.forEach((s, i) => {
      const g = el("g", { class: `bx-line bx-line-${s.key}` }, svg);
      el("polyline", { points: s.values.map((v, k) => `${X(k + 1)},${Y(v)}`).join(" ") }, g);
      s.values.forEach((v, k) => el("circle", { cx: X(k + 1), cy: Y(v), r: 4.5 }, g));
      for (let k = s.values.length; k < t.circuits; k++) el("circle", { cx: X(k + 1), cy: 18 + i * band, r: 4.5 }, g);
      // the set as one job
      el("polyline", { points: `${W - m.r + 6},${Y(s.set)} ${W - m.r + 26},${Y(s.set)}` }, g);
      text(svg, W - m.r + 34, Y(s.set), `set: ${s.set_txt}`, "c-name", { class: `c-name bx-txt-${s.key}`, ...mid });
      const lx = [0, 330, 640][i], ly = H - 22;
      el("polyline", { points: `${lx},${ly} ${lx + 40},${ly}` }, g);
      el("circle", { cx: lx + 20, cy: ly, r: 5 }, g);
      text(svg, lx + 50, ly, s.label, "c-tick", { ...mid });
    });
    return { length: 0, render() {} };
  };

  /* <div data-fig="savings" data-trace="X15"></div>
     Two panels, one point per network: the share of the MinFill time saved against the MinFill time, for the best of
     seven and for MinFill + FlowCutter at 1 s. Colour: at most `qubit_split.below` qubits or more (the boundary of the
     gate-order figure, in its colours); filled: reference set. */
  global.Figs.savings = (box, t) => {
    const W = 1000, H = 560, pw = 400, gapW = 96, m = { l: 84, t: 50, b: 130 }, ph = H - m.t - m.b;
    const svg = svgFor(box, 0, 0, W, H, "Saving against the MinFill time per network, best of seven and MinFill plus FlowCutter");
    const Y = (v) => m.t + ph - ph * v;
    t.panels.forEach((p, i) => {
      const x0 = m.l + i * (pw + gapW);
      const X = (s) => x0 + pw * s / t.axis.t_max;
      const gA = el("g", { class: "c-axis" }, svg);
      el("rect", { x: x0, y: m.t, width: pw, height: ph, class: "bx-frame" }, gA);
      for (let s = 0; s <= t.axis.t_max; s += 2) {
        if (s > 0 && s < t.axis.t_max) el("line", { x1: X(s), y1: m.t, x2: X(s), y2: m.t + ph, class: "c-grid" }, gA);
        text(gA, X(s), m.t + ph + 26, `${s} s`, "c-tick", { "text-anchor": "middle" });
      }
      [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
        if (v > 0 && v < 1) el("line", { x1: x0, y1: Y(v), x2: x0 + pw, y2: Y(v), class: "c-grid" }, gA);
        text(gA, x0 - 10, Y(v), `${Math.round(100 * v)}%`, "c-tick", { "text-anchor": "end", ...mid });
      });
      t.points.forEach((q) => el("circle", { cx: X(q.t_mf), cy: Y(q[p.key]), r: 6,
        class: `bx-sv ${q.small ? "is-small" : "is-large"}${q.set === "added" ? " is-added" : ""}` }, svg));
      text(svg, x0, m.t - 16, p.label, "c-name", { style: "fill: var(--ink)" });
      text(svg, x0 + pw / 2, m.t + ph + 56, "one contraction of the MinFill plan", "c-label", { "text-anchor": "middle" });
    });
    text(svg, 20, m.t + ph / 2, "share of the MinFill time saved", "c-label", { "text-anchor": "middle", transform: `rotate(-90 20 ${m.t + ph / 2})` });
    const ly = H - 22;
    [["is-small", `up to ${t.qubit_split.below} qubits`, 0], ["is-large", `from ${t.qubit_split.above} qubits`, 240],
     ["is-key", `reference set (${t.sets.reference})`, 480], ["is-key is-added", `added depths (${t.sets.added})`, 740]].forEach(([cls, name, lx]) => {
      el("circle", { cx: lx + 10, cy: ly, r: 7, class: `bx-sv ${cls}` }, svg);
      text(svg, lx + 26, ly, name, "c-tick", { ...mid });
    });
    return { length: 0, render() {} };
  };

  /* <div data-fig="lcscatter" data-trace="X16"></div>
     Left: predicted against measured seconds of every timed plan, log-log; Tamaki's large-step plans lie below the
     diagonal. Right: how far below the measurement the prediction is on large-step plans, per generator (median). */
  global.Figs.lcscatter = (box, t) => {
    const W = 1000, H = 560, m = { l: 84, t: 30, b: 110 }, ps = H - m.t - m.b;
    const svg = svgFor(box, 0, 0, W, H, "Predicted against measured seconds of the timed plans, and the prediction's bias per generator");
    const lo = Math.log10(t.axis.lo), hi = Math.log10(t.axis.hi), x0 = m.l;
    const X = (v) => x0 + ps * (Math.log10(v) - lo) / (hi - lo);
    const Y = (v) => m.t + ps - ps * (Math.log10(v) - lo) / (hi - lo);
    const unit = (e) => (e >= 0 ? `${Math.pow(10, e)} s` : `${Math.pow(10, e + 3)} ms`);
    const gA = el("g", { class: "c-axis" }, svg);
    el("rect", { x: x0, y: m.t, width: ps, height: ps, class: "bx-frame" }, gA);
    for (let e = Math.ceil(lo); e <= Math.floor(hi); e++) {      // the axis needn't start or end on a decade
      const v = Math.pow(10, e);
      el("line", { x1: X(v), y1: m.t, x2: X(v), y2: m.t + ps, class: "c-grid" }, gA);
      el("line", { x1: x0, y1: Y(v), x2: x0 + ps, y2: Y(v), class: "c-grid" }, gA);
      text(gA, X(v), m.t + ps + 26, unit(e), "c-tick", { "text-anchor": "middle" });
      text(gA, x0 - 10, Y(v), unit(e), "c-tick", { "text-anchor": "end", ...mid });
    }
    el("line", { x1: X(t.axis.lo), y1: Y(t.axis.lo), x2: X(t.axis.hi), y2: Y(t.axis.hi), class: "bx-diag" }, svg);
    t.points.forEach(([mx, py, cls]) => el("circle", { cx: X(mx), cy: Y(py), r: 5, class: `bx-lc is-${cls}` }, svg));
    text(svg, x0 + ps / 2, m.t + ps + 56, "measured (mean of the repeats)", "c-label", { "text-anchor": "middle" });
    text(svg, 20, m.t + ps / 2, "predicted", "c-label", { "text-anchor": "middle", transform: `rotate(-90 20 ${m.t + ps / 2})` });
    const ly = H - 18;
    [["small", `small steps (${t.classes.small})`, 0], ["large", `large steps (${t.classes.large})`, 200],
     ["tamaki", `Tamaki's, large steps (${t.classes.tamaki})`, 400]].forEach(([cls, name, lx]) => {
      el("circle", { cx: lx + 10, cy: ly, r: 6, class: `bx-lc is-${cls}` }, svg);
      text(svg, lx + 24, ly, name, "c-tick", { ...mid });
    });
    // the bias per generator
    const bx = 610, bw = 250, rowH = 52, top = m.t + 66, max = 0.4;
    text(svg, bx, m.t + 12, "prediction below the measurement,", "c-tick", { style: "fill: var(--ink)" });
    text(svg, bx, m.t + 36, "large-step plans, median", "c-tick", { style: "fill: var(--ink)" });
    t.bias.generators.forEach((g, i) => {
      const y = top + i * rowH;
      text(svg, bx, y, `${g.name} (${g.plans})`, "c-tick");
      el("rect", { x: bx, y: y + 8, width: bw * g.low / max, height: 16, class: `bx-lc-bar${g.key === "tamaki" ? " is-tamaki" : ""}` }, svg);
      text(svg, bx + bw * g.low / max + 10, y + 16, `${g.low_txt}%`, "c-name", { style: "fill: var(--ink)", ...mid });
    });
    return { length: 0, render() {} };
  };

  /* <div data-fig="draws" data-trace="X17"></div>
     One row per network: the best-of-seven saving in each of the three gate draws (filled: the reference draw), the
     generator of the fastest plan, and a note where MinFill's plan doesn't fit in a draw. */
  global.Figs.draws = (box, t) => {
    const W = 1000, rowH = 38, top = 50, ax = { l: 190, r: 530 };
    const H = top + t.rows.length * rowH + 70;
    const svg = svgFor(box, 0, 0, W, H, "Best-of-seven saving of twelve networks in three gate draws");
    const x = (v) => ax.l + (ax.r - ax.l) * v, yEnd = top + t.rows.length * rowH;
    const gA = el("g", { class: "c-axis" }, svg);
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
      el("line", { x1: x(v), y1: top - 8, x2: x(v), y2: yEnd, class: "c-grid" }, gA);
      text(gA, x(v), yEnd + 24, `${Math.round(100 * v)}%`, "c-tick", { "text-anchor": "middle" });
    });
    text(svg, ax.l, top - 22, "saving of the best of seven, per draw", "c-tick", { style: "fill: var(--ink)" });
    text(svg, ax.r + 30, top - 22, "fastest plan", "c-tick", { style: "fill: var(--ink)" });
    t.rows.forEach((r, i) => {
      const y = top + i * rowH + rowH / 2, fit = r.draws.filter((d) => d.fits), miss = r.draws.length - fit.length;
      text(svg, ax.l - 16, y, r.label, "c-tick", { "text-anchor": "end", ...mid });
      const s = fit.map((d) => d.saving);
      el("line", { x1: x(Math.min(...s)), y1: y, x2: x(Math.max(...s)), y2: y, class: "bx-draw-span" }, svg);
      fit.forEach((d) => el("circle", { cx: x(d.saving), cy: y, r: 7, class: `bx-draw${d.seed === t.seeds[0] ? " is-ref" : ""}` }, svg));
      const names = [...new Set(fit.map((d) => d.best_name))].join(", ");
      text(svg, ax.r + 30, y, miss ? `${names} · MinFill's plan: no fit in ${miss} of ${r.draws.length}` : names, "c-tick", { ...mid });
    });
    const ly = H - 18;
    el("circle", { cx: ax.l + 10, cy: ly, r: 7, class: "bx-draw is-ref" }, svg);
    text(svg, ax.l + 26, ly, `the reference draw (seed ${t.seeds[0]})`, "c-tick", { ...mid });
    el("circle", { cx: ax.l + 330, cy: ly, r: 7, class: "bx-draw" }, svg);
    text(svg, ax.l + 346, ly, `two other draws (seeds ${t.seeds.slice(1).join(", ")})`, "c-tick", { ...mid });
    return { length: 0, render() {} };
  };

  /* <div data-fig="gateorder" data-trace="X19"></div>
     One column per reference network, ordered by qubits: the seconds of one contraction with MinFill's plan, with the
     fastest plan of the seven and with the gate-order plan, on a log axis. A dashed line at the boundary between the
     two qubit counts of `crossover`; the networks whose state vector doesn't fit have no gate-order mark. */
  global.Figs.gateorder = (box, t) => {
    const W = 1000, H = 600, m = { l: 92, r: 14, t: 70, b: 132 }, gap = 9;
    const svg = svgFor(box, 0, 0, W, H, "Seconds per contraction of MinFill's plan, the best of seven and the gate-order plan, by network");
    const lo = Math.log10(t.axis.lo), hi = Math.log10(t.axis.hi), y0 = H - m.b;
    const Y = (v) => y0 - (y0 - m.t) * (Math.log10(v) - lo) / (hi - lo);
    // columns: a wider gap wherever the qubit count changes
    const breaks = t.networks.filter((n, i) => i && n.qubits !== t.networks[i - 1].qubits).length;
    const step = (W - m.l - m.r - breaks * gap) / t.networks.length;
    let x = m.l - step / 2;
    const xs = t.networks.map((n, i) => (x += step + (i && n.qubits !== t.networks[i - 1].qubits ? gap : 0)));
    const gA = el("g", { class: "c-axis" }, svg);
    [0.1, 0.2, 0.5, 1, 2, 5, 10, 20].filter((v) => v >= t.axis.lo && v <= t.axis.hi).forEach((v) => {
      el("line", { x1: m.l, y1: Y(v), x2: W - m.r, y2: Y(v), class: "c-grid" }, gA);
      text(gA, m.l - 10, Y(v), `${v} s`, "c-tick", { "text-anchor": "end", ...mid });
    });
    text(gA, 22, (m.t + y0) / 2, "one contraction", "c-label", { "text-anchor": "middle", transform: `rotate(-90 22 ${(m.t + y0) / 2})` });
    // the networks whose state vector doesn't fit
    const first = t.networks.findIndex((n) => n.gate == null);
    if (first >= 0) {
      el("rect", { x: xs[first] - step / 2 - gap / 2, y: m.t, width: W - m.r - xs[first] + step / 2 + gap / 2, height: y0 - m.t, class: "bx-go-nofit" }, svg);
      const cx = (xs[first] - step / 2 - gap / 2 + W - m.r) / 2, label = text(svg, cx, m.t + 26, "", "c-tick", { "text-anchor": "middle" });
      ["state vector", "doesn't fit"].forEach((s, k) => { el("tspan", { x: cx, dy: k ? "1.15em" : 0 }, label).textContent = s; });   // two lines: inside the box
    }
    // qubit labels: one per run of equal qubit counts up to the last network that fits, one range for the rest
    const runs = [];
    t.networks.forEach((n, i) => {
      const key = n.gate == null ? "rest" : n.qubits, last = runs[runs.length - 1];
      if (last && last.key === key) { last.b = i; last.hiQ = n.qubits; } else runs.push({ key, a: i, b: i, loQ: n.qubits, hiQ: n.qubits });
    });
    let prev = -1e9, prevLabel = null;
    runs.forEach((r) => {
      const cx = (xs[r.a] + xs[r.b]) / 2, name = r.loQ === r.hiQ ? String(r.loQ) : `${r.loQ} to ${r.hiQ}`;
      if (cx - prev < 40) { prevLabel.textContent += `, ${name}`; return; }      // too close for a label of its own: "25, 27"
      prevLabel = text(gA, cx, y0 + 28, name, "c-tick", { "text-anchor": "middle" });
      prev = cx;
    });
    text(gA, (m.l + W - m.r) / 2, y0 + 60, "qubits (one column per network)", "c-label", { "text-anchor": "middle" });
    // the boundary
    const nb = t.networks.findIndex((n) => n.qubits >= t.crossover.above), xb = (xs[nb - 1] + xs[nb]) / 2;
    el("line", { x1: xb, y1: m.t - 46, x2: xb, y2: y0, class: "bx-resline" }, svg);
    text(svg, xb - 12, m.t - 38, `up to ${t.crossover.below} qubits`, "c-name", { "text-anchor": "end", class: "c-name bx-go-txt" });
    text(svg, xb - 12, m.t - 12, `gate order fastest on ${t.small.gate_fastest} of ${t.small.networks}`, "c-tick", { "text-anchor": "end", style: "fill: var(--ink)" });
    text(svg, xb + 12, m.t - 38, `from ${t.crossover.above} qubits`, "c-name", { class: "c-name bx-go-txt7" });
    text(svg, xb + 12, m.t - 12, `one of the seven fastest on ${t.large.seven_fastest} of ${t.large.networks}`, "c-tick", { style: "fill: var(--ink)" });
    // marks
    t.networks.forEach((n, i) => {
      const v = [n.mf, n.best7, n.gate].filter((s) => s != null);
      el("line", { x1: xs[i], y1: Y(Math.max(...v)), x2: xs[i], y2: Y(Math.min(...v)), class: "bx-go-span" }, svg);
      el("circle", { cx: xs[i], cy: Y(n.mf), r: 7.5, class: "bx-go bx-go-mf" }, svg);     // larger, so it shows as a ring where the best of seven is MinFill's own plan
      el("circle", { cx: xs[i], cy: Y(n.best7), r: 5, class: "bx-go bx-go-best7" }, svg);
      if (n.gate != null) el("rect", { x: xs[i] - 5.5, y: Y(n.gate) - 5.5, width: 11, height: 11, class: "bx-go bx-go-gate", transform: `rotate(45 ${xs[i]} ${Y(n.gate)})` }, svg);
    });
    const ly = H - 20;
    [["mf", "MinFill's plan", 0], ["best7", "best of the seven generators", 250], ["gate", "gate order", 650]].forEach(([k, name, dx]) => {
      const lx = m.l + dx;
      if (k === "gate") el("rect", { x: lx - 6, y: ly - 6, width: 12, height: 12, class: "bx-go bx-go-gate", transform: `rotate(45 ${lx} ${ly})` }, svg);
      else el("circle", { cx: lx, cy: ly, r: 6.5, class: `bx-go bx-go-${k}` }, svg);
      text(svg, lx + 18, ly, name, "c-tick", { style: "fill: var(--ink)", ...mid });
    });
    return { length: 0, render() {} };
  };
})(window);
