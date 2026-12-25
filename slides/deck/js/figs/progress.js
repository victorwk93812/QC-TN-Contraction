/* progress.js — renderers for the progress deck (deck/slides/progress.html): few marks, large type.
   Every number drawn is read from the trace; the renderers only place it. Styles: the "pg-" block of css/deck.css. */
(function (global) {
  "use strict";
  const { el, text, svgFor, get } = global.SVG;
  global.Figs = global.Figs || {};
  const mid = { "dominant-baseline": "central" };

  /* <div data-fig="pgbars" data-trace="X22" data-max="35" data-step="10"
          data-bars="label|path of the seconds|path of their text|class; …"></div>
     A few horizontal bars on one linear time axis, each with its label above and its value at its end. The point is
     the ratio of the bars, so nothing is clipped or rescaled; a bar too short to see keeps a width of 3. */
  global.Figs.pgbars = (box, t, opt) => {
    const bars = opt.bars.split(";").map((s) => s.split("|").map((p) => p.trim()));
    const W = 1000, rowH = 132, top = 16, m = { l: 6, r: 150 }, max = Number(opt.max), stepV = Number(opt.step);
    const H = top + bars.length * rowH + 56;
    const svg = svgFor(box, 0, 0, W, H, "Seconds on one axis: " + bars.map((b) => b[0]).join("; "));
    const x = (v) => m.l + (W - m.l - m.r) * v / max, yEnd = top + bars.length * rowH;
    const gA = el("g", { class: "c-axis" }, svg);
    for (let v = 0; v <= max; v += stepV) {
      el("line", { x1: x(v), y1: top + 40, x2: x(v), y2: yEnd, class: "c-grid" }, gA);
      text(gA, x(v), yEnd + 32, `${v.toLocaleString("en-US")} s`, "c-tick", { "text-anchor": "middle" });
    }
    bars.forEach(([label, vPath, tPath, cls], i) => {
      const y = top + i * rowH, v = get(t, vPath);
      text(svg, m.l, y + 30, label.replace(/\{([^}]+)\}/g, (_, p) => get(t, p)), "pg-t");     // {path}: a value of the trace
      el("rect", { x: x(0), y: y + 48, width: Math.max(3, x(v) - x(0)), height: 56, class: `pg-bar pg-bar-${cls}` }, svg);
      text(svg, Math.max(x(v), x(0) + 3) + 14, y + 76, `${get(t, tPath)} s`, "pg-v", mid);
    });
    return { length: 0, render() {} };
  };

  /* <div data-fig="pgphases" data-trace="R7"></div>
     One thin stacked bar per circuit: the share of a run of the authors' library in each phase. No row labels: the
     picture is that every bar is almost all host-side work. */
  global.Figs.pgphases = (box, t) => {
    const W = 1000, rowH = 24, top = 54, m = { l: 6, r: 6 };
    const yEnd = top + t.rows.length * rowH, H = yEnd + 128;
    const svg = svgFor(box, 0, 0, W, H, "Share of a run in each phase, one bar per circuit");
    const x = (v) => m.l + (W - m.l - m.r) * v;
    text(svg, m.l, 30, `One bar per circuit (${t.circuits}): where a run of the authors' library spends its time`, "pg-t");
    t.rows.forEach((r, i) => {
      let acc = 0;
      ["indices", "data", "einsum", "rest"].forEach((k) => {
        el("rect", { x: x(acc), y: top + i * rowH + 3, width: Math.max(0, x(acc + r.shares[k]) - x(acc)), height: rowH - 6, class: `rp-ph rp-ph-${k}` }, svg);
        acc += r.shares[k];
      });
    });
    const gA = el("g", { class: "c-axis" }, svg);
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => text(gA, x(v), yEnd + 30, `${v * 100}%`, "c-tick", { "text-anchor": v === 0 ? "start" : v === 1 ? "end" : "middle" }));
    const ly = H - 24;
    [["indices", "bookkeeping on the host", 0, 2], ["einsum", "arithmetic on the GPU", 420, 1], ["rest", "rest", 800, 1]].forEach(([k, name, lx, n]) => {
      el("rect", { x: m.l + lx, y: ly - 13, width: 26, height: 26, class: `rp-ph rp-ph-${k}` }, svg);
      if (n === 2) el("rect", { x: m.l + lx + 30, y: ly - 13, width: 26, height: 26, class: "rp-ph rp-ph-data" }, svg);
      text(svg, m.l + lx + 30 * n + 10, ly, name, "pg-t", mid);
    });
    return { length: 0, render() {} };
  };

  /* <div data-fig="pgsweep" data-trace="X19"></div>
     The idea of the gate-order plan as a drawing (a few qubit lines, gates in circuit order, everything left of the
     front contracted into one tensor), and under it the three timings of `example` on one axis. */
  global.Figs.pgsweep = (box, t) => {
    const W = 1000, H = 660, n = 5, cols = 8, y0 = 64, dy = 40, x0 = 96, dx = 96;
    const svg = svgFor(box, 0, 0, W, H, "Contracting a circuit in gate order, and the example's three contraction times");
    const yq = (i) => y0 + i * dy, xc = (c) => x0 + 70 + c * dx, front = xc(4) + dx / 2, yb = yq(n - 1) + 26;
    el("rect", { x: x0 - 8, y: y0 - 26, width: front - x0 + 8, height: yb - y0 + 26, rx: 10, class: "pg-done" }, svg);
    for (let i = 0; i < n; i++) {
      el("line", { x1: x0, y1: yq(i), x2: W - 40, y2: yq(i), class: "pg-wire" }, svg);
      text(svg, x0 - 18, yq(i), "|0⟩", "pg-s", { "text-anchor": "end", ...mid });
    }
    for (let c = 0; c < cols; c++) for (let i = c % 2; i + 1 < n; i += 2)
      el("rect", { x: xc(c) - 24, y: yq(i) - 13, width: 48, height: dy + 26, rx: 7, class: `pg-gate${xc(c) < front ? " is-done" : ""}` }, svg);
    el("line", { x1: front, y1: y0 - 36, x2: front, y2: yb + 10, class: "pg-front" }, svg);
    el("path", { d: `M ${front + 12} ${y0 - 30} h 44 m -12 -9 l 12 9 l -12 9`, class: "pg-arrow" }, svg);
    const cap = el("text", { x: x0 - 8, y: yb + 40, class: "pg-t pg-done-txt" }, svg);
    el("tspan", {}, cap).textContent = "contracted so far: one tensor of 2";
    el("tspan", { dy: -10, "font-size": "0.7em" }, cap).textContent = "n";
    el("tspan", { dy: 10 }, cap).textContent = " numbers, the state vector";
    text(svg, W - 40, y0 - 34, "gates still to come", "pg-t", { "text-anchor": "end" });
    // the example on one time axis
    const e = t.example, top = yb + 96, rowH = 62, m = { l: 330, r: 110 }, max = Math.ceil(e.mf);
    const x = (v) => m.l + (W - m.l - m.r) * v / max;
    text(svg, 0, top - 14, `${e.name} (${e.qubits} qubits): one contraction`, "pg-t pg-strong");
    [["gate", "in gate order", e.gate, e.gate_txt], ["best7", `best of seven (${e.best7_generator})`, e.best7, e.best7_txt], ["mf", "MinFill's plan", e.mf, e.mf_txt]].forEach(([k, name, v, txt], i) => {
      const y = top + 8 + i * rowH;
      text(svg, m.l - 16, y + 24, name, "pg-t", { "text-anchor": "end", ...mid });
      el("rect", { x: x(0), y, width: x(v) - x(0), height: 48, class: `pg-bar pg-bar-${k}` }, svg);
      text(svg, x(v) + 14, y + 24, `${txt} s`, "pg-v", mid);
    });
    return { length: 0, render() {} };
  };

  /* <div data-fig="pgfidelity" data-trace="X21"></div>
     Measured fidelity against the fraction of the slices kept, both on log axes, with the line fidelity = fraction. */
  global.Figs.pgfidelity = (box, t) => {
    const W = 760, H = 640, m = { l: 110, r: 30, t: 60, b: 96 }, lo = -2, hi = 0;
    const svg = svgFor(box, 0, 0, W, H, "Fidelity of the state built from a fraction of the slices");
    const X = (v) => m.l + (W - m.l - m.r) * (Math.log10(v) - lo) / (hi - lo);
    const Y = (v) => H - m.b - (H - m.t - m.b) * (Math.log10(v) - lo) / (hi - lo);
    const gA = el("g", { class: "c-axis" }, svg);
    el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, class: "bx-frame" }, gA);
    [0.01, 0.1, 1].forEach((v) => {
      el("line", { x1: X(v), y1: m.t, x2: X(v), y2: H - m.b, class: "c-grid" }, gA);
      el("line", { x1: m.l, y1: Y(v), x2: W - m.r, y2: Y(v), class: "c-grid" }, gA);
      text(gA, X(v), H - m.b + 32, String(v), "c-tick", { "text-anchor": "middle" });
      text(gA, m.l - 12, Y(v), String(v), "c-tick", { "text-anchor": "end", ...mid });
    });
    text(gA, (m.l + W - m.r) / 2, H - 22, "fraction of the slices summed (of the work)", "c-label", { "text-anchor": "middle" });
    text(gA, 30, (m.t + H - m.b) / 2, "fidelity", "c-label", { "text-anchor": "middle", transform: `rotate(-90 30 ${(m.t + H - m.b) / 2})` });
    el("line", { x1: X(0.01), y1: Y(0.01), x2: X(1), y2: Y(1), class: "bx-diag" }, svg);
    text(svg, m.l, m.t - 22, `${t.fidelity.network}, ${t.fidelity.qubits} qubits: measured on a CPU`, "pg-t");
    t.fidelity.points.forEach((p) => {
      el("circle", { cx: X(p.fraction), cy: Y(p.fidelity), r: 11, class: "pg-pt" }, svg);
      const left = p.fraction >= 0.4;                       // the last label goes above the line, inside the frame
      text(svg, X(p.fraction) + (left ? -22 : 22), Y(p.fidelity) + (left ? -14 : 14), `${p.fraction_txt} → ${p.fidelity_txt}`, "pg-t", { "text-anchor": left ? "end" : "start", ...mid });
    });
    return { length: 0, render() {} };
  };

  /* <div data-fig="pgwall" data-trace="X20"></div>
     One bar for the networks whose MinFill plan is over the memory limit, split by the exact way that opens them. */
  global.Figs.pgwall = (box, t) => {
    const W = 1000, H = 560, by = 214, bh = 96;
    const svg = svgFor(box, 0, 0, W, H, "The networks behind the memory limit, by the exact way that opens them");
    text(svg, 0, 34, `${t.memory_txt} swept networks whose MinFill plan needs over ${t.sweep.limit_gb} GB`, "pg-t pg-strong");
    let acc = 0;
    const seg = {};
    t.parts.forEach((p) => {
      seg[p.key] = { a: acc * W, b: (acc + p.share) * W };
      el("rect", { x: seg[p.key].a, y: by, width: p.share * W, height: bh, class: `pg-bar pg-wall-${p.key}` }, svg);
      acc += p.share;
    });
    const g = t.by_key.gate, s = t.by_key.slice, q = t.by_key.simplify;
    text(svg, 0, by - 62, g.n_txt, "pg-big pg-wall-txt-gate");
    text(svg, 0, by - 20, g.label, "pg-t");
    text(svg, 0, by + bh + 36, g.way, "pg-t pg-wall-txt-gate");
    text(svg, W, by - 62, s.n_txt, "pg-big", { "text-anchor": "end" });
    text(svg, W, by - 20, s.label, "pg-t", { "text-anchor": "end" });
    text(svg, W, by + bh + 36, s.way, "pg-t", { "text-anchor": "end" });
    const cx = (seg.simplify.a + seg.simplify.b) / 2, ty = by + bh + 132;
    el("path", { d: `M ${cx} ${by + bh + 6} V ${ty - 46}`, class: "pg-leader" }, svg);
    text(svg, cx + 14, ty - 8, q.n_txt, "pg-big pg-wall-txt-simplify", { "text-anchor": "end" });
    text(svg, cx - 60, ty - 30, q.label, "pg-t", { "text-anchor": "end" });
    text(svg, cx - 60, ty + 2, q.way, "pg-t pg-wall-txt-simplify", { "text-anchor": "end" });
    return { length: 0, render() {} };
  };
})(window);
