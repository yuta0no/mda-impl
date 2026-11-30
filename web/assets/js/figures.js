// The interactive figures: Vega-Lite 5 specs built from a snapshot's data and drawn with
// vega-embed (blueprint §14). Vega, Vega-Lite and vega-embed are the page's only third-party
// code, loaded by the HTML as the globals `vega`, `vegaLite` and `vegaEmbed`.
//
// The rules the figures follow (the dataviz method the static figures of `mda.analysis` use):
// - A series keeps its hue, line style and marker in every figure, so it is never told apart by
//   colour alone. The hues are read from the stylesheet, at their light or dark step.
// - One y scale per chart. What the paper draws on a second axis is a chart of its own here.
// - A chart of several series has a legend, and its lines are also labelled at their ends when
//   the labels fit without touching.
// - Hovering shows one tooltip with every series at that budget. The tooltip only repeats what
//   the chart's table view holds, which needs no pointer.
// - Text is in the text colours, never in a series' colour.

import { add, clear, details, el, fill, svg } from "./dom.js";

const FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
const VL_SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json";
const HUES = ["blue", "orange", "aqua", "yellow", "magenta", "green", "violet", "red", "grey", "other"];
// The line styles and markers of matplotlib, which the data names, in Vega's words
const DASH = { "-": [1, 0], "--": [6, 4], ":": [2, 3], "-.": [7, 3, 2, 3] };
const SHAPE = { o: "circle", s: "square", "^": "triangle-up", D: "diamond", v: "triangle-down", P: "cross" };
export const LAW_HUES = ["blue", "orange", "aqua", "yellow", "magenta"]; // the top laws, by rank
const Y_EXTENT = 40; // px of every y axis' labels, so that stacked charts share their left edge
const END_LABEL_MIN_WIDTH = 560; // px of chart below which lines are not labelled at their ends
const END_LABEL_GAP = 14; // px between two end labels, below which none is drawn

// -- Theme ------------------------------------------------------------------------------------

/** The colours of the page's current theme, read from the stylesheet's tokens. */
export function tokens() {
  const css = getComputedStyle(document.documentElement);
  const get = (name) => css.getPropertyValue(name).trim();
  const hue = {};
  for (const name of HUES) hue[name] = get(`--viz-${name}`);
  return {
    surface: get("--surface"),
    ink: get("--ink"),
    ink2: get("--ink-2"),
    grid: get("--grid"),
    axis: get("--axis"),
    hue,
  };
}

/** A series' style in a theme: `{color, dash, shape}` from the data's `{hue, dash, marker}`. */
export function styleOf(series, t) {
  return {
    color: t.hue[series.hue] ?? t.hue.grey,
    dash: DASH[series.dash] ?? DASH["-"],
    shape: SHAPE[series.marker] ?? "circle",
  };
}

function config(t) {
  return {
    background: null, // the card's surface shows through
    font: FONT,
    view: { stroke: null },
    axis: {
      labelColor: t.ink2,
      titleColor: t.ink2,
      labelFontSize: 12,
      titleFontSize: 12,
      titleFontWeight: "normal",
      gridColor: t.grid,
      gridWidth: 1,
      domainColor: t.axis,
      tickColor: t.axis,
      labelPadding: 6,
    },
    axisX: { grid: false, titlePadding: 8 },
    axisY: { domain: false, ticks: false, titlePadding: 6 },
    text: { font: FONT, fontSize: 12, color: t.ink },
  };
}

// -- Keys: the swatch of a series in a legend or a tooltip ------------------------------------

const MARKERS = {
  circle: (c) => svg("circle", { cx: 14, cy: 7, r: 3.6, fill: c }),
  square: (c) => svg("rect", { x: 10.6, y: 3.6, width: 6.8, height: 6.8, fill: c }),
  "triangle-up": (c) => svg("path", { d: "M14 2.6 18.2 10.4H9.8Z", fill: c }),
  "triangle-down": (c) => svg("path", { d: "M14 11.4 18.2 3.6H9.8Z", fill: c }),
  diamond: (c) => svg("path", { d: "M14 2.4 18.4 7 14 11.6 9.6 7Z", fill: c }),
  cross: (c) => svg("path", { d: "M12.6 2.8h2.8v2.8h2.8v2.8h-2.8v2.8h-2.8V8.4H9.8V5.6h2.8Z", fill: c }),
};

/** A short stroke of a line series: its colour, dash and marker. */
export function lineKey(style) {
  const dash = style.dash.join(" ") === "1 0" ? null : style.dash.join(" ");
  return svg(
    "svg",
    { class: "key", width: 28, height: 14, viewBox: "0 0 28 14", "aria-hidden": "true" },
    svg("path", {
      d: "M1 7H27",
      stroke: style.color,
      "stroke-width": 2,
      "stroke-linecap": "round",
      "stroke-dasharray": dash,
    }),
    (MARKERS[style.shape] ?? MARKERS.circle)(style.color),
  );
}

/** The swatch of a filled series: a bar segment. */
export function rectKey(color) {
  return svg(
    "svg",
    { class: "key", width: 12, height: 12, viewBox: "0 0 12 12", "aria-hidden": "true" },
    svg("rect", { x: 0, y: 0, width: 12, height: 12, rx: 3, fill: color }),
  );
}

// -- Tooltip ----------------------------------------------------------------------------------

let tipNode;

function hideTip() {
  if (tipNode) tipNode.hidden = true;
}

/**
 * Show a tip, `{title, rows: [{key, value, name}], note}`, at the pointer. The value leads and
 * the name follows; `key` is a function that makes the row's swatch.
 */
function showTip(tip, event) {
  if (!tipNode) {
    tipNode = el("div", { class: "tip", "aria-hidden": "true", hidden: true });
    add(document.body, tipNode);
    window.addEventListener("scroll", hideTip, { passive: true, capture: true });
  }
  fill(
    tipNode,
    el("div", { class: "tip-title" }, tip.title),
    ...tip.rows.map((row) =>
      el(
        "div",
        { class: "tip-row" },
        row.key ? row.key() : el("span"),
        el("span", { class: "tip-value" }, row.value),
        el("span", { class: "tip-name" }, row.name),
      ),
    ),
  );
  if (tip.note) add(tipNode, el("div", { class: "tip-note mono" }, tip.note));
  tipNode.hidden = false;
  const { width, height } = tipNode.getBoundingClientRect();
  const margin = 12;
  let left = event.clientX + 16;
  if (left + width + margin > window.innerWidth) left = event.clientX - width - 16;
  let top = event.clientY + 16;
  if (top + height + margin > window.innerHeight) top = event.clientY - height - 16;
  tipNode.style.left = `${Math.max(margin, left)}px`;
  tipNode.style.top = `${Math.max(margin, top)}px`;
}

/** Vega's tooltip handler for a chart whose marks carry the ID of a tip of `tips` (a Map). */
function tooltipHandler(tips) {
  return (_handler, event, _item, value) => {
    const tip = value === null || value === undefined ? undefined : tips.get(String(value));
    if (tip) showTip(tip, event);
    else hideTip();
  };
}

// -- Scales -----------------------------------------------------------------------------------

/** The decades that enclose the positive finite `values`: a log axis' domain. */
export function logDomain(values) {
  const finite = values.filter((v) => Number.isFinite(v) && v > 0);
  if (!finite.length) return [0.1, 1];
  const lo = Math.floor(Math.log10(Math.min(...finite)) + 1e-9);
  let hi = Math.ceil(Math.log10(Math.max(...finite)) - 1e-9);
  if (hi <= lo) hi = lo + 1;
  return [Number(`1e${lo}`), Number(`1e${hi}`)];
}

const SUPERSCRIPT = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };

function powerOfTen(exponent) {
  return `10${[...String(exponent)].map((c) => SUPERSCRIPT[c]).join("")}`;
}

/** A decade of a fraction as a percentage: 1e-2 is "1%", 1e1 is "1,000%". */
function percentOfTen(exponent) {
  const percent = exponent + 2;
  return `${percent < 0 ? `0.${"0".repeat(-percent - 1)}1` : (10 ** percent).toLocaleString("en-GB")}%`;
}

/**
 * A log axis over the decades of `domain`: its ticks, and their labels as powers of ten, or as
 * percentages when the values are fractions (`percent`).
 */
function logAxis(domain, percent = false) {
  const lo = Math.round(Math.log10(domain[0]));
  const hi = Math.round(Math.log10(domain[1]));
  const step = hi - lo > 10 ? 2 : 1;
  const exponents = [];
  for (let e = lo; e <= hi; e += 1) exponents.push(e);
  const labels = exponents.map((e) => `'${percent ? percentOfTen(e) : powerOfTen(e)}'`).join(",");
  return {
    values: exponents.filter((e) => (e - lo) % step === 0).map((e) => Number(`1e${e}`)),
    labelExpr: `[${labels}][round(log(datum.value) / LN10) - (${lo})]`,
  };
}

/**
 * Labels at the ends of the lines, `[{x, y, label}]`, or none when they would not read: a narrow
 * chart, a single series, lines that do not end at the same x, or two labels closer than
 * `END_LABEL_GAP`. Then the legend and the tooltip name the series, as they always do.
 */
function endLabels(o, height) {
  if (!o.endLabels || o.width < END_LABEL_MIN_WIDTH || o.series.length < 2) return [];
  const ends = o.series.map((s) => {
    const drawn = s.rows.filter((r) => r.y !== null);
    return { label: s.label, ...drawn[drawn.length - 1] };
  });
  if (ends.some((e) => e.x === undefined || e.x !== ends[0].x)) return [];
  const f = o.y.log ? Math.log10 : (v) => v;
  const [d0, d1] = o.y.domain.map(f);
  const px = ends.map((e) => height * (1 - (f(e.y) - d0) / (d1 - d0))).sort((a, b) => a - b);
  if (px.some((p, i) => i > 0 && p - px[i - 1] < END_LABEL_GAP)) return [];
  return ends.map((e) => ({ x: e.x, y: e.y, label: e.label }));
}

// -- Line charts ------------------------------------------------------------------------------

/**
 * A chart of one or more series against the budget: lines with markers, each with its interval
 * band where its rows have one.
 *
 * `o`:
 * - `t`, `width`, `height`, `description`.
 * - `x`: `{title, ticks, domain, band, hide}`. With `band`, x is the band scale of the bar chart
 *   stacked above it, so that the two line up; `hide` leaves the axis' labels out.
 * - `y`: `{title, log, percent, domain, ticks, format, write(row)}`: `write` is a row's value as
 *   text, and `percent` labels a log axis of fractions in percent.
 * - `series`: `[{key, label, style: {color, dash, shape}, rows: [{x, y, lo, hi, off}]}]`. A row's
 *   `y` is null where there is no value to draw; `off` marks one that is not finite, which is
 *   drawn as a cross at the top of the chart.
 * - `marks`: `[{x, label}]`, events drawn as vertical dashed lines (the storyboard's expansions).
 * - `step`: draw steps, for a count that changes at an update.
 * - `endLabels`: label the lines at their ends when the labels fit.
 * - `tip(x)`: more rows for the tooltip at `x`, `[{key, value, name}]`.
 *
 * Returns `{spec, tips}` for `figureCard`.
 */
export function lineChart(o) {
  const { t } = o;
  const height = o.height ?? 300;
  const keys = o.series.map((s) => s.key);
  const scaleOf = (range) => ({ domain: keys, range });
  const color = { field: "k", type: "nominal", scale: scaleOf(o.series.map((s) => s.style.color)), legend: null };

  const x = {
    field: "x",
    type: o.x.band ? "ordinal" : "quantitative",
    title: o.x.hide ? null : o.x.title,
    scale: o.x.band
      ? { type: "band", domain: o.x.domain, paddingInner: 0.25, paddingOuter: 0.2 }
      : { domain: o.x.domain, nice: false },
    axis: o.x.hide
      ? { labels: false, ticks: false, title: null }
      : { values: o.x.ticks, labelAngle: 0, labelOverlap: true, ...(o.x.band ? {} : { format: "d" }) },
  };
  const log = o.y.log ? logAxis(o.y.domain, o.y.percent) : null;
  const y = {
    field: "y",
    type: "quantitative",
    title: o.y.title,
    scale: o.y.log
      ? { type: "log", domain: o.y.domain, nice: false }
      : { domain: o.y.domain, nice: false, zero: false },
    axis: {
      values: log ? log.values : o.y.ticks,
      ...(log ? { labelExpr: log.labelExpr } : { format: o.y.format ?? "~g" }),
      minExtent: Y_EXTENT,
      // Percentages over many decades are wider than the shared extent ("1,000,000%"): the axis
      // then takes the room its labels need, so that its title stays clear of them
      ...(o.y.percent ? {} : { maxExtent: Y_EXTENT }),
    },
  };

  const values = [];
  const off = [];
  for (const s of o.series) {
    for (const r of s.rows) {
      values.push({ k: s.key, x: r.x, y: r.y, lo: r.lo ?? null, hi: r.hi ?? null });
      if (r.off) off.push({ k: s.key, x: r.x });
    }
  }
  const xs = [...new Set(values.map((v) => v.x))].sort((a, b) => a - b);
  const tips = new Map();
  const hover = xs.map((xv) => {
    const rows = [];
    for (const s of o.series) {
      const row = s.rows.find((r) => r.x === xv);
      if (row) rows.push({ key: () => lineKey(s.style), value: o.y.write(row), name: s.label });
    }
    const id = `x${xv}`;
    tips.set(id, { title: `B = ${xv}`, rows: [...rows, ...(o.tip ? o.tip(xv) : [])] });
    return { x: xv, tip: id };
  });

  const layer = [];
  if (values.some((v) => v.lo !== null && v.hi !== null)) {
    layer.push({
      transform: [{ filter: "isValid(datum.lo) && isValid(datum.hi)" }],
      mark: { type: "area", opacity: 0.12 },
      encoding: { x, y: { ...y, field: "lo" }, y2: { field: "hi" }, color },
    });
  }
  if (o.marks?.length) {
    layer.push({
      data: { values: o.marks },
      mark: { type: "rule", color: t.ink2, strokeWidth: 1.5, strokeDash: [3, 3] },
      encoding: { x },
    });
  }
  layer.push({
    mark: {
      type: "line",
      strokeWidth: 2,
      strokeJoin: "round",
      strokeCap: "round",
      interpolate: o.step ? "step-after" : "linear",
      invalid: "break-paths-filter-domains",
    },
    encoding: {
      x,
      y,
      color,
      strokeDash: { field: "k", type: "nominal", scale: scaleOf(o.series.map((s) => s.style.dash)), legend: null },
    },
  });
  layer.push({
    transform: [{ filter: "isValid(datum.y)" }],
    mark: { type: "point", filled: true, opacity: 1, stroke: t.surface, strokeWidth: 1.5 },
    encoding: {
      x,
      y,
      color,
      shape: { field: "k", type: "nominal", scale: scaleOf(o.series.map((s) => s.style.shape)), legend: null },
      size: { condition: { param: "hover", empty: false, value: 120 }, value: o.dense ? 36 : 64 },
    },
  });
  if (off.length) {
    layer.push({
      data: { values: off },
      mark: { type: "point", shape: "cross", angle: 45, filled: true, opacity: 1, size: 70 },
      encoding: { x, y: { value: 5 }, color },
    });
  }
  const labels = endLabels(o, height);
  if (labels.length) {
    layer.push({
      data: { values: labels },
      mark: { type: "text", align: "left", baseline: "middle", dx: 10, color: t.ink },
      encoding: { x, y, text: { field: "label" } },
    });
  }
  // The crosshair: the rule at the budget nearest to the pointer, whose tooltip has every series
  layer.push({
    data: { values: hover },
    params: [
      {
        name: "hover",
        select: { type: "point", fields: ["x"], nearest: true, on: "pointerover", clear: "pointerout" },
      },
    ],
    mark: { type: "rule", color: t.ink2, strokeWidth: 1 },
    encoding: {
      x,
      opacity: { condition: { param: "hover", empty: false, value: 0.6 }, value: 0 },
      tooltip: { field: "tip", type: "nominal" },
    },
  });

  return {
    tips,
    spec: {
      $schema: VL_SCHEMA,
      description: o.description,
      width: o.width,
      height,
      // The fit counts the end labels, which reach past the plot, so they need no padding here
      autosize: { type: "fit-x", contains: "padding" },
      padding: { left: 0, right: 8, top: 10, bottom: 0 },
      config: config(t),
      data: { values },
      layer,
    },
  };
}

// -- The storyboard's stacked weights (Fig. 2b) -----------------------------------------------

/**
 * Stacked BIC weights per budget: one segment per top law, in rank order from the bottom, and
 * one for all other laws. Segments are separated by a gap in the surface colour.
 *
 * `o`: `{t, width, height, description, budgets, laws: [{label, expr, color}], other: {label,
 * color}, rows: [{x, rank, weight}]` with rank null for the other laws`, marks: [{x, label}]}`.
 */
export function weightsChart(o) {
  const { t } = o;
  const height = o.height ?? 240;
  const n = o.laws.length;
  const segments = [...o.laws, o.other];
  const plot = Math.max(120, o.width - Y_EXTENT - 40);
  const bar = Math.max(3, Math.min(24, Math.floor((plot / o.budgets.length) * 0.75)));
  const tips = new Map();
  const values = [];
  for (const r of o.rows) {
    const rank = r.rank ?? n;
    const segment = segments[rank];
    const id = `w${r.x}:${rank}`;
    tips.set(id, {
      title: `B = ${r.x}`,
      rows: [{ key: () => rectKey(segment.color), value: o.write(r.weight), name: segment.label }],
      note: segment.expr,
    });
    // A weight too small to see is in the table view, not drawn as a sliver
    if (r.weight > 0.001) values.push({ x: r.x, rank, w: r.weight, tip: id });
  }
  const x = {
    field: "x",
    type: "ordinal",
    title: null,
    scale: { type: "band", domain: o.budgets, paddingInner: 0.25, paddingOuter: 0.2 },
    axis: { labels: false, ticks: false },
  };
  const y = {
    type: "quantitative",
    title: "BIC weight",
    scale: { domain: [0, 1], nice: false },
    axis: { values: [0, 0.25, 0.5, 0.75, 1], format: ".2~f", minExtent: Y_EXTENT, maxExtent: Y_EXTENT },
  };
  const layer = [
    {
      params: [{ name: "segment", select: { type: "point", fields: ["tip"], on: "pointerover", clear: "pointerout" } }],
      mark: { type: "bar", size: bar, stroke: t.surface, strokeWidth: 1 },
      encoding: {
        x,
        y: { ...y, field: "w", stack: "zero" },
        color: {
          field: "rank",
          type: "ordinal",
          scale: { domain: segments.map((_, i) => i), range: segments.map((s) => s.color) },
          legend: null,
        },
        order: { field: "rank", type: "quantitative" },
        opacity: { condition: { param: "segment", value: 1 }, value: 0.45 },
        tooltip: { field: "tip", type: "nominal" },
      },
    },
  ];
  if (o.marks?.length) {
    layer.push(
      {
        data: { values: o.marks },
        mark: { type: "point", shape: "triangle-down", filled: true, opacity: 1, size: 60, color: t.ink, yOffset: -8 },
        encoding: { x, y: { ...y, datum: 1 } },
      },
      {
        data: { values: o.marks },
        mark: { type: "text", dy: -20, fontWeight: 600, color: t.ink },
        encoding: { x, y: { ...y, datum: 1 }, text: { field: "label" } },
      },
    );
  }
  return {
    tips,
    spec: {
      $schema: VL_SCHEMA,
      description: o.description,
      width: o.width,
      height,
      autosize: { type: "fit-x", contains: "padding" },
      padding: { left: 0, right: 8, top: 10, bottom: 0 },
      config: config(t),
      data: { values },
      layer,
    },
  };
}

// -- A figure on the page ---------------------------------------------------------------------

const cards = new Set();
let listening = false;

function listen() {
  if (listening) return;
  listening = true;
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    for (const card of cards) card.redraw();
  });
}

/**
 * A figure: its title, legend, charts and table view, in a card.
 *
 * `o`:
 * - `title`, `sub`: text, or nodes.
 * - `series`: the legend's entries, `[{key, label, style(t)}]`, where `style(t)` gives the
 *   swatch of the series in a theme (`lineKey` or `rectKey`). With `toggle` and two series or
 *   more, each entry is a button that hides and shows its series.
 * - `charts`: `[{build({width, t, shown}), title}]`, drawn one under the other, or side by side
 *   where there is room with `columns` (small multiples). `build` returns what `lineChart` or
 *   `weightsChart` does, or null to draw nothing; `shown(key)` says whether a series is shown.
 * - `table()`: the numbers of the figure as a table, its table view.
 * - `footer`: nodes under the figure.
 *
 * Returns `{element, redraw(), destroy()}`. The charts are redrawn when the card's width or the
 * page's theme changes.
 */
export function figureCard(o) {
  const hidden = new Set();
  const legend = el("div", { class: "legend" });
  const slots = o.charts.map((chart) => ({ ...chart, node: el("div", { class: "chart" }), result: null, run: 0 }));
  const panels = slots.map((slot) =>
    slot.title ? el("div", {}, el("div", { class: "card-sub" }, slot.title), slot.node) : slot.node,
  );
  const view = o.table ? details("Show the numbers as a table", o.table()) : null;
  const element = el(
    "figure",
    { class: "card" },
    el(
      "figcaption",
      {},
      el("div", { class: "card-title" }, o.title),
      o.sub ? el("div", { class: "card-sub" }, o.sub) : null,
    ),
    legend,
    o.columns ? el("div", { class: "grid-3" }, panels) : panels,
    view,
    ...(o.footer ?? []),
  );
  let width = 0;
  let timer;

  function drawLegend(t) {
    const toggles = o.toggle && o.series.length > 1;
    fill(
      legend,
      ...o.series.map((s) => {
        const content = [s.style(t), el("span", {}, s.label)];
        if (!toggles) return el("span", { class: "legend-item", title: s.title }, content);
        return el(
          "button",
          {
            type: "button",
            class: "legend-item",
            "aria-pressed": String(!hidden.has(s.key)),
            title: hidden.has(s.key) ? "Show this series" : "Hide this series",
            onClick: () => {
              if (hidden.has(s.key)) hidden.delete(s.key);
              else if (hidden.size < o.series.length - 1) hidden.add(s.key); // never the last one
              redraw();
            },
          },
          content,
        );
      }),
    );
    legend.hidden = o.series.length === 0;
  }

  async function redraw() {
    const t = tokens();
    drawLegend(t);
    await Promise.all(
      slots.map(async (slot) => {
        const w = Math.floor(slot.node.clientWidth);
        if (w < 80) return; // not laid out yet: the resize observer calls again
        slot.run += 1;
        const run = slot.run;
        const built = slot.build({ width: w, t, shown: (key) => !hidden.has(key) });
        if (!built) {
          slot.result?.finalize();
          slot.result = null;
          clear(slot.node);
          return;
        }
        if (!window.vegaEmbed) {
          if (slot === slots[0] && !slot.node.firstChild) {
            add(
              slot.node,
              el(
                "p",
                { class: "note" },
                "The chart library did not load, so this chart is not drawn. Its numbers are in the table below.",
              ),
            );
            if (view) view.open = true;
          }
          return;
        }
        slot.node.classList.add("is-stale");
        slot.node.style.minHeight = `${slot.node.offsetHeight}px`; // no jump while it is redrawn
        try {
          const target = el("div");
          const result = await window.vegaEmbed(target, built.spec, {
            actions: false,
            renderer: "svg",
            tooltip: tooltipHandler(built.tips),
          });
          if (run !== slot.run) {
            result.finalize(); // a later redraw overtook this one
            return;
          }
          slot.result?.finalize();
          slot.result = result;
          fill(slot.node, target);
        } finally {
          if (run === slot.run) {
            slot.node.classList.remove("is-stale");
            slot.node.style.minHeight = "";
          }
        }
      }),
    );
  }

  const observer = new ResizeObserver(() => {
    const w = Math.floor(element.clientWidth);
    if (w === width) return;
    width = w;
    clearTimeout(timer);
    timer = setTimeout(redraw, 60);
  });
  observer.observe(element);
  const card = {
    element,
    redraw,
    destroy() {
      observer.disconnect();
      clearTimeout(timer);
      cards.delete(card);
      for (const slot of slots) {
        slot.run += 1;
        slot.result?.finalize();
      }
      hideTip();
    },
  };
  cards.add(card);
  listen();
  return card;
}
