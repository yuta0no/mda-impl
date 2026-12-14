// The sections of a snapshot, which the front page and the snapshot page both show.
//
// Each function takes a snapshot (`loadSnapshot`) and returns a `<section>`, or null when the
// snapshot has nothing for it. The numbers are shown as the data files have them: this module
// lays out and formats, and estimates nothing.

import { REPO, armLabel, armStyle, cellKey, loadWorld, seriesOf } from "./data.js";
import { add, armCell, clear, el, fill, segmented, select, table } from "./dom.js";
import { LAW_HUES, figureCard, lineChart, lineKey, logDomain, rectKey, styleOf, weightsChart } from "./figures.js";
import * as fmt from "./format.js";

const X_TITLE = "Total observations, B";
const PLAIN = { hue: "grey", dash: "-", marker: "o" }; // an arm no figure gives a style to
// Styles for the arms of a world's curves that no figure draws on their own (the random-design
// arms, say), taken in this order and never reused: an arm past them is plain
const SPARE = [
  { hue: "green", dash: "-", marker: "s" },
  { hue: "red", dash: "--", marker: "v" },
  { hue: "violet", dash: "-.", marker: "P" },
  { hue: "magenta", dash: ":", marker: "D" },
];

function section(id, title, lead, ...content) {
  return el(
    "section",
    { id, "aria-labelledby": `${id}-title` },
    el("h2", { id: `${id}-title` }, title),
    lead ? el("p", {}, lead) : null,
    ...content,
  );
}

function commit(sha) {
  return sha ? el("a", { href: `${REPO}/commit/${sha}`, class: "mono" }, sha.slice(0, 7)) : fmt.noValue;
}

/** Links to a figure's static twins, drawn by `mda-impl report` in the paper's layout. */
function staticLinks(snapshot, figure, lead = "The same figure in the paper's layout: ") {
  const files = snapshot.figures.filter((f) => f.figure === figure);
  if (!files.length) return null;
  const links = files.flatMap((f, i) => [
    i ? " · " : "",
    el("a", { href: `${snapshot.base}/figs/${f.file}` }, f.file.split(".").pop().toUpperCase()),
  ]);
  return el("p", { class: "note" }, lead, links);
}

/** One of the paper's numbers as text, in its own unit, with where the paper gives it. */
function paperCell(snapshot, id) {
  const row = id ? snapshot.paperNumbers.get(id) : null;
  if (!row) return fmt.noValue;
  const signed = (v) => (v >= 0 ? `+${v}` : String(v).replace("-", "−"));
  let text;
  if (row.unit === "percent") text = `${row.value}%`;
  else if (row.unit === "points") text = `${signed(row.value)} (${signed(row.lo)} to ${signed(row.hi)}) points`;
  else text = fmt.estimate(row.value, row.lo, row.hi, String);
  const where = row.source === "figure" ? `read off ${row.where}` : row.where;
  return [text, el("span", { class: "arm-id" }, where)];
}

function intervalNote(snapshot) {
  const s = snapshot.provenance.settings;
  return `${fmt.pct(s.level, 0)} intervals from ${fmt.count(s.n_boot)} bootstrap replicates that resample worlds`;
}

// -- Pass rates -------------------------------------------------------------------------------

function meter(row, paper) {
  const at = (v) => `${100 * Math.max(0, Math.min(1, v))}%`;
  const label =
    `${fmt.pct(row.rate)}, interval ${fmt.pct(row.lo)} to ${fmt.pct(row.hi)}` +
    (paper ? `; the paper reports ${paper.value}%` : "");
  return el(
    "div",
    { class: "meter", role: "img", "aria-label": label },
    el("div", { class: "meter-fill", style: `width: ${at(row.rate)}` }),
    el("div", { class: "meter-ci", style: `left: ${at(row.lo)}; width: ${100 * (row.hi - row.lo)}%` }),
    paper ? el("div", { class: "meter-paper", style: `left: ${at(paper.value / 100)}` }) : null,
  );
}

export function passRates(snapshot) {
  const rows = snapshot.passRates;
  if (!rows.length) return null;
  const view = table({
    className: "pass-rates",
    groupBy: (r) => r.arm,
    rows,
    columns: [
      { label: "Arm", header: true, value: (r) => armCell(armLabel(snapshot, r.arm), r.arm) },
      { label: "B", num: true, value: (r) => r.budget },
      { label: "Pass rate (interval)", num: true, value: (r) => fmt.estimate(r.rate, r.lo, r.hi, fmt.pct) },
      { label: "Paper", value: (r) => paperCell(snapshot, r.paper) },
      {
        label: el("span", { class: "visually-hidden" }, "Pass rate, drawn"),
        value: (r) => meter(r, r.paper ? snapshot.paperNumbers.get(r.paper) : null),
      },
      { label: "Cells passed", num: true, value: (r) => `${fmt.count(r.passed)} of ${fmt.count(r.cells)}` },
      { label: "Canonical", num: true, value: (r) => `${r.canonical_passed} of ${r.canonical_cells}` },
      { label: "Out of library", num: true, value: (r) => `${r.compound_passed} of ${r.compound_cells}` },
    ],
  });
  const key = el(
    "div",
    { class: "note meter-key" },
    el(
      "span",
      {},
      el("span", { class: "meter" }, el("span", { class: "meter-fill", style: "width: 70%" })),
      "our pass rate",
    ),
    el(
      "span",
      {},
      el("span", { class: "meter" }, el("span", { class: "meter-ci", style: "left: 15%; width: 70%" })),
      "its interval",
    ),
    el(
      "span",
      {},
      el("span", { class: "meter" }, el("span", { class: "meter-paper", style: "left: 50%; top: 2px" })),
      "the paper's value",
    ),
  );
  return section(
    "pass-rates",
    "Pass rates",
    "A cell (one world with one seed) passes when the law it ends with has an RMSLE below 0.05 on the " +
      "benchmark's test grid. Every cell of the grid counts: a cell without a result is a failure.",
    el("div", { class: "card" }, view, key),
    el("p", { class: "note" }, `Intervals: ${intervalNote(snapshot)}.`),
  );
}

// -- Curves against the budget (Figs. 2a, 6 and 7) --------------------------------------------

/**
 * A card with the curves of one panel of a figure. `y` is `{title, log}`, or `{title, percent}`
 * for a rate; `domainRows` fixes the y domain to that of other rows (panels on shared axes).
 */
function curvesCard(snapshot, { figure, panel, title, sub, y, domainRows, height = 320 }) {
  const rows = snapshot.curves.filter((r) => r.figure === figure && r.panel === panel);
  if (!rows.length) return null;
  const budgets = [...new Set(rows.map((r) => r.budget))].sort((a, b) => a - b);
  const series = [...new Set(rows.map((r) => r.series))].map((key) => {
    const meta = seriesOf(snapshot, figure, key) ?? { ...PLAIN, label: key };
    return { key, label: meta.label, meta, rows: rows.filter((r) => r.series === key) };
  });
  const write = y.percent ? fmt.pct : fmt.sig;
  const extent = (list) => list.flatMap((r) => [r.value, r.lo, r.hi]);
  return figureCard({
    title,
    sub,
    toggle: true,
    series: series.map((s) => ({ key: s.key, label: s.label, style: (t) => lineKey(styleOf(s.meta, t)) })),
    charts: [
      {
        build: ({ width, t, shown }) => {
          const visible = series.filter((s) => shown(s.key));
          return lineChart({
            t,
            width,
            height,
            description: `${title}: ${visible.map((s) => s.label).join(", ")}`,
            endLabels: true,
            x: { title: X_TITLE, ticks: budgets, domain: [budgets[0] - 0.6, budgets[budgets.length - 1] + 0.6] },
            y: y.percent
              ? {
                  title: y.title,
                  domain: [0, 1],
                  ticks: [0, 0.25, 0.5, 0.75, 1],
                  format: ".0%",
                  write: (r) => fmt.estimate(r.y, r.lo, r.hi, write),
                }
              : {
                  title: y.title,
                  log: true,
                  domain: logDomain(extent(domainRows ?? visible.flatMap((s) => s.rows))),
                  write: (r) => fmt.estimate(r.y, r.lo, r.hi, write),
                },
            series: visible.map((s) => ({
              key: s.key,
              label: s.label,
              style: styleOf(s.meta, t),
              rows: s.rows.map((r) => ({ x: r.budget, y: r.value, lo: r.lo, hi: r.hi })),
            })),
          });
        },
      },
    ],
    table: () =>
      table({
        groupBy: (r) => r.series,
        rows,
        columns: [
          {
            label: "Series",
            header: true,
            value: (r) => armCell(seriesOf(snapshot, figure, r.series)?.label ?? r.series, r.arm),
          },
          { label: "B", num: true, value: (r) => r.budget },
          { label: y.short ?? y.title, num: true, value: (r) => write(r.value) },
          { label: "Interval", num: true, value: (r) => fmt.interval(r.lo, r.hi, write) },
          { label: "Cells", num: true, value: (r) => r.n_cells },
          { label: "Worlds", num: true, value: (r) => r.n_worlds },
        ],
      }),
  });
}

function contrastLabel(snapshot, r) {
  if (r.label) {
    // Fig. 7: a backend's arm with CMA-ES designs against its arm with random designs
    const label = seriesOf(snapshot, "fig7", r.label)?.label ?? r.label;
    return [`${label}: nMSLE ratio, CMA-ES / random designs`, el("span", { class: "arm-id" }, `${r.a} / ${r.b}`)];
  }
  const name = (arm) => seriesOf(snapshot, r.figure, arm)?.label ?? armLabel(snapshot, arm);
  const [a, b] = [name(r.a), name(r.b)];
  const what = r.quantity === "pass_difference" ? `Pass rate, ${a} minus ${b}` : `nMSLE ratio, ${a} / ${b}`;
  return `${what}${r.subset === "compound" ? ", out-of-library worlds" : ""}`;
}

/** The paired contrasts of a figure, each next to the paper's where the paper reports it. */
function contrastsTable(snapshot, figure) {
  const rows = snapshot.contrasts.filter((r) => r.figure === figure);
  if (!rows.length) return null;
  const ours = (r) =>
    r.quantity === "pass_difference"
      ? `${fmt.estimate(r.value, r.lo, r.hi, fmt.points)} points`
      : fmt.estimate(r.value, r.lo, r.hi);
  return el(
    "div",
    { class: "card" },
    el("div", { class: "card-title" }, "Paired contrasts"),
    table({
      rows,
      columns: [
        { label: "Contrast", header: true, value: (r) => contrastLabel(snapshot, r) },
        { label: "B", num: true, value: (r) => r.budget },
        { label: "Ours (interval)", num: true, value: ours },
        { label: "Cells", num: true, value: (r) => r.n_cells },
        { label: "Paper", value: (r) => paperCell(snapshot, r.paper) },
      ],
    }),
  );
}

function cohortNote(snapshot) {
  const cohort = snapshot.cohorts.fig2a;
  const rule = cohort.paper_rule
    ? "This is the paper's rule, since LLM-AutoSciLab is among them; the paper's own cohort is 115 cells in 54 worlds."
    : "It is not the paper's cohort of 115 cells in 54 worlds, which LLM-AutoSciLab defines and this snapshot does not have.";
  return el(
    "p",
    { class: "note" },
    `Cohort: ${fmt.count(cohort.cells)} of the ${fmt.plural(snapshot.provenance.grid.cells, "cell")}, in ` +
      `${fmt.plural(cohort.worlds, "world")}: those where every arm shown has a finite nMSLE at every budget ` +
      `at which it was evaluated. ${rule} Seeds are averaged within a world, and worlds combined by a ` +
      `geometric mean. Bands: ${intervalNote(snapshot)}.`,
  );
}

/** Fig. 2a as a card with its notes: the front page shows it without the section around it. */
export function fig2aCard(snapshot) {
  const cohort = snapshot.cohorts.fig2a;
  const card = curvesCard(snapshot, {
    figure: "fig2a",
    panel: "nmsle",
    title: "Predictive error against the budget",
    sub: cohort ? `Held-out nMSLE on ${fmt.count(cohort.cells)} matched cells; lower is better` : null,
    y: { title: "nMSLE (log scale)", short: "nMSLE", log: true },
  });
  return card && [card.element, cohortNote(snapshot), staticLinks(snapshot, "fig2a")];
}

export function fig2a(snapshot) {
  const card = fig2aCard(snapshot);
  const contrasts = contrastsTable(snapshot, "fig2a");
  if (!card && !contrasts) return null;
  return section(
    "fig2a",
    "Predictive error against the budget (Fig. 2a)",
    "Normalised mean squared log error on each cell's held-out query set, after B observations: " +
      "3 passive ones, then one experiment at a time.",
    ...(card ?? []),
    contrasts,
  );
}

export function fig6(snapshot) {
  const nmsle = curvesCard(snapshot, {
    figure: "fig6",
    panel: "nmsle",
    title: "Predictive error",
    sub: snapshot.cohorts.fig6 ? `nMSLE on ${fmt.count(snapshot.cohorts.fig6.cells)} cells finite in both arms` : null,
    y: { title: "nMSLE (log scale)", short: "nMSLE", log: true },
    height: 280,
  });
  const pass = curvesCard(snapshot, {
    figure: "fig6",
    panel: "pass",
    title: "Benchmark pass rate",
    sub: "Over every cell of the grid; higher is better",
    y: { title: "Pass rate", percent: true },
    height: 280,
  });
  if (!nmsle && !pass) return null;
  return section(
    "fig6",
    "The gain from LLM-proposed laws (Fig. 6)",
    "The hybrid arm against the same agent restricted to the nine laws of the seed library, which makes no LLM call.",
    el("div", { class: "grid-2" }, nmsle?.element, pass?.element),
    contrastsTable(snapshot, "fig6"),
    staticLinks(snapshot, "fig6"),
  );
}

/** The hybrid arm per LLM, which is not a figure of the paper: only in a snapshot that has it. */
export function llms(snapshot) {
  const cohort = snapshot.cohorts.llms;
  const nmsle = curvesCard(snapshot, {
    figure: "llms",
    panel: "nmsle",
    title: "Predictive error",
    sub: cohort ? `nMSLE on ${fmt.count(cohort.cells)} cells finite in every arm drawn` : null,
    y: { title: "nMSLE (log scale)", short: "nMSLE", log: true },
    height: 280,
  });
  const pass = curvesCard(snapshot, {
    figure: "llms",
    panel: "pass",
    title: "Benchmark pass rate",
    sub: "Over every cell of the grid; higher is better",
    y: { title: "Pass rate", percent: true },
    height: 280,
  });
  if (!nmsle && !pass) return null;
  return section(
    "llms",
    "The hybrid arm on other LLMs",
    "The same agent with another LLM proposing its laws, one line per LLM. This comparison is ours: the paper has no such figure.",
    el("div", { class: "grid-2" }, nmsle?.element, pass?.element),
    cohort
      ? el(
          "p",
          { class: "note" },
          `Cohort: ${fmt.plural(cohort.cells, "cell")} in ${fmt.plural(cohort.worlds, "world")}, finite in every arm drawn. ` +
            `Seeds are averaged within a world, and worlds combined by a geometric mean. Bands: ${intervalNote(snapshot)}.`,
        )
      : null,
    staticLinks(snapshot, "llms", "The same figure as an image: "),
  );
}

/** A snapshot's hand-written notes, one section each: paragraphs, a table of text, and points. */
export function notes(list) {
  return list
    .filter((note) => /^[a-z0-9][a-z0-9-]*$/.test(note.id ?? "") && note.title)
    .map((note) => {
      const fields = note.table?.fields ?? [];
      return section(
        `note-${note.id}`,
        note.title,
        null,
        ...(note.paragraphs ?? []).map((text) => el("p", {}, text)),
        fields.length
          ? table({
              columns: fields.map((label, i) => ({ label, header: i === 0, num: i > 0, value: (row) => row[i] })),
              rows: note.table.rows ?? [],
            })
          : null,
        (note.points ?? []).length ? el("ul", {}, note.points.map((text) => el("li", {}, text))) : null,
      );
    });
}

export function fig7(snapshot) {
  const all = snapshot.curves.filter((r) => r.figure === "fig7");
  if (!all.length) return null;
  const panel = (name, title) =>
    curvesCard(snapshot, {
      figure: "fig7",
      panel: name,
      title,
      y: { title: "nMSLE (log scale)", short: "nMSLE", log: true },
      domainRows: all, // the two panels share their axes, as in the paper
      height: 280,
    });
  const cohort = snapshot.cohorts.fig7;
  return section(
    "fig7",
    "Experiment design: CMA-ES against random (Fig. 7)",
    "Held-out nMSLE per inference backend, with designs that maximise model disagreement by CMA-ES " +
      "and with designs drawn at random. Lines are geometric means over cells.",
    el(
      "div",
      { class: "grid-2" },
      panel("cma", "EIG")?.element ??
        el("p", { class: "empty" }, "No arm with CMA-ES designs has results in this snapshot."),
      panel("random", "random")?.element ??
        el("p", { class: "empty" }, "No arm with random designs has results in this snapshot yet."),
    ),
    cohort
      ? el(
          "p",
          { class: "note" },
          `Cohort: ${fmt.plural(cohort.cells, "cell")} in ${fmt.plural(cohort.worlds, "world")}, finite in every arm drawn. Bands: ${intervalNote(snapshot)}.`,
        )
      : null,
    contrastsTable(snapshot, "fig7"),
    staticLinks(snapshot, "fig7"),
  );
}

// -- Passes per world -------------------------------------------------------------------------

const SUBSETS = [
  { value: "all", label: "All" },
  { value: "canonical", label: "Canonical" },
  { value: "compound", label: "Out of library" },
];

function inSubset(world, subset) {
  return subset === "all" || world.kind === subset;
}

/**
 * Seeds passed per world and arm at one budget. `onWorld(world)` is called when a world's name
 * is activated; the returned section has `select(world)`, which marks a world's row.
 */
export function passGrid(snapshot, { onWorld }) {
  if (!snapshot.passes.length) return null;
  const arms = [...new Set(snapshot.passes.map((r) => r.arm))];
  const byKey = new Map(snapshot.passes.map((r) => [`${r.arm}|${r.world}|${r.seed}|${r.budget}`, r.passed]));
  const nSeeds = snapshot.seeds.length;
  const state = { budget: snapshot.passBudgets[snapshot.passBudgets.length - 1], subset: "all", world: null };
  const body = el("div");

  function cell(arm, world) {
    const results = snapshot.seeds.map((seed) => byKey.get(`${arm}|${world}|${seed}|${state.budget}`));
    const passed = results.filter((p) => p === true).length;
    const unlogged = results.filter((p) => p === null || p === undefined).length;
    const level = levelOf(passed);
    const title =
      `${passed} of ${fmt.plural(nSeeds, "seed")} passed` +
      (unlogged ? `; ${unlogged} without a result, counted as failed` : "");
    if (unlogged) state.unlogged = true;
    return {
      passed,
      node: el("span", { class: "count", dataset: { level }, title }, `${passed}/${nSeeds}${unlogged ? "*" : ""}`),
    };
  }

  const levelOf = (passed) => (passed === 0 ? 0 : Math.max(1, Math.round((3 * passed) / nSeeds)));

  function draw() {
    state.unlogged = false;
    const worlds = snapshot.worlds.filter((w) => inSubset(w, state.subset));
    const totals = new Map(arms.map((arm) => [arm, 0]));
    const rows = worlds.map((w) => {
      const tr = el(
        "tr",
        { "aria-selected": w.world === state.world ? "true" : null },
        el(
          "th",
          { scope: "row" },
          el("button", { type: "button", class: "linklike mono", onClick: () => onWorld(w.world) }, w.world),
        ),
      );
      for (const arm of arms) {
        const c = cell(arm, w.world);
        totals.set(arm, totals.get(arm) + c.passed);
        add(tr, el("td", { class: "cell" }, c.node));
      }
      return tr;
    });
    const cells = worlds.length * nSeeds;
    fill(
      body,
      el(
        "div",
        { class: "table-wrap" },
        el(
          "table",
          { class: "pass-grid" },
          el(
            "thead",
            {},
            el(
              "tr",
              {},
              el("th", { scope: "col" }, "World"),
              arms.map((arm) => el("th", { scope: "col", class: "cell" }, armCell(armLabel(snapshot, arm), arm))),
            ),
          ),
          el("tbody", {}, rows),
          el(
            "tfoot",
            {},
            el(
              "tr",
              { class: "group-start" },
              el("th", { scope: "row" }, `Cells passed, of ${fmt.count(cells)}`),
              arms.map((arm) => el("td", { class: "cell" }, fmt.count(totals.get(arm)))),
            ),
          ),
        ),
      ),
      el(
        "p",
        { class: "note scale-key pass-grid" },
        `Seeds passed, of ${nSeeds}: `,
        counts.map((k) => el("span", { class: "count", dataset: { level: levelOf(k) } }, `${k}/${nSeeds}`)),
        state.unlogged ? " · * a seed without a result, which counts as a failure" : "",
      ),
    );
  }

  const controls = el(
    "div",
    { class: "controls" },
    segmented({
      label: "Budget B",
      options: snapshot.passBudgets.map((b) => ({ value: b, label: String(b) })),
      value: state.budget,
      onChange: (b) => {
        state.budget = b;
        draw();
      },
    }),
    segmented({
      label: "Worlds",
      options: SUBSETS,
      value: state.subset,
      onChange: (s) => {
        state.subset = s;
        draw();
      },
    }),
  );
  // The key shows every count when the seeds are few, else the ends and the middle
  const counts =
    nSeeds <= 6 ? [...Array(nSeeds + 1).keys()] : [0, Math.ceil(nSeeds / 3), Math.ceil((2 * nSeeds) / 3), nSeeds];
  draw();
  const node = section(
    "worlds",
    "Passes by world",
    "How many seeds of each world pass at a budget. Choose a world's name to see its curves and storyboards below.",
    controls,
    el("div", { class: "card" }, body),
  );
  node.select = (world) => {
    state.world = world;
    draw();
  };
  return node;
}

// -- One world: curves per seed, passes, and the storyboard -----------------------------------

function seedCurves(snapshot, data) {
  const arms = [...new Set(data.curves.map((r) => r.arm))];
  if (!arms.length) return null;
  let spare = 0;
  const meta = new Map(
    arms.map((arm) => {
      const own = armStyle(snapshot, arm, null);
      if (!own) spare += 1;
      return [arm, own ?? SPARE[spare - 1] ?? PLAIN];
    }),
  );
  const budgets = [...new Set(data.curves.map((r) => r.budget))].sort((a, b) => a - b);
  const seeds = snapshot.seeds.filter((seed) => data.curves.some((r) => r.seed === seed));
  const plottable = (r) => Number.isFinite(r.nmsle) && r.nmsle > 0;
  const hasCohort = Boolean(snapshot.cohorts.fig2a);
  const card = figureCard({
    title: "Held-out nMSLE of each seed",
    sub: "One line per arm; a cross at the top marks a budget at which the error is not finite",
    toggle: true,
    columns: true,
    series: arms.map((arm) => ({
      key: arm,
      label: armLabel(snapshot, arm),
      style: (t) => lineKey(styleOf(meta.get(arm), t)),
    })),
    charts: seeds.map((seed) => ({
      title:
        `Seed ${seed}` +
        (hasCohort
          ? snapshot.cohort.has(cellKey(data.world, seed))
            ? " · in the Fig. 2a cohort"
            : " · not in the Fig. 2a cohort"
          : ""),
      build: ({ width, t, shown }) => {
        const visible = arms.filter(shown);
        const domain = logDomain(data.curves.filter((r) => shown(r.arm) && plottable(r)).map((r) => r.nmsle));
        return lineChart({
          t,
          width,
          height: 220,
          dense: true,
          description: `Held-out nMSLE of seed ${seed} of ${data.world}: ${visible.map((a) => armLabel(snapshot, a)).join(", ")}`,
          x: {
            title: X_TITLE,
            ticks: budgets.filter((b) => b % 5 === 0 || b === budgets[0]),
            domain: [budgets[0] - 0.6, budgets[budgets.length - 1] + 0.6],
          },
          y: {
            title: "nMSLE (log scale)",
            log: true,
            domain,
            write: (r) => (r.off ? "not finite" : fmt.sig(r.y)),
          },
          series: visible.map((arm) => ({
            key: arm,
            label: armLabel(snapshot, arm),
            style: styleOf(meta.get(arm), t),
            rows: data.curves
              .filter((r) => r.arm === arm && r.seed === seed)
              .map((r) => ({ x: r.budget, y: plottable(r) ? r.nmsle : null, off: !plottable(r) })),
          })),
        });
      },
    })),
    table: () => {
      const columns = arms.flatMap((arm) => seeds.map((seed) => ({ arm, seed })));
      const value = new Map(data.curves.map((r) => [`${r.arm}|${r.seed}|${r.budget}`, r.nmsle]));
      return table({
        rows: budgets,
        columns: [
          { label: "B", header: true, value: (b) => b },
          ...columns.map((c) => ({
            label: `${c.arm}, seed ${c.seed}`,
            num: true,
            value: (b) => (value.has(`${c.arm}|${c.seed}|${b}`) ? fmt.sig(value.get(`${c.arm}|${c.seed}|${b}`)) : ""),
          })),
        ],
      });
    },
  });
  return card;
}

function worldPasses(snapshot, world) {
  const rows = snapshot.passes.filter((r) => r.world === world);
  if (!rows.length) return null;
  const cells = [...new Map(rows.map((r) => [`${r.arm}|${r.seed}`, { arm: r.arm, seed: r.seed }])).values()];
  const result = new Map(rows.map((r) => [`${r.arm}|${r.seed}|${r.budget}`, r.passed]));
  const write = (p) => (p === true ? "Pass" : p === false ? "Fail" : "No result");
  return el(
    "div",
    { class: "card" },
    el("div", { class: "card-title" }, "Passes of this world's cells"),
    table({
      groupBy: (c) => c.arm,
      rows: cells,
      columns: [
        { label: "Arm", header: true, value: (c) => armCell(armLabel(snapshot, c.arm), c.arm) },
        { label: "Seed", num: true, value: (c) => c.seed },
        ...snapshot.passBudgets.map((b) => ({
          label: `B = ${b}`,
          value: (c) => write(result.get(`${c.arm}|${c.seed}|${b}`)),
        })),
      ],
    }),
  );
}

function storyboardCard(snapshot, data, seed) {
  const board = data.storyboard;
  const steps = board.steps.filter((r) => r.seed === seed).sort((a, b) => a.budget - b.budget);
  if (!steps.length) return null;
  const laws = board.laws.filter((r) => r.seed === seed).sort((a, b) => a.rank - b.rank);
  const weights = board.weights.filter((r) => r.seed === seed);
  const budgets = steps.map((s) => s.budget);
  const marks = steps.filter((s) => s.retained !== null).map((s) => ({ x: s.budget, label: `+${s.retained}` }));
  const finite = (s) => Number.isFinite(s.nmsle) && s.nmsle > 0;
  const extra = (x) => {
    const step = steps.find((s) => s.budget === x);
    return step.retained === null
      ? []
      : [
          {
            value: `+${step.retained}`,
            name: step.retained === 1 ? "new law kept by an expansion" : "new laws kept by an expansion",
          },
        ];
  };
  const band = (more) => ({ band: true, domain: budgets, ...more });
  const top = Math.max(18, ...steps.map((s) => s.pool_size));
  const poolTicks = [];
  for (let v = 0; v <= top; v += 6) poolTicks.push(v);

  return figureCard({
    title: "Posterior storyboard",
    sub: `Seed ${seed} of ${data.world}, ${armLabel(snapshot, board.arm)}: the weight of the five laws that reach the largest weight`,
    series: [
      ...laws.map((law, i) => ({
        key: `law${i}`,
        label: law.name,
        title: law.expr,
        style: (t) => rectKey(t.hue[LAW_HUES[i]]),
      })),
      { key: "other", label: "All other laws", style: (t) => rectKey(t.hue.other) },
    ],
    charts: [
      {
        build: ({ width, t }) =>
          weightsChart({
            t,
            width,
            height: 230,
            description: `Normalised BIC weights of the top laws after each update, seed ${seed} of ${data.world}`,
            budgets,
            laws: laws.map((law, i) => ({ label: law.name, expr: law.expr, color: t.hue[LAW_HUES[i]] })),
            other: { label: "All other laws", color: t.hue.other },
            rows: weights.map((w) => ({ x: w.budget, rank: w.rank, weight: w.weight })),
            marks,
            write: (w) => fmt.sig(w),
          }),
      },
      {
        build: ({ width, t }) =>
          lineChart({
            t,
            width,
            height: 140,
            description: `Held-out nMSLE after each update, seed ${seed} of ${data.world}`,
            x: band({ hide: true }),
            y: {
              title: "nMSLE (log)",
              log: true,
              domain: logDomain(steps.filter(finite).map((s) => s.nmsle)),
              write: (r) => (r.off ? "not finite" : fmt.sig(r.y)),
            },
            series: [
              {
                key: "nmsle",
                label: "Held-out nMSLE",
                style: { color: t.hue.blue, dash: [1, 0], shape: "circle" },
                rows: steps.map((s) => ({ x: s.budget, y: finite(s) ? s.nmsle : null, off: !finite(s) })),
              },
            ],
            marks,
            tip: extra,
          }),
      },
      {
        build: ({ width, t }) =>
          lineChart({
            t,
            width,
            height: 110,
            step: true,
            description: `Laws in the pool after each update, seed ${seed} of ${data.world}`,
            x: band({ title: X_TITLE, ticks: budgets }),
            y: { title: "Laws in pool", domain: [0, top + 2], ticks: poolTicks, write: (r) => String(r.y) },
            series: [
              {
                key: "pool",
                label: "Laws in the pool",
                style: { color: t.hue.grey, dash: [1, 0], shape: "circle" },
                rows: steps.map((s) => ({ x: s.budget, y: s.pool_size })),
              },
            ],
            marks,
            tip: extra,
          }),
      },
    ],
    table: () => {
      const weight = new Map(weights.map((w) => [`${w.budget}|${w.rank}`, w.weight]));
      return el(
        "div",
        {},
        table({
          caption: "The laws, by the largest weight they reach",
          rows: laws,
          columns: [
            { label: "Rank", num: true, value: (law) => law.rank + 1 },
            { label: "Name", header: true, value: (law) => law.name },
            { label: "Expression", value: (law) => el("span", { class: "mono" }, law.expr) },
          ],
        }),
        table({
          caption: "After each update",
          rows: steps,
          columns: [
            { label: "B", header: true, value: (s) => s.budget },
            { label: "nMSLE", num: true, value: (s) => fmt.sig(s.nmsle) },
            { label: "Laws in pool", num: true, value: (s) => s.pool_size },
            { label: "New laws kept", num: true, value: (s) => (s.retained === null ? "" : `+${s.retained}`) },
            ...laws.map((law) => ({
              label: `Weight ${law.rank + 1}`,
              num: true,
              value: (s) => fmt.sig(weight.get(`${s.budget}|${law.rank}`)),
            })),
            { label: "Others", num: true, value: (s) => fmt.sig(weight.get(`${s.budget}|null`)) },
          ],
        }),
      );
    },
    footer: [
      el(
        "p",
        { class: "note" },
        "▼ and a dashed line mark an expansion: the agent's predictive check failed, so it asked the LLM for " +
          "new laws. The number is how many of them are still in the pool after pruning.",
      ),
    ],
  });
}

// -- Fitted constants (spec D30) -------------------------------------------------------------

const CONSTANT_STATS = [
  { key: "median", label: "Median", hue: "blue", dash: "-", marker: "o" },
  { key: "p90", label: "90th percentile", hue: "orange", dash: "--", marker: "s" },
  { key: "max", label: "Largest", hue: "aqua", dash: ":", marker: "^" },
];
const CONSTANT_HUES = ["blue", "orange", "aqua", "yellow", "magenta", "green", "violet"];
const CONSTANT_MARKERS = ["o", "s", "^", "D", "v", "P"];
const ERROR_TITLE = "Relative error (log scale)";
const ORIGIN = { seed: "starting library", init: "LLM, at the start", expand: "LLM, at an expansion" };

/** The summary's rows for the arm that is shown: the storyboard's, or the first that has any. */
function constantRows(snapshot) {
  const arms = [...new Set(snapshot.constants.map((r) => r.arm))];
  const featured = snapshot.provenance.settings.storyboard?.arm;
  const arm = arms.includes(featured) ? featured : arms[0];
  return snapshot.constants.filter((r) => r.arm === arm && r.n > 0);
}

function constantsCard(snapshot) {
  const rows = constantRows(snapshot);
  if (!rows.length) return null;
  const budgets = rows.map((r) => r.budget);
  return figureCard({
    title: "Error of the fitted constants",
    sub:
      `${armLabel(snapshot, rows[0].arm)}, canonical worlds: |fitted − true| / true over the constants ` +
      "of the true law; lower is better",
    toggle: true,
    series: CONSTANT_STATS.map((s) => ({ key: s.key, label: s.label, style: (t) => lineKey(styleOf(s, t)) })),
    charts: [
      {
        build: ({ width, t, shown }) => {
          const visible = CONSTANT_STATS.filter((s) => shown(s.key));
          return lineChart({
            t,
            width,
            height: 300,
            description: `Relative error of the fitted constants against the budget: ${visible.map((s) => s.label).join(", ")}`,
            endLabels: true,
            x: { title: X_TITLE, ticks: budgets, domain: [budgets[0] - 0.6, budgets[budgets.length - 1] + 0.6] },
            y: {
              title: ERROR_TITLE,
              log: true,
              percent: true,
              domain: logDomain(rows.flatMap((r) => visible.map((s) => r[s.key]))),
              write: (r) => fmt.relative(r.y),
            },
            series: visible.map((s) => ({
              key: s.key,
              label: s.label,
              style: styleOf(s, t),
              rows: rows.map((r) => ({ x: r.budget, y: r[s.key] })),
            })),
          });
        },
      },
    ],
    table: () =>
      table({
        rows,
        columns: [
          { label: "B", header: true, value: (r) => r.budget },
          { label: "Cells with the true law in the pool", num: true, value: (r) => `${r.in_pool} of ${r.cells}` },
          { label: "With the largest weight", num: true, value: (r) => r.top },
          { label: "Constants", num: true, value: (r) => r.n },
          ...CONSTANT_STATS.map((s) => ({ label: s.label, num: true, value: (r) => fmt.relative(r[s.key]) })),
        ],
      }),
  });
}

function constantsNote(snapshot) {
  const rows = constantRows(snapshot);
  const last = rows[rows.length - 1];
  return el(
    "p",
    { class: "note" },
    "The agent starts with the law of each canonical world in its library, with the constants free. Each constant, " +
      "as fitted to the observations so far, is compared with the benchmark's value. At B = " +
      `${last.budget} that law is in the pool of ${last.in_pool} of the ${fmt.plural(last.cells, "cell")}, and ` +
      `has the largest weight in ${last.top}. An observation carries 1% noise and a background effect of ` +
      "temperature and pH of up to about 6%, which the true law leaves out, so the constants that fit the data " +
      "best are not exactly the benchmark's. The other worlds are left out: a law proposed for them need not " +
      "have the true law's constants.",
  );
}

/** The fitted constants as a card with its note, for the front page; null when there are none. */
export function constantsOf(snapshot) {
  const card = constantsCard(snapshot);
  return card && [card.element, constantsNote(snapshot)];
}

export function constants(snapshot) {
  const nodes = constantsOf(snapshot);
  if (!nodes) return null;
  return section(
    "constants",
    "Fitted constants",
    "How close the constants of the true law come to the benchmark's, as observations arrive. Each world's " +
      "own constants are under “One world at a time”.",
    ...nodes,
  );
}

/** A law's fitted constants in one line: "kcat = 4.964, Km = 0.1004". */
function constantsText(rows) {
  return rows.map((c) => `${c.name} = ${fmt.sig(c.value, 4)}`).join(", ");
}

/** A world's true law, and the law with the largest weight in one seed with its constants. */
function lawsCard(snapshot, data, seed) {
  if (!data.truth && !data.fits) return null;
  const laws = data.fits ? data.fits.laws.filter((r) => r.seed === seed) : [];
  const fitted = (law) => data.fits.constants.filter((c) => c.seed === seed && c.budget === law.budget);
  return el(
    "div",
    { class: "card stack" },
    el("div", { class: "card-title" }, "Laws and constants"),
    data.truth
      ? el(
          "div",
          {},
          el("div", { class: "card-sub" }, "The true law, as the benchmark computes it"),
          el("pre", { class: "law" }, data.truth.law),
        )
      : null,
    laws.length
      ? table({
          caption: `The law with the largest weight in seed ${seed}, ${armLabel(snapshot, data.fits.arm)}`,
          rows: laws,
          columns: [
            { label: "B", header: true, value: (r) => r.budget },
            { label: "Law", value: (r) => [r.name, el("span", { class: "arm-id" }, ORIGIN[r.origin] ?? r.origin)] },
            { label: "Expression", value: (r) => el("span", { class: "mono" }, r.expr) },
            { label: "Fitted constants", value: (r) => el("span", { class: "mono" }, constantsText(fitted(r))) },
            { label: "Weight", num: true, value: (r) => fmt.sig(r.weight) },
          ],
        })
      : null,
  );
}

/** A canonical world's constants in one seed, against the benchmark's; null when it has none. */
function constantErrorsCard(snapshot, data, seed) {
  const rows = (data.fits?.errors ?? []).filter((r) => r.seed === seed);
  if (!rows.length) return null;
  const names = [...new Set(rows.map((r) => r.name))];
  const budgets = [...new Set(rows.map((r) => r.budget))].sort((a, b) => a - b);
  const style = (i) => ({
    hue: CONSTANT_HUES[i % CONSTANT_HUES.length],
    dash: "-",
    marker: CONSTANT_MARKERS[i % CONSTANT_MARKERS.length],
  });
  const at = new Map(rows.map((r) => [`${r.name}|${r.budget}`, r]));
  const shownAt = snapshot.provenance.settings.fig2a_budgets.filter((b) => budgets.includes(b));
  return figureCard({
    title: "Constants of the true law",
    sub: `Seed ${seed} of ${data.world}, ${armLabel(snapshot, data.fits.arm)}: |fitted − true| / true; lower is better`,
    toggle: true,
    series: names.map((name, i) => ({ key: name, label: name, style: (t) => lineKey(styleOf(style(i), t)) })),
    charts: [
      {
        build: ({ width, t, shown }) => {
          const visible = names.filter((name) => shown(name));
          return lineChart({
            t,
            width,
            height: 240,
            description: `Relative error of each fitted constant against the budget, seed ${seed} of ${data.world}`,
            endLabels: true,
            x: { title: X_TITLE, ticks: budgets, domain: [budgets[0] - 0.6, budgets[budgets.length - 1] + 0.6] },
            y: {
              title: ERROR_TITLE,
              log: true,
              percent: true,
              domain: logDomain(rows.filter((r) => visible.includes(r.name)).map((r) => Math.abs(r.error))),
              write: (r) =>
                `${fmt.signedRelative(r.error)} (fitted ${fmt.sig(r.fitted, 4)}, true ${fmt.sig(r.true, 4)})`,
            },
            series: visible.map((name) => ({
              key: name,
              label: name,
              style: styleOf(style(names.indexOf(name)), t),
              rows: rows
                .filter((r) => r.name === name)
                .map((r) => ({
                  x: r.budget,
                  y: Math.abs(r.error) || null,
                  error: r.error,
                  fitted: r.fitted,
                  true: r.true,
                })),
            })),
          });
        },
      },
    ],
    table: () =>
      table({
        caption: "Fitted value and its error against the benchmark's",
        rows: names,
        columns: [
          { label: "Constant", header: true, value: (name) => name },
          { label: "True", num: true, value: (name) => fmt.sig(at.get(`${name}|${budgets[0]}`).true, 4) },
          ...shownAt.map((b) => ({
            label: `B = ${b}`,
            num: true,
            value: (name) => {
              const r = at.get(`${name}|${b}`);
              return r ? `${fmt.sig(r.fitted, 4)} (${fmt.signedRelative(r.error)})` : fmt.noValue;
            },
          })),
        ],
      }),
    footer: [
      el(
        "p",
        { class: "note" },
        "The law of the true form, from the starting library, wherever it is in the pool: it need not be the " +
          "law with the largest weight.",
      ),
    ],
  });
}

/**
 * The storyboard of one world on its own, for the front page, with a choice among the seeds
 * that have one. It opens on `seed`, or on the first seed when `seed` has none. Resolves to a
 * node, or to null when the snapshot has no storyboard for the world.
 */
export async function storyboardOf(snapshot, world, seed) {
  if (!snapshot.worlds.some((w) => w.world === world)) return null;
  const data = await loadWorld(snapshot, world);
  if (!data.storyboard) return null;
  const seeds = snapshot.seeds.filter((s) => data.storyboard.steps.some((r) => r.seed === s));
  if (!seeds.length) return null;
  const drawn = snapshot.provenance.settings.storyboard; // the cell of the static figure
  const slot = el("div", { class: "stack", "aria-live": "polite" });
  let card = null;
  const show = (s) => {
    card?.destroy();
    card = storyboardCard(snapshot, data, s);
    const isDrawn = drawn && drawn.world === world && drawn.seed === s;
    fill(slot, card.element, isDrawn ? staticLinks(snapshot, "fig2b") : null);
  };
  show(seeds.includes(seed) ? seed : seeds[0]);
  if (seeds.length === 1) return slot;
  const control = segmented({
    label: "Seed of the storyboard",
    options: seeds.map((s) => ({ value: s, label: String(s) })),
    value: seeds.includes(seed) ? seed : seeds[0],
    onChange: show,
  });
  return el("div", { class: "stack" }, el("div", { class: "controls" }, control), slot);
}

/**
 * The explorer of one world at a time. `start` is `{world, seed}` to open with, and
 * `onChange({world, seed})` is called when either changes. The returned section has
 * `show(world)`.
 */
export function worldExplorer(snapshot, { start = {}, onChange = () => {} } = {}) {
  if (!snapshot.worlds.length) return null;
  const featured = snapshot.provenance.settings.storyboard;
  const has = (world) => snapshot.worlds.some((w) => w.world === world);
  const state = {
    subset: "all",
    world: has(start.world) ? start.world : featured && has(featured.world) ? featured.world : snapshot.worlds[0].world,
    seed: snapshot.seeds.includes(start.seed) ? start.seed : featured ? featured.seed : snapshot.seeds[0],
  };
  const content = el("div", { class: "explorer stack", "aria-live": "polite" });
  let cards = [];
  let load = 0;

  const worldSelect = select({ label: "World", options: [], value: state.world, onChange: (w) => show(w) });
  const previous = el("button", { type: "button", class: "button", onClick: () => step(-1) }, "Previous");
  const next = el("button", { type: "button", class: "button", onClick: () => step(1) }, "Next");
  const seedControl = segmented({
    label: "Seed of the storyboard and the laws",
    options: snapshot.seeds.map((s) => ({ value: s, label: String(s) })),
    value: state.seed,
    onChange: (s) => {
      state.seed = s;
      onChange({ world: state.world, seed: state.seed });
      render();
    },
  });

  function listed() {
    return snapshot.worlds.filter((w) => inSubset(w, state.subset) || w.world === state.world);
  }

  function fillSelect() {
    const options = listed().map((w) => el("option", { value: w.world, selected: w.world === state.world }, w.world));
    fill(worldSelect.control, ...options);
    const i = listed().findIndex((w) => w.world === state.world);
    previous.disabled = i <= 0;
    next.disabled = i === listed().length - 1;
  }

  function step(by) {
    const list = listed();
    const target = list[list.findIndex((w) => w.world === state.world) + by];
    if (target) show(target.world);
  }

  let data = null;
  function render() {
    for (const card of cards) card.destroy();
    cards = [];
    clear(content);
    if (!data) return;
    const curves = seedCurves(snapshot, data);
    if (curves) cards.push(curves);
    const nodes = [
      curves?.element ?? el("p", { class: "empty" }, "No arm has a result for this world."),
      worldPasses(snapshot, data.world),
    ];
    if (data.storyboard) {
      const board = storyboardCard(snapshot, data, state.seed);
      if (board) cards.push(board);
      nodes.push(
        board?.element ??
          el(
            "p",
            { class: "empty" },
            `The ${data.storyboard.arm} arm has no result for seed ${state.seed} of this world, so there is no storyboard.`,
          ),
      );
    }
    nodes.push(lawsCard(snapshot, data, state.seed));
    const errors = constantErrorsCard(snapshot, data, state.seed);
    if (errors) cards.push(errors);
    nodes.push(errors?.element);
    const kind = snapshot.worlds.find((w) => w.world === data.world).kind;
    add(
      content,
      el(
        "h3",
        {},
        el("span", { class: "mono" }, data.world),
        el(
          "span",
          { class: "tag" },
          kind === "canonical" ? "canonical: its law is in the seed library" : "out of library",
        ),
      ),
      ...nodes.filter(Boolean),
    );
  }

  async function show(world) {
    if (!has(world)) return;
    state.world = world;
    fillSelect();
    onChange({ world: state.world, seed: state.seed });
    load += 1;
    const mine = load;
    content.classList.add("is-stale");
    try {
      const loaded = await loadWorld(snapshot, world);
      if (mine !== load) return;
      data = loaded;
      render();
    } catch (error) {
      if (mine !== load) return;
      data = null;
      render();
      add(content, el("p", { class: "empty" }, `This world's data could not be loaded: ${error.message}`));
    } finally {
      if (mine === load) content.classList.remove("is-stale");
    }
  }

  const controls = el(
    "div",
    { class: "controls" },
    segmented({
      label: "Worlds",
      options: SUBSETS,
      value: state.subset,
      onChange: (s) => {
        state.subset = s;
        fillSelect();
      },
    }),
    worldSelect,
    el(
      "div",
      { class: "control" },
      el("span", {}, "Step through"),
      el("div", { style: "display: flex; gap: 6px" }, previous, next),
    ),
    seedControl,
  );
  const node = section(
    "world",
    "One world at a time",
    "Every arm's error in each seed of a world, and the agent's posterior over its laws as observations arrive (Fig. 2b).",
    controls,
    content,
  );
  node.show = show;
  node.state = state;
  fillSelect();
  show(state.world);
  return node;
}

// -- Provenance -------------------------------------------------------------------------------

/** What a reader should know before trusting the numbers: an array of sentences, maybe empty. */
export function warnings(snapshot) {
  const p = snapshot.provenance;
  const out = [];
  if (p.code.dirty) out.push("The report was written from a working tree with uncommitted changes.");
  for (const arm of p.arms) {
    if (arm.runs.some((run) => run.dirty))
      out.push(`${arm.name}: some of its cells were run from a working tree with uncommitted changes.`);
    const { failed, missing } = arm.cells;
    if (failed || missing) {
      const parts = [];
      if (failed) parts.push(`${fmt.plural(failed, "cell")} failed`);
      if (missing) parts.push(`${fmt.plural(missing, "cell")} of the grid ${missing === 1 ? "was" : "were"} not run`);
      out.push(
        `${arm.name}: ${parts.join(" and ")}. Such cells count as failures in the pass rates and are left out of the nMSLE cohorts.`,
      );
    }
  }
  return out;
}

function armRole(arm) {
  if (arm.baseline === "icl") return `ICL baseline, ${arm.design === "mda" ? "MDA's designs" : "LLM designs"}`;
  if (arm.baseline === "scilab") return "LLM-AutoSciLab baseline";
  // How the arm chose its conditions; a snapshot written before this was recorded has none
  const designs = { cma: ", CMA-ES designs", random: ", random designs" }[arm.design] ?? "";
  if (arm.proposer === "llm") return `MDA, LLM-proposed laws${designs}`;
  if (arm.proposer === "null") return `MDA, seed library only${designs}`;
  return arm.kind;
}

function armCost(arm) {
  if (!arm.llm && !arm.batch) return null;
  return (arm.llm?.cost_usd ?? 0) + (arm.batch?.cost_usd ?? 0);
}

export function provenance(snapshot) {
  const p = snapshot.provenance;
  const s = p.settings;
  const kinds = { canonical: 0, compound: 0 };
  for (const w of snapshot.worlds) kinds[w.kind] += 1;
  const fact = (term, ...description) => [el("dt", {}, term), el("dd", {}, ...description)];
  const facts = el(
    "dl",
    { class: "facts" },
    fact("Snapshot", el("span", { class: "mono" }, p.name), ` · written ${fmt.dateTime(p.date)}`),
    fact("Report code", commit(p.code.sha), p.code.dirty ? " with uncommitted changes" : ""),
    fact(
      "Grid",
      `${fmt.plural(p.grid.cells, "cell")}: ${fmt.plural(snapshot.worlds.length, "world")} × ${fmt.plural(p.grid.seeds.length, "seed")} ` +
        `(${p.grid.seeds.join(", ")}); ${kinds.canonical} canonical and ${kinds.compound} out of library`,
    ),
    fact("Intervals", `${intervalNote(snapshot)} (percentile; bootstrap seed ${s.boot_seed})`),
    fact(
      "Paired ratios",
      s.ratio === "log-ratio"
        ? "The seeds' log-ratios are averaged within a world, then over worlds, and exponentiated"
        : "The ratio of the two arms' aggregated curves",
    ),
    fact(
      "Budgets",
      `Fig. 2a at B = ${fmt.span(s.fig2a_budgets)}; Figs. 6 and 7 at ${fmt.span(s.control_budgets)}, with contrasts at ` +
        `B = ${s.headline_budget}; pass rates at ${fmt.span(s.pass_budgets)}; storyboards at ${fmt.span(s.storyboard_budgets)}`,
    ),
    p.missing_arms.length ? fact("Not in this snapshot", p.missing_arms.join(", "), " (no results yet)") : null,
    fact("Paper", el("a", { href: snapshot.paper.url }, `arXiv:${snapshot.paper.arxiv}`)),
  );
  const arms = table({
    rows: p.arms,
    columns: [
      { label: "Arm", header: true, value: (a) => [a.name, el("span", { class: "arm-id" }, armRole(a))] },
      { label: "LLM", value: (a) => (a.llm || a.batch ? (a.model ?? fmt.noValue) : "none") },
      { label: "Cells done", num: true, value: (a) => a.cells.done },
      { label: "Failed", num: true, value: (a) => a.cells.failed },
      { label: "Not run", num: true, value: (a) => a.cells.missing },
      {
        label: "LLM calls",
        num: true,
        value: (a) =>
          a.llm || a.batch ? fmt.count((a.llm?.calls_sent ?? 0) + (a.batch?.calls_batched ?? 0)) : fmt.noValue,
      },
      {
        label: "Tokens in / out",
        num: true,
        value: (a) => {
          if (!a.llm && !a.batch) return fmt.noValue;
          const sum = (k) => (a.llm?.[k] ?? 0) + (a.batch?.[k] ?? 0);
          return `${fmt.count(sum("input_tokens") + sum("cache_write_tokens") + sum("cache_read_tokens"))} / ${fmt.count(sum("output_tokens"))}`;
        },
      },
      { label: "API cost", num: true, value: (a) => fmt.usd(armCost(a)) },
      {
        label: "Run from",
        value: (a) => {
          const shas = [...new Set(a.runs.map((run) => run.sha).filter(Boolean))];
          return shas.length ? shas.flatMap((sha, i) => [i ? ", " : "", commit(sha)]) : fmt.noValue;
        },
      },
      {
        label: "Arm hash",
        value: (a) => (a.hash ? el("span", { class: "mono", title: a.hash }, a.hash.slice(0, 10)) : fmt.noValue),
      },
    ],
  });
  return section(
    "provenance",
    "Where these numbers come from",
    "The arms, code versions and settings behind this snapshot. Run logs, LLM transcripts and the reply cache are not published.",
    el("div", { class: "card" }, facts),
    el("div", { class: "card" }, el("div", { class: "card-title" }, "Arms"), arms),
  );
}

/** One line on what a snapshot covers, from its index entry or its provenance. */
export function coverage(entry) {
  return `${fmt.plural(entry.cells, "cell")} (${fmt.plural(entry.worlds, "world")} × ${fmt.plural(entry.seeds.length, "seed")}) · ${entry.arms.join(", ")}`;
}
