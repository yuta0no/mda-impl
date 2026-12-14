// Fetching and checking a snapshot's data (blueprint §14).
//
// The data is written by `mda.site` (Python): tidy tables, `{fields, rows}`, in files that each
// carry a `schema`. This module fetches them, refuses another schema, and decodes the tables
// into arrays of objects. A non-finite number is the string "inf", "-inf" or "nan" in the files,
// and a JS number here. Nothing is computed: the statistics are the report's.

export const SCHEMA = 1;
export const RESULTS = "results";
export const REPO = "https://github.com/yuta0no/mda-impl";

const NAME = /^[a-z0-9][a-z0-9._-]*$/; // a snapshot's name, as `mda.site` allows it
const NON_FINITE = { inf: Infinity, "-inf": -Infinity, nan: NaN };

async function getJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  const content = await response.json();
  if (content.schema !== SCHEMA) {
    throw new Error(`${url} has schema ${content.schema}; this page reads schema ${SCHEMA}`);
  }
  return content;
}

/** A number of a data file: a JSON number, or the string of a non-finite one; null stays null. */
export function number(value) {
  if (value === null || value === undefined) return null;
  if (typeof value === "string") {
    if (!(value in NON_FINITE)) throw new Error(`not a number: ${JSON.stringify(value)}`);
    return NON_FINITE[value];
  }
  return value;
}

/** The rows of a table as objects. `numbers` names the fields decoded with `number`. */
export function rows(table, numbers = []) {
  const { fields } = table;
  return table.rows.map((row) => {
    const object = {};
    fields.forEach((field, i) => {
      object[field] = numbers.includes(field) ? number(row[i]) : row[i];
    });
    return object;
  });
}

/** The snapshots, newest first: `[{name, title, date, arms, cells, worlds, seeds}]`. */
export async function loadIndex() {
  const index = await getJSON(`${RESULTS}/index.json`);
  return index.snapshots.filter((entry) => NAME.test(entry.name));
}

/**
 * The hand-written notes of a snapshot, from `results/notes.json`: `[{id, title, paragraphs,
 * table, points}]`. They are prose about its results, and no number of the report. A snapshot
 * without notes, or a file that cannot be read, gives none.
 */
export async function loadNotes(name) {
  try {
    const file = await getJSON(`${RESULTS}/notes.json`);
    const list = file.notes?.[name];
    return Array.isArray(list) ? list : [];
  } catch {
    return [];
  }
}

// Legend labels that replace the ones a snapshot was written with, per figure and series. A
// snapshot is not rewritten, so a series renamed in `mda.analysis` is renamed here for the older ones
const RELABEL = {
  fig2a: { "icl-mda": "ICL + EIG (same designs as MDA)" },
  fig7: { "BIC (fitted τ)": "MDA hybrid ℳ-open", "BIC, fixed library": "MDA fixed library" },
};

/**
 * One snapshot's data, but for its worlds' files, which `loadWorld` fetches when one is shown.
 * `entry` is the snapshot's entry of the index: a name that is not listed is never fetched.
 */
export async function loadSnapshot(entry) {
  const base = `${RESULTS}/${entry.name}`;
  const [provenance, aggregates, passes, paper] = await Promise.all(
    ["provenance", "aggregates", "passes", "paper"].map((file) => getJSON(`${base}/data/${file}.json`)),
  );
  const estimate = ["value", "lo", "hi"];
  const worlds = rows(provenance.grid.worlds).sort(byWorld);
  return {
    name: entry.name,
    base,
    provenance,
    worlds,
    seeds: provenance.grid.seeds,
    passRates: rows(aggregates.pass_rates, ["rate", "lo", "hi"]),
    curves: rows(aggregates.curves, estimate),
    contrasts: rows(aggregates.contrasts, estimate),
    series: rows(aggregates.series).map((s) => ({ ...s, label: RELABEL[s.figure]?.[s.series] ?? s.label })),
    cohorts: aggregates.cohorts,
    cohort: new Set(
      aggregates.cohorts.fig2a ? rows(aggregates.cohorts.fig2a.members).map((m) => cellKey(m.world, m.seed)) : [],
    ),
    figures: rows(aggregates.figures),
    // The fitted constants of the true form (spec D30). A snapshot written before they were
    // published has none, and the pages then leave their parts out
    constants: aggregates.constants ? rows(aggregates.constants, ["median", "p90", "max"]) : [],
    passBudgets: passes.budgets,
    passes: rows(passes.passes),
    paper: paper.paper,
    paperNumbers: new Map(rows(paper.numbers, estimate).map((row) => [row.id, row])),
  };
}

/**
 * One world's file: each arm's nMSLE and pass per seed and budget, its storyboards, its true law
 * (`truth`) and the laws the agent held with their fitted constants (`fits`). The last two are
 * null in a snapshot written before they were published.
 */
export async function loadWorld(snapshot, world) {
  if (!snapshot.worlds.some((w) => w.world === world)) {
    throw new Error(`the snapshot ${snapshot.name} has no world ${world}`);
  }
  const content = await getJSON(`${snapshot.base}/data/worlds/${world}.json`);
  const board = content.storyboard;
  const { truth, fits } = content;
  return {
    world,
    truth: truth ? { law: truth.law, constants: truth.constants && rows(truth.constants) } : null,
    fits: fits
      ? {
          arm: fits.arm,
          laws: rows(fits.laws, ["weight"]),
          constants: rows(fits.constants, ["value"]),
          errors: rows(fits.errors, ["true", "fitted", "error", "weight"]),
        }
      : null,
    curves: rows(content.curves, ["nmsle"]),
    storyboard: board && {
      arm: board.arm,
      laws: rows(board.laws),
      weights: rows(board.weights, ["weight"]),
      steps: rows(board.steps, ["nmsle"]),
    },
  };
}

export function cellKey(world, seed) {
  return `${world}/s${seed}`;
}

/** Worlds in the order of their numbers: c2 before c10. */
export function byWorld(a, b) {
  const n = (w) => {
    const match = /^c(\d+)/.exec(w.world);
    return match ? Number(match[1]) : Infinity;
  };
  return n(a) - n(b) || a.world.localeCompare(b.world);
}

/** The legend label and style of an arm or backend in a figure, from the snapshot's series. */
export function seriesOf(snapshot, figure, key) {
  return snapshot.series.find((s) => s.figure === figure && s.series === key);
}

/** An arm's label outside a figure: the paper's name for it where it has one, else its LLM's, else its name. */
export function armLabel(snapshot, arm) {
  for (const figure of ["fig2a", "fig6", "llms"]) {
    const series = seriesOf(snapshot, figure, arm);
    if (series) return series.label;
  }
  return arm;
}

/** An arm's style outside a figure: that of the first figure it is drawn in, else `fallback`. */
export function armStyle(snapshot, arm, fallback) {
  for (const figure of ["fig2a", "fig6", "llms"]) {
    const series = seriesOf(snapshot, figure, arm);
    if (series) return series;
  }
  return fallback;
}
