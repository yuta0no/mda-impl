// The front page: the write-up. Its prose is in `index.html`; this module fills in what comes
// from the data: the headline numbers and figures of one snapshot, and the list of snapshots.
// The snapshot is the one `<body data-snapshot="...">` names, or the newest when it names none,
// so the prose and the snapshot it discusses change together (blueprint §13).

import { loadIndex, loadSnapshot } from "./data.js";
import { clear, el } from "./dom.js";
import * as fmt from "./format.js";
import { coverage, fig2aCard, storyboardOf, warnings } from "./sections.js";

const HEADLINE_ARM = "hybrid"; // the paper's primary arm

function tile(label, value, ...detail) {
  return el(
    "div",
    { class: "card" },
    el("div", { class: "tile-label" }, label),
    el("div", { class: "tile-value" }, value),
    detail.filter(Boolean).map((d) => el("div", { class: "tile-detail" }, d)),
  );
}

/** The pass rates and the contrasts the paper reports a number for, each next to the paper's. */
function headline(snapshot) {
  const paper = (id) => snapshot.paperNumbers.get(id);
  const tiles = [];
  for (const row of snapshot.passRates) {
    if (row.arm !== HEADLINE_ARM || !row.paper) continue;
    tiles.push(
      tile(
        `Cells passed with ${row.budget} observations`,
        fmt.pct(row.rate),
        `${fmt.count(row.passed)} of ${fmt.count(row.cells)} cells; interval ${fmt.interval(row.lo, row.hi, fmt.pct)}`,
        `The paper reports ${paper(row.paper).value}%`,
      ),
    );
  }
  for (const row of snapshot.contrasts) {
    if (row.figure !== "fig2a" || !row.paper) continue;
    const theirs = paper(row.paper);
    tiles.push(
      tile(
        `Error against LLM-AutoSciLab at B = ${row.budget}`,
        `${fmt.sig(row.value, 2)}×`,
        `nMSLE ratio on ${fmt.count(row.n_cells)} cells; interval ${fmt.interval(row.lo, row.hi)}`,
        `The paper reports ${theirs.value} (${theirs.lo} to ${theirs.hi})`,
      ),
    );
  }
  return tiles.length ? el("div", { class: "tiles" }, tiles) : null;
}

function snapshotList(entries, featured) {
  return el(
    "ul",
    { class: "snapshot-list" },
    entries.map((e) =>
      el(
        "li",
        { class: "card" },
        el(
          "div",
          {},
          el("a", { href: `snapshot.html?${new URLSearchParams({ s: e.name })}` }, e.title),
          e.name === featured ? el("span", { class: "tag" }, "shown above") : null,
        ),
        el("div", { class: "small muted" }, `${fmt.date(e.date)} · ${coverage(e)}`),
      ),
    ),
  );
}

async function main() {
  const results = document.getElementById("results");
  const list = document.getElementById("snapshot-list");
  let entries;
  try {
    entries = await loadIndex();
  } catch (error) {
    clear(results).append(el("p", { class: "empty" }, `The results could not be loaded: ${error.message}`));
    clear(list);
    return;
  }
  if (!entries.length) {
    clear(results).append(
      el("p", { class: "empty" }, "No results have been published yet. The first snapshot will appear here."),
    );
    clear(list).append(el("p", { class: "empty" }, "No snapshot yet."));
    return;
  }
  const named = document.body.dataset.snapshot;
  const entry = entries.find((e) => e.name === named) ?? entries[0];
  clear(list).append(snapshotList(entries, entry.name));

  let snapshot;
  try {
    snapshot = await loadSnapshot(entry);
  } catch (error) {
    clear(results).append(
      el("p", { class: "empty" }, `The snapshot ${entry.name} could not be loaded: ${error.message}`),
    );
    return;
  }
  const p = snapshot.provenance;
  const href = `snapshot.html?${new URLSearchParams({ s: snapshot.name })}`;
  const issues = warnings(snapshot);
  const board = p.settings.storyboard;
  const boardSlot = el("div", { class: "stack" });
  clear(results).append(
    el(
      "p",
      { class: "note" },
      "From the snapshot ",
      el("a", { href }, p.title),
      ` of ${fmt.date(p.date)}: ${coverage({ ...entry, cells: p.grid.cells, worlds: snapshot.worlds.length, seeds: p.grid.seeds })}.`,
      issues.length ? " It has caveats, listed on its page." : "",
    ),
    headline(snapshot),
    ...(fig2aCard(snapshot) ?? []),
    boardSlot,
    el(
      "p",
      {},
      el("a", { href }, "Every figure and number of this snapshot"),
      " · pass rates, each world's curves and storyboards, and where the numbers come from.",
    ),
  );
  if (board) {
    try {
      const nodes = await storyboardOf(snapshot, board.world, board.seed);
      if (nodes) boardSlot.append(...nodes.filter(Boolean));
    } catch {
      // The storyboard is an extra here: the snapshot's page says what is missing
    }
  }
}

main();
