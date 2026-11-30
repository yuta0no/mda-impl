// The snapshot page: `snapshot.html?s=<name>` shows one snapshot in full, and without `s` the
// newest. One page serves every snapshot, so a new one needs no new HTML (blueprint §14).
// `w` and `seed` open the explorer on a world and on a seed's storyboard.

import { loadIndex, loadNotes, loadSnapshot } from "./data.js";
import { el, fill, select } from "./dom.js";
import * as fmt from "./format.js";
import {
  constants,
  coverage,
  fig2a,
  fig6,
  fig7,
  llms,
  notes,
  passGrid,
  passRates,
  provenance,
  warnings,
  worldExplorer,
} from "./sections.js";

const root = document.getElementById("snapshot");

function message(title, ...more) {
  fill(root, el("div", { class: "empty" }, el("p", {}, el("strong", {}, title)), ...more));
}

async function main() {
  const params = new URLSearchParams(window.location.search);
  let entries;
  try {
    entries = await loadIndex();
  } catch (error) {
    message("The list of snapshots could not be loaded.", el("p", { class: "small" }, error.message));
    return;
  }
  if (!entries.length) {
    message(
      "No results have been published yet.",
      el("p", {}, el("a", { href: "index.html" }, "Back to the overview")),
    );
    return;
  }
  const wanted = params.get("s");
  const entry = wanted === null ? entries[0] : entries.find((e) => e.name === wanted);
  if (!entry) {
    message(
      "There is no snapshot of that name.",
      el("p", {}, el("a", { href: "index.html#snapshots" }, "See the snapshots there are")),
    );
    return;
  }
  let snapshot;
  try {
    snapshot = await loadSnapshot(entry);
  } catch (error) {
    message("This snapshot's data could not be loaded.", el("p", { class: "small" }, error.message));
    return;
  }
  const p = snapshot.provenance;
  document.title = `${p.title} · MDA on ChemBench`;

  const remember = ({ world, seed }) => {
    const next = new URLSearchParams({ s: snapshot.name, w: world, seed: String(seed) });
    window.history.replaceState(null, "", `?${next}${window.location.hash}`);
  };
  let grid = null;
  let ready = false; // the address is rewritten only once the reader chooses something
  const explorer = worldExplorer(snapshot, {
    start: { world: params.get("w"), seed: params.has("seed") ? Number(params.get("seed")) : undefined },
    onChange: (state) => {
      grid?.select(state.world);
      if (ready) remember(state);
    },
  });
  grid = passGrid(snapshot, {
    onWorld: (world) => {
      explorer?.show(world);
      explorer?.scrollIntoView({ block: "start" });
    },
  });
  if (grid && explorer) grid.select(explorer.state.world);
  ready = true;

  const sections = [
    passRates(snapshot),
    fig2a(snapshot),
    fig6(snapshot),
    fig7(snapshot),
    llms(snapshot),
    ...notes(await loadNotes(snapshot.name)),
    constants(snapshot),
    grid,
    explorer,
    provenance(snapshot),
  ].filter(Boolean);
  const issues = warnings(snapshot);
  const switcher =
    entries.length > 1
      ? select({
          label: "Snapshot",
          options: entries.map((e) => ({ value: e.name, label: `${e.title} (${fmt.date(e.date)})` })),
          value: snapshot.name,
          onChange: (name) => {
            window.location.search = new URLSearchParams({ s: name }).toString();
          },
        })
      : null;

  fill(
    root,
    el(
      "div",
      { class: "hero" },
      el(
        "p",
        { class: "eyebrow" },
        `Snapshot · ${fmt.date(p.date)}`,
        entry === entries[0] ? "" : " · a newer one exists",
      ),
      el("h1", {}, p.title),
      el(
        "p",
        { class: "lead" },
        coverage({ ...entry, cells: p.grid.cells, worlds: snapshot.worlds.length, seeds: p.grid.seeds }),
      ),
      el(
        "nav",
        { class: "site-nav", "aria-label": "On this page" },
        sections.map((s) =>
          el("a", { href: `#${s.id}` }, s.querySelector("h2").textContent.replace(/ \(Fig\. \w+\)$/, "")),
        ),
      ),
      switcher ? el("div", { class: "controls" }, switcher) : null,
    ),
    issues.length
      ? el(
          "div",
          { class: "banner", role: "note" },
          el("strong", {}, "Read with care"),
          el(
            "ul",
            {},
            issues.map((i) => el("li", {}, i)),
          ),
        )
      : null,
    ...sections,
  );
  if (window.location.hash) document.getElementById(window.location.hash.slice(1))?.scrollIntoView();
}

main();
