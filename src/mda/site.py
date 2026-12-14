"""A report as a snapshot of the results site (blueprint §14).

The site in `web/` is hand-written HTML, CSS and JS, served as it is. This module writes only its
data, never HTML: `write_snapshot` turns the summary of one `mda.analysis.report`, and the logs
that report read, into one snapshot, a directory of its own under `web/results/`:

    web/results/index.json            the snapshots, newest first
    web/results/<name>/
      data/provenance.json            what was run: code, grid, arms, cells, LLM totals, settings
      data/aggregates.json            every aggregate of the report, with its interval and counts
      data/passes.json                each cell's pass at the budgets of the pass rates
      data/paper.json                 the paper's numbers (spec §8) that ours are shown next to
      data/worlds/<world>.json        each arm's nMSLE and pass per seed and budget in one world,
                                      the storyboards (Fig. 2b) of its cells, its true law, and
                                      the laws the agent held with their fitted constants
      figs/                           the report's static figures

- **The numbers are the report's.** The aggregates are the entries of the report's summary, laid
  out as tables, and the per-cell values are those of the logs. Nothing is estimated here, and
  the site's JS draws without computing a statistic (spec §7, "Publication").
- **Tables.** A table is `{"fields": [...], "rows": [[...], ...]}`, one row per value. A
  non-finite number is the string "inf", "-inf" or "nan", as in a run log. Every file has
  `"schema": SCHEMA`, which the JS checks.
- **What stays private.** Of an arm's manifest, only the fields named in `_arm_provenance` are
  published: no command line, no path, no batch ID. An arm given to the report by path is named
  after its out dir.
- **A snapshot is not rewritten.** `write_snapshot` refuses a directory that exists unless told to
  overwrite it. It builds the snapshot beside its place and renames it there, so a failure leaves
  nothing behind.
"""

import json
import os
import re
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mda import grid
from mda.analysis import (
    AQUA,
    BLUE,
    COMPOUND,
    FIG2A_CONTRAST,
    FIG2A_LABELS,
    FIG6_ARMS,
    FIG6_LABELS,
    FIG7_LABELS,
    GREEN,
    GREY,
    HEADLINE_BUDGET,
    MAGENTA,
    ORANGE,
    PAPER_PASS_DIFFERENCE,
    PAPER_PASS_RATE,
    PAPER_RATIO_CMA_RANDOM,
    PAPER_RATIO_HYBRID_FIXED,
    PAPER_RATIO_HYBRID_SCILAB,
    RED,
    YELLOW,
    ArmLogs,
    Cell,
    _strict,
    constant_fits,
    grid_cells,
    load_arm,
    load_run_log,
    storyboard,
    styles_for,
)
from mda.bench import canonical_worlds, true_law

SCHEMA = 1  # of every file of a snapshot and of the index; the site's JS refuses any other
INDEX = "index.json"  # beside the snapshots' directories
_NAME = re.compile(r"[a-z0-9][a-z0-9._-]*")  # a snapshot's name: one URL and path segment
_WORLD = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")  # a world's ID, which names its data file

# A style of `mda.analysis` in the site's words: the JS has each hue's light and dark step
# (dataviz palette), and draws the line styles and markers of the static figures
_HUES = {
    BLUE: "blue",
    ORANGE: "orange",
    AQUA: "aqua",
    YELLOW: "yellow",
    MAGENTA: "magenta",
    GREEN: "green",
    RED: "red",
    GREY: "grey",
}

PAPER = {
    "title": "Model Discovery Agent: LLM-assisted Bayesian experiment design for data-efficient "
    "discovery of mechanistic world models",
    "arxiv": "2608.09696v5",
    "url": "https://arxiv.org/abs/2608.09696v5",
}
# Where the paper reports each number of `mda.analysis.PAPER_*`. All are printed as numbers
# ("text"); a value read off one of the paper's figures would be "figure" (spec §7)
_WHERE_RESULTS, _WHERE_FIG6, _WHERE_FIG7 = "App. B.4", "Fig. 6 caption", "Fig. 7 caption"

# The statistics of `mda.analysis.summarise_constants`, in the order of their table
_CONSTANT_STATS = ("in_pool", "top", "n", "median", "p90", "max")

# The fields of a manifest's LLM totals that are published (`mda.grid`, `mda.llm.run_batch`)
_LLM_FIELDS = (
    "calls_sent",
    "calls_cached",
    "input_tokens",
    "output_tokens",
    "cache_write_tokens",
    "cache_read_tokens",
    "cost_usd",
)
_BATCH_FIELDS = (
    "calls_batched",
    "calls_failed",
    "input_tokens",
    "output_tokens",
    "cache_write_tokens",
    "cache_read_tokens",
    "cost_usd",
)


def check_target(site_dir: str | os.PathLike[str], *, overwrite: bool = False) -> Path:
    """The snapshot directory `site_dir`, if a snapshot can be written there.

    Raises `ValueError` when its name is not a snapshot name (lower-case letters, digits, `.`,
    `_` and `-`, starting with a letter or digit), when it exists and `overwrite` is false, or
    when the index beside it cannot be read.
    """
    site = Path(site_dir)
    if not _NAME.fullmatch(site.name):
        raise ValueError(
            f"{site.name!r} is not a snapshot name: use lower-case letters, digits, '.', '_' "
            "and '-', starting with a letter or a digit"
        )
    if site.exists() and not overwrite:
        raise ValueError(
            f"the snapshot {site} exists, and a published snapshot is not rewritten: write the "
            "report to a new snapshot, or pass --overwrite"
        )
    _read_index(site.parent / INDEX)
    return site


def write_snapshot(
    site_dir: str | os.PathLike[str],
    summary: Mapping[str, Any],
    *,
    title: str | None = None,
    overwrite: bool = False,
    now: str | None = None,
) -> Path:
    """Write the report whose summary is `summary` as the snapshot `site_dir`, and list it in the
    index beside it. Returns the snapshot's directory.

    `summary` is what `mda.analysis.report` returned: its arms' out dirs are read again for the
    per-cell values, the storyboards and the manifests, and its figures are copied. `title` is the
    snapshot's title in the list (default: its name), and `now` its date, an ISO 8601 time
    (default: the current time, UTC).

    Raises `ValueError` as `check_target` does, when two arms of the report have the same name,
    or when a log or a manifest cannot be read.
    """
    site = check_target(site_dir, overwrite=overwrite)
    name = site.name
    code = _code_state(site.parent)  # the snapshots' directory apart
    s = json.loads(json.dumps(_strict(dict(summary))))  # as its summary.json: keys are strings
    settings = s["settings"]
    worlds, seeds = list(settings["world_ids"]), list(settings["seeds"])
    for world in worlds:
        if not _WORLD.fullmatch(world):
            raise ValueError(f"the world {world!r} cannot name a data file")
    cells = grid_cells(worlds, seeds)
    date = now or datetime.now(UTC).isoformat(timespec="seconds")

    arms: dict[str, ArmLogs] = {}  # by public name, in the report's order
    for spec, entry in s["arms"].items():
        arm = load_arm(entry["path"], _public(spec))
        if arm.name in arms:
            raise ValueError(
                f"two arms of the report are named {arm.name!r} ({arms[arm.name].path} and "
                f"{arm.path}): a snapshot names an arm after its out dir"
            )
        arms[arm.name] = arm

    tmp = site.with_name(f".{name}.tmp")  # built here, then renamed into place
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        (tmp / "data" / "worlds").mkdir(parents=True)
        (tmp / "figs").mkdir()
        figures = []
        for file, source in s.get("figures", {}).items():
            shutil.copyfile(source, tmp / "figs" / file)
            figures.append([Path(file).stem, file])
        _write(
            tmp / "data" / "provenance.json",
            _provenance(s, arms, cells, name=name, title=title or name, date=date, code=code),
        )
        _write(tmp / "data" / "aggregates.json", _aggregates(s, figures))
        _write(tmp / "data" / "passes.json", _passes(arms, cells, settings["pass_budgets"]))
        _write(tmp / "data" / "paper.json", paper_numbers())
        boards = _storyboard_arm(s, arms)
        for world in worlds:
            _write(
                tmp / "data" / "worlds" / f"{world}.json",
                _world(
                    world,
                    seeds,
                    arms,
                    boards,
                    settings["storyboard_budgets"],
                    sorted({*settings["fig2a_budgets"], *settings["pass_budgets"]}),
                ),
            )
        _replace(site, tmp)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    _update_index(
        site.parent / INDEX,
        {
            "name": name,
            "title": title or name,
            "date": date,
            "arms": list(arms),
            "cells": len(cells),
            "worlds": len(worlds),
            "seeds": seeds,
        },
    )
    return site


def _replace(site: Path, built: Path) -> None:
    """Put the directory `built` at `site`. A snapshot already there is moved aside first and
    put back if the move fails, so `site` is never left without a snapshot it had."""
    aside = site.with_name(f".{site.name}.old")
    if aside.exists():
        shutil.rmtree(aside)
    if site.exists():
        site.rename(aside)
    try:
        built.rename(site)
    except BaseException:
        if aside.exists():
            aside.rename(site)
        raise
    shutil.rmtree(aside, ignore_errors=True)


# -- Tables and files ------------------------------------------------------------------------------


def _table(fields: Sequence[str], rows: Iterable[Sequence[Any]]) -> dict[str, Any]:
    """A tidy table: one row per value, each a list in the order of `fields`."""
    out = [list(row) for row in rows]
    if any(len(row) != len(fields) for row in out):
        raise ValueError(f"a row of the table {list(fields)} has another number of values")
    return {"fields": list(fields), "rows": out}


def _dump(obj: Any, indent: int = 0) -> str:
    """Strict JSON with one table row per line: short, and readable in a diff."""
    pad = " " * indent

    def flat(v: Any) -> bool:
        return not isinstance(v, dict | list)

    def scalar(v: Any) -> str:
        return json.dumps(v, ensure_ascii=False, allow_nan=False)

    if isinstance(obj, dict):
        if not obj:
            return "{}"
        items = [f"{pad} {scalar(str(k))}: {_dump(v, indent + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    if isinstance(obj, list):
        if all(flat(v) for v in obj):
            return scalar(obj)
        if all(isinstance(v, list) and all(flat(x) for x in v) for v in obj):
            return "[\n" + ",\n".join(f"{pad} {scalar(v)}" for v in obj) + f"\n{pad}]"
        return "[\n" + ",\n".join(f"{pad} {_dump(v, indent + 1)}" for v in obj) + f"\n{pad}]"
    return scalar(obj)


def _write(path: Path, content: Mapping[str, Any]) -> None:
    path.write_text(_dump(_strict({"schema": SCHEMA, **content})) + "\n", encoding="utf-8")


def _public(spec: str) -> str:
    """The name under which an arm is published: its out dir's, also when the report was given
    the arm by path, as `load_arm` names it."""
    return Path(spec).name


# -- Provenance ------------------------------------------------------------------------------------


def _provenance(
    s: Mapping[str, Any],
    arms: Mapping[str, ArmLogs],
    cells: Sequence[Cell],
    *,
    name: str,
    title: str,
    date: str,
    code: Mapping[str, Any],
) -> dict[str, Any]:
    settings = s["settings"]
    canonical = set(canonical_worlds())
    board = settings["storyboard"]
    return {
        "name": name,
        "title": title,
        "date": date,
        "code": dict(code),  # of the code that wrote the report
        "grid": {
            "worlds": _table(
                ["world", "kind"],
                [[w, "canonical" if w in canonical else COMPOUND] for w in settings["world_ids"]],
            ),
            "seeds": settings["seeds"],
            "cells": len(cells),
        },
        "settings": {
            "n_boot": settings["n_boot"],
            "level": settings["level"],
            "boot_seed": settings["seed"],
            "ratio": settings["ratio"],
            "interval": settings["interval"],
            "fig2a_budgets": settings["fig2a_budgets"],
            "control_budgets": settings["control_budgets"],
            "pass_budgets": settings["pass_budgets"],
            "headline_budget": settings["headline_budget"],
            "storyboard": None
            if board is None
            else {"arm": _public(board[0]), "world": board[1], "seed": board[2]},
            "storyboard_budgets": settings["storyboard_budgets"],
        },
        "arms": [_arm_provenance(arm, cells) for arm in arms.values()],
        "missing_arms": [_public(spec) for spec in s["missing_arms"]],
    }


def _code_state(results: Path, checkout: Path | None = None) -> dict[str, Any]:
    """The commit of the code that writes a snapshot, and whether its working tree differs from
    it: what `mda.grid` records of a run, but for the files under `results`, the directory of the
    snapshots. A snapshot is written there before it is committed, and is data, not code: it must
    not make the next one look as if it came from changed code. `checkout` is a directory of the
    code's git checkout (default: this package's)."""

    def git(*args: str, at: Path) -> str:
        done = subprocess.run(["git", *args], cwd=at, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    try:
        here = Path(__file__).resolve().parent if checkout is None else checkout
        top = Path(git("rev-parse", "--show-toplevel", at=here))
        where = results.resolve()
        paths = ["."]  # the whole checkout, seen from its top
        if where != top and where.is_relative_to(top):
            paths.append(f":(exclude){where.relative_to(top).as_posix()}")
        changes = git("status", "--porcelain", "--", *paths, at=top)
        return {"sha": git("rev-parse", "HEAD", at=top), "dirty": bool(changes)}
    except (OSError, subprocess.CalledProcessError):  # no git, or not a checkout
        return {"sha": None, "dirty": None}


def _design(manifest: Mapping[str, Any]) -> Any:
    """How an arm's conditions were chosen. A baseline names it itself ("mda" or "llm" for ICL, and
    nothing for LLM-AutoSciLab, whose pipeline chooses them); an MDA arm's is its config's, "cma"
    or "random" (spec §6). A baseline's manifest holds a config too, which says nothing of it."""
    if manifest.get("baseline") is not None:
        return manifest.get("design")
    config = manifest.get("config")
    return config.get("design") if isinstance(config, dict) else None


def _arm_provenance(arm: ArmLogs, cells: Sequence[Cell]) -> dict[str, Any]:
    """What is published about an arm: its kind, and from its manifest the hash, the LLM, each
    run's code version, and the LLM totals summed over its runs. An out dir without a manifest
    (logs written by hand) gives the kind and the cell counts alone."""
    path = arm.path / grid.MANIFEST
    manifest: dict[str, Any] = {}
    if path.is_file():
        try:
            manifest = json.loads(path.read_text())
            runs = manifest["runs"]
            if not isinstance(runs, list) or not all(isinstance(run, dict) for run in runs):
                raise TypeError("its runs are not a list of entries")
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"{path}: not a manifest ({e!r})") from e
    last: dict[str, Any] = {}  # each cell's status in the last run that ran it
    runs_out = []
    llm: dict[str, float] = dict.fromkeys(_LLM_FIELDS, 0)
    batch: dict[str, float] = dict.fromkeys(_BATCH_FIELDS, 0)
    has_llm = has_batch = False
    for run in manifest.get("runs", []):
        for key, entry in (run.get("cells") or {}).items():
            last[key] = entry.get("status")
        git = run.get("git") or {}
        runs_out.append(
            {
                "started": run.get("started"),
                "finished": run.get("finished"),
                "sha": git.get("sha"),
                "dirty": git.get("dirty"),
            }
        )
        if isinstance(run.get("llm"), dict):
            has_llm = True
            for k in _LLM_FIELDS:
                llm[k] += run["llm"].get(k, 0)
        if isinstance(run.get("batch"), dict):
            has_batch = True
            for k in _BATCH_FIELDS:
                batch[k] += run["batch"].get(k, 0)
    done = sum(c in arm.nmsle for c in cells)
    failed = sum(c not in arm.nmsle and last.get(f"{c[0]}/s{c[1]}") == "failed" for c in cells)
    source = manifest.get("source")  # ICL (+MDA design): the arm whose logs it replays
    return {
        "name": arm.name,
        "kind": arm.kind,
        "hash": manifest.get("arm_hash"),
        "proposer": manifest.get("proposer"),
        "baseline": manifest.get("baseline"),
        "design": _design(manifest),
        "source_hash": source.get("arm_hash") if isinstance(source, dict) else None,
        "provider": manifest.get("provider"),
        "model": manifest.get("model"),
        "cells": {"done": done, "failed": failed, "missing": len(cells) - done - failed},
        "runs": runs_out,
        "llm": llm if has_llm else None,
        "batch": batch if has_batch else None,
    }


# -- Aggregates ------------------------------------------------------------------------------------


def _estimate_rows(estimate: Mapping[str, Any]) -> list[list[Any]]:
    """(budget, value, lo, hi, n_cells, n_worlds) for each budget of an `Estimate.to_dict()`."""
    return [
        [b, v, lo, hi, estimate["n_cells"], estimate["n_worlds"]]
        for b, v, lo, hi in zip(
            estimate["budgets"], estimate["value"], estimate["lo"], estimate["hi"], strict=True
        )
    ]


def _web_label(label: str) -> str:
    """A legend label of `mda.analysis` without its TeX."""
    return label.replace("$\\mathcal{M}$", "ℳ")


def _aggregates(s: Mapping[str, Any], figures: Sequence[Sequence[str]]) -> dict[str, Any]:
    """The report's summary as tables: pass rates, the curves of each figure, the paired
    contrasts, the series' styles and the cohorts. The LLM figure, when the report has one, is
    the figure `llms`, with a series per arm labelled by its LLM."""
    settings = s["settings"]
    pass_rows = []
    for spec, by_budget in s["pass_rates"].items():
        arm = _public(spec)
        for budget, row in by_budget.items():
            b = int(budget)
            pass_rows.append(
                [arm, b, row["passed"], row["cells"], *row["rate"]]
                + [*row["canonical"], *row[COMPOUND], _paper_ref(f"pass_rate/{arm}/{b}", b)]
            )

    curves: list[list[Any]] = []  # figure, panel, series, arm, budget, value, lo, hi, n, nw
    contrasts: list[list[Any]] = []
    series: list[list[Any]] = []  # figure, series, label, hue, dash, marker
    cohorts: dict[str, Any] = {}

    def add_series(figure: str, keys: Sequence[str], labels: Mapping[str, str]) -> None:
        for key, style in styles_for(keys).items():
            series.append(
                [
                    figure,
                    key,
                    _web_label(labels.get(key, key)),
                    _HUES[style.colour],
                    style.linestyle,
                    style.marker,
                ]
            )

    def add_contrast(
        figure: str,
        quantity: str,
        a: str,
        b: str,
        label: str | None,
        subset: str,
        estimate: Mapping[str, Any],
        paper: str,
    ) -> None:
        for budget, *rest in _estimate_rows(estimate):
            ref = _paper_ref(paper, budget)
            contrasts.append([figure, quantity, a, b, label, subset, budget, *rest, ref])

    fig2a = s.get("fig2a", {})
    if "curves" in fig2a:
        for arm, estimate in fig2a["curves"].items():
            curves += [["fig2a", "nmsle", arm, arm, *row] for row in _estimate_rows(estimate)]
        add_series("fig2a", list(fig2a["arms"]), FIG2A_LABELS)
        cohorts["fig2a"] = {
            "cells": fig2a["cells"],
            "worlds": fig2a["worlds"],
            "arms": fig2a["arms"],
            # The paper's cohort is the cells where SciLab is evaluable at every budget (spec §7)
            "paper_rule": FIG2A_CONTRAST[1] in fig2a["arms"],
            "members": _table(["world", "seed"], fig2a["cohort"]),
        }
    a, b = FIG2A_CONTRAST
    for budget, estimate in fig2a.get("ratio_hybrid_scilab", {}).items():
        add_contrast(
            "fig2a", "nmsle_ratio", a, b, None, "all", estimate, f"nmsle_ratio/{a}/{b}/{budget}"
        )

    fig6 = s.get("fig6", {})
    if fig6:
        a, b = (_public(spec) for spec in settings["fig6"])
        for arm in (a, b):
            for panel in ("nmsle", "pass"):
                if f"{panel}_{arm}" in fig6:
                    curves += [
                        ["fig6", panel, arm, arm, *row]
                        for row in _estimate_rows(fig6[f"{panel}_{arm}"])
                    ]
        add_series("fig6", [a, b], FIG6_LABELS)
        for subset in ("all", COMPOUND):
            for key, quantity in (("pass_difference", "pass_difference"), ("ratio", "nmsle_ratio")):
                if f"{key}_{subset}" in fig6:
                    paper = f"{quantity}/{a}/{b}/{subset}"
                    add_contrast(
                        "fig6", quantity, a, b, None, subset, fig6[f"{key}_{subset}"], paper
                    )
        if f"nmsle_{a}" in fig6 or f"nmsle_{b}" in fig6:
            one = fig6.get(f"nmsle_{a}") or fig6[f"nmsle_{b}"]
            cohorts["fig6"] = {"cells": one["n_cells"], "worlds": one["n_worlds"]}

    fig7 = s.get("fig7", {})
    backends = fig7.get("backends", {})
    if backends:
        for label, entry in backends.items():
            for panel in ("cma", "random"):
                if f"{panel}_curve" in entry:
                    arm = _public(entry[panel])
                    curves += [
                        ["fig7", panel, label, arm, *row]
                        for row in _estimate_rows(entry[f"{panel}_curve"])
                    ]
            if "ratio" in entry:
                add_contrast(
                    "fig7",
                    "nmsle_ratio",
                    _public(entry["cma"]),
                    _public(entry["random"]),
                    label,
                    "all",
                    entry["ratio"],
                    f"nmsle_ratio/cma/random/{label}",
                )
        add_series("fig7", list(backends), FIG7_LABELS)
        cohorts["fig7"] = {"cells": fig7["cells"], "worlds": fig7["worlds"]}

    llms = s.get("llms", {})
    if llms.get("arms"):
        for spec in llms["arms"]:
            arm = _public(spec)
            for panel in ("nmsle", "pass"):
                if f"{panel}_{spec}" in llms:
                    curves += [
                        ["llms", panel, arm, arm, *row]
                        for row in _estimate_rows(llms[f"{panel}_{spec}"])
                    ]
        add_series(
            "llms",
            [_public(arm) for arm in llms["arms"]],
            {_public(arm): label for arm, label in llms["labels"].items()},
        )
        cohorts["llms"] = {"cells": llms["cells"], "worlds": llms["worlds"]}

    return {
        "pass_rates": _table(
            [
                "arm",
                "budget",
                "passed",
                "cells",
                "rate",
                "lo",
                "hi",
                "canonical_passed",
                "canonical_cells",
                "compound_passed",
                "compound_cells",
                "paper",
            ],
            pass_rows,
        ),
        "curves": _table(
            [
                "figure",
                "panel",
                "series",
                "arm",
                "budget",
                "value",
                "lo",
                "hi",
                "n_cells",
                "n_worlds",
            ],
            curves,
        ),
        "contrasts": _table(
            [
                "figure",
                "quantity",
                "a",
                "b",
                "label",
                "subset",
                "budget",
                "value",
                "lo",
                "hi",
                "n_cells",
                "n_worlds",
                "paper",
            ],
            contrasts,
        ),
        "series": _table(["figure", "series", "label", "hue", "dash", "marker"], series),
        "cohorts": cohorts,
        # The constants of the true form in the canonical worlds (D30), per arm with run logs
        "constants": _table(
            ["arm", "budget", "cells", "in_pool", "top", "n", "median", "p90", "max"],
            [
                [_public(spec), b, c["cells"], *(c[k][j] for k in _CONSTANT_STATS)]
                for spec, c in s.get("constants", {}).items()
                for j, b in enumerate(c["budgets"])
            ],
        ),
        "figures": _table(["figure", "file"], figures),
    }


# -- The paper's numbers ---------------------------------------------------------------------------


def _paper_rows() -> list[list[Any]]:
    """(id, quantity, budget, value, lo, hi, unit, source, where) for each number of spec §8 that
    `mda.analysis` holds. The ID is what a row of ours names in its `paper` field."""
    rows: list[list[Any]] = []
    for (arm, budget), value in PAPER_PASS_RATE.items():
        rows.append(
            [f"pass_rate/{arm}/{budget}", "pass_rate", budget, value, None, None, "percent"]
            + ["text", _WHERE_RESULTS]
        )
    a, b = FIG2A_CONTRAST
    for budget, interval in PAPER_RATIO_HYBRID_SCILAB.items():
        rows.append(
            [f"nmsle_ratio/{a}/{b}/{budget}", "nmsle_ratio", budget, *interval, "ratio"]
            + ["text", _WHERE_RESULTS]
        )
    a, b = FIG6_ARMS
    for subset, interval in PAPER_PASS_DIFFERENCE.items():
        rows.append(
            [f"pass_difference/{a}/{b}/{subset}", "pass_difference", HEADLINE_BUDGET, *interval]
            + ["points", "text", _WHERE_FIG6]
        )
    for subset, interval in PAPER_RATIO_HYBRID_FIXED.items():
        rows.append(
            [f"nmsle_ratio/{a}/{b}/{subset}", "nmsle_ratio", HEADLINE_BUDGET, *interval, "ratio"]
            + ["text", _WHERE_FIG6]
        )
    for label, interval in PAPER_RATIO_CMA_RANDOM.items():
        rows.append(
            [f"nmsle_ratio/cma/random/{label}", "nmsle_ratio", HEADLINE_BUDGET, *interval, "ratio"]
            + ["text", _WHERE_FIG7]
        )
    return rows


# The budget at which the paper reports each of its numbers
_PAPER_BUDGET: dict[str, int] = {row[0]: row[2] for row in _paper_rows()}


def _paper_ref(candidate: str, budget: int) -> str | None:
    """The ID of the paper's number that one of ours is shown next to: `candidate`, the ID our
    number would have, when the paper reports such a number and reports it at this budget."""
    return candidate if _PAPER_BUDGET.get(candidate) == budget else None


def paper_numbers() -> dict[str, Any]:
    """The paper's numbers that ours are compared with (spec §8), as the table of `paper.json`.
    `source` is "text" for a number the paper prints and "figure" for one read off a figure."""
    return {
        "paper": PAPER,
        "numbers": _table(
            ["id", "quantity", "budget", "value", "lo", "hi", "unit", "source", "where"],
            _paper_rows(),
        ),
    }


# -- Per-cell values -------------------------------------------------------------------------------


def _passes(
    arms: Mapping[str, ArmLogs], cells: Sequence[Cell], budgets: Sequence[int]
) -> dict[str, Any]:
    """Each cell's pass at each budget of the pass rates, for the arms whose logs record passes:
    true, false, or null for a cell without a log or a log without the budget, which the pass
    rate counts as a failure (spec §7)."""
    rows = []
    for arm in arms.values():
        if arm.passed is None:
            continue
        for cell in cells:
            curve = arm.passed.get(cell, {})
            rows += [[arm.name, *cell, b, curve.get(b)] for b in budgets]
    return {
        "budgets": list(budgets),
        "passes": _table(["arm", "world", "seed", "budget", "passed"], rows),
    }


def _storyboard_arm(s: Mapping[str, Any], arms: Mapping[str, ArmLogs]) -> ArmLogs | None:
    """The arm whose cells get a storyboard: the arm of the report's Fig. 2b, if its logs are run
    logs, which alone have a pool."""
    board = s["settings"]["storyboard"]
    if board is None:
        return None
    arm = arms.get(_public(board[0]))
    return arm if arm is not None and arm.run_logs and arm.passed is not None else None


def _world(
    world: str,
    seeds: Sequence[int],
    arms: Mapping[str, ArmLogs],
    board_arm: ArmLogs | None,
    board_budgets: Sequence[int],
    law_budgets: Sequence[int],
) -> dict[str, Any]:
    """One world's file: every arm's nMSLE and pass per seed and budget, as its logs have them,
    the world's true law, and from the logs of the storyboard arm, for each of its cells: the
    storyboard (D24), the law with the largest weight and its fitted constants at the budgets of
    `law_budgets`, and, in a canonical world, the constants of the true form next to the
    benchmark's at every budget (D30)."""
    curves = []
    for arm in arms.values():
        for seed in seeds:
            cell = (world, seed)
            passed = {} if arm.passed is None else arm.passed.get(cell, {})
            # In ascending budget, as `load_arm` requires of a log's steps
            for budget, value in arm.nmsle.get(cell, {}).items():
                curves.append([arm.name, seed, budget, value, passed.get(budget)])
    truth = true_law(world)
    content: dict[str, Any] = {
        "world": world,
        "truth": {
            "law": truth.text,
            "constants": None
            if truth.constants is None
            else _table(["name", "value"], truth.constants.items()),
        },
        "curves": _table(["arm", "seed", "budget", "nmsle", "passed"], curves),
        "storyboard": None,
        "fits": None,
    }
    if board_arm is None:
        return content
    laws, weights, steps = [], [], []
    held, constants, errors = [], [], []
    wanted, at = set(board_budgets), set(law_budgets)
    logged = False
    for seed in seeds:
        if (world, seed) not in board_arm.nmsle:
            continue
        log = load_run_log(board_arm.path, world, seed)
        logged = True
        for step in log.steps:
            if step.budget in at and step.map is not None:
                m = step.pool[step.map]
                held.append([seed, step.budget, m.name, m.expr, m.origin, m.weight])
                constants += [
                    [seed, step.budget, name, value]
                    for name, value in zip(m.params, m.theta, strict=True)
                ]
        errors += [
            [seed, f.budget, f.name, f.true, f.fitted, f.error, f.weight, f.top]
            for f in constant_fits(log)
        ]
        if not any(step.budget in wanted for step in log.steps):
            continue  # a storyboard needs one of its budgets
        board = storyboard(log, board_budgets)
        laws += [
            [seed, rank, name, expr]
            for rank, (name, expr) in enumerate(zip(board.laws, board.exprs, strict=True))
        ]
        # The last row of the weights is every other law together: rank null
        ranks = [*range(len(board.laws)), None]
        for rank, row in zip(ranks, board.weights.tolist(), strict=True):
            weights += [[seed, b, rank, w] for b, w in zip(board.budgets, row, strict=True)]
        steps += [
            [seed, b, nmsle, size, board.expansions.get(b)]
            for b, nmsle, size in zip(board.budgets, board.nmsle, board.pool_size, strict=True)
        ]
    if steps:
        content["storyboard"] = {
            "arm": board_arm.name,
            "laws": _table(["seed", "rank", "name", "expr"], laws),
            "weights": _table(["seed", "budget", "rank", "weight"], weights),
            # `retained`: at an expansion, the new models still in the pool after pruning
            "steps": _table(["seed", "budget", "nmsle", "pool_size", "retained"], steps),
        }
    if logged:
        content["fits"] = {
            "arm": board_arm.name,
            # The law with the largest weight after each update, and its constants
            "laws": _table(["seed", "budget", "name", "expr", "origin", "weight"], held),
            "constants": _table(["seed", "budget", "name", "value"], constants),
            # The true form's constants (`mda.analysis.ConstantFit`); no row outside the
            # canonical worlds
            "errors": _table(
                ["seed", "budget", "name", "true", "fitted", "error", "weight", "top"], errors
            ),
        }
    return content


# -- The index -------------------------------------------------------------------------------------


def _read_index(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema": SCHEMA, "snapshots": []}
    try:
        index = json.loads(path.read_text())
        if index["schema"] != SCHEMA or not isinstance(index["snapshots"], list):
            raise ValueError(f"not an index of schema {SCHEMA}")
        for entry in index["snapshots"]:
            if not isinstance(entry["name"], str) or not isinstance(entry["date"], str):
                raise TypeError("an entry without a name or a date")
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{path}: not the index of the snapshots ({e!r})") from e
    return index


def _update_index(path: Path, entry: Mapping[str, Any]) -> None:
    """List the snapshot `entry` in the index, in place of an entry of the same name, newest
    first. The dates are ISO 8601 in UTC, so they sort as text."""
    index = _read_index(path)
    snapshots = [e for e in index["snapshots"] if e["name"] != entry["name"]] + [dict(entry)]
    snapshots.sort(key=lambda e: e["name"])
    snapshots.sort(key=lambda e: e["date"], reverse=True)
    text = _dump(_strict({"schema": SCHEMA, "snapshots": snapshots})) + "\n"
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
