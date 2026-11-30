import json
import math
import re
import shutil
import subprocess
from dataclasses import replace
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import mda.grid
import mda.site
from mda.analysis import (
    COMPOUND,
    PAPER_PASS_DIFFERENCE,
    PAPER_PASS_RATE,
    PAPER_RATIO_CMA_RANDOM,
    PAPER_RATIO_HYBRID_FIXED,
    PAPER_RATIO_HYBRID_SCILAB,
    constant_fits,
    load_run_log,
    report,
    storyboard,
)
from mda.bench import true_law
from mda.cli import main
from mda.config import DEFAULTS
from mda.grid import MANIFEST, Arm, cell_path, run_grid, select_worlds
from mda.library import SEED_BY_WORLD
from mda.run import Evaluation, ModelRecord, RunLog, StepRecord
from mda.site import INDEX, SCHEMA, check_target, paper_numbers, write_snapshot
from mda.site import _code_state as real_code_state  # the fixture `code_version` replaces it

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
WORLDS = [*select_worlds("canonical")[:2], *select_worlds("compound")[:2]]
SEEDS = [0, 1]
BUDGETS = range(3, 26)
SHA = "f" * 40
NOW = "2026-11-30T12:00:00+00:00"
# What a manifest holds and a snapshot must not: a command line, a cache path, a batch ID
PRIVATE = ("--secret-flag", "/home/someone/cache", "msgbatch_PRIVATE")
LAWS = [(f"law{i}", f"k{i} * C_A / (K{i} + C_A)") for i in range(7)]


# -- A toy runs dir --------------------------------------------------------------------------------


def run_log(world: str, seed: int, rng: np.random.Generator, *, infinite: int | None = None):
    """A run log with a pool at every step: five laws from the start and two more from an
    expansion at B = 6, one of them pruned again at B = 9."""
    steps = []
    for b in BUDGETS:
        live = LAWS[:5] if b < 6 else LAWS if b < 9 else LAWS[:6]
        weights = rng.dirichlet(np.ones(len(live)))
        pool = [
            ModelRecord(
                name,
                expr,
                [],
                [],
                1.0,
                0.0,
                float(w),
                0.0,
                "expand" if i >= 5 else "seed",
                6 if i >= 5 else 3,
            )
            for i, ((name, expr), w) in enumerate(zip(live, weights, strict=True))
        ]
        nmsle = math.inf if b == infinite else float(np.exp(rng.normal(-3, 1)))
        steps.append(
            StepRecord(
                budget=b,
                x=None if b == 3 else [0.0] * 7,
                y=None if b == 3 else 1.0,
                design=None if b == 3 else "cma",
                e_star=None if b == 3 else 0.1,
                n_added=2 if b == 6 else 0,
                n_e=int(b >= 6),
                cap=24,
                map=0,
                pool=pool,
                llm_calls=[],
                eval=Evaluation(rmsle=0.1, nmsle=nmsle, passed=bool(rng.random() < 0.6)),
            )
        )
    return RunLog(world, seed, "NullProposer", DEFAULTS.to_dict(), [], [], steps)


def write_log(out: Path, world: str, seed: int, content: str) -> None:
    path = cell_path(out, world, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def other_log(schema: str, world: str, seed: int, steps: list[dict[str, Any]]) -> str:
    return json.dumps({"schema": schema, "world": world, "seed": seed, "steps": steps})


def write_manifest(out: Path, arm_hash: str, runs: list[dict[str, Any]], **header: Any) -> None:
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"format": 1, "arm_hash": arm_hash, **header, "runs": runs}
    (out / MANIFEST).write_text(json.dumps(manifest))


def a_run(sha: str, cells: dict[str, str], **totals: Any) -> dict[str, Any]:
    """A run's entry of a manifest, with the fields a snapshot must leave out."""
    return {
        "arm": "any",
        "started": "2026-11-29T10:00:00+00:00",
        "finished": "2026-11-29T10:05:00+00:00",
        "git": {"sha": sha, "dirty": sha.startswith("d")},
        "versions": {"python": "3.12.0"},
        "command": ["mda-impl", "run", PRIVATE[0]],
        "worlds": WORLDS,
        "seeds": SEEDS,
        "jobs": 2,
        "cache_dir": PRIVATE[1],
        "skipped": 0,
        "cells": {key: {"seconds": 1.0, "status": status} for key, status in cells.items()},
        **totals,
    }


def llm_totals(scale: int) -> dict[str, Any]:
    return {
        "calls_sent": 3 * scale,
        "calls_cached": scale,
        "input_tokens": 1000 * scale,
        "output_tokens": 2000 * scale,
        "cache_write_tokens": 0,
        "cache_read_tokens": 5 * scale,
        "cost_usd": 0.25 * scale,
    }


def make_runs(runs: Path) -> Path:
    """A runs dir of five arms on 4 worlds x 2 seeds:

    - `hybrid`: run logs with pools, one cell infinite at B = 10; a manifest of two runs, each
      with LLM totals.
    - `fixed`: run logs, one cell without a log. Its manifest has two runs, in which three cells
      change status: see `test_provenance_of_an_arm_is_read_from_its_manifest`.
    - `fixed-random`: run logs, one cell without a log or a record, a log of a seed outside the
      grid, and no manifest.
    - `scilab`: scored laws at the five budgets of Fig. 2a, one cell not finite; no manifest.
    - `icl-mda`: nMSLE curves without passes; a manifest of two runs, each with a batch.
    """
    rng = np.random.default_rng(3)
    for name in ("hybrid", "fixed", "fixed-random"):
        for world in WORLDS:
            for seed in SEEDS:
                if (name, world, seed) in {("fixed", WORLDS[1], 1), ("fixed-random", WORLDS[2], 0)}:
                    continue
                infinite = 10 if (name, world, seed) == ("hybrid", WORLDS[3], 1) else None
                log = run_log(world, seed, rng, infinite=infinite)
                write_log(runs / name, world, seed, log.to_json())
    write_log(runs / "fixed-random", WORLDS[0], 5, run_log(WORLDS[0], 5, rng).to_json())
    for world in WORLDS:
        for seed in SEEDS:
            steps = [
                {
                    "budget": b,
                    "eval": {
                        "rmsle": 0.1,
                        "nmsle": "inf"
                        if (world, seed, b) == (WORLDS[0], 1, 15)
                        else float(np.exp(rng.normal(-1, 1))),
                        "passed": bool(rng.random() < 0.3),
                    },
                }
                for b in (5, 10, 15, 20, 25)
            ]
            write_log(runs / "scilab", world, seed, other_log("scilab/1", world, seed, steps))
            curve = [
                {"budget": b, "eval": {"nmsle": float(np.exp(rng.normal(-2, 1)))}} for b in BUDGETS
            ]
            write_log(runs / "icl-mda", world, seed, other_log("icl/1", world, seed, curve))
    done = {f"{w}/s{s}": "done" for w in WORLDS for s in SEEDS}
    write_manifest(
        runs / "hybrid",
        "a" * 64,
        [a_run("1" * 40, done, llm=llm_totals(1)), a_run("d" * 40, {}, llm=llm_totals(10))],
        proposer="llm",
        provider="anthropic",
        model="claude-test-1",
        config=DEFAULTS.to_dict(),
    )
    write_manifest(
        runs / "fixed",
        "b" * 64,
        [
            a_run("1" * 40, {**done, f"{WORLDS[0]}/s0": "failed"}),
            a_run(
                "2" * 40,
                {
                    f"{WORLDS[0]}/s0": "done",  # failed, then retried
                    f"{WORLDS[1]}/s1": "failed",  # the cell without a log: done once, lost since
                    f"{WORLDS[2]}/s0": "failed",  # recorded as failed, yet its log is there
                },
            ),
        ],
        proposer="null",
        provider="anthropic",
        model="claude-test-1",
        config=DEFAULTS.to_dict(),
    )
    batch = {
        "batches": [PRIVATE[2]],
        "calls_batched": 40,
        "calls_failed": 2,
        "input_tokens": 500,
        "output_tokens": 600,
        "cache_write_tokens": 0,
        "cache_read_tokens": 0,
        "cost_usd": 0.125,
    }
    write_manifest(
        runs / "icl-mda",
        "c" * 64,
        [
            a_run("1" * 40, done, llm=llm_totals(2), batch=batch, source_dir=PRIVATE[1]),
            a_run("1" * 40, {}, llm=llm_totals(1), batch=batch, source_dir=PRIVATE[1]),
        ],
        baseline="icl",
        design="mda",
        provider="anthropic",
        model="claude-test-2",
        config=DEFAULTS.to_dict(),
        icl={},
        source={"arm_hash": "a" * 64, "proposer": "llm"},
    )
    return runs


def make_report(runs: Path, out: Path, **options: Any) -> dict[str, Any]:
    options = {"worlds": WORLDS, "seeds": SEEDS, "n_boot": 200, "say": lambda _: None} | options
    return report(runs, out, **options)


def table(t: dict[str, Any]) -> list[dict[str, Any]]:
    assert set(t) == {"fields", "rows"}
    assert all(len(row) == len(t["fields"]) for row in t["rows"])
    return [dict(zip(t["fields"], row, strict=True)) for row in t["rows"]]


def read(path: Path) -> dict[str, Any]:
    """A published file, which is strict JSON: no NaN or Infinity constants."""

    def refuse(constant: str) -> None:
        raise AssertionError(f"{path} holds the non-JSON constant {constant}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=refuse)


def clean_code(results: Path, checkout: Path | None = None) -> dict[str, Any]:
    return {"sha": SHA, "dirty": False}


@pytest.fixture(autouse=True)
def code_version(monkeypatch):
    """The code version of every snapshot and run of a test, whatever the checkout the tests run
    in. `test_code_state_*` call the real `_code_state` on a repository of their own."""
    monkeypatch.setattr(mda.site, "_code_state", clean_code)
    monkeypatch.setattr(mda.grid, "_git_state", lambda: {"sha": SHA, "dirty": False})


class Published:
    def __init__(self, base: Path) -> None:
        self.runs = make_runs(base / "runs")
        self.out = base / "reports"
        self.summary = make_report(self.runs, self.out, formats=("png", "pdf"))
        self.site = write_snapshot(
            base / "web" / "results" / "toy", self.summary, title="A toy report", now=NOW
        )
        self.written = json.loads((self.out / "summary.json").read_text())

    def data(self, name: str) -> dict[str, Any]:
        return read(self.site / "data" / f"{name}.json")


@pytest.fixture(scope="module")
def published(tmp_path_factory) -> Published:
    """A report on the toy runs dir, published once as the snapshot `toy`. The tests read it."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mda.site, "_code_state", clean_code)
        return Published(tmp_path_factory.mktemp("published"))


# -- The numbers are the report's ------------------------------------------------------------------


def estimate_rows(e: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [
        (b, v, lo, hi, e["n_cells"], e["n_worlds"])
        for b, v, lo, hi in zip(e["budgets"], e["value"], e["lo"], e["hi"], strict=True)
    ]


def test_every_file_of_a_snapshot_has_the_schema_and_is_strict_json(published):
    files = sorted(p for p in published.site.rglob("*.json"))
    names = {str(p.relative_to(published.site)) for p in files}
    assert names == {
        "data/provenance.json",
        "data/aggregates.json",
        "data/passes.json",
        "data/paper.json",
        *(f"data/worlds/{w}.json" for w in WORLDS),
    }
    for path in files:
        assert read(path)["schema"] == SCHEMA
    assert read(published.site.parent / INDEX)["schema"] == SCHEMA


def test_pass_rates_are_the_report_s(published):
    rows = table(published.data("aggregates")["pass_rates"])
    want = published.written["pass_rates"]
    assert set(want) == {"hybrid", "fixed", "fixed-random", "scilab"}  # not the ICL arm
    assert len(rows) == sum(len(by_budget) for by_budget in want.values())
    for row in rows:
        ours = want[row["arm"]][str(row["budget"])]
        assert [row["passed"], row["cells"]] == [ours["passed"], ours["cells"]]
        assert [row["rate"], row["lo"], row["hi"]] == ours["rate"]
        assert [row["canonical_passed"], row["canonical_cells"]] == ours["canonical"]
        assert [row["compound_passed"], row["compound_cells"]] == ours[COMPOUND]


def test_curves_are_the_report_s_and_no_others(published):
    s = published.written
    want: set[tuple[Any, ...]] = set()
    for arm, e in s["fig2a"]["curves"].items():
        want |= {("fig2a", "nmsle", arm, arm, *r) for r in estimate_rows(e)}
    for arm in ("hybrid", "fixed"):
        for panel in ("nmsle", "pass"):
            want |= {
                ("fig6", panel, arm, arm, *r) for r in estimate_rows(s["fig6"][f"{panel}_{arm}"])
            }
    for label, entry in s["fig7"]["backends"].items():
        for panel in ("cma", "random"):
            if f"{panel}_curve" in entry:
                rows = estimate_rows(entry[f"{panel}_curve"])
                want |= {("fig7", panel, label, entry[panel], *r) for r in rows}
    got = [tuple(row) for row in published.data("aggregates")["curves"]["rows"]]
    assert len(got) == len(set(got)) == len(want)
    assert set(got) == want
    # The toy report has every figure, the scilab arm and a backend with one arm
    assert set(s["fig2a"]["curves"]) == {"hybrid", "scilab", "icl-mda"}
    assert set(s["fig7"]["backends"]) == {"BIC (fitted τ)", "BIC, fixed library"}
    assert "random_curve" not in s["fig7"]["backends"]["BIC (fitted τ)"]


def test_contrasts_are_the_report_s_and_no_others(published):
    s = published.written
    want: set[tuple[Any, ...]] = set()
    for e in s["fig2a"]["ratio_hybrid_scilab"].values():
        want |= {
            ("fig2a", "nmsle_ratio", "hybrid", "scilab", None, "all", *r) for r in estimate_rows(e)
        }
    for subset in ("all", COMPOUND):
        for key, quantity in (("pass_difference", "pass_difference"), ("ratio", "nmsle_ratio")):
            rows = estimate_rows(s["fig6"][f"{key}_{subset}"])
            want |= {("fig6", quantity, "hybrid", "fixed", None, subset, *r) for r in rows}
    rows = estimate_rows(s["fig7"]["backends"]["BIC, fixed library"]["ratio"])
    label = "BIC, fixed library"
    want |= {("fig7", "nmsle_ratio", "fixed", "fixed-random", label, "all", *r) for r in rows}
    got = [tuple(row[:-1]) for row in published.data("aggregates")["contrasts"]["rows"]]
    assert len(got) == len(set(got)) == len(want) == 2 + 4 + 1
    assert set(got) == want


def test_cohorts_are_the_report_s(published):
    s, cohorts = published.written, published.data("aggregates")["cohorts"]
    fig2a = cohorts["fig2a"]
    assert (fig2a["cells"], fig2a["worlds"]) == (s["fig2a"]["cells"], s["fig2a"]["worlds"])
    members = [tuple(row) for row in fig2a["members"]["rows"]]
    assert fig2a["members"]["fields"] == ["world", "seed"]
    assert len(members) == fig2a["cells"] == 6  # 8 cells but the two that are not finite
    assert (WORLDS[3], 1) not in members and (WORLDS[0], 1) not in members
    assert fig2a["arms"] == ["hybrid", "scilab", "icl-mda"] and fig2a["paper_rule"] is True
    assert cohorts["fig6"] == {
        "cells": s["fig6"]["nmsle_hybrid"]["n_cells"],
        "worlds": s["fig6"]["nmsle_hybrid"]["n_worlds"],
    }
    assert cohorts["fig7"] == {"cells": s["fig7"]["cells"], "worlds": s["fig7"]["worlds"]}


def test_cohort_without_the_scilab_arm_is_not_the_paper_s(tmp_path):
    runs = make_runs(tmp_path / "runs")
    summary = make_report(runs, tmp_path / "out", fig2a=["hybrid", "icl-mda"])
    site = write_snapshot(tmp_path / "results" / "no-scilab", summary, now=NOW)
    fig2a = read(site / "data" / "aggregates.json")["cohorts"]["fig2a"]
    assert fig2a["arms"] == ["hybrid", "icl-mda"] and fig2a["paper_rule"] is False


def test_series_have_the_styles_and_labels_of_the_static_figures(published):
    rows = table(published.data("aggregates")["series"])
    by_key = {(r["figure"], r["series"]): r for r in rows}
    assert len(by_key) == len(rows) == 3 + 2 + 2
    assert by_key[("fig2a", "hybrid")] == {
        "figure": "fig2a",
        "series": "hybrid",
        "label": "MDA + EIG",
        "hue": "blue",
        "dash": "-",
        "marker": "o",
    }
    assert by_key[("fig2a", "scilab")]["label"] == "SciLab: common validation"
    assert [by_key[("fig2a", "scilab")][k] for k in ("hue", "dash", "marker")] == [
        "yellow",
        "--",
        "s",
    ]
    assert [by_key[("fig2a", "icl-mda")][k] for k in ("hue", "dash", "marker")] == [
        "aqua",
        ":",
        "^",
    ]
    assert by_key[("fig6", "hybrid")]["label"] == "MDA hybrid ℳ-open"  # no TeX on the site
    assert by_key[("fig6", "fixed")]["hue"] == "grey"
    assert by_key[("fig7", "BIC (fitted τ)")]["hue"] == "red"
    assert by_key[("fig7", "BIC, fixed library")]["label"] == "BIC, fixed library"


def test_static_figures_are_the_report_s_files(published):
    rows = table(published.data("aggregates")["figures"])
    files = {r["file"] for r in rows}
    assert files == {
        f"{fig}.{fmt}" for fig in ("fig2a", "fig2b", "fig6", "fig7") for fmt in ("png", "pdf")
    }
    assert {r["figure"] for r in rows} == {"fig2a", "fig2b", "fig6", "fig7"}
    assert {p.name for p in (published.site / "figs").iterdir()} == files
    for file in files:
        assert (published.site / "figs" / file).read_bytes() == (published.out / file).read_bytes()


# -- Per-cell values -------------------------------------------------------------------------------


def log_steps(runs: Path, arm: str, world: str, seed: int) -> list[dict[str, Any]] | None:
    path = cell_path(runs / arm, world, seed)
    return json.loads(path.read_text())["steps"] if path.is_file() else None


def test_world_files_hold_each_cell_s_values_as_its_log_has_them(published):
    arms = ["hybrid", "scilab", "icl-mda", "fixed", "fixed-random"]
    n_rows = 0
    for world in WORLDS:
        content = published.data(f"worlds/{world}")
        assert content["world"] == world
        assert content["curves"]["fields"] == ["arm", "seed", "budget", "nmsle", "passed"]
        got = [tuple(row) for row in content["curves"]["rows"]]
        want = []
        for arm in arms:
            for seed in SEEDS:
                for step in log_steps(published.runs, arm, world, seed) or []:
                    want.append(
                        (
                            arm,
                            seed,
                            step["budget"],
                            step["eval"]["nmsle"],
                            step["eval"].get("passed"),
                        )
                    )
        assert sorted(got, key=str) == sorted(want, key=str)
        n_rows += len(got)
    assert n_rows == (8 + 7 + 7) * 23 + 8 * 5 + 8 * 23
    rows = table(published.data(f"worlds/{WORLDS[3]}")["curves"])
    cell = {r["budget"]: r for r in rows if (r["arm"], r["seed"]) == ("hybrid", 1)}
    assert cell[10]["nmsle"] == "inf"  # as a run log writes it
    assert all(r["passed"] is None for r in rows if r["arm"] == "icl-mda")
    assert all(isinstance(r["passed"], bool) for r in rows if r["arm"] == "scilab")
    missing = table(published.data(f"worlds/{WORLDS[1]}")["curves"])
    assert not [r for r in missing if (r["arm"], r["seed"]) == ("fixed", 1)]


def test_world_files_hold_the_storyboard_of_every_cell_of_its_arm(published):
    budgets = list(range(3, 16))
    for world in WORLDS:
        board = published.data(f"worlds/{world}")["storyboard"]
        assert board["arm"] == "hybrid"
        laws, weights, steps = (table(board[k]) for k in ("laws", "weights", "steps"))
        for seed in SEEDS:
            want = storyboard(load_run_log(published.runs / "hybrid", world, seed), budgets)
            mine = sorted((r for r in laws if r["seed"] == seed), key=lambda r: r["rank"])
            assert [r["rank"] for r in mine] == list(range(5))
            assert [r["name"] for r in mine] == list(want.laws)
            assert [r["expr"] for r in mine] == list(want.exprs)
            for rank in (*range(5), None):
                row = sorted(
                    (r for r in weights if (r["seed"], r["rank"]) == (seed, rank)),
                    key=lambda r: r["budget"],
                )
                assert [r["budget"] for r in row] == budgets
                k = 5 if rank is None else rank  # the last row: every other law together
                assert [r["weight"] for r in row] == want.weights[k].tolist()
            mine = sorted((r for r in steps if r["seed"] == seed), key=lambda r: r["budget"])
            assert [r["budget"] for r in mine] == budgets
            assert [r["pool_size"] for r in mine] == list(want.pool_size)
            assert [r["retained"] for r in mine] == [want.expansions.get(b) for b in budgets]
            assert [r["retained"] for r in mine if r["retained"] is not None] == [2]
            nmsle = ["inf" if math.isinf(v) else v for v in want.nmsle]
            assert [r["nmsle"] for r in mine] == nmsle
    steps = table(published.data(f"worlds/{WORLDS[3]}")["storyboard"]["steps"])
    assert [r["nmsle"] for r in steps if (r["seed"], r["budget"]) == (1, 10)] == ["inf"]


def test_storyboards_follow_the_report_s_cell_and_need_run_logs(tmp_path):
    runs = make_runs(tmp_path / "runs")
    cell = ("fixed", WORLDS[0], 0)
    summary = make_report(runs, tmp_path / "a", storyboard_cell=cell, storyboard_budgets=[5, 6, 7])
    site = write_snapshot(tmp_path / "results" / "fixed-boards", summary, now=NOW)
    board = read(site / "data" / "worlds" / f"{WORLDS[1]}.json")["storyboard"]
    assert board["arm"] == "fixed"
    steps = table(board["steps"])
    assert {r["seed"] for r in steps} == {0}  # the fixed arm has no log of seed 1 in this world
    assert sorted({r["budget"] for r in steps}) == [5, 6, 7]
    provenance = read(site / "data" / "provenance.json")["settings"]
    assert provenance["storyboard"] == {"arm": "fixed", "world": WORLDS[0], "seed": 0}
    assert provenance["storyboard_budgets"] == [5, 6, 7]

    for n, cell in enumerate([("scilab", WORLDS[0], 0), ("nowhere", WORLDS[0], 0), None]):
        summary = make_report(runs, tmp_path / "b", storyboard_cell=cell)
        site = write_snapshot(tmp_path / "results" / f"none-{n}", summary, now=NOW)
        for world in WORLDS:
            assert read(site / "data" / "worlds" / f"{world}.json")["storyboard"] is None


def test_cell_run_to_fewer_budgets_than_the_storyboard_shows_has_none(tmp_path):
    runs = make_runs(tmp_path / "runs")
    path = cell_path(runs / "hybrid", WORLDS[1], 0)
    log = RunLog.from_json(path.read_text())
    path.write_text(replace(log, steps=[s for s in log.steps if s.budget <= 5]).to_json())
    summary = make_report(
        runs, tmp_path / "out", storyboard_cell=("hybrid", WORLDS[0], 0), storyboard_budgets=[8, 9]
    )
    site = write_snapshot(tmp_path / "results" / "short-cell", summary, now=NOW)
    steps = table(read(site / "data" / "worlds" / f"{WORLDS[1]}.json")["storyboard"]["steps"])
    assert {(r["seed"], r["budget"]) for r in steps} == {(1, 8), (1, 9)}  # seed 0 stopped at B = 5
    curves = table(read(site / "data" / "worlds" / f"{WORLDS[1]}.json")["curves"])
    assert [r["budget"] for r in curves if (r["arm"], r["seed"]) == ("hybrid", 0)] == [3, 4, 5]


def test_passes_are_each_cell_s_at_the_budgets_of_the_pass_rates(published):
    content = published.data("passes")
    assert content["budgets"] == [15, 20, 25]
    rows = table(content["passes"])
    assert {r["arm"] for r in rows} == {"hybrid", "fixed", "fixed-random", "scilab"}
    assert len(rows) == 4 * 8 * 3  # every cell of the grid, with a log or not
    for r in rows:
        steps = log_steps(published.runs, r["arm"], r["world"], r["seed"])
        if steps is None:
            assert r["passed"] is None
        else:
            (step,) = [s for s in steps if s["budget"] == r["budget"]]
            assert r["passed"] is step["eval"]["passed"]
    assert sum(r["passed"] is None for r in rows) == 2 * 3
    # The counts of the pass rates are these cells'
    for row in table(published.data("aggregates")["pass_rates"]):
        cells = [r for r in rows if (r["arm"], r["budget"]) == (row["arm"], row["budget"])]
        assert sum(r["passed"] is True for r in cells) == row["passed"]
        assert len(cells) == row["cells"]


# -- Laws and constants (D30) ----------------------------------------------------------------------


def fitted_log(world: str, seed: int) -> RunLog:
    """A run log whose pool holds two laws at every budget: an LLM law with the largest weight
    until B = 10, and the world's seed (if it has one), each constant off by 1/B."""
    steps = []
    for b in BUDGETS:
        pool = [
            ModelRecord(
                "llm_law", "a*C_A + b", ["a", "b"], [float(b), 0.5], 1.0, 0.0, 0.6, 0.0, "init", 3
            )
        ]
        if world in SEED_BY_WORLD:
            law, truth = SEED_BY_WORLD[world], true_law(world).constants
            assert truth is not None
            names = [q.name for q in law.params]
            theta = [truth[n] * (1 + 1 / b) for n in names]
            weight = 0.4 if b < 10 else 0.9
            pool.append(
                ModelRecord(law.name, law.expr, names, theta, 1.0, 0.0, weight, 0.0, "seed", 3)
            )
        best = max(range(len(pool)), key=lambda i: pool[i].weight)
        steps.append(
            StepRecord(
                budget=b,
                x=None if b == 3 else [0.0] * 7,
                y=None if b == 3 else 1.0,
                design=None if b == 3 else "cma",
                e_star=None,
                n_added=0,
                n_e=0,
                cap=24,
                map=best,
                pool=pool,
                llm_calls=[],
                eval=Evaluation(rmsle=0.1, nmsle=0.5, passed=False),
            )
        )
    return RunLog(world, seed, "LLMProposer", DEFAULTS.to_dict(), [], [], steps)


class Fitted:
    """A snapshot of one arm whose logs hold fitted constants: two canonical worlds and a
    compound one, one seed, with no log for the second canonical world."""

    def __init__(self, base: Path) -> None:
        self.runs = base / "runs"
        for world in (WORLDS[0], WORLDS[2]):
            write_log(self.runs / "hybrid", world, 0, fitted_log(world, 0).to_json())
        self.summary = make_report(self.runs, base / "report", worlds=WORLDS[:3], seeds=[0])
        self.site = write_snapshot(base / "web" / "results" / "fitted", self.summary, now=NOW)

    def data(self, name: str) -> dict[str, Any]:
        return read(self.site / "data" / f"{name}.json")


@pytest.fixture(scope="module")
def fitted(tmp_path_factory) -> Fitted:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mda.site, "_code_state", clean_code)
        return Fitted(tmp_path_factory.mktemp("fitted"))


def test_world_files_hold_the_true_law_of_every_world(published):
    for world in WORLDS:
        truth, law = published.data(f"worlds/{world}")["truth"], true_law(world)
        assert truth["law"] == law.text
        if law.constants is None:
            assert truth["constants"] is None
        else:
            assert truth["constants"] == {
                "fields": ["name", "value"],
                "rows": [list(item) for item in law.constants.items()],
            }
    assert published.data(f"worlds/{WORLDS[0]}")["truth"]["constants"] is not None
    assert published.data(f"worlds/{WORLDS[2]}")["truth"]["constants"] is None


def test_world_files_hold_the_law_with_the_largest_weight_and_its_constants(fitted):
    world = WORLDS[0]
    fits = fitted.data(f"worlds/{world}")["fits"]
    assert fits["arm"] == "hybrid"
    law = SEED_BY_WORLD[world]
    truth = true_law(world).constants
    assert truth is not None
    budgets = [5, 10, 15, 20, 25]  # of Fig. 2a and of the pass rates
    assert fits["laws"] == {
        "fields": ["seed", "budget", "name", "expr", "origin", "weight"],
        "rows": [[0, 5, "llm_law", "a*C_A + b", "init", 0.6]]
        + [[0, b, law.name, law.expr, "seed", 0.9] for b in budgets[1:]],
    }
    assert fits["constants"]["fields"] == ["seed", "budget", "name", "value"]
    assert fits["constants"]["rows"] == [[0, 5, "a", 5.0], [0, 5, "b", 0.5]] + [
        [0, b, q.name, truth[q.name] * (1 + 1 / b)] for b in budgets[1:] for q in law.params
    ]


def test_world_files_hold_the_constants_of_the_true_form_in_a_canonical_world(fitted):
    world = WORLDS[0]
    errors = fitted.data(f"worlds/{world}")["fits"]["errors"]
    assert errors["fields"] == [
        "seed",
        "budget",
        "name",
        "true",
        "fitted",
        "error",
        "weight",
        "top",
    ]
    want = constant_fits(load_run_log(fitted.runs / "hybrid", world, 0))
    assert errors["rows"] == [
        [0, f.budget, f.name, f.true, f.fitted, f.error, f.weight, f.top] for f in want
    ]
    rows = table(errors)
    assert [r["budget"] for r in rows] == [b for b in BUDGETS for _ in SEED_BY_WORLD[world].params]
    assert all(r["error"] == pytest.approx(1 / r["budget"]) for r in rows)
    assert [r["top"] for r in rows if r["budget"] in (9, 10)] == [False, False, True, True]
    # A compound world has laws, but no constant to compare; a world without a log has neither
    compound = fitted.data(f"worlds/{WORLDS[2]}")["fits"]
    assert compound["errors"]["rows"] == [] and len(compound["laws"]["rows"]) == 5
    assert fitted.data(f"worlds/{WORLDS[1]}")["fits"] is None


def test_constants_summary_is_the_report_s(fitted):
    summary = fitted.summary["constants"]["hybrid"]
    assert summary["cells"] == 2 and summary["budgets"] == list(BUDGETS)
    assert summary["in_pool"] == [1] * 23 and summary["top"] == [0] * 7 + [1] * 16
    got = fitted.data("aggregates")["constants"]
    assert got["fields"] == [
        "arm",
        "budget",
        "cells",
        "in_pool",
        "top",
        "n",
        "median",
        "p90",
        "max",
    ]
    assert got["rows"] == [
        ["hybrid", b, 2, *(summary[k][j] for k in ("in_pool", "top", "n", "median", "p90", "max"))]
        for j, b in enumerate(BUDGETS)
    ]
    assert [row[6] for row in got["rows"]] == pytest.approx([1 / b for b in BUDGETS])


def test_arms_without_pools_give_no_constants(published):
    """The toy pools of `make_runs` hold no seed law, and the baselines' logs hold no pool."""
    rows = table(published.data("aggregates")["constants"])
    assert rows == []
    for world in WORLDS:
        fits = published.data(f"worlds/{world}")["fits"]
        assert fits["arm"] == "hybrid" and fits["errors"]["rows"] == []


# -- The paper's numbers ---------------------------------------------------------------------------


def test_paper_numbers_are_those_of_the_analysis_with_their_source():
    content = paper_numbers()
    assert content["paper"]["arxiv"] == "2608.09696v5"
    rows = {r["id"]: r for r in table(content["numbers"])}
    assert len(rows) == 4 + 2 + 2 + 2 + 2
    for (arm, budget), value in PAPER_PASS_RATE.items():
        r = rows[f"pass_rate/{arm}/{budget}"]
        assert (r["value"], r["lo"], r["hi"], r["unit"], r["budget"]) == (
            value,
            None,
            None,
            "percent",
            budget,
        )
        assert r["where"] == "App. B.4"
    for budget, interval in PAPER_RATIO_HYBRID_SCILAB.items():
        r = rows[f"nmsle_ratio/hybrid/scilab/{budget}"]
        assert (r["value"], r["lo"], r["hi"], r["unit"], r["budget"]) == (
            *interval,
            "ratio",
            budget,
        )
    for subset in ("all", COMPOUND):
        r = rows[f"pass_difference/hybrid/fixed/{subset}"]
        assert (r["value"], r["lo"], r["hi"]) == PAPER_PASS_DIFFERENCE[subset]
        assert (r["unit"], r["budget"], r["where"]) == ("points", 15, "Fig. 6 caption")
        r = rows[f"nmsle_ratio/hybrid/fixed/{subset}"]
        assert (r["value"], r["lo"], r["hi"]) == PAPER_RATIO_HYBRID_FIXED[subset]
    for label, interval in PAPER_RATIO_CMA_RANDOM.items():
        r = rows[f"nmsle_ratio/cma/random/{label}"]
        assert (r["value"], r["lo"], r["hi"], r["where"]) == (*interval, "Fig. 7 caption")
    assert {r["source"] for r in rows.values()} == {"text"}  # none is read off a figure
    assert {r["quantity"] for r in rows.values()} == {"pass_rate", "pass_difference", "nmsle_ratio"}


def test_our_numbers_name_the_paper_s_where_the_paper_reports_them(published):
    paper = {r["id"] for r in table(published.data("paper")["numbers"])}
    assert published.data("paper") == {"schema": SCHEMA, **paper_numbers()}
    aggregates = published.data("aggregates")
    refs = {(r["arm"], r["budget"]): r["paper"] for r in table(aggregates["pass_rates"])}
    assert {k: v for k, v in refs.items() if v is not None} == {
        ("hybrid", 20): "pass_rate/hybrid/20",
        ("hybrid", 25): "pass_rate/hybrid/25",
        ("scilab", 20): "pass_rate/scilab/20",
        ("scilab", 25): "pass_rate/scilab/25",
    }
    contrasts = table(aggregates["contrasts"])
    got = {(r["figure"], r["quantity"], r["subset"], r["budget"]): r["paper"] for r in contrasts}
    assert got == {
        ("fig2a", "nmsle_ratio", "all", 20): "nmsle_ratio/hybrid/scilab/20",
        ("fig2a", "nmsle_ratio", "all", 25): "nmsle_ratio/hybrid/scilab/25",
        ("fig6", "pass_difference", "all", 15): "pass_difference/hybrid/fixed/all",
        ("fig6", "pass_difference", COMPOUND, 15): "pass_difference/hybrid/fixed/compound",
        ("fig6", "nmsle_ratio", "all", 15): "nmsle_ratio/hybrid/fixed/all",
        ("fig6", "nmsle_ratio", COMPOUND, 15): "nmsle_ratio/hybrid/fixed/compound",
        ("fig7", "nmsle_ratio", "all", 15): None,  # the fixed-library pair is not in the paper
    }
    assert {ref for ref in [*refs.values(), *got.values()] if ref is not None} <= paper


def test_paper_s_numbers_go_only_with_its_arms_and_its_budget(tmp_path):
    runs = make_runs(tmp_path / "runs")
    shutil.copytree(runs / "fixed-random", runs / "hybrid-random")

    def contrasts(name: str, **options: Any) -> list[dict[str, Any]]:
        summary = make_report(runs, tmp_path / name, **options)
        site = write_snapshot(tmp_path / "results" / name, summary, now=NOW)
        return table(read(site / "data" / "aggregates.json")["contrasts"])

    # The paper's backend, at its budget: the CMA-ES/random ratio has the paper's beside it
    rows = contrasts("paper-pair")
    fig7 = {r["label"]: r for r in rows if r["figure"] == "fig7"}
    assert fig7["BIC (fitted τ)"]["paper"] == "nmsle_ratio/cma/random/BIC (fitted τ)"
    assert (fig7["BIC (fitted τ)"]["a"], fig7["BIC (fitted τ)"]["b"]) == ("hybrid", "hybrid-random")
    assert fig7["BIC, fixed library"]["paper"] is None
    # Another pair in Fig. 6, or another budget: the paper's numbers are not ours' counterparts
    rows = contrasts("other-pair", fig6=("fixed-random", "fixed"))
    assert [r["paper"] for r in rows if r["figure"] == "fig6"] == [None] * 4
    rows = contrasts("other-budget", headline_budget=10)
    assert {r["budget"] for r in rows if r["figure"] != "fig2a"} == {10}
    assert [r["paper"] for r in rows if r["figure"] != "fig2a"] == [None] * 6


# -- Provenance ------------------------------------------------------------------------------------


def test_provenance_names_the_snapshot_the_code_the_grid_and_the_settings(published):
    p = published.data("provenance")
    assert (p["name"], p["title"], p["date"]) == ("toy", "A toy report", NOW)
    assert p["code"] == {"sha": SHA, "dirty": False}
    canonical = set(select_worlds("canonical"))
    assert table(p["grid"]["worlds"]) == [
        {"world": w, "kind": "canonical" if w in canonical else "compound"} for w in WORLDS
    ]
    assert (p["grid"]["seeds"], p["grid"]["cells"]) == (SEEDS, 8)
    assert p["settings"] == {
        "n_boot": 200,
        "level": 0.95,
        "boot_seed": 0,
        "ratio": "log-ratio",
        "interval": published.written["settings"]["interval"],
        "fig2a_budgets": [5, 10, 15, 20, 25],
        "control_budgets": list(range(3, 16)),
        "pass_budgets": [15, 20, 25],
        "headline_budget": 15,
        "storyboard": {"arm": "hybrid", "world": "c10_mm_competitive_arrhenius", "seed": 0},
        "storyboard_budgets": list(range(3, 16)),
    }
    assert p["missing_arms"] == ["icl-llm", "hybrid-random", "smc", "smc-random"]
    assert [a["name"] for a in p["arms"]] == [
        "hybrid",
        "scilab",
        "icl-mda",
        "fixed",
        "fixed-random",
    ]


def test_provenance_of_an_arm_is_read_from_its_manifest(published):
    arms = {a["name"]: a for a in published.data("provenance")["arms"]}
    assert arms["hybrid"] == {
        "name": "hybrid",
        "kind": "run logs",
        "hash": "a" * 64,
        "proposer": "llm",
        "baseline": None,
        "design": "cma",  # its config's
        "source_hash": None,
        "provider": "anthropic",
        "model": "claude-test-1",
        "cells": {"done": 8, "failed": 0, "missing": 0},
        "runs": [
            {
                "started": "2026-11-29T10:00:00+00:00",
                "finished": "2026-11-29T10:05:00+00:00",
                "sha": "1" * 40,
                "dirty": False,
            },
            {
                "started": "2026-11-29T10:00:00+00:00",
                "finished": "2026-11-29T10:05:00+00:00",
                "sha": "d" * 40,
                "dirty": True,
            },
        ],
        # Summed over the two runs
        "llm": {
            "calls_sent": 33,
            "calls_cached": 11,
            "input_tokens": 11000,
            "output_tokens": 22000,
            "cache_write_tokens": 0,
            "cache_read_tokens": 55,
            "cost_usd": 2.75,
        },
        "batch": None,
    }
    # A cell is failed when it has no log and the last run that ran it failed. A cell that failed
    # and was then rerun is done, and so is one recorded as failed whose log is there
    assert arms["fixed"]["cells"] == {"done": 7, "failed": 1, "missing": 0}
    assert (arms["fixed"]["proposer"], arms["fixed"]["llm"]) == ("null", None)
    assert [r["sha"] for r in arms["fixed"]["runs"]] == ["1" * 40, "2" * 40]
    icl = arms["icl-mda"]
    assert (icl["kind"], icl["baseline"], icl["design"]) == ("nMSLE curves", "icl", "mda")
    assert (icl["source_hash"], icl["model"]) == ("a" * 64, "claude-test-2")
    assert icl["batch"] == {  # summed over the two runs, as the LLM totals are
        "calls_batched": 80,
        "calls_failed": 4,
        "input_tokens": 1000,
        "output_tokens": 1200,
        "cache_write_tokens": 0,
        "cache_read_tokens": 0,
        "cost_usd": 0.25,
    }
    assert icl["llm"]["cost_usd"] == 0.75
    # Logs written by hand, without a manifest: the kind and the cell counts alone
    assert arms["scilab"] == {
        "name": "scilab",
        "kind": "scored laws",
        "hash": None,
        "proposer": None,
        "baseline": None,
        "design": None,
        "source_hash": None,
        "provider": None,
        "model": None,
        "cells": {"done": 8, "failed": 0, "missing": 0},
        "runs": [],
        "llm": None,
        "batch": None,
    }
    # Its log of a seed outside the grid is not one of the grid's cells
    assert arms["fixed-random"]["cells"] == {"done": 7, "failed": 0, "missing": 1}


def test_snapshot_publishes_no_command_line_path_or_batch_id(published):
    files = [p for p in published.site.parent.rglob("*") if p.is_file() and p.suffix == ".json"]
    assert len(files) == 4 + len(WORLDS) + 1  # the snapshot's and the index
    private = [
        *PRIVATE,
        str(published.runs),
        str(published.out),
        "runs_dir",
        "cache_dir",
        "command",
    ]
    for path in files:
        text = path.read_text(encoding="utf-8")
        for word in private:
            assert word not in text, f"{path.name} holds {word!r}"


def test_arm_given_by_path_is_published_under_its_out_dir_s_name(tmp_path):
    runs = make_runs(tmp_path / "runs")
    elsewhere = tmp_path / "elsewhere" / "deep"
    shutil.copytree(runs / "hybrid", elsewhere / "moved")
    spec = str(elsewhere / "moved")
    ghost = str(tmp_path / "nowhere" / "ghost")  # an arm without logs, given by path too
    summary = make_report(
        runs,
        tmp_path / "out",
        fig2a=[spec, "scilab"],
        fig6=(spec, "fixed"),
        fig7=[
            ("BIC, fixed library", "fixed", "fixed-random"),
            ("Absent", ghost, ghost + "-random"),
        ],
        storyboard_cell=(spec, WORLDS[0], 0),
    )
    site = write_snapshot(tmp_path / "results" / "by-path", summary, now=NOW)
    aggregates = read(site / "data" / "aggregates.json")
    assert {r["arm"] for r in table(aggregates["pass_rates"])} == {
        "moved",
        "scilab",
        "fixed",
        "fixed-random",
    }
    assert {r["series"] for r in table(aggregates["curves"]) if r["figure"] == "fig6"} == {
        "moved",
        "fixed",
    }
    assert {(r["a"], r["b"]) for r in table(aggregates["contrasts"]) if r["figure"] == "fig6"} == {
        ("moved", "fixed")
    }
    provenance = read(site / "data" / "provenance.json")
    assert provenance["arms"][0]["name"] == "moved"
    assert provenance["missing_arms"] == ["ghost", "ghost-random"]
    assert provenance["settings"]["storyboard"]["arm"] == "moved"
    assert read(site / "data" / "worlds" / f"{WORLDS[0]}.json")["storyboard"]["arm"] == "moved"
    for path in site.rglob("*.json"):
        assert str(tmp_path) not in path.read_text(encoding="utf-8")


def test_two_arms_with_one_name_are_refused(tmp_path):
    runs = make_runs(tmp_path / "runs")
    shutil.copytree(runs / "hybrid", tmp_path / "other" / "hybrid")
    spec = str(tmp_path / "other" / "hybrid")
    summary = make_report(runs, tmp_path / "out", fig2a=["hybrid", spec])
    target = tmp_path / "results" / "twice"
    with pytest.raises(ValueError, match="two arms of the report are named 'hybrid'"):
        write_snapshot(target, summary, now=NOW)
    assert not target.exists() and not (target.parent / INDEX).exists()


def test_unreadable_manifest_is_refused_with_its_path(tmp_path):
    runs = make_runs(tmp_path / "runs")
    summary = make_report(runs, tmp_path / "out")
    (runs / "hybrid" / MANIFEST).write_text('{"format": 1, "runs": "none"}')
    target = tmp_path / "results" / "bad-manifest"
    with pytest.raises(ValueError, match=re.escape(str(runs / "hybrid" / MANIFEST))):
        write_snapshot(target, summary, now=NOW)
    assert not target.exists() and not list(target.parent.glob(".*"))


def test_design_of_an_arm_is_its_config_s_and_a_baseline_s_is_its_own(tmp_path):
    """Two MDA arms that differ in the design alone must not be published as one description."""
    runs = make_runs(tmp_path / "runs")
    done = {f"{w}/s{s}": "done" for w in WORLDS for s in SEEDS}
    header = {"provider": "anthropic", "model": "claude-test-1"}
    random = replace(DEFAULTS, design="random").to_dict()
    write_manifest(
        runs / "fixed", "b" * 64, [a_run("1" * 40, done)], proposer="null", config=random, **header
    )
    # The pipeline of LLM-AutoSciLab chooses its own conditions: its manifest names no design,
    # and its config, which every manifest holds, is not about it
    scilab = {"baseline": "scilab", "config": DEFAULTS.to_dict(), "scilab": {}}
    write_manifest(runs / "scilab", "e" * 64, [a_run("1" * 40, done)], **scilab, **header)
    summary = make_report(runs, tmp_path / "out")
    site = write_snapshot(tmp_path / "results" / "designs", summary, now=NOW)
    design = {a["name"]: a["design"] for a in read(site / "data" / "provenance.json")["arms"]}
    assert design == {
        "hybrid": "cma",
        "fixed": "random",
        "icl-mda": "mda",  # its own entry, though its config says "cma"
        "scilab": None,
        "fixed-random": None,  # no manifest
    }
    # A manifest without a config, or with one that is not a table of settings
    for config in ({}, {"config": None}, {"config": ["random"]}):
        assert mda.site._design({"proposer": "llm", **config}) is None


def test_manifest_of_a_real_grid_gives_the_arm_s_provenance(tmp_path):
    """The manifest as `run_grid` writes it, not as this file's helper does."""
    arm = Arm("quick", "null", replace(DEFAULTS, n_active=0, n_starts=1))
    worlds = WORLDS[:1]
    run_grid(arm, worlds, SEEDS, out_dir=tmp_path / "runs" / "quick")
    summary = report(
        tmp_path / "runs",
        tmp_path / "out",
        worlds=worlds,
        seeds=[*SEEDS, 2],
        fig2a=["quick"],
        fig2a_budgets=[3],
        fig7=[],
        storyboard_cell=("quick", worlds[0], 0),
        storyboard_budgets=[3],
        pass_budgets=[3],
        n_boot=50,
        say=lambda _: None,
    )
    site = write_snapshot(tmp_path / "results" / "real", summary, now=NOW)
    (quick,) = read(site / "data" / "provenance.json")["arms"]
    assert quick["hash"] == arm.digest
    assert (quick["proposer"], quick["provider"]) == ("null", DEFAULTS.llm_provider)
    assert quick["design"] == DEFAULTS.design == "cma"
    assert quick["model"] == DEFAULTS.llm_model
    assert quick["cells"] == {"done": 2, "failed": 0, "missing": 1}
    assert [(r["sha"], r["dirty"]) for r in quick["runs"]] == [(SHA, False)]
    assert quick["runs"][0]["started"] <= quick["runs"][0]["finished"]
    assert quick["llm"] is None and quick["batch"] is None
    board = read(site / "data" / "worlds" / f"{worlds[0]}.json")["storyboard"]
    assert len(table(board["laws"])) == 2 * 5  # the nine seed laws: five and the rest, per seed


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
    return done.stdout.strip()


@pytest.fixture
def checkout(tmp_path) -> Path:
    """A git repository with one commit: some code, a page, and the index of its results dir."""
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "code.py").write_text("x = 1\n")
    (repo / "web" / "results").mkdir(parents=True)
    (repo / "web" / "index.html").write_text("<p>a page</p>\n")
    (repo / "web" / "results" / INDEX).write_text('{"schema": 1, "snapshots": []}\n')
    git(repo, "init", "-q")
    git(repo, "add", ".")
    who = [
        "-c",
        "user.name=A test",
        "-c",
        "user.email=test@example.com",
        "-c",
        "commit.gpgsign=false",
    ]
    git(repo, *who, "commit", "-q", "-m", "first")
    return repo


def test_code_state_is_the_commit_and_whether_anything_but_the_snapshots_changed(checkout):
    results = checkout / "web" / "results"
    head = git(checkout, "rev-parse", "HEAD")
    assert len(head) == 40
    assert real_code_state(results, checkout / "src") == {"sha": head, "dirty": False}
    # A snapshot not committed yet, one being written, and the index that lists them: data
    for name in ("new", ".newer.tmp"):
        (results / name / "data").mkdir(parents=True)
        (results / name / "data" / "provenance.json").write_text("{}")
    (results / INDEX).write_text('{"schema": 1, "snapshots": [{"name": "new"}]}\n')
    assert real_code_state(results, checkout / "src") == {"sha": head, "dirty": False}
    # A page beside the results dir, or the code, is not
    (checkout / "web" / "index.html").write_text("<p>another page</p>\n")
    assert real_code_state(results, checkout / "src") == {"sha": head, "dirty": True}
    git(checkout, "checkout", "-q", "--", "web/index.html")
    assert real_code_state(results, checkout / "src") == {"sha": head, "dirty": False}
    (checkout / "src" / "new_module.py").write_text("y = 2\n")
    assert real_code_state(results, checkout / "src") == {"sha": head, "dirty": True}


def test_code_state_with_the_snapshots_outside_the_checkout_or_without_one(checkout, tmp_path):
    head = git(checkout, "rev-parse", "HEAD")
    elsewhere = tmp_path / "elsewhere" / "results"
    assert real_code_state(elsewhere, checkout) == {"sha": head, "dirty": False}
    # Then nothing of the checkout is set apart, its own results dir included
    (checkout / "web" / "results" / "new.json").write_text("{}")
    assert real_code_state(elsewhere, checkout) == {"sha": head, "dirty": True}
    assert real_code_state(checkout, checkout) == {"sha": head, "dirty": True}  # nor all of it
    assert real_code_state(elsewhere, tmp_path) == {"sha": None, "dirty": None}  # not a checkout


def test_snapshot_written_into_its_checkout_does_not_make_the_code_dirty(checkout, monkeypatch):
    """The state is taken for the results dir, before the snapshot's files are written: neither
    this snapshot nor the one written before it and not committed counts as a change."""
    monkeypatch.setattr(mda.site, "_code_state", lambda results: real_code_state(results, checkout))
    runs = make_runs(checkout.parent / "runs")
    summary = make_report(runs, checkout.parent / "out")
    head = git(checkout, "rev-parse", "HEAD")
    for name in ("first", "second"):
        site = write_snapshot(checkout / "web" / "results" / name, summary, now=NOW)
        assert read(site / "data" / "provenance.json")["code"] == {"sha": head, "dirty": False}
    (checkout / "src" / "code.py").write_text("x = 2\n")
    site = write_snapshot(checkout / "web" / "results" / "third", summary, now=NOW)
    assert read(site / "data" / "provenance.json")["code"] == {"sha": head, "dirty": True}


def test_provenance_records_the_settings_the_report_was_given(tmp_path):
    runs = make_runs(tmp_path / "runs")
    summary = make_report(
        runs,
        tmp_path / "out",
        n_boot=64,
        level=0.9,
        seed=7,
        ratio="curve-ratio",
        headline_budget=10,
        pass_budgets=[10, 20],
        fig2a_budgets=[5, 25],
        control_budgets=list(range(3, 11)),
    )
    site = write_snapshot(tmp_path / "results" / "settings", summary, now=NOW)
    settings = read(site / "data" / "provenance.json")["settings"]
    assert (settings["n_boot"], settings["level"], settings["boot_seed"]) == (64, 0.9, 7)
    assert (settings["ratio"], settings["headline_budget"]) == ("curve-ratio", 10)
    assert settings["pass_budgets"] == [10, 20]
    assert settings["fig2a_budgets"] == [5, 25]
    assert settings["control_budgets"] == list(range(3, 11))
    assert read(site / "data" / "passes.json")["budgets"] == [10, 20]
    aggregates = read(site / "data" / "aggregates.json")
    assert {r["budget"] for r in table(aggregates["pass_rates"])} == {10, 20}
    assert {r["budget"] for r in table(aggregates["curves"]) if r["figure"] == "fig2a"} == {5, 25}


def test_arms_without_a_style_of_their_own_take_the_spares_in_the_report_s_order(tmp_path):
    """As `styles_for` gives them to the static figure: by position, not by name."""
    runs = make_runs(tmp_path / "runs")
    shutil.copytree(runs / "fixed", runs / "zeta")
    shutil.copytree(runs / "fixed-random", runs / "alpha")
    summary = make_report(runs, tmp_path / "out", fig2a=["hybrid", "zeta", "alpha"])
    site = write_snapshot(tmp_path / "results" / "spares", summary, now=NOW)
    rows = table(read(site / "data" / "aggregates.json")["series"])
    style = {
        r["series"]: (r["label"], r["hue"], r["dash"], r["marker"])
        for r in rows
        if r["figure"] == "fig2a"
    }
    assert style == {
        "hybrid": ("MDA + EIG", "blue", "-", "o"),
        "zeta": ("zeta", "green", "-", "s"),
        "alpha": ("alpha", "red", "--", "v"),
    }


# -- Snapshots are not rewritten, and the index ----------------------------------------------------


def tree(path: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()
    }


@pytest.fixture(scope="module")
def summary(tmp_path_factory) -> dict[str, Any]:
    base = tmp_path_factory.mktemp("summary")
    return make_report(make_runs(base / "runs"), base / "out")


def test_existing_snapshot_is_refused_unless_overwritten(summary, tmp_path):
    target = tmp_path / "results" / "first"
    write_snapshot(target, summary, title="First", now=NOW)
    before = tree(tmp_path / "results")
    with pytest.raises(ValueError, match="exists, and a published snapshot is not rewritten"):
        write_snapshot(target, summary, title="Again", now="2026-12-01T00:00:00+00:00")
    with pytest.raises(ValueError, match="exists"):
        check_target(target)
    assert tree(tmp_path / "results") == before

    (target / "stale.txt").write_text("left by the first version")
    write_snapshot(target, summary, title="Again", overwrite=True, now="2026-12-01T00:00:00+00:00")
    assert not (target / "stale.txt").exists()
    assert read(target / "data" / "provenance.json")["title"] == "Again"
    assert sorted(p.name for p in target.parent.iterdir()) == ["first", INDEX]  # nothing set aside
    (entry,) = read(target.parent / INDEX)["snapshots"]  # replaced, not listed twice
    assert (entry["name"], entry["title"], entry["date"]) == (
        "first",
        "Again",
        "2026-12-01T00:00:00+00:00",
    )


@pytest.mark.parametrize("name", ["Fig2", "fig 2", ".hidden", "-x", "a/b/..", "é"])
def test_snapshot_name_must_be_one_url_and_path_segment(summary, tmp_path, name):
    target = tmp_path / "results" / name
    with pytest.raises(ValueError, match="is not a snapshot name"):
        write_snapshot(target, summary, now=NOW)
    assert not (tmp_path / "results").exists() or not list((tmp_path / "results").iterdir())


def test_index_lists_the_snapshots_newest_first(summary, tmp_path):
    results = tmp_path / "results"
    write_snapshot(results / "b-second", summary, now="2026-12-02T00:00:00+00:00")
    write_snapshot(results / "a-first", summary, title="The first", now="2026-12-01T00:00:00+00:00")
    write_snapshot(results / "c-third", summary, now="2026-12-03T00:00:00+00:00")
    index = read(results / INDEX)
    assert [e["name"] for e in index["snapshots"]] == ["c-third", "b-second", "a-first"]
    assert index["snapshots"][2] == {
        "name": "a-first",
        "title": "The first",
        "date": "2026-12-01T00:00:00+00:00",
        "arms": ["hybrid", "scilab", "icl-mda", "fixed", "fixed-random"],
        "cells": 8,
        "worlds": 4,
        "seeds": [0, 1],
    }
    assert index["snapshots"][0]["title"] == "c-third"  # the name, when no title is given
    assert not list(results.glob(".*"))  # no temporary file or directory is left


def test_overwrite_that_cannot_put_the_new_snapshot_in_place_keeps_the_old_one(
    summary, tmp_path, monkeypatch
):
    results = tmp_path / "results"
    write_snapshot(results / "kept", summary, title="The first", now=NOW)
    before = tree(results)
    rename = Path.rename

    def failing(self: Path, target: Path) -> Path:
        if self.name.endswith(".tmp"):  # the snapshot as built, on its way to its place
            raise OSError("cannot rename (raised by a test)")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", failing)
    with pytest.raises(OSError, match="cannot rename"):
        write_snapshot(results / "kept", summary, title="The second", overwrite=True, now=NOW)
    assert tree(results) == before
    assert sorted(p.name for p in results.iterdir()) == [INDEX, "kept"]


def test_leftovers_of_a_killed_run_are_cleared(summary, tmp_path):
    results = tmp_path / "results"
    for leftover in (".again.tmp", ".again.old"):
        (results / leftover / "data").mkdir(parents=True)
        (results / leftover / "data" / "junk.json").write_text("{}")
    site = write_snapshot(results / "again", summary, now=NOW)
    assert not (site / "data" / "junk.json").exists()
    assert sorted(p.name for p in results.iterdir()) == ["again", INDEX]
    # Nor do they stop an overwrite, which moves the old snapshot aside
    (results / ".again.old" / "data").mkdir(parents=True)
    (results / ".again.old" / "data" / "junk.json").write_text("{}")
    write_snapshot(results / "again", summary, title="Twice", overwrite=True, now=NOW)
    assert read(site / "data" / "provenance.json")["title"] == "Twice"
    assert sorted(p.name for p in results.iterdir()) == ["again", INDEX]


def test_snapshot_dated_now_by_default(summary, tmp_path):
    site = write_snapshot(tmp_path / "results" / "dated", summary)
    date = read(site / "data" / "provenance.json")["date"]
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", date)
    assert read(site.parent / INDEX)["snapshots"][0]["date"] == date


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        '{"schema": 2, "snapshots": []}',
        '{"schema": 1}',
        '{"schema": 1, "snapshots": [{}]}',
    ],
)
def test_index_that_cannot_be_read_stops_the_snapshot_before_it_is_written(
    summary, tmp_path, content
):
    results = tmp_path / "results"
    results.mkdir()
    (results / INDEX).write_text(content)
    with pytest.raises(ValueError, match="not the index of the snapshots"):
        write_snapshot(results / "new", summary, now=NOW)
    assert [p.name for p in results.iterdir()] == [INDEX]
    assert (results / INDEX).read_text() == content


def test_failure_while_writing_leaves_no_snapshot_and_no_entry(summary, tmp_path, monkeypatch):
    results = tmp_path / "results"
    write_snapshot(results / "kept", summary, now=NOW)
    before = tree(results)
    calls = []

    def fail_on_the_third_world(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(args[0])
        if len(calls) == 3:
            raise RuntimeError("disk full (raised by a test)")
        return {"world": args[0]}

    monkeypatch.setattr(mda.site, "_world", fail_on_the_third_world)
    with pytest.raises(RuntimeError, match="disk full"):
        write_snapshot(results / "broken", summary, now=NOW)
    with pytest.raises(RuntimeError, match="disk full"):  # nor does it harm the one it replaces
        calls.clear()
        write_snapshot(results / "kept", summary, overwrite=True, now=NOW)
    assert tree(results) == before
    assert sorted(p.name for p in results.iterdir()) == [INDEX, "kept"]


# -- The command -----------------------------------------------------------------------------------


def cli_report(runs: Path, out: Path, *args: str) -> int:
    worlds = ",".join(WORLDS)
    base = ["report", "--runs", str(runs), "--out", str(out), "--worlds", worlds, "--seeds", "0,1"]
    return main([*base, "--n-boot", "50", *args])


def test_cli_report_writes_a_snapshot_with_png_and_pdf_figures(tmp_path, capsys):
    runs = make_runs(tmp_path / "runs")
    target = tmp_path / "web" / "results" / "from-cli"
    assert cli_report(runs, tmp_path / "out", "--site", str(target), "--title", "From the CLI") == 0
    out = capsys.readouterr().out
    assert f"Snapshot from-cli: {len(tree(target))} files in {target}" in out
    assert str(target.parent / INDEX) in out
    assert read(target / "data" / "provenance.json")["title"] == "From the CLI"
    # --format was left at png: the site's figures are drawn as png and pdf all the same
    figs = {p.name for p in (target / "figs").iterdir()}
    assert figs == {f"{f}.{e}" for f in ("fig2a", "fig2b", "fig6", "fig7") for e in ("png", "pdf")}
    assert (tmp_path / "out" / "fig2a.pdf").is_file() and (
        tmp_path / "out" / "summary.json"
    ).is_file()
    assert [e["name"] for e in read(target.parent / INDEX)["snapshots"]] == ["from-cli"]
    # The settings the command line gave are the snapshot's
    assert read(target / "data" / "provenance.json")["settings"]["n_boot"] == 50

    assert cli_report(runs, tmp_path / "again", "--site", str(target)) == 2
    captured = capsys.readouterr()
    assert "exists, and a published snapshot is not rewritten" in captured.err
    assert captured.out == "" and not (tmp_path / "again").exists()  # refused before the report
    assert cli_report(runs, tmp_path / "again", "--site", str(target), "--overwrite") == 0
    assert read(target / "data" / "provenance.json")["title"] == "from-cli"
    assert len(read(target.parent / INDEX)["snapshots"]) == 1


def test_cli_report_without_site_writes_no_snapshot_and_keeps_its_formats(tmp_path, capsys):
    runs = make_runs(tmp_path / "runs")
    assert cli_report(runs, tmp_path / "out") == 0
    assert "Snapshot" not in capsys.readouterr().out
    assert (
        sorted(p.suffix for p in (tmp_path / "out").iterdir() if p.stem.startswith("fig"))
        == [".png"] * 4
    )


@pytest.mark.parametrize("args", [["--title", "T"], ["--overwrite"]])
def test_cli_snapshot_options_need_site(tmp_path, capsys, args):
    runs = make_runs(tmp_path / "runs")
    assert cli_report(runs, tmp_path / "out", *args) == 2
    assert "--title and --overwrite go with --site" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_cli_refuses_a_bad_snapshot_name(tmp_path, capsys):
    runs = make_runs(tmp_path / "runs")
    assert cli_report(runs, tmp_path / "out", "--site", str(tmp_path / "results" / "Bad Name")) == 2
    assert "is not a snapshot name" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


# -- The site's files ------------------------------------------------------------------------------

CDN = "https://cdn.jsdelivr.net/npm/"


class Page(HTMLParser):
    """The references of a page: scripts, stylesheets, links and images."""

    def __init__(self) -> None:
        super().__init__()
        self.scripts: list[dict[str, str | None]] = []
        self.refs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "script":
            self.scripts.append(a)
        for key in ("src", "href"):
            value = a.get(key)
            if value is not None and not (
                tag == "script" and key == "src" and value.startswith(CDN)
            ):
                self.refs.append(value)


def pages() -> dict[str, Page]:
    out = {}
    for path in sorted(WEB.glob("*.html")):
        page = Page()
        page.feed(path.read_text(encoding="utf-8"))
        out[path.name] = page
    return out


def test_site_has_its_pages():
    assert {"index.html", "snapshot.html"} <= set(pages())


def test_every_local_reference_of_a_page_resolves():
    for name, page in pages().items():
        for ref in page.refs:
            if re.match(r"(https?:)?//|mailto:|#", ref):
                assert ref.startswith(("https://", "#")), f"{name}: {ref} is not https"
                continue
            target = (WEB / ref.split("#")[0].split("?")[0]).resolve()
            assert target.is_relative_to(WEB.resolve()), f"{name}: {ref} leaves the site"
            assert target.is_file(), f"{name}: {ref} does not exist"


def test_modules_import_only_files_of_the_site():
    js = WEB / "assets" / "js"
    modules = sorted(js.glob("*.js"))
    assert modules
    for path in modules:
        text = path.read_text(encoding="utf-8")
        for spec in re.findall(
            r"""^\s*(?:import|export)\b[^'"]*?from\s+['"]([^'"]+)['"]""", text, re.M
        ):
            assert spec.startswith("./"), f"{path.name} imports {spec}"
            assert (js / spec).is_file(), f"{path.name} imports {spec}, which does not exist"
        assert "innerHTML" not in text, (
            f"{path.name}: data goes into the page as text, never as HTML"
        )


def test_modules_add_children_through_the_dom_helpers():
    """The DOM's own `append` writes a null child as the text "null". `add` and `fill` of dom.js
    leave such a child out, so the other modules add children through them alone."""
    native = re.compile(r"\.(append|prepend|replaceChildren|replaceWith|after|before)\(")
    for path in sorted((WEB / "assets" / "js").glob("*.js")):
        if path.name == "dom.js":
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            found = native.search(line)
            assert not found, (
                f"{path.name}:{number} calls the DOM's {found.group(1)}(): use add or fill of dom.js"
            )


def test_third_party_scripts_are_pinned_and_checked():
    """Each is loaded from jsDelivr at an exact version, with its hash (subresource integrity)."""
    seen = set()
    for name, page in pages().items():
        for script in page.scripts:
            src = script.get("src")
            if src is None:
                raise AssertionError(f"{name} has an inline script")
            if not src.startswith("http"):
                assert script.get("type") == "module", f"{name}: {src} is not a module"
                continue
            match = re.fullmatch(re.escape(CDN) + r"([a-z-]+)@(\d+\.\d+\.\d+)/[\w./-]+\.js", src)
            assert match, f"{name}: {src} is not a jsDelivr file at an exact version"
            assert re.fullmatch(r"sha384-[A-Za-z0-9+/]{64}", script.get("integrity") or ""), src
            assert script.get("crossorigin") == "anonymous", src
            seen.add(match.group(1))
    assert seen == {"vega", "vega-lite", "vega-embed"}


def test_published_index_lists_snapshots_that_have_their_data():
    index = read(WEB / "results" / INDEX)
    assert index["schema"] == SCHEMA
    names = [e["name"] for e in index["snapshots"]]
    assert len(names) == len(set(names))
    assert names == [
        e["name"] for e in sorted(index["snapshots"], key=lambda e: e["date"], reverse=True)
    ]
    on_disk = {p.name for p in (WEB / "results").iterdir() if p.is_dir()}
    assert on_disk == set(names)
    for entry in index["snapshots"]:
        site = WEB / "results" / entry["name"]
        provenance = read(site / "data" / "provenance.json")
        assert (provenance["name"], provenance["date"]) == (entry["name"], entry["date"])
        aggregates = read(site / "data" / "aggregates.json")
        for file in ("passes.json", "paper.json"):
            assert read(site / "data" / file)["schema"] == SCHEMA
        for row in table(provenance["grid"]["worlds"]):
            assert read(site / "data" / "worlds" / f"{row['world']}.json")["world"] == row["world"]
        for row in table(aggregates["figures"]):
            assert (site / "figs" / row["file"]).is_file()


# -- The LLM figure --------------------------------------------------------------------------------


def test_a_snapshot_holds_the_llm_figure_of_a_report_that_has_one(tmp_path):
    runs = make_runs(tmp_path / "runs")
    other = tmp_path / "elsewhere" / "other-llm"  # an arm given by path, with no manifest
    shutil.copytree(runs / "fixed-random", other)
    summary = make_report(
        runs, tmp_path / "reports", formats=("png", "pdf"), llms=["hybrid", str(other), "fixed"]
    )
    site = write_snapshot(tmp_path / "web" / "results" / "llms", summary, now=NOW)
    aggregates = read(site / "data" / "aggregates.json")
    s = json.loads((tmp_path / "reports" / "summary.json").read_text())["llms"]
    names = (("hybrid", "hybrid"), (str(other), "other-llm"), ("fixed", "fixed"))
    want = {
        ("llms", panel, name, name, *r)
        for spec, name in names
        for panel in ("nmsle", "pass")
        for r in estimate_rows(s[f"{panel}_{spec}"])
    }
    got = {tuple(r.values()) for r in table(aggregates["curves"]) if r["figure"] == "llms"}
    assert got == want and want
    assert aggregates["cohorts"]["llms"] == {"cells": s["cells"], "worlds": s["worlds"]}
    series = {r["series"]: r for r in table(aggregates["series"]) if r["figure"] == "llms"}
    assert list(series) == ["hybrid", "other-llm", "fixed"]
    assert [r["label"] for r in series.values()] == [s["labels"][spec] for spec, _ in names]
    assert series["other-llm"]["label"] == "other-llm"
    assert (series["hybrid"]["hue"], series["fixed"]["hue"]) == ("blue", "grey")
    assert str(tmp_path) not in (site / "data" / "aggregates.json").read_text()
    figures = {r["file"] for r in table(aggregates["figures"]) if r["figure"] == "llms"}
    assert figures == {"llms.png", "llms.pdf"}
    assert (site / "figs" / "llms.png").is_file()


def test_a_snapshot_without_the_llm_figure_has_none_of_it(published):
    aggregates = published.data("aggregates")
    assert "llms" not in aggregates["cohorts"]
    assert not [r for r in table(aggregates["curves"]) if r["figure"] == "llms"]
    assert not [r for r in table(aggregates["series"]) if r["figure"] == "llms"]


def test_published_notes_are_about_listed_snapshots_and_hold_text_alone():
    """`results/notes.json` is written by hand: sections of prose that `snapshot.html` adds to
    a snapshot's page (`sections.js`, `notes`)."""
    notes = read(WEB / "results" / "notes.json")
    assert notes["schema"] == SCHEMA
    listed = {e["name"] for e in read(WEB / "results" / INDEX)["snapshots"]}
    assert set(notes["notes"]) <= listed
    for sections in notes["notes"].values():
        ids = [s["id"] for s in sections]
        assert len(ids) == len(set(ids))
        for s in sections:
            assert re.fullmatch(r"[a-z0-9][a-z0-9-]*", s["id"]) and s["title"].strip()
            assert set(s) <= {"id", "title", "paragraphs", "table", "points"}
            texts = [*s.get("paragraphs", []), *s.get("points", [])]
            if "table" in s:
                rows = table(s["table"])
                texts += [v for row in rows for v in row.values()]
            assert texts and all(isinstance(t, str) for t in texts)
