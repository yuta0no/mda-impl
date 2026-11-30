import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from mda.analysis import (
    BOOT_SEED,
    COMPOUND,
    FIG2A_ARMS,
    FIG2A_LABELS,
    LEVEL,
    N_BOOT,
    PAPER_PASS_RATE,
    PAPER_RATIO_HYBRID_SCILAB,
    STYLES,
    ArmLogs,
    ConstantFit,
    Estimate,
    aggregate_nmsle,
    aggregate_pass,
    cohort,
    constant_fits,
    evaluated_budgets,
    grid_cells,
    load_arm,
    nmsle_values,
    paired_ratio,
    pass_difference,
    pass_values,
    plot_fig2a,
    plot_fig6,
    plot_fig7,
    plot_storyboard,
    report,
    resolve_arm,
    storyboard,
    summarise_constants,
    world_resamples,
)
from mda.cli import main
from mda.config import DEFAULTS
from mda.grid import cell_path, select_worlds
from mda.llm import FakeLLM, Request
from mda.propose import LLMProposer
from mda.run import Evaluation, ModelRecord, RunLog, StepRecord, run_cell

C0, C1, C10 = "c0_michaelis_menten", "c1_competitive_inhibition", "c10_mm_competitive_arrhenius"
C11 = select_worlds("c12")[0]  # a third world


# -- Toy logs --------------------------------------------------------------------------------------


def model(name: str, expr: str, weight: float, origin: str = "seed", added_at: int = 3):
    return ModelRecord(name, expr, [], [], 1.0, 0.0, weight, 0.0, origin, added_at)


def step(
    budget: int,
    nmsle: float,
    passed: bool = False,
    pool: list[ModelRecord] | None = None,
    n_added: int = 0,
) -> StepRecord:
    return StepRecord(
        budget=budget,
        x=None if budget == 3 else [0.0] * 7,
        y=None if budget == 3 else 1.0,
        design=None if budget == 3 else "cma",
        e_star=None if budget == 3 else 0.1,
        n_added=n_added,
        n_e=0,
        cap=24,
        map=None,
        pool=[] if pool is None else pool,
        llm_calls=[],
        eval=Evaluation(rmsle=0.1, nmsle=nmsle, passed=passed),
    )


def run_log(world: str, seed: int, nmsle: dict[int, float], passed=()) -> RunLog:
    steps = [step(b, v, b in passed) for b, v in nmsle.items()]
    return RunLog(world, seed, "NullProposer", DEFAULTS.to_dict(), [], [], steps)


def write_run_log(out: Path, log: RunLog) -> None:
    path = cell_path(out, log.world, log.seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(log.to_json())


def write_icl_log(out: Path, world: str, seed: int, nmsle: dict[int, float | str | None]) -> None:
    """A log as feat/icl writes it: no RunLog schema, no passes and no pool (the contract)."""
    path = cell_path(out, world, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    steps = [{"budget": b, "eval": {"nmsle": v}} for b, v in nmsle.items()]
    path.write_text(json.dumps({"schema": "icl-1", "world": world, "seed": seed, "steps": steps}))


def write_scilab_log(out: Path, world: str, seed: int, nmsle: dict, passed=()) -> None:
    """A log as the SciLab baseline writes it: another schema than a run log's, one step per
    budget, each with `eval.nmsle` and `eval.passed`, and no pool."""
    path = cell_path(out, world, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    steps = [
        {"budget": b, "eval": {"rmsle": 0.1, "nmsle": v, "passed": b in passed}}
        for b, v in nmsle.items()
    ]
    path.write_text(
        json.dumps({"schema": "scilab/1", "world": world, "seed": seed, "steps": steps})
    )


def arm(name: str, nmsle: dict, passed: dict | None = None) -> ArmLogs:
    return ArmLogs(name, Path(name), nmsle, passed)


# -- Loading ---------------------------------------------------------------------------------------


def test_run_logs_load_with_their_passes(tmp_path):
    write_run_log(tmp_path, run_log(C0, 0, {3: 0.5, 4: math.inf}, passed={3}))
    write_run_log(tmp_path, run_log(C1, 2, {3: 0.25, 4: 0.125}, passed={4}))
    a = load_arm(tmp_path)
    assert a.name == tmp_path.name
    assert a.kind == "run logs"
    assert a.cells == [(C0, 0), (C1, 2)]
    assert a.budgets == (3, 4)
    assert a.nmsle[(C0, 0)] == {3: 0.5, 4: math.inf}
    assert a.passed == {(C0, 0): {3: True, 4: False}, (C1, 2): {3: False, 4: True}}


def test_icl_shaped_logs_load_as_curves_without_passes(tmp_path):
    """The contract with feat/icl: world, seed and steps of budget and eval.nmsle, a schema that
    `RunLog.from_json` refuses, non-finite numbers as strings, a subset of the budgets."""
    write_icl_log(tmp_path, C0, 0, {5: 0.5, 10: "inf", 25: "nan"})
    write_icl_log(tmp_path, C0, 1, {5: 0.25, 10: 0.125, 25: 0.0625})
    write_icl_log(tmp_path, C1, 0, {5: None})  # no forecast: not finite
    with pytest.raises(ValueError, match="schema"):
        RunLog.from_json(cell_path(tmp_path, C0, 0).read_text())
    a = load_arm(tmp_path, name="icl-mda")
    assert a.name == "icl-mda"
    assert a.passed is None
    assert a.kind == "nMSLE curves"
    assert a.budgets == (5, 10, 25)
    assert a.nmsle[(C0, 0)][5] == 0.5
    assert a.nmsle[(C0, 0)][10] == math.inf
    assert math.isnan(a.nmsle[(C0, 0)][25])
    assert math.isnan(a.nmsle[(C1, 0)][5])
    with pytest.raises(ValueError, match="record no passes"):
        pass_values(a, [(C0, 0)], [5])
    # The nMSLE of its finite cells aggregates as any other arm's
    cells = cohort([a], grid_cells([C0], [0, 1]), [5, 10, 25])
    assert cells == [(C0, 1)]
    est = aggregate_nmsle(nmsle_values(a, cells, [5, 10, 25]), [C0], [5, 10, 25], n_boot=10)
    np.testing.assert_allclose(est.value, [0.25, 0.125, 0.0625])


def test_loading_ignores_transcripts_and_temporary_files(tmp_path):
    write_run_log(tmp_path, run_log(C0, 0, {3: 0.5}))
    (tmp_path / C0 / "s0.transcript.jsonl").write_text("{}\n")
    (tmp_path / C0 / ".s1.json.abc.tmp").write_text("partial")
    (tmp_path / "manifest.json").write_text("{}")
    assert load_arm(tmp_path).cells == [(C0, 0)]


@pytest.mark.parametrize(
    "content, message",
    [
        ("{", "not a run log"),
        (json.dumps({"world": C1, "seed": 0, "steps": []}), "holds the cell"),
        (json.dumps({"world": C0, "seed": 0}), "not a run log"),
        (
            json.dumps(
                {
                    "world": C0,
                    "seed": 0,
                    "steps": [
                        {"budget": 4, "eval": {"nmsle": 1}},
                        {"budget": 3, "eval": {"nmsle": 1}},
                    ],
                }
            ),
            "ascending",
        ),
        (
            json.dumps(
                {
                    "world": C0,
                    "seed": 0,
                    "steps": [
                        {"budget": 3, "eval": {"nmsle": 1}},
                        {"budget": 3, "eval": {"nmsle": 2}},
                    ],
                }
            ),
            "ascending",
        ),
        (
            json.dumps({"world": C0, "seed": 0, "steps": [{"budget": 3, "eval": {}}]}),
            "not a run log",
        ),
    ],
)
def test_unreadable_log_is_refused_with_its_path(tmp_path, content, message):
    path = cell_path(tmp_path, C0, 0)
    path.parent.mkdir(parents=True)
    path.write_text(content)
    with pytest.raises(ValueError, match=message) as info:
        load_arm(tmp_path)
    assert str(path) in str(info.value)


def test_scilab_shaped_logs_load_with_their_passes_and_are_not_run_logs(tmp_path):
    """The contract with feat/scilab: as ICL's, and `eval.passed` at every step."""
    write_scilab_log(tmp_path, C0, 0, {5: 0.5, 10: "inf"}, passed={5})
    write_scilab_log(tmp_path, C1, 1, {5: 0.25, 10: 0.125}, passed={5, 10})
    with pytest.raises(ValueError, match="schema"):
        RunLog.from_json(cell_path(tmp_path, C0, 0).read_text())
    a = load_arm(tmp_path, name="scilab")
    assert (a.kind, a.run_logs, a.budgets) == ("scored laws", False, (5, 10))
    assert a.nmsle[(C0, 0)] == {5: 0.5, 10: math.inf}
    assert a.passed == {(C0, 0): {5: True, 10: False}, (C1, 1): {5: True, 10: True}}
    np.testing.assert_array_equal(
        pass_values(a, [(C0, 0), (C1, 1), (C1, 0)], [5, 10]),
        [[True, False], [True, True], [False, False]],  # a missing log is a failure
    )
    # A step without a pass leaves the arm with curves alone
    d = json.loads(cell_path(tmp_path, C0, 0).read_text())
    del d["steps"][1]["eval"]["passed"]
    cell_path(tmp_path, C0, 0).write_text(json.dumps(d))
    assert load_arm(tmp_path).passed is None and load_arm(tmp_path).kind == "nMSLE curves"


def test_out_dir_mixing_logs_of_two_baselines_is_refused(tmp_path):
    write_scilab_log(tmp_path, C0, 0, {5: 0.5})
    write_icl_log(tmp_path, C0, 1, {5: 0.5})
    with pytest.raises(ValueError, match="mixes logs of several schemas"):
        load_arm(tmp_path)


def test_run_log_of_the_current_schema_that_does_not_parse_is_refused(tmp_path):
    write_run_log(tmp_path, run_log(C0, 0, {3: 0.5}))
    d = json.loads(cell_path(tmp_path, C0, 0).read_text())
    del d["steps"][0]["pool"]
    cell_path(tmp_path, C0, 0).write_text(json.dumps(d))
    with pytest.raises(ValueError, match="not a run log"):
        load_arm(tmp_path)


def test_out_dir_mixing_run_logs_and_other_logs_is_refused(tmp_path):
    write_run_log(tmp_path, run_log(C0, 0, {3: 0.5}))
    write_icl_log(tmp_path, C0, 1, {3: 0.5})
    with pytest.raises(ValueError, match="mixes"):
        load_arm(tmp_path)


def test_out_dir_without_logs_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="no run logs"):
        load_arm(tmp_path / "nothing")
    with pytest.raises(FileNotFoundError):
        load_arm(tmp_path)


# -- Infinite errors and the cohort (spec §7) ------------------------------------------------------


def test_missing_cells_and_budgets_are_nan_in_scores_and_failures_in_passes():
    a = arm("a", {(C0, 0): {3: 0.5, 4: 0.25}}, {(C0, 0): {3: True, 4: True}})
    cells = [(C0, 0), (C0, 1)]
    np.testing.assert_array_equal(
        nmsle_values(a, cells, [3, 4, 5]), [[0.5, 0.25, np.nan], [np.nan] * 3]
    )
    np.testing.assert_array_equal(
        pass_values(a, cells, [3, 4, 5]), [[True, True, False], [False, False, False]]
    )


def test_cohort_keeps_the_cells_finite_in_every_arm_at_every_budget():
    nan, inf = math.nan, math.inf
    a = arm(
        "a",
        {
            (C0, 0): {3: 1.0, 4: 1.0},
            (C0, 1): {3: inf, 4: 1.0},  # infinite at one budget
            (C1, 0): {3: 1.0, 4: 1.0},
            (C1, 1): {3: 1.0, 4: 1.0},
            (C11, 0): {3: 1.0},  # its log lacks a budget the arm was evaluated at
        },
    )
    b = arm(
        "b",
        {
            (C0, 0): {3: 1.0, 4: 1.0},
            (C0, 1): {3: 1.0, 4: 1.0},
            (C1, 0): {3: 1.0, 4: nan},  # NaN is not finite either
            (C11, 0): {3: 1.0, 4: 1.0},
            # (C1, 1) has no log in b
        },
    )
    cells = grid_cells([C0, C1, C11], [0, 1])
    assert cohort([a, b], cells, [3, 4]) == [(C0, 0)]
    assert cohort([a], cells, [3, 4]) == [(C0, 0), (C1, 0), (C1, 1)]
    assert cohort([a, b], cells, [3]) == [(C0, 0), (C1, 0), (C11, 0)]


def test_arm_evaluated_at_some_budgets_constrains_only_those():
    mda = arm("mda", {(C0, s): {b: 1.0 for b in range(3, 26)} for s in range(3)})
    icl = arm("icl", {(C0, 0): {5: 1.0, 10: 2.0}, (C0, 1): {5: 1.0, 10: math.inf}})
    shown = [5, 10, 15]
    assert evaluated_budgets(icl, shown) == (5, 10)
    assert cohort([mda, icl], grid_cells([C0], range(3)), shown) == [(C0, 0)]
    other = arm("other", {(C0, 0): {7: 1.0}})  # evaluated at none of the budgets shown
    assert cohort([mda, other], grid_cells([C0], range(3)), shown) == grid_cells([C0], range(3))


@pytest.mark.parametrize("bad", [math.inf, math.nan, 0.0, -1.0])
def test_aggregates_refuse_non_finite_or_non_positive_errors(bad):
    values = np.array([[0.5], [bad]])
    with pytest.raises(ValueError, match="cohort"):
        aggregate_nmsle(values, [C0, C1], [3], n_boot=10)
    with pytest.raises(ValueError, match="cohort"):
        paired_ratio(np.array([[0.5], [0.5]]), values, [C0, C1], [3], n_boot=10)


def test_infinite_error_is_a_failure_in_the_pass_rate_and_out_of_the_cohort(tmp_path):
    """A cell whose predictor cannot be evaluated (nMSLE inf, not passed) counts against the pass
    rate over all cells, and leaves the nMSLE cohort."""
    write_run_log(tmp_path, run_log(C0, 0, {15: 0.01}, passed={15}))
    write_run_log(tmp_path, run_log(C0, 1, {15: math.inf}))
    write_run_log(tmp_path, run_log(C1, 0, {15: 0.04}, passed={15}))
    a = load_arm(tmp_path)
    cells = grid_cells([C0, C1], [0, 1])  # (C1, 1) has no log: also a failure
    est = aggregate_pass(pass_values(a, cells, [15]), [w for w, _ in cells], [15], n_boot=10)
    assert est.at(15)[0] == pytest.approx(0.5)
    assert est.n_cells == 4
    assert cohort([a], cells, [15]) == [(C0, 0), (C1, 0)]


# -- Aggregation against hand computation ----------------------------------------------------------


def toy() -> tuple[np.ndarray, list[str]]:
    """Two budgets; world C0 has two seeds and C1 and C11 one each."""
    values = np.array([[0.1, 0.02], [0.3, 0.06], [0.05, 0.01], [0.8, 0.4]])
    return values, [C0, C0, C1, C11]


def test_nmsle_is_the_seed_mean_within_world_then_the_geometric_mean_over_worlds():
    values, worlds = toy()
    est = aggregate_nmsle(values, worlds, [3, 4], n_boot=50)
    # World means: C0 (0.2, 0.04), C1 (0.05, 0.01), C11 (0.8, 0.4)
    expected = [(0.2 * 0.05 * 0.8) ** (1 / 3), (0.04 * 0.01 * 0.4) ** (1 / 3)]
    np.testing.assert_allclose(est.value, expected)
    assert (est.n_cells, est.n_worlds, est.budgets) == (4, 3, (3, 4))


def test_fig7_aggregation_is_the_geometric_mean_over_cells():
    values, worlds = toy()
    est = aggregate_nmsle(values, worlds, [3, 4], how="cell", n_boot=50)
    expected = [(0.1 * 0.3 * 0.05 * 0.8) ** (1 / 4), (0.02 * 0.06 * 0.01 * 0.4) ** (1 / 4)]
    np.testing.assert_allclose(est.value, expected)


def test_pass_rate_is_the_world_mean_of_the_seed_means():
    passed = np.array([[True], [False], [True], [True], [False], [False]])
    worlds = [C0, C0, C0, C1, C1, C1]  # 2/3 and 1/3
    assert aggregate_pass(passed, worlds, [15], n_boot=10).at(15)[0] == pytest.approx(0.5)
    # Unequal seeds: the world means are averaged, not the cells
    est = aggregate_pass(np.array([[True], [True], [False]]), [C0, C0, C1], [15], n_boot=10)
    assert est.at(15)[0] == pytest.approx(0.5)


def test_pass_difference_is_the_world_mean_of_paired_differences():
    a = np.array([[True], [True], [True], [False]])
    b = np.array([[False], [True], [False], [False]])
    est = pass_difference(a, b, [C0, C0, C1, C1], [15], n_boot=10)
    # C0: 1 - 0.5; C1: 0.5 - 0
    assert est.at(15)[0] == pytest.approx(0.5)
    # Unequal seeds: C0 (3 seeds) 2/3 - 0, C1 (1 seed) 0 - 1; the cells would give 1/4
    a = np.array([[True], [True], [False], [False]])
    b = np.array([[False], [False], [False], [True]])
    est = pass_difference(a, b, [C0, C0, C0, C1], [15], n_boot=10)
    assert est.at(15)[0] == pytest.approx((2 / 3 - 1) / 2)


def test_paired_ratio_d19_averages_the_seeds_log_ratios_within_world_then_over_worlds():
    a = np.array([[0.1], [0.4], [0.02]])
    b = np.array([[0.2], [0.1], [0.08]])
    worlds = [C0, C0, C1]
    est = paired_ratio(a, b, worlds, [15], n_boot=10)
    c0 = (math.log(0.5) + math.log(4.0)) / 2
    c1 = math.log(0.25)
    assert est.at(15)[0] == pytest.approx(math.exp((c0 + c1) / 2))


def test_paired_ratio_alternative_is_the_ratio_of_the_aggregated_curves():
    a = np.array([[0.1], [0.4], [0.02]])
    b = np.array([[0.2], [0.1], [0.08]])
    worlds = [C0, C0, C1]
    est = paired_ratio(a, b, worlds, [15], method="curve-ratio", n_boot=10)
    curve_a = aggregate_nmsle(a, worlds, [15], n_boot=10).value[0]
    curve_b = aggregate_nmsle(b, worlds, [15], n_boot=10).value[0]
    assert curve_a == pytest.approx(math.sqrt(0.25 * 0.02))
    assert est.at(15)[0] == pytest.approx(curve_a / curve_b)
    d19 = paired_ratio(a, b, worlds, [15], n_boot=10).at(15)[0]
    assert d19 != pytest.approx(curve_a / curve_b)  # the two estimators differ here


def test_unknown_options_are_rejected():
    values, worlds = toy()
    # The tests' runtime type checks refuse these first; a caller without them gets ValueError
    unchecked_aggregate = getattr(aggregate_nmsle, "__wrapped__", aggregate_nmsle)
    unchecked_ratio = getattr(paired_ratio, "__wrapped__", paired_ratio)
    with pytest.raises(ValueError, match="aggregation"):
        unchecked_aggregate(values, worlds, [3, 4], how=cast(Any, "median"))
    with pytest.raises(ValueError, match="ratio method"):
        unchecked_ratio(values, values, worlds, [3, 4], method=cast(Any, "mean"))
    with pytest.raises(ValueError, match="level"):
        aggregate_nmsle(values, worlds, [3, 4], level=1.5)
    with pytest.raises(ValueError, match="no cells"):
        aggregate_nmsle(np.zeros((0, 1)), [], [3])


# -- The world bootstrap ---------------------------------------------------------------------------


def test_world_resamples_draw_every_world_with_replacement():
    counts = world_resamples(7, 1000, seed=3)
    assert counts.shape == (1000, 7)
    assert (counts.sum(axis=1) == 7).all()
    assert (counts == 0).any() and (counts > 1).any()  # with replacement
    # Every world is drawn equally often on average
    np.testing.assert_allclose(counts.mean(axis=0), 1, atol=0.1)


def many_worlds(n_budgets: int = 2) -> tuple[np.ndarray, list[str]]:
    """Twelve worlds with one to three seeds each, and log-normal errors."""
    rng = np.random.default_rng(0)
    worlds = [w for w in select_worlds("all")[:12] for _ in range(int(rng.integers(1, 4)))]
    return np.exp(rng.normal(-3, 2, size=(len(worlds), n_budgets))), worlds


def test_bootstrap_is_reproducible_for_a_seed_and_changes_with_it():
    values, worlds = many_worlds()
    first = aggregate_nmsle(values, worlds, [3, 4], seed=11)
    again = aggregate_nmsle(values, worlds, [3, 4], seed=11)
    other = aggregate_nmsle(values, worlds, [3, 4], seed=12)
    np.testing.assert_array_equal(first.lo, again.lo)
    np.testing.assert_array_equal(first.hi, again.hi)
    assert not np.array_equal(first.lo, other.lo) or not np.array_equal(first.hi, other.hi)
    np.testing.assert_array_equal(first.value, other.value)  # the estimate has no randomness


def test_default_bootstrap_has_5000_replicates_and_a_95_percent_interval(monkeypatch):
    import mda.analysis as analysis

    seen = {}
    real = analysis.world_resamples

    def spy(n_worlds, n_boot, seed):
        seen.update(n_worlds=n_worlds, n_boot=n_boot, seed=seed)
        return real(n_worlds, n_boot, seed)

    monkeypatch.setattr(analysis, "world_resamples", spy)
    values, worlds = toy()
    aggregate_nmsle(values, worlds, [3, 4])
    assert seen == {"n_worlds": 3, "n_boot": N_BOOT, "seed": 0}
    assert N_BOOT == 5000


def brute_force(values, worlds, *, n_boot, seed, level):
    """The world bootstrap written out: draw worlds, gather their cells, recompute the statistic."""
    names = sorted(set(worlds))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(names), size=(n_boot, len(names)))
    reps = []
    for row in draws:
        means = [
            values[[i for i, w in enumerate(worlds) if w == names[k]]].mean(axis=0) for k in row
        ]
        reps.append(np.exp(np.mean(np.log(means), axis=0)))
    return np.quantile(np.array(reps), [(1 - level) / 2, (1 + level) / 2], axis=0)


def test_bootstrap_interval_equals_resampling_worlds_and_recomputing():
    values, worlds = many_worlds(3)
    est = aggregate_nmsle(values, worlds, [5, 10, 15], n_boot=300, seed=5, level=0.9)
    lo, hi = brute_force(values, worlds, n_boot=300, seed=5, level=0.9)
    np.testing.assert_allclose(est.lo, lo)
    np.testing.assert_allclose(est.hi, hi)
    assert (est.lo <= est.value).all() and (est.value <= est.hi).all()


def test_bootstrap_does_not_depend_on_the_order_of_the_cells():
    values, worlds = many_worlds()
    order = np.random.default_rng(1).permutation(len(worlds))
    a = aggregate_nmsle(values, worlds, [3, 4], n_boot=500)
    b = aggregate_nmsle(values[order], [worlds[i] for i in order], [3, 4], n_boot=500)
    np.testing.assert_allclose(b.value, a.value)
    np.testing.assert_allclose(b.lo, a.lo)
    np.testing.assert_allclose(b.hi, a.hi)


def test_cell_bootstrap_draws_worlds_and_pools_their_cells():
    """Fig. 7: a world drawn twice brings its cells twice, and the geometric mean is over the
    cells drawn, so a world with more seeds weighs more."""
    values, worlds = many_worlds(2)
    est = aggregate_nmsle(values, worlds, [3, 4], how="cell", n_boot=300, seed=2)
    names = sorted(set(worlds))
    draws = np.random.default_rng(2).integers(0, len(names), size=(300, len(names)))
    reps = []
    for row in draws:
        cells = [i for k in row for i, w in enumerate(worlds) if w == names[k]]
        reps.append(np.exp(np.log(values[cells]).mean(axis=0)))
    lo, hi = np.quantile(np.array(reps), [0.025, 0.975], axis=0)
    np.testing.assert_allclose(est.lo, lo)
    np.testing.assert_allclose(est.hi, hi)


def resampled(worlds, statistic, *, n_boot, seed, level):
    """The world bootstrap written out for any statistic: draw worlds, then recompute the statistic
    from the rows of each world drawn, a world drawn twice bringing its rows twice."""
    names = sorted(set(worlds))
    rows = {w: [i for i, v in enumerate(worlds) if v == w] for w in names}
    draws = np.random.default_rng(seed).integers(0, len(names), size=(n_boot, len(names)))
    reps = [statistic([rows[names[k]] for k in row]) for row in draws]
    return np.quantile(np.array(reps), [(1 - level) / 2, (1 + level) / 2], axis=0)


def test_pass_and_ratio_intervals_equal_resampling_worlds_and_recomputing():
    """As for the nMSLE above, for the pass rate, the pass difference and both paired ratios, at
    settings that are not the defaults: an estimator that ignored its replicates, its level or
    its seed would not match."""
    a, worlds = many_worlds(4)
    rng = np.random.default_rng(3)
    b = a * np.exp(rng.normal(0, 1, size=a.shape))
    pa, pb = rng.random(a.shape) < 0.6, rng.random(a.shape) < 0.3
    budgets = [3, 4, 5, 6]

    def mean(x, groups):  # over the worlds drawn, of each world's mean over its seeds
        return np.mean([x[g].mean(axis=0) for g in groups], axis=0)

    cases = {
        "pass rate": (
            lambda **kw: aggregate_pass(pa, worlds, budgets, **kw),
            lambda groups: mean(pa, groups),
        ),
        "pass difference": (
            lambda **kw: pass_difference(pa, pb, worlds, budgets, **kw),
            lambda groups: mean(pa, groups) - mean(pb, groups),
        ),
        "log-ratio": (
            lambda **kw: paired_ratio(a, b, worlds, budgets, **kw),
            lambda groups: np.exp(mean(np.log(a / b), groups)),
        ),
        "curve-ratio": (
            lambda **kw: paired_ratio(a, b, worlds, budgets, method="curve-ratio", **kw),
            lambda groups: np.exp(
                np.mean([np.log(a[g].mean(axis=0) / b[g].mean(axis=0)) for g in groups], axis=0)
            ),
        ),
    }
    settings = {"n_boot": 300, "seed": 5, "level": 0.9}
    for name, (estimator, statistic) in cases.items():
        est = estimator(**settings)
        lo, hi = resampled(worlds, statistic, **settings)
        np.testing.assert_allclose(est.lo, lo, err_msg=name)
        np.testing.assert_allclose(est.hi, hi, err_msg=name)
        # Each setting changes the interval, so the match above depends on all three
        for default in ({"n_boot": N_BOOT}, {"seed": BOOT_SEED}, {"level": LEVEL}):
            other = estimator(**{**settings, **default})
            assert not (np.allclose(other.lo, lo) and np.allclose(other.hi, hi)), (name, default)


def test_one_world_gives_a_degenerate_interval():
    est = aggregate_nmsle(np.array([[0.1], [0.3]]), [C0, C0], [3], n_boot=100)
    assert est.at(3) == pytest.approx((0.2, 0.2, 0.2))


def test_arms_on_one_cohort_share_the_world_draws():
    """Two arms that differ by a constant factor in every cell have bands that differ by it too:
    their replicates draw the same worlds."""
    values, worlds = toy()
    a = aggregate_nmsle(values, worlds, [3, 4], n_boot=500)
    b = aggregate_nmsle(3 * values, worlds, [3, 4], n_boot=500)
    np.testing.assert_allclose(b.lo, 3 * a.lo)
    np.testing.assert_allclose(b.hi, 3 * a.hi)


# -- The storyboard (Fig. 2b) ----------------------------------------------------------------------


def storyboard_log() -> RunLog:
    """Seven laws over four budgets, an expansion at B=5 keeping 1 of its 2 new laws, and one at
    B=6 keeping none."""
    s = [
        step(
            3,
            1.0,
            pool=[model("a", "x*C_A", 0.5), model("b", "y*C_A", 0.3), model("c", "z*C_A", 0.2)],
            n_added=4,  # the initialisation: not an expansion
        ),
        step(
            4,
            0.5,
            pool=[model("a", "x * C_A", 0.6), model("b", "y*C_A", 0.1), model("d", "w*C_A", 0.3)],
        ),
        step(
            5,
            0.1,
            pool=[
                model("e", "v*C_A", 0.7, "expand", 5),
                model("a", "x*C_A", 0.1),
                model("f", "u*C_A", 0.1),
                model("g", "t*C_A", 0.1, "init", 3),
            ],
            n_added=2,
        ),
        step(
            6,
            0.01,
            pool=[model("e", "v*C_A", 0.7, "expand", 5), model("a", "(x*C_A)", 0.3)],
            n_added=6,
        ),
    ]
    return RunLog(C10, 0, "LLMProposer", DEFAULTS.to_dict(), [], [], s)


def test_storyboard_tracks_the_laws_with_the_largest_peak_weight():
    board = storyboard(storyboard_log(), range(3, 7))
    assert board.budgets == (3, 4, 5, 6)
    # Peak weights: e 0.7, a 0.6, b 0.3 = d 0.3 (b has more in total), c 0.2; then f, g
    assert board.laws == ("e", "a", "b", "d", "c")
    np.testing.assert_allclose(
        board.weights,
        [
            [0, 0, 0.7, 0.7],
            [0.5, 0.6, 0.1, 0.3],  # one law whatever its formatting (D13)
            [0.3, 0.1, 0, 0],
            [0, 0.3, 0, 0],
            [0.2, 0, 0, 0],
            [0, 0, 0.2, 0],  # all other laws: f and g
        ],
    )
    np.testing.assert_allclose(board.weights.sum(axis=0), 1)
    assert board.expansions == {5: 1, 6: 0}
    assert board.pool_size == (3, 3, 4, 2)
    assert board.nmsle == (1.0, 0.5, 0.1, 0.01)


def test_storyboard_breaks_peak_ties_by_total_weight_before_first_appearance():
    s = [
        step(3, 1.0, pool=[model("early", "x*C_A", 0.5), model("rest", "z*C_A", 0.5)]),
        step(4, 1.0, pool=[model("late", "y*C_A", 0.5), model("rest", "z*C_A", 0.5)]),
        step(5, 1.0, pool=[model("late", "y*C_A", 0.4), model("rest", "z*C_A", 0.6)]),
    ]
    board = storyboard(RunLog(C10, 0, "p", {}, [], [], s), [3, 4, 5], n_top=2)
    # "rest" peaks highest; "early" and "late" tie at 0.5, and "late" has more in total
    assert board.laws == ("rest", "late")


def test_storyboard_keeps_the_budgets_asked_for_and_fewer_laws():
    board = storyboard(storyboard_log(), [4, 5], n_top=2)
    assert board.budgets == (4, 5)
    assert board.laws == ("e", "a")
    np.testing.assert_allclose(board.weights[-1], [0.4, 0.2])
    assert board.expansions == {5: 1}
    with pytest.raises(ValueError, match="none of the budgets"):
        storyboard(storyboard_log(), [20])


def test_storyboard_tells_apart_laws_that_share_a_name():
    s = [step(3, 1.0, pool=[model("mm", "x*C_A", 0.6), model("mm", "y*C_A", 0.4)])]
    board = storyboard(RunLog(C10, 0, "p", {}, [], [], s), [3])
    assert board.laws == ("mm (1)", "mm (2)")


def fake_reply(request: Request) -> str:
    """Laws that are new at every call, so that each expansion adds some."""
    n = int(request.user.split("Propose ")[1].split(" ")[0])
    b = request.user.count(" -> r0=")
    laws = [
        {
            "name": f"pow{b}_{i}",
            "expr": f"k{b} * Enz * C_A**{i + 1} / (K{b} + C_A**{i + 1})",
            "params": [
                {"name": f"k{b}", "low": 1e-3, "high": 1e3},
                {"name": f"K{b}", "low": 1e-3, "high": 1e3},
            ],
        }
        for i in range(n)
    ]
    return json.dumps({"hypotheses": laws})


@pytest.fixture(scope="module")
def expanding_log() -> RunLog:
    """A hybrid cell on a fake LLM: the fractal world, which no law fits, expands every update."""
    config = replace(DEFAULTS, n_active=3, n_starts=1, n_evals=9)
    proposer = LLMProposer(FakeLLM(fake_reply), call_prefix="t/c93/s0", config=config)
    return run_cell("c93_fractal_competitive", 0, config, proposer)


def test_storyboard_of_a_run_counts_the_new_models_retained(expanding_log, tmp_path):
    log = expanding_log
    board = storyboard(log, range(3, 7))
    updates = [s for s in log.steps if s.x is not None]
    assert all(s.n_added > 0 for s in updates)
    assert set(board.expansions) == {s.budget for s in updates}
    for s in updates:
        new = {m.expr for m in s.pool if m.added_at == s.budget}
        assert board.expansions[s.budget] == len(new) <= s.n_added
    assert board.pool_size == tuple(len(s.pool) for s in log.steps)
    np.testing.assert_allclose(
        board.weights.sum(axis=0), [sum(m.weight for m in s.pool) for s in log.steps]
    )
    path = plot_storyboard(board, tmp_path / "fig2b.png")
    assert path.stat().st_size > 10_000


# -- Figures and the report ------------------------------------------------------------------------


def test_each_figure_is_written(tmp_path):
    from mda.analysis import STYLES, Series

    values, worlds = toy()
    est = aggregate_nmsle(values, worlds, [3, 4], n_boot=50)
    pr = aggregate_pass(values > 0.1, worlds, [3, 4], n_boot=50)
    s = [Series("A", est, STYLES["hybrid"]), Series("B", est, STYLES["fixed"])]
    paths = [
        plot_fig2a(s, tmp_path / "a.png", n_cells=4),
        plot_fig6(s, [Series("A", pr, STYLES["hybrid"])], tmp_path / "b.pdf"),
        plot_fig7(s, s[:1], tmp_path / "c.png"),
    ]
    for path in paths:
        assert path.stat().st_size > 5_000


def test_matplotlib_is_imported_only_to_draw():
    """`import mda` imports nothing, and `mda.analysis` and the CLI import without matplotlib.
    (pycma imports pyplot when matplotlib is installed, so its absence is simulated.)"""
    code = (
        "import sys; import mda; assert 'matplotlib' not in sys.modules; "
        "sys.modules['matplotlib'] = None; import mda.analysis, mda.cli; print('ok')"
    )
    out = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "ok"


@pytest.fixture
def runs(tmp_path) -> Path:
    """A runs dir: a fixed-like arm of run logs on 2 worlds x 2 seeds, its random twin, and an
    ICL-shaped arm evaluated at two budgets."""
    runs = tmp_path / "runs"
    rng = np.random.default_rng(1)
    for name in ("fixed", "fixed-random", "hybrid"):
        for world in (C0, C10):
            for seed in (0, 1):
                nmsle = {b: float(np.exp(rng.normal(-3, 1))) for b in range(3, 26)}
                passed = {b for b in nmsle if world == C0 and (name == "hybrid" or seed == 0)}
                write_run_log(runs / name, run_log(world, seed, nmsle, passed))
    for world in (C0, C10):
        for seed in (0, 1):
            write_icl_log(runs / "icl-mda", world, seed, {5: 0.5, 25: "inf" if seed else 0.25})
    return runs


def test_report_writes_the_numbers_and_figures_and_names_missing_arms(runs, tmp_path):
    # The fixed arm lost one cell's log, and another cell cannot be evaluated at B = 5
    cell_path(runs / "fixed", C10, 1).unlink()
    log = RunLog.from_json(cell_path(runs / "fixed", C10, 0).read_text())
    steps = [
        replace(s, eval=replace(s.eval, nmsle=math.inf)) if s.budget == 5 else s for s in log.steps
    ]
    write_run_log(runs / "fixed", replace(log, steps=steps))
    lines: list[str] = []
    out = tmp_path / "report"
    summary = report(
        runs,
        out,
        worlds=[C0, C10],
        seeds=[0, 1],
        storyboard_cell=("fixed", C10, 0),
        n_boot=200,
        say=lines.append,
    )
    text = "\n".join(lines)
    assert "icl-llm: no logs" in text
    assert "SMC: no logs for smc or smc-random" in text
    assert summary["missing_arms"] == ["scilab", "icl-llm", "hybrid-random", "smc", "smc-random"]
    assert "not the paper's 115 cells in 54 worlds, which the SciLab arm defines" in text
    assert "ratio_hybrid_scilab" not in summary["fig2a"]
    assert summary["arms"]["icl-mda"] == {
        "path": str(runs / "icl-mda"),
        "kind": "nMSLE curves",
        "logs": 4,
    }
    assert summary["arms"]["fixed"]["logs"] == 3
    # The missing log is a failure: the rate is over all 4 cells
    assert summary["pass_rates"]["fixed"][15]["passed"] == 1
    assert summary["pass_rates"]["fixed"][15]["cells"] == 4
    assert summary["pass_rates"]["fixed"][15]["rate"][0] == pytest.approx(0.25)
    assert summary["pass_rates"]["hybrid"][25]["passed"] == 2
    assert "icl-mda: no passes in its logs" in text
    # Fig. 2a: the ICL arm's infinite errors at B=25 leave two cells of the four
    assert summary["fig2a"]["cells"] == 2
    assert summary["fig2a"]["curves"]["icl-mda"]["budgets"] == [5, 25]
    assert summary["fig2a"]["curves"]["hybrid"]["budgets"] == [5, 10, 15, 20, 25]
    # Fig. 6: hybrid minus fixed at B=15 is +1/4 over all worlds; no compound world passes
    # Fig. 6: nMSLE on the 2 cells finite in both arms, pass rates over all 4
    assert summary["fig6"]["nmsle_fixed"]["n_cells"] == 2
    assert summary["fig6"]["pass_fixed"]["n_cells"] == 4
    assert summary["fig6"]["ratio_all"]["n_cells"] == 3  # finite in both at B = 15 alone
    diff = summary["fig6"]["pass_difference_all"]
    assert diff["value"] == [pytest.approx(0.25)]
    assert summary["fig6"]["pass_difference_compound"]["value"] == [0.0]
    # Fig. 7: the hybrid arm has no random-design twin, so it is drawn in one panel only
    assert "BIC (fitted τ): no logs for hybrid-random; only one panel drawn" in text
    assert set(summary["fig7"]["backends"]) == {"BIC (fitted τ)", "BIC, fixed library"}
    assert "ratio" not in summary["fig7"]["backends"]["BIC (fitted τ)"]
    assert "ratio" in summary["fig7"]["backends"]["BIC, fixed library"]
    # Fig. 7 lines are geometric means over the cells of one cohort for every arm drawn
    arms = [load_arm(runs / n) for n in ("hybrid", "fixed", "fixed-random")]
    common = cohort(arms, grid_cells([C0, C10], [0, 1]), range(3, 16))
    assert summary["fig7"]["cells"] == len(common) == 2
    expected = aggregate_nmsle(
        nmsle_values(arms[1], common, range(3, 16)),
        [w for w, _ in common],
        range(3, 16),
        how="cell",
        n_boot=10,
    )
    np.testing.assert_allclose(
        summary["fig7"]["backends"]["BIC, fixed library"]["cma_curve"]["value"], expected.value
    )
    for name in ("fig2a.png", "fig2b.png", "fig6.png", "fig7.png", "summary.txt", "summary.json"):
        assert (out / name).stat().st_size > 0
    written = json.loads((out / "summary.json").read_text())  # strict JSON
    assert written["settings"]["n_boot"] == 200
    assert written["fig2b"]["nmsle"][2] == "inf"  # the storyboard's cell at B = 5
    assert (out / "summary.txt").read_text() == "\n".join(lines) + "\n"


def test_fig2a_has_the_scilab_curve_its_cohort_and_the_paper_s_contrast(runs, tmp_path):
    """Fig. 2a with the baseline: four curves in the paper's order, on the cells where every arm
    is finite, which the SciLab arm's failures cut as they cut the paper's cohort; its pass
    rates; and the paired hybrid/SciLab ratio at B = 20 and 25 next to the paper's."""
    assert FIG2A_ARMS == ("hybrid", "scilab", "icl-mda", "icl-llm")
    assert FIG2A_LABELS["scilab"] == "SciLab: common validation"
    assert STYLES["scilab"] not in [STYLES[a] for a in FIG2A_ARMS if a != "scilab"]
    assert PAPER_PASS_RATE[("scilab", 20)] == PAPER_PASS_RATE[("scilab", 25)] == 15.8
    rng = np.random.default_rng(2)
    cells = grid_cells([C0, C10], [0, 1])
    for world, seed in cells:
        curve: dict[int, Any] = {b: float(np.exp(rng.normal(0, 1))) for b in (5, 10, 15, 20, 25)}
        if (world, seed) == (C10, 1):
            curve[20] = "inf"  # a law that cannot be evaluated on this cell's query set
        if (world, seed) == (C0, 1):
            del curve[25]  # a run that never finished
        write_scilab_log(runs / "scilab", world, seed, curve, passed={25} if seed == 0 else ())
    lines: list[str] = []
    summary = report(
        runs,
        tmp_path / "report",
        worlds=[C0, C10],
        seeds=[0, 1],
        fig2a=["hybrid", "scilab"],
        storyboard_cell=None,
        n_boot=120,
        level=0.4,
        seed=3,
        say=lines.append,
    )
    text = "\n".join(lines)
    # A level at which, with two worlds, the interval is not the default level's
    boot: dict[str, Any] = {"n_boot": 120, "level": 0.4, "seed": 3}
    hybrid, scilab = load_arm(runs / "hybrid"), load_arm(runs / "scilab")
    # The cohort: seed 0 of both worlds. Seed 1 of c0 has no B = 25, and that of c10 is not
    # finite at B = 20
    common = cohort([hybrid, scilab], cells, (5, 10, 15, 20, 25))
    assert common == [(C0, 0), (C10, 0)]
    assert summary["fig2a"]["cells"] == 2 and summary["fig2a"]["worlds"] == 2
    assert "the paper's rule, the SciLab arm being among them" in text
    assert list(summary["fig2a"]["curves"]) == ["hybrid", "scilab"]
    expected = aggregate_nmsle(
        nmsle_values(scilab, common, (5, 10, 15, 20, 25)),
        [w for w, _ in common],
        (5, 10, 15, 20, 25),
        **boot,
    )
    assert summary["fig2a"]["curves"]["scilab"] == expected.to_dict()
    # Pass rates over all four cells, a missing budget counting as a failure
    assert summary["pass_rates"]["scilab"][25]["passed"] == 2
    assert summary["pass_rates"]["scilab"][25]["cells"] == 4
    assert summary["pass_rates"]["scilab"][15]["passed"] == 0
    assert "(paper 15.8%)" in text
    # The contrast, at each budget on the cells finite in both arms there
    for budget, n_cells in ((20, 3), (25, 3)):
        pair = cohort([hybrid, scilab], cells, [budget])
        assert len(pair) == n_cells
        ratio = paired_ratio(
            nmsle_values(hybrid, pair, [budget]),
            nmsle_values(scilab, pair, [budget]),
            [w for w, _ in pair],
            [budget],
            **boot,
        )
        assert summary["fig2a"]["ratio_hybrid_scilab"][str(budget)] == ratio.to_dict()
        wide = paired_ratio(
            nmsle_values(hybrid, pair, [budget]),
            nmsle_values(scilab, pair, [budget]),
            [w for w, _ in pair],
            [budget],
        )
        assert wide.to_dict() != ratio.to_dict()  # the report's bootstrap settings are used
        paper = PAPER_RATIO_HYBRID_SCILAB[budget]
        assert f"nMSLE ratio hybrid/scilab at B={budget} (log-ratio, {n_cells} cells" in text
        assert f"paper {paper[0]:.3g} ({paper[1]:.3g} to {paper[2]:.3g})" in text
    assert PAPER_RATIO_HYBRID_SCILAB == {
        20: (0.00624, 0.00263, 0.0158),
        25: (0.00351, 0.00152, 0.00830),
    }
    assert (tmp_path / "report" / "fig2a.png").stat().st_size > 0

    # A baseline run to B = 10 only has no contrast at 20 and 25, and the other estimator is used
    for world, seed in cells:
        write_scilab_log(runs / "short", world, seed, {5: 1.0, 10: 2.0})
    lines.clear()
    summary = report(
        runs,
        tmp_path / "short",
        worlds=[C0, C10],
        seeds=[0, 1],
        fig2a=["hybrid", "short"],
        storyboard_cell=None,
        n_boot=20,
        say=lines.append,
    )
    assert "ratio_hybrid_scilab" not in summary["fig2a"]
    assert summary["fig2a"]["curves"]["short"]["budgets"] == [5, 10]


def test_fig2a_contrast_uses_the_report_s_ratio_method(runs, tmp_path):
    cells = grid_cells([C0, C10], [0, 1])
    rng = np.random.default_rng(4)
    for world, seed in cells:
        curve = {b: float(np.exp(rng.normal(0, 1))) for b in (5, 10, 15, 20, 25)}
        write_scilab_log(runs / "scilab", world, seed, curve)
    grid: dict[str, Any] = {"worlds": [C0, C10], "seeds": [0, 1], "storyboard_cell": None}
    grid |= {"n_boot": 30, "say": lambda _: None}
    a = report(runs, tmp_path / "a", **grid)["fig2a"]["ratio_hybrid_scilab"]
    b = report(runs, tmp_path / "b", ratio="curve-ratio", **grid)["fig2a"]["ratio_hybrid_scilab"]
    hybrid, scilab = load_arm(runs / "hybrid"), load_arm(runs / "scilab")
    for method, got in (("log-ratio", a), ("curve-ratio", b)):
        want = paired_ratio(
            nmsle_values(hybrid, cells, [25]),
            nmsle_values(scilab, cells, [25]),
            [w for w, _ in cells],
            [25],
            method=cast(Any, method),
            n_boot=30,
        )
        assert got["25"] == want.to_dict()
    assert a["25"]["value"] != b["25"]["value"]


def test_report_names_the_paper_s_contrasts_at_their_own_budget_alone(runs, tmp_path):
    """The contrasts of Figs. 6 and 7 are the paper's at B = 15: beside ours at another budget
    they would read as its number for that budget."""

    def lines_of(**options: Any) -> list[str]:
        lines: list[str] = []
        report(
            runs,
            tmp_path / "out",
            worlds=[C0, C10],
            seeds=[0, 1],
            n_boot=50,
            formats=(),
            say=lines.append,
            **options,
        )
        return [line for line in lines if " at B=" in line and ("ratio" in line or "minus" in line)]

    at_15 = lines_of()
    assert at_15 and all(" at B=15" in line for line in at_15)
    assert sum("; paper" in line for line in at_15) >= 3  # Fig. 6's two kinds, Fig. 7's ratio
    at_20 = lines_of(headline_budget=20)
    assert len(at_20) == len(at_15) and all(" at B=20" in line for line in at_20)
    assert not any("paper" in line for line in at_20)


def test_report_with_no_arms_says_so_and_draws_nothing(tmp_path):
    lines: list[str] = []
    summary = report(tmp_path / "runs", tmp_path / "out", worlds=[C0], seeds=[0], say=lines.append)
    assert summary["figures"] == {}
    assert "none of the arms" in "\n".join(lines)
    assert "Fig. 6: hybrid against fixed\n  no logs for hybrid, fixed; not drawn" in "\n".join(
        lines
    )


def test_arm_is_a_name_under_the_runs_dir_or_a_path():
    assert resolve_arm("runs", "hybrid") == Path("runs/hybrid")
    assert resolve_arm("runs", "elsewhere/hybrid") == Path("elsewhere/hybrid")
    assert resolve_arm("runs", "./hybrid") == Path("hybrid")


WORLDS = [*select_worlds("canonical")[:3], *select_worlds("compound")[:5]]
SEEDS = [0, 1, 2]
RUN_ARMS = ("hybrid", "hybrid-random", "fixed", "fixed-random")
# One cell with an infinite error, at one budget, in two of the arms
INFINITE = {("hybrid", WORLDS[4], 1): 7, ("fixed-random", WORLDS[6], 0): 4}


@pytest.fixture(scope="module")
def many_runs(tmp_path_factory) -> Path:
    """A runs dir on 3 canonical and 5 compound worlds x 3 seeds, in which the errors and passes
    differ from cell to cell, so that each number of a report depends on its cells and on the
    bootstrap settings. Four arms of run logs, and an ICL-shaped one at five budgets. The fixed
    arm lacks one log and has one of a seed outside the grid; `INFINITE` and one ICL cell are not
    finite. The tests read it and do not change it."""
    runs = tmp_path_factory.mktemp("many") / "runs"
    rng = np.random.default_rng(2)
    for name in RUN_ARMS:
        for i, world in enumerate(WORLDS):
            for seed in SEEDS:
                nmsle = {b: float(np.exp(rng.normal(-3, 1))) for b in range(3, 26)}
                if (name, world, seed) in INFINITE:
                    nmsle[INFINITE[(name, world, seed)]] = math.inf
                passed = {b for b in nmsle if rng.random() < (i + 1) / 9}
                write_run_log(runs / name, run_log(world, seed, nmsle, passed))
    cell_path(runs / "fixed", WORLDS[0], 2).unlink()
    write_run_log(runs / "fixed", run_log(WORLDS[1], 7, {b: 0.1 for b in range(3, 26)}))
    for world in WORLDS:
        for seed in SEEDS:
            curve: dict[int, float | str | None] = {
                b: float(np.exp(rng.normal(-2, 1))) for b in (5, 10, 15, 20, 25)
            }
            if (world, seed) == (WORLDS[2], 0):
                curve[20] = "inf"
            write_icl_log(runs / "icl-mda", world, seed, curve)
    return runs


def same(got: dict[str, Any], want: Estimate) -> None:
    """An estimate of a report's summary is `want`: budgets, values, interval and counts."""
    assert got["budgets"] == list(want.budgets)
    np.testing.assert_allclose(got["value"], want.value)
    np.testing.assert_allclose(got["lo"], want.lo)
    np.testing.assert_allclose(got["hi"], want.hi)
    assert (got["n_cells"], got["n_worlds"]) == (want.n_cells, want.n_worlds)


def test_each_number_of_the_report_is_its_estimator_on_its_cells_with_the_reports_settings(
    many_runs, tmp_path, monkeypatch
):
    """Every estimate in the summary, recomputed here from the logs: the cells and budgets each
    one is taken on, the ratio estimator, and the replicates, level and seed of its interval."""
    import mda.analysis as analysis

    draws: list[tuple[int, int]] = []
    real = analysis.world_resamples

    def spy(n_worlds, n_boot, seed):
        draws.append((n_boot, seed))
        return real(n_worlds, n_boot, seed)

    boot: dict[str, Any] = {"n_boot": 400, "level": 0.5, "seed": 7}
    at_default_level: dict[str, Any] = {**boot, "level": LEVEL}
    control, headline, pass_budgets, fig2a_budgets = list(range(3, 13)), 10, [9, 12], [5, 10, 20]
    backends = [("fitted", "hybrid", "hybrid-random"), ("library", "fixed", "fixed-random")]
    with monkeypatch.context() as patch:
        patch.setattr(analysis, "world_resamples", spy)
        summary = report(
            many_runs,
            tmp_path / "out",
            worlds=WORLDS,
            seeds=SEEDS,
            fig2a=["hybrid", "icl-mda"],
            fig2a_budgets=fig2a_budgets,
            fig6=("hybrid", "fixed"),
            fig7=backends,
            control_budgets=control,
            storyboard_cell=None,
            pass_budgets=pass_budgets,
            headline_budget=headline,
            ratio="curve-ratio",
            formats=[],
            say=lambda line: None,
            **boot,
        )
    # Every interval drew its worlds with the report's replicates and seed
    assert set(draws) == {(400, 7)}

    def check(got: dict[str, Any], estimator, *args, **kwargs) -> None:
        """`got` is the estimator's value at the report's settings, whose interval is not the one
        at the default level: a report that dropped its level would not match."""
        same(got, estimator(*args, **kwargs, **boot))
        other = estimator(*args, **kwargs, **at_default_level)
        assert not (np.allclose(got["lo"], other.lo) and np.allclose(got["hi"], other.hi))

    def worlds_of(cells):
        return [w for w, _ in cells]

    cells = grid_cells(WORLDS, SEEDS)
    arms = {name: load_arm(many_runs / name) for name in (*RUN_ARMS, "icl-mda")}
    canonical = np.array([w in WORLDS[:3] for w, _ in cells])
    assert summary["arms"]["fixed"]["logs"] == 23  # of its 24 logs, those of the grid

    # Pass rates: over all cells, at the budgets asked for, with the counts of each kind of world
    for name in RUN_ARMS:
        passed = pass_values(arms[name], cells, pass_budgets)
        rows = summary["pass_rates"][name]
        assert list(rows) == pass_budgets
        rate = aggregate_pass(passed, worlds_of(cells), pass_budgets, **boot)
        wide = aggregate_pass(passed, worlds_of(cells), pass_budgets, **at_default_level)
        for j, b in enumerate(pass_budgets):
            assert rows[b]["passed"] == passed[:, j].sum()
            assert rows[b]["cells"] == 24
            assert rows[b]["canonical"] == [passed[canonical, j].sum(), 9]
            assert rows[b][COMPOUND] == [passed[~canonical, j].sum(), 15]
            assert rows[b]["rate"] == pytest.approx(rate.at(b))
            assert rows[b]["rate"] != pytest.approx(wide.at(b))

    # Fig. 2a: one cohort, each arm at the budgets it has
    group = [arms["hybrid"], arms["icl-mda"]]
    common = cohort(group, cells, fig2a_budgets)
    assert summary["fig2a"]["cells"] == len(common) == 23
    for arm in group:
        values = nmsle_values(arm, common, fig2a_budgets)
        check(
            summary["fig2a"]["curves"][arm.name],
            aggregate_nmsle,
            values,
            worlds_of(common),
            fig2a_budgets,
        )

    # Fig. 6: nMSLE on the cohort of the two arms, pass rates over all cells, and the contrasts
    # at the headline budget on the cells finite in both there
    a, b = arms["hybrid"], arms["fixed"]
    common = cohort([a, b], cells, control)
    fig6 = summary["fig6"]
    for arm in (a, b):
        values = nmsle_values(arm, common, control)
        check(fig6[f"nmsle_{arm.name}"], aggregate_nmsle, values, worlds_of(common), control)
        passed = pass_values(arm, cells, control)
        check(fig6[f"pass_{arm.name}"], aggregate_pass, passed, worlds_of(cells), control)
    compound = [c for c, canon in zip(cells, canonical, strict=True) if not canon]
    for subset, sub in (("all", cells), (COMPOUND, compound)):
        check(
            fig6[f"pass_difference_{subset}"],
            pass_difference,
            pass_values(a, sub, [headline]),
            pass_values(b, sub, [headline]),
            worlds_of(sub),
            [headline],
        )
        pair = cohort([a, b], sub, [headline])
        check(
            fig6[f"ratio_{subset}"],
            paired_ratio,
            nmsle_values(a, pair, [headline]),
            nmsle_values(b, pair, [headline]),
            worlds_of(pair),
            [headline],
            method="curve-ratio",
        )
    assert len(common) == 22 < len(cohort([a, b], cells, [headline]))

    # Fig. 7: one cohort for its four arms, geometric means over cells, and each backend's ratio
    # at the headline budget on the cells finite in its two arms there
    common = cohort([arms[name] for name in RUN_ARMS], cells, control)
    assert summary["fig7"]["cells"] == len(common) == 21
    for label, cma, rnd in backends:
        entry = summary["fig7"]["backends"][label]
        for key, name in (("cma_curve", cma), ("random_curve", rnd)):
            values = nmsle_values(arms[name], common, control)
            check(entry[key], aggregate_nmsle, values, worlds_of(common), control, how="cell")
        pair = cohort([arms[cma], arms[rnd]], cells, [headline])
        assert len(pair) > len(common)
        check(
            entry["ratio"],
            paired_ratio,
            nmsle_values(arms[cma], pair, [headline]),
            nmsle_values(arms[rnd], pair, [headline]),
            worlds_of(pair),
            [headline],
            method="curve-ratio",
        )


@pytest.fixture
def short_runs(tmp_path) -> Path:
    """The fixed arm stopped at B = 8; the hybrid arm and `fixed-random` ran to B = 25. The
    hybrid arm passes in both worlds, the other two in C0 only."""
    runs = tmp_path / "runs"
    rng = np.random.default_rng(4)
    for name, last in (("hybrid", 25), ("fixed", 8), ("fixed-random", 25)):
        for world in (C0, C10):
            for seed in (0, 1):
                nmsle = {b: float(np.exp(rng.normal(-3, 1))) for b in range(3, last + 1)}
                passed = set(nmsle) if name == "hybrid" or world == C0 else set()
                write_run_log(runs / name, run_log(world, seed, nmsle, passed))
    return runs


def test_arm_run_to_fewer_budgets_is_drawn_at_the_budgets_it_has(short_runs, tmp_path, capsys):
    """An arm that stopped before the last budget of Figs. 6 and 7 does not stop the report. It
    did: the cohort asks an arm only for the budgets it has (D23), and the curves and the
    contrasts then asked it for all of them."""
    out = tmp_path / "out"
    grid = ["--worlds", "c0,c10", "--seeds", "0,1", "--n-boot", "20"]
    assert main(["report", "--runs", str(short_runs), "--out", str(out), *grid]) == 0
    text = capsys.readouterr().out
    summary = json.loads((out / "summary.json").read_text())
    short, full = list(range(3, 9)), list(range(3, 16))
    fig6 = summary["fig6"]
    assert fig6["nmsle_fixed"]["budgets"] == fig6["pass_fixed"]["budgets"] == short
    assert fig6["nmsle_hybrid"]["budgets"] == fig6["pass_hybrid"]["budgets"] == full
    assert fig6["nmsle_fixed"]["n_cells"] == fig6["nmsle_hybrid"]["n_cells"] == 4
    assert "  fixed: evaluated at B = 3..8 only; drawn there" in text
    assert "hybrid: evaluated at" not in text
    # No contrast at B = 15, where the fixed arm did not run: its pass rate there is not 0
    assert "  no contrast at B=15: fixed not evaluated there" in text
    assert not [k for k in fig6 if k.startswith(("pass_difference", "ratio"))]
    library = summary["fig7"]["backends"]["BIC, fixed library"]
    assert library["cma_curve"]["budgets"] == short
    assert library["random_curve"]["budgets"] == full
    assert "ratio" not in library
    assert "  BIC, fixed library: no ratio at B=15: fixed not evaluated there" in text
    assert (out / "fig6.png").stat().st_size > 0
    assert (out / "fig7.png").stat().st_size > 0

    # At a budget that both arms have, the contrasts are there
    at8 = report(
        short_runs,
        tmp_path / "at8",
        worlds=[C0, C10],
        seeds=[0, 1],
        storyboard_cell=None,
        headline_budget=8,
        n_boot=20,
        formats=[],
        say=lambda line: None,
    )
    assert at8["fig6"]["pass_difference_all"]["value"] == [pytest.approx(0.5)]
    assert at8["fig6"]["ratio_all"]["budgets"] == [8]
    assert at8["fig7"]["backends"]["BIC, fixed library"]["ratio"]["budgets"] == [8]


def test_arm_evaluated_at_none_of_the_budgets_of_a_figure_is_not_drawn(short_runs, tmp_path):
    lines: list[str] = []
    grid: dict[str, Any] = {"worlds": [C0, C10], "seeds": [0, 1], "storyboard_cell": None}
    summary = report(
        short_runs,
        tmp_path / "some",
        control_budgets=[9, 11, 13, 30],
        headline_budget=9,
        n_boot=20,
        formats=[],
        say=lines.append,
        **grid,
    )
    # The fixed arm stopped at B = 8: the other arms are drawn, where they ran, and it has no
    # contrast. The lines name the budgets, which are not a range here
    assert lines.count("  fixed: evaluated at none of B = 9, 11, 13, 30; not drawn") == 2
    assert lines.count("  hybrid: evaluated at B = 9, 11, 13 only; drawn there") == 2
    assert {k for k in summary["fig6"] if "fixed" in k} == set()
    assert summary["fig6"]["nmsle_hybrid"]["budgets"] == [9, 11, 13]
    assert "  no contrast at B=9: fixed not evaluated there" in lines
    library = summary["fig7"]["backends"]["BIC, fixed library"]
    assert "cma_curve" not in library and "ratio" not in library
    assert library["random_curve"]["budgets"] == [9, 11, 13]

    # No arm has the budgets: neither figure is drawn
    lines.clear()
    summary = report(
        short_runs, tmp_path / "none", control_budgets=[30, 31], say=lines.append, **grid
    )
    assert "  no arm was evaluated at B = 30, 31; not drawn" in lines
    # Only Fig. 2a, which has its own budgets, reports a cohort
    assert [line.split(":")[0] for line in lines if "cohort" in line] == ["  cohort"]
    assert summary["fig6"] == {} and summary["fig7"] == {"backends": {}}
    assert set(summary["figures"]) == {"fig2a.png"}
    assert not (tmp_path / "none" / "fig6.png").exists()
    assert not (tmp_path / "none" / "fig7.png").exists()


def test_cli_report_runs_on_a_runs_dir(runs, tmp_path, capsys):
    out = tmp_path / "out"
    status = main(
        [
            "report",
            "--runs",
            str(runs),
            "--out",
            str(out),
            "--worlds",
            "c0,c10",
            "--seeds",
            "0,1",
            "--fig2a",
            f"fixed,{runs / 'icl-mda'}",
            "--fig2a-budgets",
            "5-6,25",
            "--fig6",
            "hybrid,fixed",
            "--fig7",
            "lib=fixed,fixed-random",
            "--storyboard",
            "fixed/c10/0",
            "--n-boot",
            "100",
            "--level",
            "0.8",
            "--boot-seed",
            "7",
            "--budget",
            "10",
            "--control-budgets",
            "3-8",
            "--storyboard-budgets",
            "4-6",
            "--ratio",
            "curve-ratio",
            "--format",
            "png,pdf",
        ]
    )
    assert status == 0
    summary = json.loads((out / "summary.json").read_text())
    s = summary["settings"]
    assert (s["n_boot"], s["level"], s["seed"], s["ratio"]) == (100, 0.8, 7, "curve-ratio")
    assert summary["fig2b"]["budgets"] == [4, 5, 6]
    assert summary["fig6"]["pass_hybrid"]["budgets"] == list(range(3, 9))
    assert summary["fig6"]["ratio_all"]["budgets"] == [10]
    # The options reach the numbers: the curve ratio, at level 0.8 and bootstrap seed 7
    hybrid, fixed = load_arm(runs / "hybrid"), load_arm(runs / "fixed")
    cells = cohort([hybrid, fixed], grid_cells([C0, C10], [0, 1]), [10])
    expected = paired_ratio(
        nmsle_values(hybrid, cells, [10]),
        nmsle_values(fixed, cells, [10]),
        [w for w, _ in cells],
        [10],
        method="curve-ratio",
        n_boot=100,
        level=0.8,
        seed=7,
    )
    got = summary["fig6"]["ratio_all"]
    np.testing.assert_allclose([got["value"][0], got["lo"][0], got["hi"][0]], expected.at(10))
    assert summary["fig2a"]["curves"]["fixed"]["budgets"] == [5, 6, 25]
    assert summary["fig2b"]["world"] == C10
    assert set(summary["fig7"]["backends"]) == {"lib"}
    assert (out / "fig7.pdf").stat().st_size > 0
    assert "Fig. 2a" in capsys.readouterr().out


def test_cli_report_passes_the_grid_the_pair_of_fig6_and_the_cell_of_the_storyboard(runs, tmp_path):
    """The options that the test above leaves at their defaults, or at values that give the same
    numbers as the defaults: here each one changes the summary."""
    out = tmp_path / "out"
    args = ["--worlds", "c10", "--seeds", "1", "--fig6", "fixed-random,fixed"]
    args += ["--storyboard", "fixed-random/c10/1", "--n-boot", "20"]
    assert main(["report", "--runs", str(runs), "--out", str(out), *args]) == 0
    summary = json.loads((out / "summary.json").read_text())
    s = summary["settings"]
    assert (s["worlds"], s["seeds"], s["cells"]) == (1, [1], 1)
    # One cell in the grid, of the four that each arm has a log for
    assert summary["arms"]["fixed"]["logs"] == 1
    assert summary["pass_rates"]["hybrid"]["15"]["cells"] == 1
    assert summary["pass_rates"]["hybrid"]["15"]["canonical"] == [0, 0]
    assert {"nmsle_fixed-random", "pass_fixed-random", "nmsle_fixed", "pass_fixed"} <= set(
        summary["fig6"]
    )
    assert "pass_hybrid" not in summary["fig6"]
    fig2b = summary["fig2b"]
    assert (fig2b["arm"], fig2b["world"], fig2b["seed"]) == ("fixed-random", C10, 1)


@pytest.mark.parametrize(
    "args",
    [
        ["--storyboard", "fixed/c10"],
        ["--storyboard", "fixed/nope/0"],
        ["--fig6", "hybrid"],
        ["--fig7", "fixed,fixed-random"],
        ["--fig2a-budgets", "a-b"],
        ["--ratio", "mean"],
    ],
)
def test_cli_report_rejects_bad_options(args, tmp_path):
    with pytest.raises(SystemExit) as info:
        main(["report", "--runs", str(tmp_path), *args])
    assert info.value.code == 2


def test_cli_report_exits_2_on_a_log_it_cannot_read(runs, tmp_path, capsys):
    cell_path(runs / "fixed", C0, 0).write_text("{")
    status = main(["report", "--runs", str(runs), "--out", str(tmp_path / "o"), "--worlds", "c0"])
    assert status == 2
    assert "not a run log" in capsys.readouterr().err


def test_compound_worlds_are_the_48_outside_the_seed_library():
    assert len(select_worlds(COMPOUND)) == 48


# -- Fitted constants (D30) ------------------------------------------------------------------------


def fitted(name: str, theta: list[float], weight: float, origin: str = "seed") -> ModelRecord:
    params = ["kcat", "Km", "Ki"][: len(theta)]
    return ModelRecord(name, "expr", params, theta, 1.0, 0.0, weight, 0.0, origin, 3)


def test_constant_fits_compare_the_seed_of_the_true_form_with_the_benchmark():
    seed = "competitive_inhibition"  # of C1, whose constants are kcat 5, Km 2 and Ki 0.3
    other = fitted("mixed_inhibition", [1.0], 0.7, "init")
    steps = [
        step(3, 0.5, pool=[other, fitted(seed, [5.5, 2.0, 0.27], 0.3)]),
        # a tie for the largest weight counts as having it
        step(4, 0.5, pool=[replace(other, weight=0.5), fitted(seed, [5.0, 1.0, 0.3], 0.5)]),
        step(5, 0.5, pool=[other]),  # the seed was pruned
        step(6, 0.5, pool=[fitted(seed, [5.0, math.nan, 0.3], 1.0)]),  # its fit is not finite
        step(7, 0.5, pool=[fitted(seed, [5.0, 2.0, 0.3], 1.0, "init")]),  # the LLM's law, so named
    ]
    fits = constant_fits(RunLog(C1, 0, "NullProposer", DEFAULTS.to_dict(), [], [], steps))
    assert [(f.budget, f.name) for f in fits] == [
        (b, name) for b in (3, 4) for name in ("kcat", "Km", "Ki")
    ]
    assert [f.error for f in fits] == pytest.approx([0.1, 0.0, -0.1, 0.0, -0.5, 0.0])
    assert [(f.true, f.fitted) for f in fits[:3]] == [(5.0, 5.5), (2.0, 2.0), (0.3, 0.27)]
    assert [f.weight for f in fits] == [0.3] * 3 + [0.5] * 3
    assert [f.top for f in fits] == [False] * 3 + [True] * 3


def test_constant_fits_are_for_the_canonical_worlds_alone():
    pool = [fitted("arrhenius", [1.0, 2.0, 3.0], 1.0)]
    log = RunLog(C10, 0, "NullProposer", DEFAULTS.to_dict(), [], [], [step(3, 0.5, pool=pool)])
    assert constant_fits(log) == []


def test_constants_summary_counts_the_cells_and_takes_quantiles_of_the_absolute_errors():
    def fit(budget: int, error: float, top: bool = True) -> ConstantFit:
        return ConstantFit(budget, "k", 1.0, 1.0 + error, error, 0.5, top)

    fits = {
        (C0, 0): [fit(5, 0.1), fit(5, -0.3), fit(10, 0.2, top=False)],
        (C0, 1): [fit(5, 0.2, top=False)],
        (C1, 0): [],  # a cell that never holds the true form
    }
    s = summarise_constants(fits, [5, 10, 15])
    assert s["in_pool"] == [2, 1, 0]
    assert s["top"] == [1, 0, 0]
    assert s["n"] == [3, 1, 0]
    assert s["median"][:2] == pytest.approx([0.2, 0.2])
    assert s["p90"][:2] == pytest.approx([0.28, 0.2])  # linear interpolation
    assert s["max"][:2] == pytest.approx([0.3, 0.2])
    assert [s[k][2] for k in ("median", "p90", "max")] == [None, None, None]


def test_report_gives_the_constants_of_each_arm_with_run_logs(tmp_path):
    held = [
        step(b, 0.5, pool=[fitted("michaelis_menten", [5.0 * (1 + e), 0.1], 1.0)])
        for b, e in ((5, 0.2), (10, 0.1))
    ]
    write_run_log(tmp_path / "hybrid", RunLog(C0, 0, "P", DEFAULTS.to_dict(), [], [], held))
    write_run_log(tmp_path / "hybrid", run_log(C0, 1, {5: 0.5, 10: 0.5}))  # an empty pool
    write_run_log(tmp_path / "hybrid", run_log(C10, 0, {5: 0.5, 10: 0.5}))  # not canonical
    write_icl_log(tmp_path / "icl-mda", C0, 0, {5: 0.5, 10: 0.5})  # no pools
    lines: list[str] = []
    summary = report(
        tmp_path, tmp_path / "out", worlds=[C0, C10], seeds=[0, 1], n_boot=50, say=lines.append
    )
    assert summary["constants"] == {
        "hybrid": {
            "cells": 2,
            "budgets": [5, 10],
            "in_pool": [1, 1],
            "top": [1, 1],
            "n": [2, 2],
            "median": pytest.approx([0.1, 0.05]),
            "p90": pytest.approx([0.18, 0.09]),
            "max": pytest.approx([0.2, 0.1]),
        }
    }
    text = "\n".join(lines)
    assert "Constants of the true form, 2 canonical cells" in text
    assert "B=5: in the pool of 1/2 cells, with the largest weight in 1; 2 constants" in text
    assert "median 10.00%, 90th percentile 18.00%, largest 20.00%" in text


# -- The LLM figure --------------------------------------------------------------------------------


def test_llm_label_is_the_model_of_the_manifest(tmp_path):
    from mda.analysis import NO_LLM_LABEL, llm_label

    def arm(name: str, manifest: Any) -> Path:
        out = tmp_path / name
        out.mkdir()
        if manifest is not None:
            (out / "manifest.json").write_text(json.dumps(manifest))
        return out

    assert llm_label(arm("a", {"proposer": "llm", "model": "Qwen/Qwen3.5-27B"})) == "Qwen3.5-27B"
    assert (
        llm_label(arm("b", {"proposer": "llm", "model": "claude-haiku-5-5"})) == "claude-haiku-5-5"
    )
    # The fixed library's config names the default model, which it never calls
    assert llm_label(arm("c", {"proposer": "null", "model": "claude-haiku-5-5"})) == NO_LLM_LABEL
    assert llm_label(arm("no-manifest", None)) == "no-manifest"
    assert llm_label(arm("baseline", {"baseline": "scilab", "model": "m"})) == "baseline"
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "manifest.json").write_text("{")
    assert llm_label(tmp_path / "broken") == "broken"


def test_report_draws_the_llm_figure_only_when_asked(runs, tmp_path):
    plain = report(
        runs, tmp_path / "plain", worlds=[C0, C10], seeds=[0, 1], n_boot=50, say=lambda _: None
    )
    assert "llms" not in plain and not (tmp_path / "plain" / "llms.png").exists()
    assert plain["settings"]["llms"] == []

    (runs / "hybrid" / "manifest.json").write_text(
        json.dumps({"proposer": "llm", "model": "Org/Model-9B"})
    )
    lines: list[str] = []
    out = tmp_path / "llms"
    s = report(
        runs,
        out,
        worlds=[C0, C10],
        seeds=[0, 1],
        llms=["hybrid", "fixed", "icl-mda", "absent"],
        llm_budgets=[5, 10, 25],
        n_boot=50,
        say=lines.append,
    )
    text = "\n".join(lines)
    assert "no logs for absent; left out" in text
    assert "icl-mda: evaluated at B = 5, 25 only; drawn there" in text
    assert "absent" in s["missing_arms"]
    llms = s["llms"]
    assert llms["arms"] == ["hybrid", "fixed", "icl-mda"]
    assert llms["labels"] == {"hybrid": "Model-9B", "fixed": "fixed", "icl-mda": "icl-mda"}
    # The cohort: the cells finite in every arm drawn; icl-mda is infinite at B = 25 in seed 1
    cells = grid_cells([C0, C10], [0, 1])
    arms = {n: load_arm(runs / n) for n in llms["arms"]}
    common = cohort(list(arms.values()), cells, [5, 10, 25])
    assert (llms["cells"], llms["worlds"]) == (len(common), 2) == (2, 2)
    want = aggregate_nmsle(
        nmsle_values(arms["hybrid"], common, [5, 10, 25]),
        [w for w, _ in common],
        [5, 10, 25],
        n_boot=50,
    )
    assert llms["nmsle_hybrid"] == want.to_dict()
    assert llms["nmsle_icl-mda"]["budgets"] == [5, 25]
    # Pass rates are over the whole grid, and an arm without passes has none
    passes = aggregate_pass(
        pass_values(arms["fixed"], cells, [5, 10, 25]),
        [w for w, _ in cells],
        [5, 10, 25],
        n_boot=50,
    )
    assert llms["pass_fixed"] == passes.to_dict()
    assert "pass_icl-mda" not in llms
    assert s["figures"]["llms.png"] == str(out / "llms.png")
    assert (out / "llms.png").stat().st_size > 5_000
    # The other figures do not change with it
    assert s["fig6"] == plain["fig6"] and s.get("fig2a") == plain.get("fig2a")


def test_cli_report_takes_the_arms_and_budgets_of_the_llm_figure(runs, tmp_path, capsys):
    out = tmp_path / "out"
    args = [
        "report",
        "--runs",
        str(runs),
        "--out",
        str(out),
        "--worlds",
        "c0,c10",
        "--seeds",
        "0,1",
    ]
    assert main([*args, "--n-boot", "20", "--llms", "hybrid,fixed", "--llm-budgets", "5,10"]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["settings"]["llms"] == ["hybrid", "fixed"]
    assert summary["settings"]["llm_budgets"] == [5, 10]
    assert summary["llms"]["pass_hybrid"]["budgets"] == [5, 10]
    assert "LLMs: the hybrid arm per LLM" in capsys.readouterr().out
