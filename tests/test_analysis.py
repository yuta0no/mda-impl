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
    COMPOUND,
    N_BOOT,
    ArmLogs,
    aggregate_nmsle,
    aggregate_pass,
    cohort,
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
    storyboard,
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
    assert summary["missing_arms"] == ["icl-llm", "hybrid-random", "smc", "smc-random"]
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


def test_report_with_no_arms_says_so_and_draws_nothing(tmp_path):
    lines: list[str] = []
    summary = report(tmp_path / "runs", tmp_path / "out", worlds=[C0], seeds=[0], say=lines.append)
    assert summary["figures"] == {}
    assert "none of the arms" in "\n".join(lines)
    assert "Fig. 6: hybrid against fixed\n  no logs for hybrid, fixed; not drawn" in "\n".join(
        lines
    )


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
