"""Aggregation, the world bootstrap, and the figures of the ChemBench experiment (spec §7).

The numbers, from run logs to intervals:

- `load_arm` reads an arm's out dir, `<out>/<world>/s<seed>.json` as `mda.grid` writes it. It
  needs only `world`, `seed` and, per step, `budget` and `eval.nmsle`, so it also reads logs that
  are not `RunLog`s, such as the ICL baselines'. A log that `RunLog.from_json` reads also gives
  the cell's passes, and so does one whose every step has `eval.passed`, the SciLab baseline's.
- `nmsle_values` and `pass_values` lay an arm out as one row per cell and one column per budget.
  A cell without a log, or a log without a budget, is NaN in the first and a failure in the
  second (spec §7: failures are counted).
- `cohort` keeps the cells where every compared arm has a finite nMSLE at every budget it was
  evaluated at (spec §7, "Cohort"). nMSLE is aggregated only on a cohort.
- `aggregate_nmsle` averages the seeds of a world arithmetically, then takes the geometric mean
  over worlds (Fig. 2a, Fig. 6), or takes the geometric mean over all cells (Fig. 7).
  `aggregate_pass`, `pass_difference` and `paired_ratio` (D19) give the other numbers of spec §8.
- Every interval is a percentile interval over `N_BOOT` world-bootstrap replicates (D21): the
  worlds are drawn with replacement and each brings all of its cells. The draws depend only on
  the number of worlds and the seed, so two arms on one cohort share them.

The figures (`plot_fig2a`, `plot_storyboard`, `plot_fig6`, `plot_fig7`) mirror the paper's
layout, axes and scales, so that ours and the paper's can be compared side by side. `report`
runs everything for the out dirs in a runs dir and is what `mda-impl report` calls. Matplotlib is
imported when a figure is drawn, so importing this module stays light.

The report's settings (replicates, interval level, bootstrap seed, budgets shown) are function
arguments with the defaults below, not `MDAConfig` fields: they change no run, and a new config
field would change every arm's hash, so existing out dirs would refuse to resume (blueprint §6).
"""

import json
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from mda.arrays import CellPasses, CellScores, Curve, Resamples
from mda.bench import canonical_worlds, true_law
from mda.grid import cell_path, select_worlds
from mda.hypothesis import normalise_expr
from mda.library import SEED_BY_WORLD
from mda.run import SCHEMA, RunLog

type Cell = tuple[str, int]  # (world, seed)
type Aggregation = Literal["world", "cell"]
type RatioMethod = Literal["log-ratio", "curve-ratio"]

N_BOOT = 5000  # world-bootstrap replicates (App. B.4, spec §7)
LEVEL = 0.95  # interval level (App. B.4, spec §7)
BOOT_SEED = 0  # seed of the world draws; any seed gives the same intervals up to Monte Carlo error
FIG2A_BUDGETS = (5, 10, 15, 20, 25)  # Fig. 2a: where LLM-AutoSciLab was rerun, so every arm
CONTROL_BUDGETS = tuple(range(3, 16))  # Figs. 6 and 7: 3 passive + 12 active observations
PASS_BUDGETS = (15, 20, 25)  # the budgets of the paper's pass rates (spec §8)
HEADLINE_BUDGET = 15  # of the paired contrasts in the captions of Figs. 6 and 7 (spec §8)
STORYBOARD_BUDGETS = tuple(range(3, 16))  # Fig. 2b
WEIGHT_TIE = 1e-9  # two laws of one form share the weight: their weights differ by rounding
N_TOP_LAWS = 5  # Fig. 2b: "colors track the five laws attaining the most posterior mass"
COMPOUND = "compound"  # the 48 worlds outside the seed library (spec §8, "out-of-library")

# Default arms of each figure, by out-dir name under the runs dir
# In the order of the paper's legend
FIG2A_ARMS = ("hybrid", "scilab", "icl-mda", "icl-llm")
FIG6_ARMS = ("hybrid", "fixed")
# Fig. 7: (backend, CMA-ES arm, random-design arm). "smc" is the arm planned in blueprint §11.
# The fixed-library pair is not in the paper's figure; it is the pair that runs without an API
FIG7_BACKENDS = (
    ("BIC (fitted τ)", "hybrid", "hybrid-random"),
    ("SMC", "smc", "smc-random"),
    ("BIC, fixed library", "fixed", "fixed-random"),
)
STORYBOARD = ("hybrid", "c10_mm_competitive_arrhenius", 0)  # (arm, world, seed): Fig. 2b's world
# The LLM figure, which is not one of the paper's: the hybrid arm on several LLMs, each an arm of
# its own (blueprint §15). No arm by default, so the figure is drawn only when asked for
LLM_ARMS: tuple[str, ...] = ()
LLM_BUDGETS = FIG2A_BUDGETS
NO_LLM_LABEL = "No LLM (fixed library)"

# The paper's numbers (spec §8), printed next to ours; intervals as (estimate, lower, upper)
type _Interval = tuple[float, float, float]
PAPER_PASS_RATE: dict[tuple[str, int], float] = {
    ("hybrid", 20): 74.9,
    ("hybrid", 25): 78.4,
    ("scilab", 20): 15.8,
    ("scilab", 25): 15.8,
}
# Fig. 2a's paired contrast (App. B.4): the hybrid/SciLab nMSLE ratio at B = 20 and 25
FIG2A_CONTRAST = ("hybrid", "scilab")
FIG2A_CONTRAST_BUDGETS = (20, 25)
PAPER_RATIO_HYBRID_SCILAB: dict[int, _Interval] = {
    20: (0.00624, 0.00263, 0.0158),
    25: (0.00351, 0.00152, 0.00830),
}
PAPER_PASS_DIFFERENCE: dict[str, _Interval] = {  # hybrid minus fixed at B = 15, in points
    "all": (33.3, 22.8, 43.9),
    COMPOUND: (39.6, 27.8, 51.4),
}
PAPER_RATIO_HYBRID_FIXED: dict[str, _Interval] = {  # at B = 15
    "all": (0.059, 0.032, 0.109),
    COMPOUND: (0.0356, 0.0185, 0.0681),
}
PAPER_RATIO_CMA_RANDOM: dict[str, _Interval] = {  # at B = 15, per backend
    "BIC (fitted τ)": (0.314, 0.127, 0.698),
    "SMC": (0.132, 0.061, 0.287),
}

_LOG_NAME = re.compile(r"s(\d+)\.json")


# -- Loading ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmLogs:
    """The scores in one arm's out dir, per cell and budget."""

    name: str
    path: Path
    nmsle: Mapping[Cell, Mapping[int, float]]  # NaN where the log has no number
    # Each cell's passes, when its logs record them: a `RunLog`, or a log whose every step has
    # `eval.passed` (SciLab). None when the arm's logs do not (ICL)
    passed: Mapping[Cell, Mapping[int, bool]] | None
    # Whether the logs are `RunLog`s, which alone have a pool to draw a storyboard from
    run_logs: bool = True

    @property
    def cells(self) -> list[Cell]:
        return sorted(self.nmsle)

    @property
    def budgets(self) -> tuple[int, ...]:
        """Every budget at which some cell was evaluated, in order."""
        return tuple(sorted({b for curve in self.nmsle.values() for b in curve}))

    @property
    def kind(self) -> str:
        if self.passed is None:
            return "nMSLE curves"
        return "run logs" if self.run_logs else "scored laws"


def load_arm(out_dir: str | os.PathLike[str], name: str | None = None) -> ArmLogs:
    """The logs in `out_dir`, an arm's out dir, named `name` (default: the directory's name).

    A log is `<out>/<world>/s<seed>.json`, a JSON object with `world`, `seed` and `steps`, each step
    with `budget` and `eval.nmsle`, in ascending budget; a non-finite number is the string "inf",
    "-inf" or "nan". Nothing else is needed, so an arm without passes or pools (ICL) loads too.
    When every log is a `RunLog` of the current schema, the passes are read with it. They are
    also read from logs of another schema whose every step has a boolean `eval.passed`, as the
    SciLab baseline's have.

    Raises `FileNotFoundError` when `out_dir` holds no log, and `ValueError` naming the file when
    a log cannot be read, holds another cell than its path says, or when the dir mixes `RunLog`s
    with other logs, or logs of several schemas.
    """
    out = Path(out_dir)
    paths = sorted(p for p in out.glob("*/s*.json") if _LOG_NAME.fullmatch(p.name))
    if not paths:
        raise FileNotFoundError(f"no run logs in {out}")
    nmsle: dict[Cell, dict[int, float]] = {}
    passed: dict[Cell, dict[int, bool]] = {}
    schemas: set[Any] = set()
    for path in paths:
        match = _LOG_NAME.fullmatch(path.name)
        assert match is not None
        cell = (path.parent.name, int(match.group(1)))
        text = path.read_text()
        try:
            d = json.loads(text)
            if (d["world"], d["seed"]) != cell:
                raise ValueError(f"holds the cell ({d['world']}, {d['seed']})")
            budgets = [int(s["budget"]) for s in d["steps"]]
            if any(a >= b for a, b in zip(budgets, budgets[1:], strict=False)):
                raise ValueError("its steps are not in ascending budget")
            nmsle[cell] = {
                b: _number(s["eval"]["nmsle"]) for b, s in zip(budgets, d["steps"], strict=True)
            }
            schemas.add(d.get("schema"))
            if d.get("schema") == SCHEMA:
                log = RunLog.from_json(text)
                passed[cell] = {s.budget: bool(s.eval.passed) for s in log.steps}
            elif all(isinstance(s["eval"].get("passed"), bool) for s in d["steps"]):
                passed[cell] = {
                    b: s["eval"]["passed"] for b, s in zip(budgets, d["steps"], strict=True)
                }
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"{path}: not a run log ({e!r})") from e
    if SCHEMA in schemas and len(schemas) > 1:
        raise ValueError(f"{out} mixes run logs (mda.run, schema {SCHEMA}) with other logs")
    if len(schemas) > 1:
        raise ValueError(f"{out} mixes logs of several schemas: {sorted(map(str, schemas))}")
    if passed and len(passed) < len(nmsle):  # one schema, but only some logs record passes
        passed = {}
    return ArmLogs(name or out.name, out, nmsle, passed or None, run_logs=schemas == {SCHEMA})


def load_run_log(out_dir: str | os.PathLike[str], world: str, seed: int) -> RunLog:
    """The `RunLog` of one cell of an arm's out dir. Raises `FileNotFoundError` if it has none."""
    path = cell_path(out_dir, world, seed)
    if not path.is_file():
        raise FileNotFoundError(f"no run log {path}")
    return RunLog.from_json(path.read_text())


def _number(v: Any) -> float:
    """A JSON number, or the string of a non-finite one; None (no prediction) is NaN."""
    return math.nan if v is None else float(v)


# -- Cells, cohorts and matrices -------------------------------------------------------------------


def grid_cells(worlds: Sequence[str], seeds: Sequence[int]) -> list[Cell]:
    """Every (world, seed) cell of a grid, the denominator of a pass rate (171 by default)."""
    return [(w, s) for w in dict.fromkeys(worlds) for s in dict.fromkeys(seeds)]


def evaluated_budgets(arm: ArmLogs, budgets: Sequence[int]) -> tuple[int, ...]:
    """The budgets of `budgets` at which the arm was evaluated in at least one cell."""
    have = set(arm.budgets)
    return tuple(b for b in budgets if b in have)


def nmsle_values(arm: ArmLogs, cells: Sequence[Cell], budgets: Sequence[int]) -> CellScores:
    """The arm's nMSLE per cell (rows) and budget (columns); NaN where a cell has no log or its
    log has no such budget."""
    out = np.full((len(cells), len(budgets)), np.nan)
    for i, cell in enumerate(cells):
        curve = arm.nmsle.get(cell, {})
        for j, b in enumerate(budgets):
            out[i, j] = curve.get(b, math.nan)
    return out


def pass_values(arm: ArmLogs, cells: Sequence[Cell], budgets: Sequence[int]) -> CellPasses:
    """Whether each cell passed at each budget. A cell without a log, or a log without the budget,
    is a failure (spec §7). Raises `ValueError` for an arm whose logs record no passes (ICL)."""
    if arm.passed is None:
        raise ValueError(f"arm {arm.name}: its logs record no passes (they are not mda.run logs)")
    out = np.zeros((len(cells), len(budgets)), dtype=bool)
    for i, cell in enumerate(cells):
        curve = arm.passed.get(cell, {})
        for j, b in enumerate(budgets):
            out[i, j] = curve.get(b, False)
    return out


def cohort(arms: Sequence[ArmLogs], cells: Sequence[Cell], budgets: Sequence[int]) -> list[Cell]:
    """The cells of `cells` where every arm has a finite nMSLE at every budget of `budgets` at
    which that arm was evaluated (spec §7, "Cohort"). A cell without a log in some arm is out.

    An arm evaluated at only some of the budgets (an ICL arm, say) constrains only those, so it
    does not empty the cohort; an arm evaluated at none of them constrains nothing.
    """
    finite = np.ones(len(cells), dtype=bool)
    for arm in arms:
        shown = evaluated_budgets(arm, budgets)
        if shown:
            finite &= np.isfinite(nmsle_values(arm, cells, shown)).all(axis=1)
    return [c for c, keep in zip(cells, finite, strict=True) if keep]


# -- The world bootstrap ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Estimate:
    """A statistic at each budget, with its world-bootstrap interval."""

    budgets: tuple[int, ...]
    value: Curve
    lo: Curve
    hi: Curve
    n_cells: int
    n_worlds: int

    def at(self, budget: int) -> tuple[float, float, float]:
        """(estimate, lower, upper) at one budget."""
        j = self.budgets.index(budget)
        return float(self.value[j]), float(self.lo[j]), float(self.hi[j])

    def to_dict(self) -> dict[str, Any]:
        return {
            "budgets": list(self.budgets),
            "value": self.value.tolist(),
            "lo": self.lo.tolist(),
            "hi": self.hi.tolist(),
            "n_cells": self.n_cells,
            "n_worlds": self.n_worlds,
        }


def world_resamples(n_worlds: int, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> Resamples:
    """How many times each world is drawn in each bootstrap replicate: `n_worlds` draws with
    replacement per replicate. It depends only on its arguments, so every statistic over the same
    worlds uses the same draws."""
    if n_worlds < 1 or n_boot < 1:
        raise ValueError(f"need at least one world and one replicate, got {n_worlds}, {n_boot}")
    draws = np.random.default_rng(seed).integers(0, n_worlds, size=(n_boot, n_worlds))
    flat = (draws + n_worlds * np.arange(n_boot)[:, None]).ravel()
    return np.bincount(flat, minlength=n_boot * n_worlds).reshape(n_boot, n_worlds)


def _worlds_of(worlds: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """The distinct worlds, sorted, and the index of each cell's world among them."""
    names = sorted(set(worlds))
    index = {w: i for i, w in enumerate(names)}
    return names, np.array([index[w] for w in worlds], dtype=int)


def _per_world_sum(x: np.ndarray, idx: np.ndarray, n_worlds: int) -> np.ndarray:
    """The sum of the rows of `x` within each world: (cells, budgets) -> (worlds, budgets)."""
    out = np.zeros((n_worlds, x.shape[1]))
    np.add.at(out, idx, x)
    return out


def _bootstrap(
    num: np.ndarray,
    den: np.ndarray,
    *,
    budgets: Sequence[int],
    n_cells: int,
    transform: Callable[[np.ndarray], np.ndarray],
    n_boot: int,
    level: float,
    seed: int,
) -> Estimate:
    """`transform(sum_w c_w num_w / sum_w c_w den_w)` with every c_w = 1 for the estimate, and with
    the world counts of each bootstrap replicate for the percentile interval (D21)."""
    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1), got {level}")
    n_worlds = num.shape[0]
    counts = world_resamples(n_worlds, n_boot, seed).astype(float)
    value = transform(num.sum(axis=0) / den.sum(axis=0))
    replicates = transform((counts @ num) / (counts @ den))
    lo, hi = np.quantile(replicates, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return Estimate(tuple(budgets), value, lo, hi, n_cells, n_worlds)


def _check_scores(values: np.ndarray, what: str) -> None:
    bad = ~(np.isfinite(values) & (values > 0))
    if bad.any():
        raise ValueError(
            f"{what}: {int(bad.any(axis=1).sum())} cells have a non-finite or non-positive nMSLE; "
            "aggregate a cohort (`cohort`) instead"
        )


def _check_shape(values: np.ndarray, worlds: Sequence[str], budgets: Sequence[int]) -> None:
    if values.shape != (len(worlds), len(budgets)):
        raise ValueError(
            f"values of shape {values.shape} for {len(worlds)} cells and {len(budgets)} budgets"
        )
    if not worlds:
        raise ValueError("no cells to aggregate")


def aggregate_nmsle(
    values: CellScores,
    worlds: Sequence[str],
    budgets: Sequence[int],
    *,
    how: Aggregation = "world",
    n_boot: int = N_BOOT,
    level: float = LEVEL,
    seed: int = BOOT_SEED,
) -> Estimate:
    """The aggregate nMSLE at each budget of one arm's cells, `worlds[i]` being row i's world.

    `how="world"`: the arithmetic mean over the seeds of a world, then the geometric mean over
    worlds (Fig. 2a, Fig. 6; spec §7). `how="cell"`: the geometric mean over worlds and seeds, that
    is over cells (Fig. 7). Every value must be finite and positive: restrict to a cohort first.
    """
    _check_shape(values, worlds, budgets)
    _check_scores(values, "aggregate_nmsle")
    names, idx = _worlds_of(worlds)
    n = _per_world_sum(np.ones_like(values), idx, len(names))
    if how == "world":
        num, den = np.log(_per_world_sum(values, idx, len(names)) / n), np.ones_like(n)
    elif how == "cell":
        num, den = _per_world_sum(np.log(values), idx, len(names)), n
    else:
        raise ValueError(f"unknown aggregation {how!r}: use 'world' or 'cell'")
    return _bootstrap(
        num,
        den,
        budgets=budgets,
        n_cells=len(worlds),
        transform=np.exp,
        n_boot=n_boot,
        level=level,
        seed=seed,
    )


def aggregate_pass(
    passed: CellPasses,
    worlds: Sequence[str],
    budgets: Sequence[int],
    *,
    n_boot: int = N_BOOT,
    level: float = LEVEL,
    seed: int = BOOT_SEED,
) -> Estimate:
    """The pass rate at each budget: the mean over the seeds of a world, then over worlds, which is
    the fraction of cells passed when every world has the same seeds. Pass `pass_values` over the
    whole grid, so that failures, missing logs included, are counted (spec §7)."""
    _check_shape(passed, worlds, budgets)
    names, idx = _worlds_of(worlds)
    n = _per_world_sum(np.ones(passed.shape), idx, len(names))
    num = _per_world_sum(passed.astype(float), idx, len(names)) / n
    return _bootstrap(
        num,
        np.ones_like(num),
        budgets=budgets,
        n_cells=len(worlds),
        transform=lambda x: x,
        n_boot=n_boot,
        level=level,
        seed=seed,
    )


def pass_difference(
    passed_a: CellPasses,
    passed_b: CellPasses,
    worlds: Sequence[str],
    budgets: Sequence[int],
    *,
    n_boot: int = N_BOOT,
    level: float = LEVEL,
    seed: int = BOOT_SEED,
) -> Estimate:
    """Pass rate of A minus that of B, as a fraction, on the same cells (D22): per world, the mean
    of A's seeds minus the mean of B's, then the mean over worlds, bootstrapping worlds (Fig. 6
    caption: "Intervals average the three replicates within world and bootstrap worlds")."""
    _check_shape(passed_a, worlds, budgets)
    _check_shape(passed_b, worlds, budgets)
    names, idx = _worlds_of(worlds)
    n = _per_world_sum(np.ones(passed_a.shape), idx, len(names))
    diff = passed_a.astype(float) - passed_b.astype(float)
    num = _per_world_sum(diff, idx, len(names)) / n
    return _bootstrap(
        num,
        np.ones_like(num),
        budgets=budgets,
        n_cells=len(worlds),
        transform=lambda x: x,
        n_boot=n_boot,
        level=level,
        seed=seed,
    )


def paired_ratio(
    values_a: CellScores,
    values_b: CellScores,
    worlds: Sequence[str],
    budgets: Sequence[int],
    *,
    method: RatioMethod = "log-ratio",
    n_boot: int = N_BOOT,
    level: float = LEVEL,
    seed: int = BOOT_SEED,
) -> Estimate:
    """The nMSLE ratio of A to B on the same cells, row i of both being one cell (D19).

    `method="log-ratio"` (D19): the mean of the cells' log-ratios log(a / b) over the seeds of a
    world, then over worlds, exponentiated. `method="curve-ratio"` (the alternative of D19): the
    ratio of the two arms' aggregated curves, each aggregated as `aggregate_nmsle(how="world")`.
    Either way the worlds are bootstrapped with the same draws for A and B. Every value must be
    finite and positive: restrict to the cohort of the two arms first.
    """
    _check_shape(values_a, worlds, budgets)
    _check_shape(values_b, worlds, budgets)
    _check_scores(values_a, "paired_ratio (A)")
    _check_scores(values_b, "paired_ratio (B)")
    names, idx = _worlds_of(worlds)
    n = _per_world_sum(np.ones(values_a.shape), idx, len(names))
    if method == "log-ratio":
        num = _per_world_sum(np.log(values_a / values_b), idx, len(names)) / n
    elif method == "curve-ratio":
        mean_a = _per_world_sum(values_a, idx, len(names)) / n
        mean_b = _per_world_sum(values_b, idx, len(names)) / n
        num = np.log(mean_a) - np.log(mean_b)
    else:
        raise ValueError(f"unknown ratio method {method!r}: use 'log-ratio' or 'curve-ratio'")
    return _bootstrap(
        num,
        np.ones_like(num),
        budgets=budgets,
        n_cells=len(worlds),
        transform=np.exp,
        n_boot=n_boot,
        level=level,
        seed=seed,
    )


# -- The posterior storyboard (Fig. 2b) ------------------------------------------------------------


@dataclass(frozen=True)
class Storyboard:
    """What Fig. 2b draws of one cell, over a range of budgets."""

    world: str
    seed: int
    budgets: tuple[int, ...]
    laws: tuple[str, ...]  # the legend names of the top laws, in rank order
    exprs: tuple[str, ...]  # their dedupe keys (`normalise_expr`), which identify them
    # weights[k, j]: the weight of law k at budgets[j]; the last row is all the other laws
    weights: np.ndarray
    expansions: dict[int, int]  # budget of each expansion -> new models retained after pruning
    nmsle: tuple[float, ...]
    pool_size: tuple[int, ...]  # the live pool after each update


def storyboard(log: RunLog, budgets: Sequence[int], n_top: int = N_TOP_LAWS) -> Storyboard:
    """The storyboard of one cell (Fig. 2b), at the budgets of `budgets` that the log holds.

    A law is identified by its dedupe key (D13), and named after its first appearance. The top
    laws are the `n_top` with the largest peak weight over the budgets shown, ties broken by
    their total weight, then by first appearance (D24). An expansion is an update whose proposer
    added candidates (`n_added > 0`, before pruning); its label counts the models it added that
    are still in the pool after pruning (Fig. 2b caption).
    """
    steps = [s for s in log.steps if s.budget in set(budgets)]
    if not steps:
        raise ValueError(f"the log of ({log.world}, {log.seed}) has none of the budgets {budgets}")
    key_cache: dict[str, str] = {}

    def key(expr: str) -> str:
        if expr not in key_cache:
            key_cache[expr] = normalise_expr(expr)
        return key_cache[expr]

    order: dict[str, int] = {}  # key -> first appearance
    names: dict[str, str] = {}
    weight: dict[str, np.ndarray] = {}
    for j, step in enumerate(steps):
        for m in step.pool:
            k = key(m.expr)
            if k not in order:
                order[k], names[k], weight[k] = len(order), m.name, np.zeros(len(steps))
            weight[k][j] += m.weight
    ranked = sorted(order, key=lambda k: (-weight[k].max(), -weight[k].sum(), order[k]))
    top = ranked[:n_top]
    rows = [weight[k] for k in top]
    rest = [weight[k] for k in ranked[n_top:]]
    rows.append(np.sum(rest, axis=0) if rest else np.zeros(len(steps)))
    plain = [names[k] for k in top]
    labels = [  # two laws can share a name: number them
        f"{name} ({plain[: i + 1].count(name)})" if plain.count(name) > 1 else name
        for i, name in enumerate(plain)
    ]
    expansions = {
        s.budget: sum(m.origin == "expand" and m.added_at == s.budget for m in s.pool)
        for s in steps
        if s.x is not None and s.n_added > 0
    }
    return Storyboard(
        world=log.world,
        seed=log.seed,
        budgets=tuple(s.budget for s in steps),
        laws=tuple(labels),
        exprs=tuple(top),
        weights=np.array(rows),
        expansions=expansions,
        nmsle=tuple(s.eval.nmsle for s in steps),
        pool_size=tuple(len(s.pool) for s in steps),
    )


# -- Fitted constants ------------------------------------------------------------------------------


@dataclass(frozen=True)
class ConstantFit:
    """One constant of a canonical world's true form, as the agent fitted it at one budget."""

    budget: int
    name: str
    true: float
    fitted: float
    error: float  # (fitted - true) / true
    weight: float  # of the law of the true form
    top: bool  # whether no law of the pool has a larger weight, a tie counted (`WEIGHT_TIE`)


def constant_fits(log: RunLog) -> list[ConstantFit]:
    """The constants of the true form in a canonical world's cell, at each budget (D30).

    The law of the true form is the world's seed (`mda.library.SEED_BY_WORLD`), whose constants
    have the benchmark's names, so each is compared with the benchmark's value
    (`mda.bench.true_law`). A budget gives no row when that seed is not in the pool, pruned or
    never there, or when its fit is not finite. A world outside the canonical nine gives none:
    the laws proposed for it need not have the true law's constants.
    """
    seed = SEED_BY_WORLD.get(log.world)
    if seed is None:
        return []
    truth = true_law(log.world).constants
    assert truth is not None  # a canonical world
    out = []
    for step in log.steps:
        held = [m for m in step.pool if m.origin == "seed" and m.name == seed.name]
        if not held or not all(math.isfinite(v) for v in held[0].theta):
            continue
        law = held[0]
        top = law.weight >= max(m.weight for m in step.pool) - WEIGHT_TIE
        for name, fitted in zip(law.params, law.theta, strict=True):
            error = (fitted - truth[name]) / truth[name]
            out.append(ConstantFit(step.budget, name, truth[name], fitted, error, law.weight, top))
    return out


def summarise_constants(
    fits: Mapping[Cell, Sequence[ConstantFit]], budgets: Sequence[int]
) -> dict[str, list[Any]]:
    """Per budget, over the cells of `fits`: in how many the true form is in the pool
    (`in_pool`) and has its largest weight (`top`), the number of its constants (`n`), and the
    median, the 90th percentile (linear interpolation) and the maximum of their absolute
    relative errors, None where no cell has the true form."""
    out: dict[str, list[Any]] = {k: [] for k in ("in_pool", "top", "n", "median", "p90", "max")}
    for b in budgets:
        at = {cell: [f for f in rows if f.budget == b] for cell, rows in fits.items()}
        errors = np.array([abs(f.error) for rows in at.values() for f in rows])
        out["in_pool"].append(sum(bool(rows) for rows in at.values()))
        out["top"].append(sum(bool(rows) and rows[0].top for rows in at.values()))
        out["n"].append(len(errors))
        have = len(errors) > 0
        out["median"].append(float(np.median(errors)) if have else None)
        out["p90"].append(float(np.quantile(errors, 0.9)) if have else None)
        out["max"].append(float(errors.max()) if have else None)
    return out


# -- Figures ---------------------------------------------------------------------------------------

# Colours from the dataviz reference palette (light mode, white surface). Each set drawn together
# was checked with its validator: the Fig. 2a lines without SciLab (blue, orange, aqua) and the
# Fig. 7 lines (blue, red, green) pass on all pairs, the storyboard's five bars on adjacent pairs.
# No four hues of the palette pass on all pairs, so Fig. 2a's four lines (blue, yellow, aqua,
# orange, in the legend's order) pass on adjacent pairs: yellow against orange is safe for
# colour-blind readers and close for the others. Line styles and markers differ too, so no series
# is told apart by colour alone
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GREEN, RED, GREY, LIGHT_GREY = "#008a17", "#ec4647", "#737373", "#b5b5b5"
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"
LAW_COLOURS = (BLUE, ORANGE, AQUA, YELLOW, MAGENTA)  # the storyboard's top laws, in rank order


@dataclass(frozen=True)
class Style:
    colour: str
    linestyle: str = "-"
    marker: str = "o"


# A style follows the arm (or backend), whichever figure it is in
STYLES = {
    "hybrid": Style(BLUE, "-", "o"),
    "scilab": Style(YELLOW, "--", "s"),
    "icl-mda": Style(AQUA, ":", "^"),
    "icl-llm": Style(ORANGE, "-.", "D"),
    "fixed": Style(GREY, "--", "o"),
    "BIC (fitted τ)": Style(RED, "-", "s"),
    "SMC": Style(BLUE, "-", "o"),
    "BIC (fixed τ = 1)": Style(GREEN, "-", "^"),
    "BIC, fixed library": Style(GREY, "--", "o"),
}
_SPARE_STYLES = (Style(GREEN, "-", "s"), Style(RED, "--", "v"), Style(YELLOW, "-.", "P"))
# Legend labels of the arms, per figure, as the paper names them
FIG2A_LABELS = {
    "hybrid": "MDA + EIG",
    "scilab": "SciLab: common validation",
    "icl-mda": "ICL + EIG (same designs as MDA)",
    "icl-llm": "ICL + LLM design",
    "fixed": "MDA fixed library",
}
FIG6_LABELS = {"hybrid": "MDA hybrid $\\mathcal{M}$-open", "fixed": "MDA fixed library"}
# Legend labels of the backends of Fig. 7, named after the arms rather than the paper's backends,
# whose names stay the keys of the summary
FIG7_LABELS = {
    "BIC (fitted τ)": FIG6_LABELS["hybrid"],
    "BIC, fixed library": FIG6_LABELS["fixed"],
}


@dataclass(frozen=True)
class Series:
    """One line of a figure: an estimate with its band."""

    label: str
    estimate: Estimate
    style: Style


def llm_label(out_dir: str | os.PathLike[str]) -> str:
    """The legend label of an arm in the LLM figure: the model its manifest names, without the
    organisation before a `/`; `NO_LLM_LABEL` for an arm whose proposer makes no call; and the
    out dir's name when it has no manifest, or one that does not say."""
    out = Path(out_dir)
    try:
        manifest = json.loads((out / "manifest.json").read_text())
    except (OSError, ValueError):
        return out.name
    if not isinstance(manifest, dict):
        return out.name
    if manifest.get("proposer") == "null":
        return NO_LLM_LABEL
    model = manifest.get("model")
    if manifest.get("proposer") == "llm" and isinstance(model, str) and model:
        return model.rsplit("/", 1)[-1]
    return out.name


def styles_for(keys: Sequence[str]) -> dict[str, Style]:
    """The style of each arm or backend: its own when it has one, else a spare in a fixed order."""
    spare = iter(_SPARE_STYLES * (len(keys) // len(_SPARE_STYLES) + 1))
    return {k: STYLES[k] if k in STYLES else next(spare) for k in keys}


def _pyplot_free_figure(**kwargs: Any) -> Any:
    """A matplotlib `Figure` outside pyplot: `savefig` renders it with the canvas of the file's
    format (Agg for PNG), so it needs no display and leaves pyplot's backend and figures alone."""
    from matplotlib.figure import Figure

    return Figure(**kwargs)


def _tidy(ax: Any) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK)


def _draw_series(ax: Any, s: Series) -> None:
    e, st = s.estimate, s.style
    ax.fill_between(e.budgets, e.lo, e.hi, color=st.colour, alpha=0.13, linewidth=0)
    ax.plot(
        e.budgets,
        e.value,
        color=st.colour,
        linestyle=st.linestyle,
        marker=st.marker,
        linewidth=2,
        markersize=5,
        label=s.label,
    )


def _save(fig: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    return path


def plot_fig2a(series: Sequence[Series], path: str | os.PathLike[str], *, n_cells: int) -> Path:
    """Fig. 2a: nMSLE against the budget, one curve per arm with its band, on a log scale."""
    fig = _pyplot_free_figure(figsize=(6.0, 5.0))
    ax = fig.subplots()
    for s in series:
        _draw_series(ax, s)
    _tidy(ax)
    ax.set_yscale("log")
    ax.set_xticks(sorted({b for s in series for b in s.estimate.budgets}))
    ax.set_xlabel("Total observations")
    ax.set_ylabel("Normalized mean squared log error ↓")
    ax.set_title(f"Predictive error · {n_cells} matched cells")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    return _save(fig, Path(path))


def plot_storyboard(board: Storyboard, path: str | os.PathLike[str], *, title: str = "") -> Path:
    """Fig. 2b: stacked normalised BIC weights of the top laws above, nMSLE and the live pool
    below, with the expansions marked across both panels."""
    fig = _pyplot_free_figure(figsize=(4.8, 6.6))
    top, bottom = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2.4, 1.3]})
    x = np.array(board.budgets)
    base = np.zeros(len(x))
    colours = [*LAW_COLOURS[: len(board.laws)], LIGHT_GREY]
    for row, label, colour in zip(
        board.weights, [*board.laws, "all other laws"], colours, strict=True
    ):
        top.bar(x, row, 0.8, bottom=base, color=colour, label=label, edgecolor="white", lw=0.6)
        base = base + row
    top.set_ylim(0, 1)
    top.set_ylabel("normalized BIC weight $\\widetilde{p}(m \\mid D)$")
    top.set_title(title or f"{board.world} · seed {board.seed}", fontsize=10)
    top.legend(loc="lower left", fontsize=7, framealpha=0.9)
    _tidy(top)
    top.grid(False, axis="x")

    bottom.plot(x, board.nmsle, color=BLUE, marker="o", markersize=4, lw=1.6, label="nMSLE")
    bottom.set_yscale("log")
    bottom.set_ylabel("held-out nMSLE", color=BLUE)
    bottom.set_xlabel("total observations")
    _tidy(bottom)
    pool = bottom.twinx()  # the paper's second axis, kept so the two figures compare
    pool.plot(
        x,
        board.pool_size,
        color=GREY,
        linestyle="--",
        marker="o",
        markersize=3,
        lw=1.6,
        drawstyle="steps-post",  # the size changes at the update that changed it, as in the paper
        label="live pool after update",
    )
    pool.set_ylim(0, max(18, max(board.pool_size) + 2))
    pool.set_yticks(range(0, int(pool.get_ylim()[1]) + 1, 3))
    pool.set_ylabel("live models", color=GREY)
    pool.spines["top"].set_visible(False)
    bottom.legend(loc="upper right", fontsize=7)
    pool.legend(loc="lower left", fontsize=7)
    bottom.set_xticks(x)
    bottom.tick_params(axis="x", labelsize=7)

    for b, retained in board.expansions.items():
        for ax in (top, bottom):
            ax.axvline(b, color=RED, linestyle=":", linewidth=2.2, zorder=5)
        top.plot(b, 1.0, marker="v", color=RED, markersize=9, clip_on=False, zorder=6)
        top.text(
            b,
            0.955,
            f"+{retained}",
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            color=INK,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none"},
            zorder=7,
        )
    fig.suptitle(
        "Red dotted lines: expansion (+new models retained)", fontsize=9, color=RED, y=0.995
    )
    fig.tight_layout()
    return _save(fig, Path(path))


def plot_fig6(
    nmsle: Sequence[Series], passes: Sequence[Series], path: str | os.PathLike[str]
) -> Path:
    """Fig. 6: nMSLE (left, log scale) and pass rate (right) against the budget, per arm."""
    fig = _pyplot_free_figure(figsize=(9.0, 3.4))
    left, right = fig.subplots(1, 2)
    for s in nmsle:
        _draw_series(left, s)
    for s in passes:
        _draw_series(right, s)
    for ax in (left, right):
        _tidy(ax)
        ax.set_xlabel("total observations")
    left.set_yscale("log")
    left.set_ylabel("predictive nMSLE ↓")
    left.legend(frameon=False, loc="upper right", fontsize=8)
    right.set_ylim(-0.02, 1.03)
    right.set_ylabel("benchmark pass rate ↑")
    if nmsle:
        n = nmsle[0].estimate
        left.set_title(f"{n.n_cells} cells in {n.n_worlds} worlds", fontsize=9, color=INK_2)
    if passes:
        p = passes[0].estimate
        right.set_title(f"all {p.n_cells} cells", fontsize=9, color=INK_2)
    fig.tight_layout()
    return _save(fig, Path(path))


def plot_llms(
    nmsle: Sequence[Series], passes: Sequence[Series], path: str | os.PathLike[str]
) -> Path:
    """The LLM figure: nMSLE (left, log scale) and pass rate (right) against the budget, one
    curve per arm, each the same agent on another LLM. It has the layout of Fig. 6."""
    return plot_fig6(nmsle, passes, path)


def plot_fig7(
    cma: Sequence[Series], random: Sequence[Series], path: str | os.PathLike[str]
) -> Path:
    """Fig. 7: nMSLE against the budget per backend, CMA-ES designs (left) and random designs
    (right), on shared axes."""
    fig = _pyplot_free_figure(figsize=(9.0, 3.8))
    left, right = fig.subplots(1, 2, sharey=True)
    for ax, series, title in ((left, cma, "EIG"), (right, random, "random")):
        for s in series:
            _draw_series(ax, s)
        _tidy(ax)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("total observations")
        budgets = sorted({b for s in [*cma, *random] for b in s.estimate.budgets})
        if budgets:
            ax.set_xticks(sorted({budgets[0], *[b for b in budgets if b % 5 == 0]}))
    left.set_ylabel("predictive nMSLE ↓")
    handles: dict[str, Any] = {}
    for ax in (left, right):
        for h, label in zip(*ax.get_legend_handles_labels(), strict=True):
            handles.setdefault(label, h)
    fig.legend(
        list(handles.values()),
        list(handles),
        loc="upper center",
        ncol=max(len(handles), 1),
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return _save(fig, Path(path))


# -- The report ------------------------------------------------------------------------------------


@dataclass
class _Report:
    say: Callable[[str], None]
    summary: dict[str, Any] = field(default_factory=dict)

    def line(self, text: str = "") -> None:
        self.say(text)
        self.summary.setdefault("text", []).append(text)


def _ci(v: _Interval, fmt: str) -> str:
    return f"{v[0]:{fmt}} ({v[1]:{fmt}} to {v[2]:{fmt}})"


def _pct(v: _Interval) -> str:
    return f"{100 * v[0]:.1f}% ({100 * v[1]:.1f} to {100 * v[2]:.1f})"


def _points(v: _Interval) -> str:
    return f"{100 * v[0]:+.1f} points ({100 * v[1]:+.1f} to {100 * v[2]:+.1f})"


def _span(budgets: Sequence[int]) -> str:
    """Budgets in a line of the report: `3..15` for a run of consecutive ones, else a list."""
    b = list(budgets)
    if len(b) > 2 and b == list(range(b[0], b[-1] + 1)):
        return f"{b[0]}..{b[-1]}"
    return ", ".join(map(str, b))


def resolve_arm(runs_dir: str | os.PathLike[str], spec: str) -> Path:
    """The out dir of an arm given by name (`<runs>/<name>`) or by path (anything with a `/`)."""
    return Path(spec) if "/" in spec or os.sep in spec else Path(runs_dir) / spec


def report(
    runs_dir: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    worlds: Sequence[str],
    seeds: Sequence[int],
    fig2a: Sequence[str] = FIG2A_ARMS,
    fig2a_budgets: Sequence[int] = FIG2A_BUDGETS,
    fig6: tuple[str, str] = FIG6_ARMS,
    fig7: Sequence[tuple[str, str, str]] = FIG7_BACKENDS,
    control_budgets: Sequence[int] = CONTROL_BUDGETS,
    llms: Sequence[str] = LLM_ARMS,
    llm_budgets: Sequence[int] = LLM_BUDGETS,
    storyboard_cell: tuple[str, str, int] | None = STORYBOARD,
    storyboard_budgets: Sequence[int] = STORYBOARD_BUDGETS,
    pass_budgets: Sequence[int] = PASS_BUDGETS,
    headline_budget: int = HEADLINE_BUDGET,
    n_boot: int = N_BOOT,
    level: float = LEVEL,
    seed: int = BOOT_SEED,
    ratio: RatioMethod = "log-ratio",
    formats: Sequence[str] = ("png",),
    say: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Every number and figure that the arms in `runs_dir` allow, written to `out_dir`.

    Arms are named by their out dir under `runs_dir`, or given as paths. An arm without logs is
    left out of what needs it, with a line saying so. An arm is drawn at the budgets of a figure
    at which it was evaluated, and a contrast at a budget where one of its two arms was not
    evaluated is left out, with a line too (D23). The text goes to `say` and to
    `<out>/summary.txt`, the numbers to `<out>/summary.json`, the figures to `<out>/fig2a.<fmt>`,
    `fig2b.<fmt>`, `fig6.<fmt>` and `fig7.<fmt>`, and with `llms`, the arms of the LLM figure,
    to `<out>/llms.<fmt>`. Returns the summary.

    Raises `ValueError` when a log cannot be read.
    """
    out = Path(out_dir)
    cells = grid_cells(worlds, seeds)
    compound = set(select_worlds(COMPOUND))
    canonical = set(canonical_worlds())
    boot: dict[str, Any] = {"n_boot": n_boot, "level": level, "seed": seed}
    r = _Report(say)
    r.summary["settings"] = {
        "runs_dir": str(runs_dir),
        "worlds": len(set(worlds)),
        "seeds": list(dict.fromkeys(seeds)),
        "cells": len(cells),
        **boot,
        "ratio": ratio,
        "interval": "percentile, worlds resampled with replacement (D21)",
        # What was asked for, so that the summary describes its report in full: a snapshot of
        # the results site is built from it (`mda.site`)
        "world_ids": list(dict.fromkeys(worlds)),
        "fig2a": list(fig2a),
        "fig2a_budgets": list(fig2a_budgets),
        "fig6": list(fig6),
        "fig7": [list(backend) for backend in fig7],
        "control_budgets": list(control_budgets),
        "llms": list(llms),
        "llm_budgets": list(llm_budgets),
        "storyboard": None if storyboard_cell is None else list(storyboard_cell),
        "storyboard_budgets": list(storyboard_budgets),
        "pass_budgets": list(pass_budgets),
        "headline_budget": headline_budget,
    }
    r.line(
        f"{len(cells)} cells: {len(set(worlds))} worlds x seeds "
        f"{','.join(map(str, dict.fromkeys(seeds)))}. Intervals: {level:.0%}, {n_boot:,} "
        f"world-bootstrap replicates, seed {seed}. A missing log counts as a failure."
    )

    # Arms
    names = [*fig2a, *fig6, *[a for _, *pair in fig7 for a in pair], *llms]
    if storyboard_cell is not None:
        names.append(storyboard_cell[0])
    arms: dict[str, ArmLogs] = {}
    r.summary["arms"], r.summary["missing_arms"] = {}, []
    r.line("\nArms")
    for spec in dict.fromkeys(names):
        path = resolve_arm(runs_dir, spec)
        try:
            arm = load_arm(path)  # named after its out dir, also when given by path
        except FileNotFoundError:
            r.summary["missing_arms"].append(spec)
            r.line(f"  {spec}: no logs in {path}; left out of what needs it")
            continue
        arms[spec] = arm
        have = sum(c in arm.nmsle for c in cells)
        r.summary["arms"][spec] = {"path": str(path), "kind": arm.kind, "logs": have}
        r.line(f"  {spec}: {have} of {len(cells)} cells have a log ({arm.kind}, {path})")

    # Pass rates over every cell
    r.line(f"\nPass rates over all {len(cells)} cells (RMSLE < 0.05), with 95% world-bootstrap CI")
    r.summary["pass_rates"] = {}
    for name, arm in arms.items():
        if arm.passed is None:
            r.line(f"  {name}: no passes in its logs; left out")
            continue
        passed = pass_values(arm, cells, pass_budgets)
        est = aggregate_pass(passed, [w for w, _ in cells], pass_budgets, **boot)
        rows: dict[int, dict[str, Any]] = {}
        parts = []
        for j, b in enumerate(pass_budgets):
            in_canon = [i for i, (w, _) in enumerate(cells) if w in canonical]
            in_comp = [i for i, (w, _) in enumerate(cells) if w in compound]
            rows[b] = {
                "passed": int(passed[:, j].sum()),
                "cells": len(cells),
                "rate": est.at(b),
                "canonical": [int(passed[in_canon, j].sum()), len(in_canon)],
                COMPOUND: [int(passed[in_comp, j].sum()), len(in_comp)],
            }
            paper = PAPER_PASS_RATE.get((name, b))
            parts.append(
                f"B={b}: {int(passed[:, j].sum())}/{len(cells)} = {_pct(est.at(b))}"
                f" [canonical {rows[b]['canonical'][0]}/{rows[b]['canonical'][1]}, "
                f"compound {rows[b][COMPOUND][0]}/{rows[b][COMPOUND][1]}]"
                + (f" (paper {paper}%)" if paper is not None else "")
            )
        r.summary["pass_rates"][name] = rows
        r.line(f"  {name}:")
        for part in parts:
            r.line(f"    {part}")

    # The constants of the true form, in the canonical worlds
    _constants(r, arms, cells, canonical, fig2a_budgets)

    figures: dict[str, Path] = {}

    # Fig. 2a
    present = [a for a in fig2a if a in arms]
    r.line("\nFig. 2a: nMSLE against B")
    if not present:
        r.line(f"  none of the arms {list(fig2a)} has logs; not drawn")
    else:
        group = [arms[a] for a in present]
        shown = {a.name: evaluated_budgets(a, fig2a_budgets) for a in group}
        for a in group:
            if not shown[a.name]:
                r.line(f"  {a.name}: evaluated at none of B = {list(fig2a_budgets)}; left out")
        group = [a for a in group if shown[a.name]]
        common = cohort(group, cells, fig2a_budgets)
        nw = len({w for w, _ in common})
        r.line(
            f"  cohort: {len(common)} of {len(cells)} cells in {nw} worlds, where every arm shown "
            f"({', '.join(a.name for a in group)}) has a finite nMSLE at every B it was evaluated "
            + (
                "at (the paper's rule, the SciLab arm being among them; its own cohort is 115 "
                "cells in 54 worlds: spec §7)"
                if FIG2A_CONTRAST[1] in shown and shown[FIG2A_CONTRAST[1]]
                else "at (not the paper's 115 cells in 54 worlds, which the SciLab arm defines: "
                "spec §7)"
            )
        )
        series = []
        styles = styles_for([a.name for a in group])
        r.summary["fig2a"] = {
            "cells": len(common),
            "worlds": nw,
            "curves": {},
            "arms": [a.name for a in group],  # those that define the cohort
            "cohort": [list(c) for c in common],
        }
        if common:
            cw = [w for w, _ in common]
            for a in group:
                est = aggregate_nmsle(
                    nmsle_values(a, common, shown[a.name]), cw, shown[a.name], **boot
                )
                series.append(Series(FIG2A_LABELS.get(a.name, a.name), est, styles[a.name]))
                r.summary["fig2a"]["curves"][a.name] = est.to_dict()
                r.line(
                    f"  {a.name}: "
                    + "; ".join(f"B={b} {_ci(est.at(b), '.3g')}" for b in est.budgets)
                )
            for fmt in formats:
                figures[f"fig2a.{fmt}"] = plot_fig2a(
                    series, out / f"fig2a.{fmt}", n_cells=len(common)
                )
        else:
            r.line("  the cohort is empty; not drawn")
        _fig2a_contrast(r, arms, cells, ratio, boot)

    # Fig. 2b
    r.line("\nFig. 2b: posterior storyboard")
    if storyboard_cell is None:
        r.line("  not asked for")
    else:
        arm_name, world, cell_seed = storyboard_cell
        if arm_name not in arms or not arms[arm_name].run_logs or arms[arm_name].passed is None:
            r.line(f"  {arm_name}: no run logs; not drawn")
        else:
            try:
                log = load_run_log(arms[arm_name].path, world, cell_seed)
            except FileNotFoundError as e:
                r.line(f"  {e}; not drawn")
            else:
                board = storyboard(log, storyboard_budgets)
                r.summary["fig2b"] = {
                    "arm": arm_name,
                    "world": world,
                    "seed": cell_seed,
                    "budgets": list(board.budgets),
                    "laws": list(board.laws),
                    "expansions": board.expansions,
                    "pool_size": list(board.pool_size),
                    "nmsle": list(board.nmsle),
                }
                exp = ", ".join(f"B={b} (+{k})" for b, k in board.expansions.items()) or "none"
                r.line(
                    f"  {arm_name} {world} s{cell_seed}, B={board.budgets[0]}..{board.budgets[-1]}:"
                    f" expansions {exp}; pool {list(board.pool_size)}"
                )
                title = f"{world} · seed {cell_seed} · {arm_name}"
                for fmt in formats:
                    figures[f"fig2b.{fmt}"] = plot_storyboard(
                        board, out / f"fig2b.{fmt}", title=title
                    )

    # Fig. 6 and the hybrid-fixed contrasts
    a_name, b_name = fig6
    r.line(f"\nFig. 6: {a_name} against {b_name}")
    if a_name not in arms or b_name not in arms:
        lacking = [n for n in fig6 if n not in arms]
        r.line(f"  no logs for {', '.join(lacking)}; not drawn")
    elif arms[a_name].passed is None or arms[b_name].passed is None:
        r.line("  both arms need run logs with passes; not drawn")
    else:
        a, b = arms[a_name], arms[b_name]
        r.summary["fig6"] = _fig6(
            r, a, b, cells, control_budgets, headline_budget, compound, ratio, boot, out, formats
        )
        figures.update(r.summary["fig6"].pop("figures"))

    # Fig. 7
    r.line("\nFig. 7: CMA-ES against random design, per backend")
    r.summary["fig7"] = _fig7(
        r, arms, fig7, cells, control_budgets, headline_budget, ratio, boot, out, formats
    )
    figures.update(r.summary["fig7"].pop("figures"))

    # The LLM figure, when asked for
    if llms:
        r.line("\nLLMs: the hybrid arm per LLM")
        r.summary["llms"] = _llms(r, arms, llms, cells, llm_budgets, boot, out, formats)
        figures.update(r.summary["llms"].pop("figures"))

    r.summary["figures"] = {k: str(v) for k, v in figures.items()}
    if figures:
        r.line("\nFigures: " + ", ".join(str(p) for p in figures.values()))
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.txt").write_text("\n".join(r.summary["text"]) + "\n")
    (out / "summary.json").write_text(json.dumps(_strict(r.summary), indent=2) + "\n")
    return r.summary


def _constants(
    r: "_Report",
    arms: Mapping[str, ArmLogs],
    cells: Sequence[Cell],
    canonical: set[str],
    shown: Sequence[int],
) -> None:
    """How close the fitted constants of the true form are to the benchmark's, for each arm
    with run logs, over the canonical cells of the grid (D30). The summary holds every budget
    of the logs; the lines, the budgets of `shown`."""
    r.summary["constants"] = {}
    canon = [c for c in cells if c[0] in canonical]
    with_pools = {
        name: arm for name, arm in arms.items() if arm.run_logs and arm.passed is not None
    }
    if not canon or not with_pools:
        return
    r.line(
        f"\nConstants of the true form, {len(canon)} canonical cells: "
        "|fitted - true| / true, where that law is in the pool"
    )
    for name, arm in with_pools.items():
        fits = {
            c: constant_fits(load_run_log(arm.path, *c)) if c in arm.nmsle else [] for c in canon
        }
        budgets = sorted({f.budget for rows in fits.values() for f in rows})
        stats = summarise_constants(fits, budgets)
        r.summary["constants"][name] = {"cells": len(canon), "budgets": budgets, **stats}
        if not budgets:
            r.line(f"  {name}: the true form is in no pool")
            continue
        r.line(f"  {name}:")
        for b in shown:
            if b not in budgets:
                continue
            j = budgets.index(b)
            r.line(
                f"    B={b}: in the pool of {stats['in_pool'][j]}/{len(canon)} cells, with the "
                f"largest weight in {stats['top'][j]}; {stats['n'][j]} constants: median "
                f"{stats['median'][j]:.2%}, 90th percentile {stats['p90'][j]:.2%}, "
                f"largest {stats['max'][j]:.2%}"
            )


def _fig2a_contrast(
    r: "_Report",
    arms: Mapping[str, ArmLogs],
    cells: Sequence[Cell],
    ratio: RatioMethod,
    boot: dict[str, Any],
) -> None:
    """The paired hybrid/SciLab nMSLE ratio at B = 20 and 25, next to the paper's (App. B.4)."""
    a_name, b_name = FIG2A_CONTRAST
    if a_name not in arms or b_name not in arms:
        return
    a, b = arms[a_name], arms[b_name]
    out: dict[str, Any] = {}
    for budget in FIG2A_CONTRAST_BUDGETS:
        if not evaluated_budgets(a, [budget]) or not evaluated_budgets(b, [budget]):
            r.line(
                f"  nMSLE ratio {a_name}/{b_name} at B={budget}: not evaluated in both; left out"
            )
            continue
        pair = cohort([a, b], cells, [budget])
        if not pair:
            r.line(f"  nMSLE ratio {a_name}/{b_name} at B={budget}: no cell finite in both")
            continue
        rat = paired_ratio(
            nmsle_values(a, pair, [budget]),
            nmsle_values(b, pair, [budget]),
            [w for w, _ in pair],
            [budget],
            method=ratio,
            **boot,
        )
        r.line(
            f"  nMSLE ratio {a_name}/{b_name} at B={budget} ({ratio}, {len(pair)} cells finite "
            f"in both): {_ci(rat.at(budget), '.3g')}; "
            f"paper {_ci(PAPER_RATIO_HYBRID_SCILAB[budget], '.3g')}"
        )
        out[str(budget)] = rat.to_dict()
    if out:
        r.summary.setdefault("fig2a", {})["ratio_hybrid_scilab"] = out


def _strict(obj: Any) -> Any:
    """`obj` as strict JSON values: numpy scalars as Python ones, tuples as lists, and a non-finite
    float as the string "inf", "-inf" or "nan", as in a run log (`mda.run`)."""
    if isinstance(obj, np.integer | np.floating):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _strict(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_strict(v) for v in obj]
    return obj


def _shown(r: _Report, arm: ArmLogs, budgets: Sequence[int]) -> tuple[int, ...]:
    """The budgets of a figure at which `arm` is drawn: those of `budgets` at which it was
    evaluated in some cell (D23). A line says so when they are not all of them, as for an arm run
    with fewer experiments than the figure shows."""
    at = evaluated_budgets(arm, budgets)
    if not at:
        r.line(f"  {arm.name}: evaluated at none of B = {_span(budgets)}; not drawn")
    elif len(at) < len(budgets):
        r.line(f"  {arm.name}: evaluated at B = {_span(at)} only; drawn there")
    return at


def _fig6(
    r: _Report,
    a: ArmLogs,
    b: ArmLogs,
    cells: list[Cell],
    budgets: Sequence[int],
    headline: int,
    compound: set[str],
    ratio: RatioMethod,
    boot: dict[str, Any],
    out: Path,
    formats: Sequence[str],
) -> dict[str, Any]:
    styles = styles_for([a.name, b.name])
    result: dict[str, Any] = {"figures": {}}
    worlds = [w for w, _ in cells]
    shown = [_shown(r, arm, budgets) for arm in (a, b)]
    common = cohort([a, b], cells, budgets)
    nw = len({w for w, _ in common})
    if any(shown):
        r.line(
            f"  nMSLE cohort: {len(common)} of {len(cells)} cells in {nw} worlds, finite in both "
            f"arms at every B in {budgets[0]}..{budgets[-1]} at which the arm was evaluated"
        )
    nmsle_series, pass_series = [], []
    for arm, at in zip((a, b), shown, strict=True):
        if not at:
            continue
        label = FIG6_LABELS.get(arm.name, arm.name)
        if common:
            est = aggregate_nmsle(nmsle_values(arm, common, at), [w for w, _ in common], at, **boot)
            nmsle_series.append(Series(label, est, styles[arm.name]))
            result[f"nmsle_{arm.name}"] = est.to_dict()
        pr = aggregate_pass(pass_values(arm, cells, at), worlds, at, **boot)
        pass_series.append(Series(label, pr, styles[arm.name]))
        result[f"pass_{arm.name}"] = pr.to_dict()

    # The contrasts at the headline budget: over all worlds and over the compound ones. There is
    # none where an arm was not evaluated: its pass rate of 0 would be a run that stopped earlier
    subsets: tuple[str, ...] = ("all", COMPOUND)
    lacking = [arm.name for arm in (a, b) if not evaluated_budgets(arm, [headline])]
    if lacking:
        r.line(f"  no contrast at B={headline}: {' and '.join(lacking)} not evaluated there")
        subsets = ()
    for subset in subsets:
        sub = [c for c in cells if subset == "all" or c[0] in compound]
        if not sub:
            continue
        diff = pass_difference(
            pass_values(a, sub, [headline]),
            pass_values(b, sub, [headline]),
            [w for w, _ in sub],
            [headline],
            **boot,
        )
        ours = (a.name, b.name) == FIG6_ARMS and headline == HEADLINE_BUDGET  # as the paper's
        paper = PAPER_PASS_DIFFERENCE[subset] if ours else None
        r.line(
            f"  pass rate {a.name} minus {b.name} at B={headline}, {subset} worlds "
            f"({len(sub)} cells): {_points(diff.at(headline))}"
            + (f"; paper {paper[0]:+.1f} ({paper[1]:+.1f} to {paper[2]:+.1f})" if paper else "")
        )
        result[f"pass_difference_{subset}"] = diff.to_dict()
        pair = cohort([a, b], sub, [headline])
        if pair:
            rat = paired_ratio(
                nmsle_values(a, pair, [headline]),
                nmsle_values(b, pair, [headline]),
                [w for w, _ in pair],
                [headline],
                method=ratio,
                **boot,
            )
            paper = PAPER_RATIO_HYBRID_FIXED[subset] if ours else None
            r.line(
                f"  nMSLE ratio {a.name}/{b.name} at B={headline} ({ratio}), {subset} worlds "
                f"({len(pair)} cells finite in both): {_ci(rat.at(headline), '.3g')}"
                + (f"; paper {_ci(paper, '.3g')}" if paper else "")
            )
            result[f"ratio_{subset}"] = rat.to_dict()
    if pass_series:
        for fmt in formats:
            result["figures"][f"fig6.{fmt}"] = plot_fig6(
                nmsle_series, pass_series, out / f"fig6.{fmt}"
            )
    return result


def _llms(
    r: _Report,
    arms: Mapping[str, ArmLogs],
    names: Sequence[str],
    cells: list[Cell],
    budgets: Sequence[int],
    boot: dict[str, Any],
    out: Path,
    formats: Sequence[str],
) -> dict[str, Any]:
    """The LLM figure: each arm's nMSLE on the cells where every arm drawn is finite at every
    budget shown, aggregated as in Fig. 2a, and its pass rate over the whole grid."""
    result: dict[str, Any] = {"figures": {}, "arms": [], "labels": {}}
    lacking = [n for n in names if n not in arms]
    if lacking:
        r.line(f"  no logs for {', '.join(lacking)}; left out")
    shown = {n: _shown(r, arms[n], budgets) for n in names if n in arms}
    present = [n for n in shown if shown[n]]
    if not present:
        r.line("  no arm to draw; not drawn")
        return result
    group = [arms[n] for n in present]
    styles = styles_for(present)
    labels = {n: llm_label(arms[n].path) for n in present}
    result["arms"], result["labels"] = present, labels
    common = cohort(group, cells, budgets)
    nw = len({w for w, _ in common})
    result["cells"], result["worlds"] = len(common), nw
    r.line(
        f"  nMSLE cohort: {len(common)} of {len(cells)} cells in {nw} worlds, finite in every "
        "arm drawn at every B at which the arm was evaluated"
    )
    worlds = [w for w, _ in cells]
    nmsle_series, pass_series = [], []
    for n in present:
        arm, at = arms[n], shown[n]
        r.line(f"  {n} ({labels[n]}):")
        if common:
            est = aggregate_nmsle(nmsle_values(arm, common, at), [w for w, _ in common], at, **boot)
            nmsle_series.append(Series(labels[n], est, styles[n]))
            result[f"nmsle_{n}"] = est.to_dict()
            r.line("    nMSLE: " + "; ".join(f"B={b} {_ci(est.at(b), '.3g')}" for b in at))
        if arm.passed is None:
            r.line("    no passes in its logs")
            continue
        pr = aggregate_pass(pass_values(arm, cells, at), worlds, at, **boot)
        pass_series.append(Series(labels[n], pr, styles[n]))
        result[f"pass_{n}"] = pr.to_dict()
        r.line("    pass rate: " + "; ".join(f"B={b} {_pct(pr.at(b))}" for b in at))
    if nmsle_series or pass_series:
        for fmt in formats:
            result["figures"][f"llms.{fmt}"] = plot_llms(
                nmsle_series, pass_series, out / f"llms.{fmt}"
            )
    return result


def _fig7(
    r: _Report,
    arms: dict[str, ArmLogs],
    backends: Sequence[tuple[str, str, str]],
    cells: list[Cell],
    budgets: Sequence[int],
    headline: int,
    ratio: RatioMethod,
    boot: dict[str, Any],
    out: Path,
    formats: Sequence[str],
) -> dict[str, Any]:
    result: dict[str, Any] = {"figures": {}, "backends": {}}
    present = []
    for label, cma, rnd in backends:
        lacking = [n for n in (cma, rnd) if n not in arms]
        if len(lacking) == 2:
            r.line(f"  {label}: no logs for {cma} or {rnd}; left out")
            continue
        if lacking:
            r.line(f"  {label}: no logs for {lacking[0]}; only one panel drawn")
        present.append((label, cma, rnd))
    if not present:
        r.line("  no backend has logs; not drawn")
        return result
    names = list(dict.fromkeys(n for _, *pair in present for n in pair if n in arms))
    shown = {n: _shown(r, arms[n], budgets) for n in names}
    if not any(shown.values()):
        r.line(f"  no arm was evaluated at B = {_span(budgets)}; not drawn")
        return result
    common = cohort([arms[n] for n in names], cells, budgets)
    nw = len({w for w, _ in common})
    r.line(
        f"  cohort: {len(common)} of {len(cells)} cells in {nw} worlds, finite in every arm "
        f"drawn at every B in {budgets[0]}..{budgets[-1]} at which the arm was evaluated; lines "
        "are geometric means over cells (Fig. 7 caption)"
    )
    if not common:
        r.line("  the cohort is empty; not drawn")
        return result
    cw = [w for w, _ in common]
    styles = styles_for([label for label, *_ in present])
    panels: dict[str, list[Series]] = {"cma": [], "random": []}
    for label, cma, rnd in present:
        entry: dict[str, Any] = {"cma": cma, "random": rnd}
        for panel, name in (("cma", cma), ("random", rnd)):
            at = shown.get(name, ())
            if at:
                est = aggregate_nmsle(
                    nmsle_values(arms[name], common, at), cw, at, how="cell", **boot
                )
                panels[panel].append(Series(FIG7_LABELS.get(label, label), est, styles[label]))
                entry[panel + "_curve"] = est.to_dict()
        if cma in arms and rnd in arms:
            lacking = [n for n in (cma, rnd) if not evaluated_budgets(arms[n], [headline])]
            if lacking:
                r.line(
                    f"  {label}: no ratio at B={headline}: {' and '.join(lacking)} not evaluated "
                    "there"
                )
            pair = [] if lacking else cohort([arms[cma], arms[rnd]], cells, [headline])
            if pair:
                rat = paired_ratio(
                    nmsle_values(arms[cma], pair, [headline]),
                    nmsle_values(arms[rnd], pair, [headline]),
                    [w for w, _ in pair],
                    [headline],
                    method=ratio,
                    **boot,
                )
                # The paper's number is at its own budget: beside another it would mislead
                paper = PAPER_RATIO_CMA_RANDOM.get(label) if headline == HEADLINE_BUDGET else None
                r.line(
                    f"  {label}: nMSLE ratio {cma}/{rnd} at B={headline} ({ratio}, {len(pair)} "
                    f"cells finite in both): {_ci(rat.at(headline), '.3g')}"
                    + (f"; paper {_ci(paper, '.3g')}" if paper else "")
                )
                entry["ratio"] = rat.to_dict()
        result["backends"][label] = entry
    result["cells"], result["worlds"] = len(common), nw
    for fmt in formats:
        result["figures"][f"fig7.{fmt}"] = plot_fig7(
            panels["cma"], panels["random"], out / f"fig7.{fmt}"
        )
    return result
