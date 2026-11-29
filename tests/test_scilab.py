import contextlib
import io
import json
import os
import shutil
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import sympy

import mda.cli
import mda.scilab
from mda._vendor.autoscilab.data.store import ExperimentStore
from mda._vendor.autoscilab.equation_learner.learner import (
    EquationLearner,
    _exponent_range_from_slopes,
)
from mda._vendor.autoscilab.llm.prompts import SYSTEM_PROMPT, LLMProposal, SearchRegion
from mda._vendor.autoscilab.oracle.base import OracleResult
from mda.analysis import load_arm, report
from mda.bench import BOUNDS, INPUT_NAMES, World, WorldSpec
from mda.config import DEFAULTS, SCILAB_DEFAULTS, MDAConfig, ScilabConfig
from mda.grid import MANIFEST, CellContext, GridError, cell_path
from mda.llm import FakeLLM, LLMError, Pricing, Rates, Reply, Request, StopReason, Usage
from mda.metrics import nmsle, rmsle
from mda.run import RunLog, query_set
from mda.scilab import (
    GOAL,
    HIDDEN_WORLD,
    PROPOSAL_SCHEMA,
    SCHEMA,
    CommonValidationLearner,
    PySRError,
    ScilabArm,
    ScilabCall,
    ScilabClient,
    ScilabEvaluation,
    ScilabLog,
    ScilabLoop,
    ScilabOracle,
    ScilabReplyError,
    constant_candidate,
    constant_law,
    discovery_config,
    evaluate_law,
    predict_law,
    run_budget,
    run_scilab_cell,
    run_scilab_grid,
    scilab_job,
    selector_seed,
    trace_path,
    validation_rows,
)

ROOT = Path(__file__).resolve().parents[1]
C0, C10 = "c0_michaelis_menten", "c10_mm_competitive_arrhenius"
# Priced, so that the manifest's totals show
PRICE = Pricing(Rates(1.0, 2.0, 0.0, 0.0))
USAGE = Usage(input_tokens=1000, output_tokens=500)  # $0.002 per reply at PRICE


# PySR, faked: no test needs Julia but the last one


class FakeRegressor:
    """Stands in for `pysr.PySRRegressor`: it "finds" y = c * x0, x0 being the first column it
    is given, and records how it was built and what it was fitted on."""

    fitted: list["FakeRegressor"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fit(self, X, y):
        self.columns, self.n = list(X.columns), len(X)
        x0 = np.asarray(X.iloc[:, 0], dtype=float)
        self.c = float(np.sum(x0 * y) / np.sum(x0 * x0))
        FakeRegressor.fitted.append(self)
        return self

    def predict(self, X):
        return self.c * np.asarray(X.iloc[:, 0], dtype=float)

    def sympy(self):
        return sympy.Float(self.c) * sympy.Symbol(self.columns[0])


def install_fake_pysr() -> None:
    module = types.ModuleType("pysr")
    module.PySRRegressor = FakeRegressor  # ty: ignore[missing-attribute]
    sys.modules["pysr"] = module


@contextlib.contextmanager
def fake_pysr_installed():
    before = sys.modules.get("pysr")
    install_fake_pysr()
    FakeRegressor.fitted = []
    try:
        yield
    finally:
        if before is None:
            sys.modules.pop("pysr", None)
        else:
            sys.modules["pysr"] = before


@pytest.fixture(autouse=True)
def fake_pysr():
    with fake_pysr_installed():
        yield


# The LLM, scripted

FULL = {name: [float(lo), float(hi)] for name, (lo, hi) in zip(INPUT_NAMES, BOUNDS, strict=True)}
MM = "C0 * Enz * C_A / (C1 + C_A)"
COMPETITIVE = "C0 * Enz * C_A / (C1 * (1 + C_I / C2) + C_A)"
# The law of c10_mm_competitive_arrhenius
TRUE_C10 = "C0 * exp(-C1 * (1/T - 1/310.0)) * Enz * C_A / (C2 * (1 + C_I / C3) + C_A)"
ARBITRATION = "single integer"  # words of the system prompt of upstream's arbitration call


def proposal(**changes) -> str:
    d = {
        "reasoning": "scripted",
        "hypothesis": MM,
        "search_regions": [
            {"bounds": FULL, "n_experiments": 5, "priority": "high", "rationale": "everywhere"}
        ],
        "phase": "discovery",
        "confidence": 0.5,
        "done": False,
        "alternate_hypotheses": [COMPETITIVE, TRUE_C10],
    }
    return json.dumps(d | changes)


def answer(request: Request) -> str:
    """Three hypotheses, the world's law among them, and the first candidate at arbitration."""
    return "0" if ARBITRATION in request.system else proposal()


def light(request: Request) -> str:
    """One hypothesis and no alternative: the fastest run, with nothing to disagree about."""
    return "0" if ARBITRATION in request.system else proposal(alternate_hypotheses=[])


def priced(request: Request) -> Reply:
    return Reply(text=light(request), stop_reason=StopReason.END_TURN, usage=USAGE, model="fake")


def unusable(reason: StopReason = StopReason.MAX_TOKENS) -> Reply:
    return Reply(text='{"reasoning": "cut', stop_reason=reason, usage=Usage(), model="fake")


def proposals(llm: FakeLLM) -> list[Request]:
    return [r for r in llm.requests if ARBITRATION not in r.system]


SMALL = replace(SCILAB_DEFAULTS, budgets=(5, 10, 15))
ONE = replace(SCILAB_DEFAULTS, budgets=(5,), pysr_iterations=3)


@pytest.fixture(scope="module")
def cell() -> tuple[ScilabLog, FakeLLM, str, list[FakeRegressor]]:
    """One cell of c10 at budgets 5, 10 and 15, with its LLM, its trace and its PySR fits."""
    llm, trace = FakeLLM(answer), io.StringIO()
    with fake_pysr_installed():
        log = run_scilab_cell(C10, 0, llm, call_prefix="scilab/c10/s0", scilab=SMALL, trace=trace)
        fits = list(FakeRegressor.fitted)
    return log, llm, trace.getvalue(), fits


# Settings


def test_defaults_are_the_paper_s_runs():
    # App. B.3: the pipeline at each budget B in 5..25, one final 800-iteration PySR fit, the
    # common-validation selector; D25 (batches of 5), D27 (3 attempts), D28 (the world hidden)
    c = SCILAB_DEFAULTS
    assert c.budgets == (5, 10, 15, 20, 25)
    assert (c.batch_size, c.pysr_iterations, c.selector) == (5, 800, "common-validation")
    assert (c.attempts, c.show_world) == (3, False)
    assert ScilabConfig() == c
    assert ScilabConfig.from_dict(c.to_dict()) == c
    assert ScilabConfig.from_dict({}) == c
    # The baseline's settings are its own: none is an `MDAConfig` field, whose hash they
    # would change
    assert not set(c.to_dict()) & set(DEFAULTS.to_dict())


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"budgets": ()}, "budgets"),
        ({"budgets": (10, 5)}, "increase"),
        ({"budgets": (5, 5)}, "increase"),
        ({"budgets": (3, 5)}, "at least 5"),
        ({"batch_size": 0}, "batch_size"),
        ({"pysr_iterations": 0}, "pysr_iterations"),
        ({"attempts": 0}, "attempts"),
    ],
)
def test_invalid_settings_are_refused(fields, message):
    with pytest.raises(ValueError, match=message):
        ScilabConfig(**fields)


def test_unknown_setting_is_refused():
    with pytest.raises(TypeError):
        ScilabConfig.from_dict({"n_query": 60})


def test_run_settings_are_upstream_s_runner_with_the_paper_s_changes():
    cfg = discovery_config(C10, 15, SCILAB_DEFAULTS, DEFAULTS)
    # Upstream's ChemBench budget runner
    assert (cfg.max_experiments_per_iter, cfg.pysr_n_iterations) == (5, 800)
    assert (cfg.policy, cfg.acquisition, cfg.eq_learner_every) == ("families_v3", "ei", 20)
    assert (cfg.use_domain_tags, cfg.hypothesis_grammar_source) == (False, "universal")
    assert (cfg.ensemble_mode, cfg.strong_model, cfg.confidence_threshold) == (False, None, 1.1)
    # The paper's (App. B.3, App. G.1), and the benchmark's setting (spec §1)
    assert cfg.goal == GOAL
    assert GOAL == "Discover the governing rate law for this enzyme-catalyzed biochemical reaction."
    assert (cfg.iterative_refinement_enabled, cfg.mid_run_gt_eval) == (False, False)
    assert (cfg.budget, cfg.difficulty, cfg.noise_level, cfg.law_version) == (
        15,
        "medium",
        0.01,
        "v0",
    )
    # Ours: the model and its token cap are the arm's, and the world is not named (D28)
    assert (cfg.llm_model, cfg.max_completion_tokens) == (DEFAULTS.llm_model, 16_000)
    assert cfg.domain_id == HIDDEN_WORLD
    shown = discovery_config(C10, 15, replace(SCILAB_DEFAULTS, show_world=True), DEFAULTS)
    assert shown.domain_id == C10
    other = replace(SCILAB_DEFAULTS, batch_size=4, pysr_iterations=40)
    cfg = discovery_config(C10, 15, other, replace(DEFAULTS, llm_model="m", llm_max_tokens=9))
    assert (cfg.max_experiments_per_iter, cfg.pysr_n_iterations) == (4, 40)
    assert (cfg.llm_model, cfg.max_completion_tokens) == ("m", 9)


# The oracle


def test_oracle_is_the_paper_s_setting_and_gives_no_ground_truth():
    oracle = ScilabOracle(C10)
    world = World(WorldSpec(C10))
    x = dict(zip(INPUT_NAMES, [1.0, 2.0, 3.0, 4.0, 0.5, 300.0, 7.0], strict=True))
    assert oracle.run(x).measurement == world.observe(np.array(list(x.values())))
    truth = world.oracle.get_ground_truth_law_str()
    assert np.isfinite(world.oracle.evaluate_law(truth)["rmsle"])  # the benchmark's would score
    result = oracle.evaluate_law(truth)
    assert np.isnan(result["rmsle"]) and result["exact_accuracy"] == 0.0
    assert "disabled" in result["error"] and oracle.n_evaluations == 1


def test_oracle_hides_the_world_unless_shown():
    hidden, shown = ScilabOracle(C10), ScilabOracle(C10, show_world=True)
    assert (hidden.domain, hidden.domain_tags) == (HIDDEN_WORLD, [])
    assert shown.domain == C10 and shown.domain_tags
    # The universal grammar names every mechanism family, and so not this world's
    for oracle in (hidden, shown):
        text = oracle.param_description
        assert "mechanism unknown" in text and "Enzyme kinetic mechanism families" in text
        assert C10 not in text


# Laws

TWO_ROWS = np.array([[2.0, 0.0, 1.0, 0.0, 3.0, 310.0, 7.0], [4.0, 1.0, 1.0, 0.0, 1.0, 300.0, 7.0]])
SIGNATURE = f"def discovered_law({', '.join(INPUT_NAMES)}):\n"


def test_predict_law_runs_a_law_as_the_benchmark_would():
    law = SIGNATURE + "    return math.sqrt(C_A) * Enz\n"
    np.testing.assert_allclose(predict_law(law, TWO_ROWS), [np.sqrt(2.0) * 3.0, 2.0])
    np.testing.assert_allclose(
        predict_law(SIGNATURE + "    return np.exp(C_I)\n", TWO_ROWS), [1.0, np.e]
    )
    assert constant_law(0.25) == SIGNATURE + "    return 0.25\n"
    np.testing.assert_allclose(predict_law(constant_law(0.25), TWO_ROWS), [0.25, 0.25])


@pytest.mark.parametrize(
    "body",
    [
        "return (C_I - 0.5) ** 0.5",  # complex at C_I = 0, real at C_I = 1
        "return math.log(C_I)",  # a domain error at C_I = 0
        "return 1.0 / C_I",  # a division by zero at C_I = 0
    ],
)
def test_law_that_fails_at_a_condition_is_nan_there_only(body):
    pred = predict_law(SIGNATURE + f"    {body}\n", TWO_ROWS)
    assert np.isnan(pred[0]) and np.isfinite(pred[1])


@pytest.mark.parametrize(
    "law",
    ["def discovered_law(:\n", "def another(C_A):\n    return 1.0\n", "raise RuntimeError\n"],
)
def test_law_that_cannot_be_compiled_predicts_nothing(law):
    assert np.isnan(predict_law(law, np.ones((3, 7)))).all()


def test_evaluate_law_scores_as_an_mda_step_is_scored():
    world = World(WorldSpec(C0))
    queries = query_set(world, 3)
    truth = world.oracle.get_ground_truth_law_str()
    exact = evaluate_law(truth, world, queries)
    assert exact.rmsle < 1e-9 and exact.nmsle < 1e-9 and exact.passed
    X_test = world.heldout(42, 1000)
    scored = evaluate_law(SIGNATURE + "    return 0.5 * C_A\n", world, queries)
    assert scored.rmsle == rmsle(0.5 * X_test[:, 0], world.truth(X_test))
    assert scored.nmsle == nmsle(0.5 * queries[:, 0], world.truth(queries))
    assert not scored.passed
    # No law, and a law that cannot be evaluated somewhere on the test grid: failures
    failure = ScilabEvaluation(float("inf"), float("inf"), False)
    assert evaluate_law(None, world, queries) == failure
    assert evaluate_law("nonsense", world, queries) == failure
    assert evaluate_law(SIGNATURE + "    return (C_I - 25.0) ** 0.5\n", world, queries) == failure


# The validation split


def test_validation_rows_are_the_paper_s_count_drawn_as_upstream_draws():
    # App. B.3: max(2, floor(0.2 B)) validation observations
    budgets = (5, 10, 15, 20, 25)
    assert [int(validation_rows(n).sum()) for n in budgets] == [2, 2, 3, 4, 5]
    assert [int(validation_rows(n, "original").sum()) for n in budgets] == [1, 2, 3, 4, 5]
    for n in (10, 25):
        upstream = np.random.default_rng(42).choice(n, max(1, int(0.2 * n)), replace=False)
        assert sorted(np.flatnonzero(validation_rows(n))) == sorted(upstream)
        np.testing.assert_array_equal(validation_rows(n), validation_rows(n))


# The common-validation selector


def saturating_store(n: int = 10, seed: int = 0) -> tuple[ExperimentStore, ScilabOracle]:
    """`n` observations of 5 Enz C_A / (2 + C_A) with 1% noise, every input positive, so that a
    power law can be fitted to them."""
    rng = np.random.default_rng(seed)
    oracle = ScilabOracle(C0)
    store = ExperimentStore(HIDDEN_WORLD, list(INPUT_NAMES))
    for _ in range(n):
        x = [float(np.exp(rng.uniform(np.log(max(lo, 0.05)), np.log(hi)))) for lo, hi in BOUNDS]
        rate = 5.0 * x[4] * x[0] / (2.0 + x[0]) * (1 + 0.01 * rng.standard_normal())
        store.add(OracleResult(dict(zip(INPUT_NAMES, x, strict=True)), rate, HIDDEN_WORLD, 0.01))
    return store, oracle


def test_upstream_s_selector_prefers_a_power_law_that_memorises_its_training_rows():
    """The defect the paper corrects (App. B.3): with 10 observations the prefit, seven exponents
    and an intercept on eight training rows, scores a training R² of 1, which upstream compares
    with the other candidates' validation R²."""
    store, oracle = saturating_store()
    best = EquationLearner(oracle, n_iterations=5).fit(
        store, GOAL, MM, n_bootstrap=0, skeleton_families=[MM]
    )
    assert best is not None and "^" in best.skeleton_str  # the power law
    assert best.r2 > 0.999999
    X, y = store.to_arrays()
    val = validation_rows(len(X), "original")
    assert EquationLearner._r2(y[val], predict_law(best.law_str, X[val])) < 0.9


def test_common_validation_scores_every_candidate_on_the_same_rows():
    store, oracle = saturating_store()
    learner = CommonValidationLearner(oracle, n_iterations=7)
    best = learner.fit(store, GOAL, MM, skeleton_families=[MM, COMPETITIVE])
    assert learner.sources == ["skeleton", "skeleton", "power-law", "pysr", "constant"]
    X, y = store.to_arrays()
    val = validation_rows(len(X))
    assert val.sum() == 2
    for eq in learner.candidates:
        pred = predict_law(eq.law_str, X[val])
        assert eq.r2 == EquationLearner._r2(y[val], pred)
        assert eq.rmsle == EquationLearner._rmsle(y[val], pred)
    # The saturating law is found, and the power law's exact fit of its training rows no
    # longer counts: its fitter reports 1, the validation rows do not
    assert best is learner.best and best in learner.skel_candidates
    assert best.r2 > 0.99 and best.r2 == max(c.r2 for c in learner.candidates)
    power = learner.candidates[2]
    fitter_r2 = learner.fitter_r2[2]
    assert fitter_r2 is not None and fitter_r2 > 0.999999 and power.r2 < best.r2
    assert learner.skel_candidates == learner.candidates[:2]
    # Every fit saw the training rows alone
    assert [m.n for m in FakeRegressor.fitted] == [8]
    assert power.n_data_points == 8 and learner.candidates[0].n_data_points == 8
    constant = learner.candidates[-1]
    assert predict_law(constant.law_str, X[:1])[0] == np.median(y[~val])


def test_current_hypothesis_is_the_first_skeleton_and_the_constant_is_the_training_median():
    store, oracle = saturating_store(15, seed=1)
    learner = CommonValidationLearner(oracle, n_iterations=7)
    learner.fit(store, GOAL, COMPETITIVE, skeleton_families=[MM])
    # The hypothesis is fitted too, ahead of the families, as upstream orders them
    assert learner.sources[:2] == ["skeleton", "skeleton"]
    assert "C_I" in learner.candidates[0].skeleton_str
    assert "C_I" not in learner.candidates[1].skeleton_str
    # ... unless the loop has none yet
    learner.fit(store, GOAL, "unknown", skeleton_families=[MM])
    assert learner.sources.count("skeleton") == 1
    learner.fit(store, GOAL, MM)  # and no skeleton without families, as in upstream
    assert "skeleton" not in learner.sources
    X, y = store.to_arrays()
    val = validation_rows(15)
    assert np.median(y[~val]) != np.median(y)
    assert predict_law(learner.candidates[-1].law_str, X[:1])[0] == np.median(y[~val])


def test_pysr_fit_has_upstream_s_settings():
    store, oracle = saturating_store(15)
    learner = CommonValidationLearner(oracle, n_iterations=7)
    learner.fit(store, GOAL, MM, n_iterations=33, relevant_vars=["C_A", "Enz"])
    (model,) = FakeRegressor.fitted
    assert model.kwargs["niterations"] == 33 and model.kwargs["populations"] == 20
    assert model.kwargs["binary_operators"] == ["+", "-", "*", "/", "^"]
    assert model.kwargs["unary_operators"] == ["sqrt", "log", "exp", "abs"]
    assert (model.kwargs["maxsize"], model.kwargs["random_state"]) == (25, 0)
    # The variable filter and upstream's constant column; 12 training rows of 15
    assert model.columns == ["C_A", "Enz", "euler_e"] and model.n == 12
    pysr = learner.candidates[learner.sources.index("pysr")]
    # The exported law takes all seven inputs, as the benchmark calls it
    assert pysr.law_str.startswith(SIGNATURE)
    # These rates span three decades, so PySR fitted log10(y), as upstream has it do, and the
    # law undoes the logarithm
    X, y = store.to_arrays()
    assert np.log10(y.max() / y.min()) > 3 and pysr.skeleton_str.startswith("10**(")
    np.testing.assert_allclose(predict_law(pysr.law_str, X), 10 ** (model.c * X[:, 0]), rtol=1e-6)
    learner.fit(store, GOAL, MM)  # the learner's own iterations, and every input
    assert FakeRegressor.fitted[-1].kwargs["niterations"] == 7
    assert FakeRegressor.fitted[-1].columns == [*INPUT_NAMES, "euler_e"]


def test_skeletons_are_fitted_from_five_observations():
    store, oracle = saturating_store(5)
    learner = CommonValidationLearner(oracle, n_iterations=7)
    learner.fit(store, GOAL, MM, skeleton_families=[MM])
    assert learner.sources[0] == "skeleton" and learner.candidates[0].n_data_points == 3
    # Upstream fits none below 10 observations
    upstream = EquationLearner(oracle, n_iterations=7)
    upstream.fit(store, GOAL, MM, n_bootstrap=0, skeleton_families=[MM])
    assert upstream.skel_candidates == []


def test_constant_is_the_law_when_nothing_else_can_be_scored():
    store, oracle = saturating_store(4)
    assert CommonValidationLearner(oracle).fit(store, GOAL, MM) is None  # as upstream: too few
    # Rates of zero everywhere: no power law, and a PySR law whose R² is undefined
    zeros = ExperimentStore(HIDDEN_WORLD, list(INPUT_NAMES))
    X, _ = saturating_store(6)[0].to_arrays()
    for row in X.tolist():
        zeros.add(OracleResult(dict(zip(INPUT_NAMES, row, strict=True)), 0.0, HIDDEN_WORLD, 0.0))
    learner = CommonValidationLearner(oracle, n_iterations=7)
    best = learner.fit(zeros, GOAL, "unknown")
    assert best is not None and learner.sources[-1] == "constant"
    assert predict_law(best.law_str, X).tolist() == [0.0] * 6
    # A constant whose validation R² is undefined ranks last, and is still a candidate
    last = constant_candidate(np.array([2.0, 4.0, 9.0]), X[:2], np.array([1.0, 1.0]), n_train=3)
    assert (last.r2, last.rmsle) == (-1e6, float("inf"))
    assert predict_law(last.law_str, X[:1])[0] == 4.0
    scored = constant_candidate(np.array([2.0, 4.0, 9.0]), X[:2], np.array([3.0, 5.0]), n_train=3)
    assert scored.r2 == 0.0 and scored.is_valid()


def store_of(X: np.ndarray, y: np.ndarray) -> ExperimentStore:
    store = ExperimentStore(HIDDEN_WORLD, list(INPUT_NAMES))
    for row, rate in zip(X.tolist(), y.tolist(), strict=True):
        store.add(OracleResult(dict(zip(INPUT_NAMES, row, strict=True)), rate, HIDDEN_WORLD, 0.01))
    return store


def power_law_inputs(learner: CommonValidationLearner) -> list[str]:
    """The inputs of the power-law candidate, read off its form `c * C_A^a * Enz^b`."""
    form = learner.candidates[learner.sources.index("power-law")].skeleton_str
    return [term.split("^")[0] for term in form.split(" * ")[1:]]


def test_power_law_prefit_sees_the_inputs_the_hypothesis_names():
    """Upstream's variable filter is applied before its prefit as before PySR."""
    store, oracle = saturating_store(15)
    learner = CommonValidationLearner(oracle, n_iterations=7)
    learner.fit(store, GOAL, MM, relevant_vars=["C_A", "Enz"])
    assert power_law_inputs(learner) == ["C_A", "Enz"]
    power = learner.candidates[learner.sources.index("power-law")]
    assert power.law_str.startswith(SIGNATURE)  # the law still takes all seven
    learner.fit(store, GOAL, MM)
    assert power_law_inputs(learner) == list(INPUT_NAMES)


def test_exponent_range_of_the_pysr_fit_is_drawn_from_the_training_rows():
    """Upstream bounds PySR's exponents by the log-log slopes of every observation, the
    validation rows among them. Here they are the training rows', as for everything fitted
    (D26)."""
    store, oracle = saturating_store(15)
    X, y = store.to_arrays()
    val = validation_rows(15)
    learner = CommonValidationLearner(oracle, n_iterations=7)
    learner.fit(store, GOAL, MM)
    ours = _exponent_range_from_slopes(store_of(X[~val], y[~val]), oracle)
    assert ours is not None and ours != _exponent_range_from_slopes(store, oracle)
    assert FakeRegressor.fitted[-1].kwargs["constraints"] == {"^": ours}
    # The three training rows of five observations are too few for slopes, so the range is the
    # one upstream reads off the hypothesis; upstream itself would take the five rows' slopes
    few, _ = saturating_store(5)
    learner.fit(few, GOAL, "C0 * Enz * C_A**2")
    assert FakeRegressor.fitted[-1].kwargs["constraints"] == {"^": (1.0, 3.0)}
    assert _exponent_range_from_slopes(few, oracle) not in (None, (1.0, 3.0))


class UnscoredLaw(FakeRegressor):
    """A fit whose exported law has no value at any condition, though the model predicts."""

    def sympy(self):
        return sympy.log(sympy.Symbol(self.columns[0]) - 1000)


class NoPredictions(FakeRegressor):
    def predict(self, X):
        raise ValueError("Failed to evaluate the expression")


class NoExport(FakeRegressor):
    def sympy(self):
        raise ValueError("no sympy form")


class BrokenFit(FakeRegressor):
    def fit(self, X, y):
        raise RuntimeError("Julia died")


def use_regressor(monkeypatch, regressor: type[FakeRegressor]) -> None:
    monkeypatch.setattr(sys.modules["pysr"], "PySRRegressor", regressor)


def test_law_without_a_validation_score_is_no_candidate(monkeypatch):
    """A PySR law that cannot be evaluated on the validation rows is dropped, as upstream drops
    a fit that is not valid. Kept, its undefined R² would make it the best of this pool, where
    it is listed first."""
    use_regressor(monkeypatch, UnscoredLaw)
    store, oracle = saturating_store(5)
    learner = CommonValidationLearner(oracle, n_iterations=7)
    best = learner.fit(store, GOAL, "unknown")
    assert len(FakeRegressor.fitted) == 1  # PySR ran, on three rows: too few for a power law
    assert learner.sources == ["constant"] and best is learner.candidates[0]
    assert best is not None and best.is_valid()


@pytest.mark.parametrize("regressor", [NoPredictions, NoExport])
def test_pysr_law_that_cannot_be_predicted_or_exported_is_no_candidate(monkeypatch, regressor):
    """Failures of the law PySR found: upstream goes on without a symbolic candidate, and so
    does the run."""
    use_regressor(monkeypatch, regressor)
    store, oracle = saturating_store()
    learner = CommonValidationLearner(oracle, n_iterations=7)
    best = learner.fit(store, GOAL, MM, skeleton_families=[MM])
    assert len(FakeRegressor.fitted) == 1
    assert learner.sources == ["skeleton", "power-law", "constant"]
    assert best is learner.candidates[0]


def test_pysr_that_cannot_be_fitted_or_imported_raises(monkeypatch):
    """PySR failing is not a failure of a law: the run would have no symbolic fit, and be
    recorded as complete. Upstream raises when PySR is not installed, and goes on without a
    candidate after a fit that raises."""
    store, oracle = saturating_store()
    learner = CommonValidationLearner(oracle, n_iterations=7)
    use_regressor(monkeypatch, BrokenFit)
    with pytest.raises(PySRError, match="the PySR fit raised RuntimeError: Julia died"):
        learner.fit(store, GOAL, MM, skeleton_families=[MM])
    monkeypatch.setitem(sys.modules, "pysr", None)  # `import pysr` now raises
    monkeypatch.setattr(learner, "_skeleton_fit_one", lambda *_: pytest.fail("fitted first"))
    with pytest.raises(PySRError, match="PySR cannot be imported .*ModuleNotFoundError"):
        learner.fit(store, GOAL, MM, skeleton_families=[MM])
    assert learner.fit(saturating_store(4)[0], GOAL, MM) is None  # too few to need PySR


def test_memory_derived_candidates_use_the_same_split():
    """App. B.3: "memory-derived candidates use this same split". Upstream offers its
    arbitration the hypotheses its memory holds as validated, fitted on every row and scored on
    the rows they were fitted on. None arises at the paper's settings, where nothing validates a
    hypothesis before the final fit."""
    store, oracle = saturating_store()
    X, y = store.to_arrays()
    val = validation_rows(10)

    def loop_with_memory(selector: str) -> ScilabLoop:
        client = ScilabClient(FakeLLM([]), call_prefix="p")
        config = discovery_config(C0, 10, SCILAB_DEFAULTS, DEFAULTS)
        loop = ScilabLoop(config, oracle=oracle, client=client, selector=selector)
        for result in store.get_all():
            loop._store.add(result)
        loop._memory.add_validated_hypothesis(iteration=1, hypothesis=MM, fit_rmsle=0.1, n_data=5)
        return loop

    loop = loop_with_memory("common-validation")
    (eq,) = loop._validated_hypothesis_candidates(top_k=5)
    on_training_rows = loop._fit_hypothesis_expression(MM, X[~val], y[~val])
    on_every_row = loop._fit_hypothesis_expression(MM, X, y)
    assert on_training_rows is not None and on_every_row is not None
    assert eq.constants == on_training_rows["constants"] != on_every_row["constants"]
    assert eq.n_data_points == 8
    assert eq.r2 == EquationLearner._r2(y[val], predict_law(eq.law_str, X[val]))
    assert eq.rmsle == EquationLearner._rmsle(y[val], predict_law(eq.law_str, X[val]))
    # It joins the pool the log records, with the R² of its own fit
    learner = loop._eq_learner
    assert isinstance(learner, CommonValidationLearner)
    assert (learner.candidates, learner.sources) == ([eq], ["memory"])
    assert learner.fitter_r2 == [on_training_rows["r2"]]
    # Upstream's, under its own selector
    (theirs,) = loop_with_memory("original")._validated_hypothesis_candidates(top_k=5)
    assert theirs.constants == on_every_row["constants"] and theirs.n_data_points == 10
    assert theirs.r2 == on_every_row["r2"]


# The client


def one_message(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def test_client_sends_upstream_s_prompts_and_asks_for_structured_output():
    llm = FakeLLM([proposal()])
    client = ScilabClient(llm, call_prefix="scilab/c0/s0/b05")
    value = client.complete_json(one_message("the data"), "the system", LLMProposal, "propose")
    assert isinstance(value, LLMProposal) and value.hypothesis == MM
    assert value.search_regions[0].bounds == FULL
    (request,) = llm.requests
    assert request.user == "the data"
    # Upstream's system prompt for a JSON reply: its words, then the schema without descriptions
    head, schema = request.system.split("\n\nSCHEMA:\n")
    assert head == (
        "the system\n\nYou MUST respond with a single valid JSON object with these fields: "
        '"reasoning", "hypothesis", "search_regions", "phase", "confidence", "done", '
        '"alternate_hypotheses". Fill in every field with actual content — do NOT echo or '
        "return the schema itself."
    )
    assert set(json.loads(schema)["properties"]) == set(LLMProposal.model_fields)
    assert "description" not in schema
    assert request.schema == PROPOSAL_SCHEMA
    assert client.calls == [ScilabCall("scilab/c0/s0/b05/call00/try1", None, "propose", None)]


def test_structured_schema_has_the_fields_of_upstream_s_reply_model():
    assert set(PROPOSAL_SCHEMA["properties"]) == set(LLMProposal.model_fields)
    region = PROPOSAL_SCHEMA["properties"]["search_regions"]["items"]
    assert set(region["properties"]) == set(SearchRegion.model_fields)
    assert list(region["properties"]["bounds"]["properties"]) == list(INPUT_NAMES)

    def closed(schema):  # the API needs every object closed, with every property required
        if schema.get("type") == "object":
            assert schema["additionalProperties"] is False
            assert schema["required"] == list(schema["properties"])
            for sub in schema["properties"].values():
                closed(sub)
        elif schema.get("type") == "array":
            closed(schema["items"])
        assert not {"minimum", "maximum", "minItems", "maxItems"} & set(schema)

    closed(PROPOSAL_SCHEMA)


def test_client_without_structured_output_sends_no_schema():
    llm = FakeLLM([proposal()])
    client = ScilabClient(llm, call_prefix="p", structured_output=False)
    client.complete_json(one_message("u"), "s", LLMProposal)
    assert llm.requests[0].schema is None and "SCHEMA:" in llm.requests[0].system


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        (unusable(), "stopped with max_tokens"),
        (unusable(StopReason.REFUSAL), "stopped with refusal"),
        ("not json", "Expecting value"),
        (proposal(search_regions=[]), "search_regions"),  # upstream's model wants 1 to 8
        (proposal(alternate_hypotheses=["h"] * 6), "alternate_hypotheses"),  # at most 5
        (proposal(confidence=2.0), "confidence"),
    ],
)
def test_unusable_reply_is_asked_for_again_under_a_new_call_id(bad, error):
    llm = FakeLLM([bad, proposal()])
    client = ScilabClient(llm, call_prefix="p")
    assert client.complete_json(one_message("u"), "s", LLMProposal, "propose").hypothesis == MM
    assert [c.call_id for c in client.calls] == ["p/call00/try1", "p/call00/try2"]
    assert client.calls[0].error is not None and error in client.calls[0].error
    assert client.calls[1].error is None
    assert llm.requests[0] == llm.requests[1]  # the same request, as upstream resends it


@pytest.mark.parametrize("attempts", [1, 2, 4])
def test_proposal_fails_after_its_attempts(attempts):
    llm = FakeLLM(["nope"] * 10)
    client = ScilabClient(llm, call_prefix="p", attempts=attempts)
    with pytest.raises(ScilabReplyError, match=f"no usable reply in {attempts} attempts"):
        client.complete_json(one_message("u"), "s", LLMProposal, "propose")
    assert len(llm.requests) == len(client.calls) == attempts
    assert all(c.error for c in client.calls)


def test_reply_is_read_as_upstream_reads_it():
    fenced = f"```json\n{proposal()}\n```"
    as_objects = proposal(
        search_regions=[
            {
                "bounds": {k: {"min": lo, "max": hi} for k, (lo, hi) in FULL.items()},
                "n_experiments": 2,
                "priority": "low",
                "rationale": "r",
            }
        ]
    )
    client = ScilabClient(FakeLLM([fenced, as_objects]), call_prefix="p")
    assert client.complete_json(one_message("u"), "s", LLMProposal).hypothesis == MM
    assert client.complete_json(one_message("u"), "s", LLMProposal).search_regions[0].bounds == FULL
    assert [c.call_id for c in client.calls] == ["p/call00/try1", "p/call01/try1"]


def test_free_text_call_returns_the_reply_or_nothing():
    llm = FakeLLM(["<think>hm</think> 2 ", unusable(), unusable(), unusable()])
    client = ScilabClient(llm, call_prefix="p")
    assert client.complete(one_message("pick"), "sys", max_tokens=16) == "2"
    assert llm.requests[0] == Request("sys", "pick", None)
    assert client.complete(one_message("pick"), "sys") == ""  # upstream then takes the best R²
    assert [(c.call_id, c.kind, c.error is None) for c in client.calls] == [
        ("p/call00/try1", "arbitrate", True),
        ("p/call01/try1", "arbitrate", False),
        ("p/call01/try2", "arbitrate", False),
        ("p/call01/try3", "arbitrate", False),
    ]


def test_client_takes_one_user_message():
    client = ScilabClient(FakeLLM([]), call_prefix="p")
    with pytest.raises(ValueError, match="one user message"):
        client.complete(one_message("a") + one_message("b"), "s")


# One cell


def test_each_run_collects_exactly_its_budget_in_batches_of_five(cell):
    log, llm, _, _ = cell
    assert (log.world, log.seed, log.schema) == (C10, 0, SCHEMA)
    assert (log.config, log.scilab) == (DEFAULTS.to_dict(), SMALL.to_dict())
    assert [s.budget for s in log.steps] == [5, 10, 15]
    world = World(WorldSpec(C10))
    for step in log.steps:
        assert step.status == "ok" and step.error is None
        assert len(step.x) == len(step.y) == step.budget
        X = np.array(step.x)
        assert (BOUNDS[:, 0] <= X).all() and (BOUNDS[:, 1] >= X).all()
        assert step.y == [world.observe(x) for x in X]
        assert [i.n_observed for i in step.iterations] == list(range(5, step.budget + 1, 5))
        # One proposal per batch, then at most one arbitration
        n = step.budget // 5
        kinds = [c.kind for c in step.llm_calls]
        assert kinds[:n] == ["propose_experiments"] * n and kinds[n:] in ([], ["arbitrate"])
        assert [c.call_id for c in step.llm_calls] == [
            f"scilab/c10/s0/b{step.budget:02d}/call{k:02d}/try1" for k in range(len(kinds))
        ]
    # The runs share nothing: each collects its own observations
    assert len(proposals(llm)) == 1 + 2 + 3
    assert len(llm.requests) == sum(len(s.llm_calls) for s in log.steps)


def test_warm_sweeps_and_phases_are_upstream_s(cell):
    """The paper's account of the baseline: its warm sweeps override the LLM's regions "for the
    sole batch at B=5, both batches at B=10, the first two batches at B=15"."""
    log, _, _, _ = cell
    assert [[i.sweep for i in s.iterations] for s in log.steps] == [
        ["C_A"],
        ["C_A", "C_I"],
        ["C_A", "C_I", None],
    ]
    assert [[i.phase for i in s.iterations] for s in log.steps] == [
        ["discovery"],
        ["discovery", "discovery"],
        ["discovery", "discovery", "validation"],
    ]
    for step in log.steps:
        assert all(i.hypothesis == MM for i in step.iterations)
        assert all(i.alternates == [COMPETITIVE, TRUE_C10] for i in step.iterations)
        assert all(i.acquisition == "disagree" for i in step.iterations)
    # A sweep varies its input over the range and holds C_B near its geometric middle
    first = np.array(log.steps[0].x)
    assert first[:, 0].max() / first[:, 0].min() > 30
    assert (first[:, 2] >= 1 / 1.25).all() and (first[:, 2] <= 1.25).all()


def test_prompts_are_upstream_s_with_the_paper_s_goal_and_no_world(cell):
    _, llm, _, _ = cell
    for request in proposals(llm):
        assert request.system.startswith(SYSTEM_PROMPT + "\n\nYou MUST respond")
        assert request.schema == PROPOSAL_SCHEMA
        assert request.user.startswith(f"GOAL: {GOAL}\n\nDOMAIN: {HIDDEN_WORLD}\n")
        assert "Reaction: enzyme-catalyzed biochemical reaction (mechanism unknown)" in request.user
        assert "Hypothesis grammar: Enzyme kinetic mechanism families" in request.user
    for request in llm.requests:
        for text in (request.system, request.user):
            assert C10 not in text and "mm_competitive" not in text
    first, *_, last = proposals(llm)
    assert "0% of budget used, 5 experiments remaining" in first.user
    assert "No experiments yet." in first.user
    assert "66% of budget used, 5 experiments remaining" in last.user
    assert "PHASE: VALIDATION" in last.user


def test_world_is_named_when_shown():
    llm = FakeLLM(light)
    record, _ = run_budget(C10, 0, 5, llm, call_prefix="p", scilab=replace(ONE, show_world=True))
    assert record.status == "ok"
    assert f"DOMAIN: {C10}\n" in llm.requests[0].user


def test_final_law_is_chosen_on_the_validation_rows_and_scored_like_an_mda_step(cell):
    log, _, _, fits = cell
    world = World(WorldSpec(C10))
    queries = query_set(world, 0)
    assert log.queries == queries.tolist()
    for step in log.steps:
        X, y = np.array(step.x), np.array(step.y)
        val = validation_rows(step.budget)
        sources = [c.source for c in step.candidates]
        assert sources[-1] == "constant" and sources.count("constant") == 1
        assert set(sources) <= {"skeleton", "power-law", "pysr", "constant"}
        for c in step.candidates:
            assert c.r2 == EquationLearner._r2(y[val], predict_law(c.law, X[val]))
        (chosen,) = [c for c in step.candidates if c.chosen]
        assert (step.law, step.form) == (chosen.law, chosen.form)
        # Upstream's arbitration: the LLM chooses among the candidates with R² of 0.7 or more
        # when there are several, and picked the first, the best
        viable = [c for c in step.candidates if c.r2 >= 0.7]
        assert step.llm_calls[-1].kind == (
            "arbitrate" if len(viable) >= 2 else "propose_experiments"
        )
        assert chosen.r2 == max(c.r2 for c in step.candidates)
        assert step.eval == evaluate_law(step.law, world, queries)
        assert step.eval.passed == (step.eval.rmsle < 0.05)
        assert step.seconds > 0
    # With the world's law among the hypotheses, 10 observations recover it
    chosen = next(c for c in log.steps[1].candidates if c.chosen)
    assert chosen.source == "skeleton" and "exp" in chosen.form and log.steps[1].eval.passed
    # PySR ran once per run, on the training rows, for the arm's 800 iterations
    assert [m.n for m in fits] == [3, 8, 12]
    assert {m.kwargs["niterations"] for m in fits} == {800}


def test_loop_asks_for_the_ground_truth_and_gets_none(cell):
    _, _, trace, _ = cell
    assert trace.count("=====") == 6 and f"{C10} seed 0: budget 15" in trace
    assert trace.count("Running final equation fitting") == 3
    assert "RMSLE: nan" in trace  # upstream's print of its ground-truth evaluation
    assert "Best GT-validated equation" not in trace  # its choice by ground truth never fires


def test_run_is_reproducible_and_the_seed_changes_its_draws():
    state = np.random.get_state()  # noqa: NPY002
    a, law_a = run_budget(C0, 0, 10, FakeLLM(light), call_prefix="p", scilab=ONE)
    b, _ = run_budget(C0, 0, 10, FakeLLM(light), call_prefix="p", scilab=ONE)
    c, _ = run_budget(C0, 1, 10, FakeLLM(light), call_prefix="p", scilab=ONE)
    assert (a.x, a.y, a.law) == (b.x, b.y, b.law) and a.law == law_a
    # Upstream draws a run's first batch from a generator of its own, seeded the same in every
    # run: the replicates of a cell differ from the second batch on (and in the LLM's replies)
    assert a.x[:5] == c.x[:5] and a.x[5:] != c.x[5:]
    assert len({selector_seed(0, 5), selector_seed(1, 5), selector_seed(0, 10)}) == 3
    # NumPy's global generator, which upstream's selector draws from, is left as it was
    after = np.random.get_state()  # noqa: NPY002
    assert state[0] == after[0] and (state[1] == after[1]).all() and state[2:] == after[2:]
    # The run has no evaluation yet: `run_scilab_cell` scores its law
    assert a.eval == ScilabEvaluation(float("inf"), float("inf"), False)
    assert FakeRegressor.fitted[0].kwargs["niterations"] == 3


def test_cell_passes_its_seed_and_settings_to_each_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    world = World(WorldSpec(C0))
    config = replace(DEFAULTS, n_query=7, structured_output=False)
    settings = replace(ONE, budgets=(10,), attempts=2)
    llm = FakeLLM(light)
    log = run_scilab_cell(C0, 1, llm, call_prefix="p", config=config, scilab=settings)
    # The query set is the cell's, of the config's size
    assert log.queries == query_set(world, 1, 7).tolist() != query_set(world, 0, 7).tolist()
    assert log.config == config.to_dict()
    # The run is seeded by the cell's seed: the second batch is that of seed 1
    own, _ = run_budget(C0, 1, 10, FakeLLM(light), call_prefix="p", config=config, scilab=settings)
    other, _ = run_budget(
        C0, 0, 10, FakeLLM(light), call_prefix="p", config=config, scilab=settings
    )
    assert log.steps[0].x == own.x != other.x
    # The config's switch reaches the requests, and the settings' attempts the client
    assert all(r.schema is None for r in llm.requests)
    failing = FakeLLM(["nope"] * 5)
    record, _ = run_budget(C0, 1, 10, failing, call_prefix="p", config=config, scilab=settings)
    assert record.status == "failed" and len(failing.requests) == len(record.llm_calls) == 2
    # Upstream's loop would save its own results under the current directory
    assert list(tmp_path.iterdir()) == []


def test_run_whose_proposal_is_unusable_fails_without_a_law():
    llm = FakeLLM(["nope", unusable(), "{}"])
    record, law = run_budget(C0, 0, 5, llm, call_prefix="scilab/c0/s0", scilab=ONE)
    assert (record.status, law, record.law, record.form) == ("failed", None, None, None)
    assert record.error is not None
    assert "propose_experiments: no usable reply in 3 attempts" in record.error
    assert [c.call_id for c in record.llm_calls] == [
        f"scilab/c0/s0/b05/call00/try{a}" for a in (1, 2, 3)
    ]
    assert all(c.error for c in record.llm_calls)
    assert (record.x, record.y, record.iterations, record.candidates) == ([], [], [], [])


def test_failed_run_is_a_failure_of_its_budget_alone():
    def script(request: Request) -> str:
        if "10 experiments remaining" in request.user:  # the first proposal at B = 10
            return "nope"
        return light(request)

    settings = replace(ONE, budgets=(5, 10))
    log = run_scilab_cell(C0, 0, FakeLLM(script), call_prefix="p", scilab=settings)
    assert [s.status for s in log.steps] == ["ok", "failed"]
    assert log.steps[1].eval == ScilabEvaluation(float("inf"), float("inf"), False)
    text = log.to_json()
    json.loads(text, parse_constant=lambda c: pytest.fail(f"not strict JSON: {c}"))
    assert json.loads(text)["steps"][1]["eval"] == {"rmsle": "inf", "nmsle": "inf", "passed": False}
    assert ScilabLog.from_json(text) == log


def test_recovered_proposal_is_used():
    llm = FakeLLM(["nope", proposal(alternate_hypotheses=[]), "0"])
    record, law = run_budget(C0, 0, 5, llm, call_prefix="p", scilab=replace(ONE, attempts=2))
    assert record.status == "ok" and law is not None
    assert [c.error is None for c in record.llm_calls[:2]] == [False, True]


def test_failed_request_is_raised():
    with pytest.raises(LLMError, match="down"):
        run_budget(C0, 0, 5, FakeLLM([LLMError("down")]), call_prefix="p", scilab=ONE)


def test_failed_request_at_the_arbitration_is_raised_too():
    """Upstream's loop catches every exception around its arbitration call and takes the
    candidate with the best R². The run would be recorded as complete, with a law chosen
    without the call and no trace of the call in its log."""

    def script(request: Request) -> str | Exception:
        if ARBITRATION in request.system:
            return LLMError("down")
        return proposal(alternate_hypotheses=[COMPETITIVE])  # two laws that fit c0: a choice

    llm, trace = FakeLLM(script), io.StringIO()
    with pytest.raises(LLMError, match="down"):
        run_budget(C0, 0, 10, llm, call_prefix="p", scilab=ONE, trace=trace)
    assert ARBITRATION in llm.requests[-1].system and len(proposals(llm)) == 2
    assert "[LLM arbitration] failed (down), falling back to max R²" in trace.getvalue()


def test_run_without_a_working_pysr_is_raised_and_not_recorded(monkeypatch):
    use_regressor(monkeypatch, BrokenFit)
    with pytest.raises(PySRError, match="the PySR fit raised RuntimeError: Julia died"):
        run_budget(C0, 0, 5, FakeLLM(light), call_prefix="p", scilab=ONE)
    # A PySR that cannot be imported stops the run before any observation or request is made,
    # under either selector
    monkeypatch.setitem(sys.modules, "pysr", None)
    llm = FakeLLM(light)
    for selector in ("common-validation", "original"):
        with pytest.raises(PySRError, match="PySR cannot be imported .*README"):
            run_budget(C0, 0, 5, llm, call_prefix="p", scilab=replace(ONE, selector=selector))
    assert llm.requests == []


def test_budgets_20_and_25_run_as_the_paper_describes():
    """The budgets of the paper's headline numbers. Its account of the baseline: the warm sweeps
    override the LLM's regions for "the first three batches at B=20"; and App. B.3: each run
    "receives one final 800-iteration PySR fit; intermediate symbolic refinement is disabled,
    including at B=20 where the upstream default would otherwise add another fit"."""
    llm, trace = FakeLLM(light), io.StringIO()
    settings = replace(SCILAB_DEFAULTS, budgets=(20, 25))
    log = run_scilab_cell(C0, 0, llm, call_prefix="p", scilab=settings, trace=trace)
    assert [(s.budget, s.status, len(s.y)) for s in log.steps] == [(20, "ok", 20), (25, "ok", 25)]
    assert [[i.sweep for i in s.iterations] for s in log.steps] == [
        ["C_A", "C_I", "C_B", None],
        ["C_A", "C_I", "C_B", "C_P", None],
    ]
    assert [[i.phase for i in s.iterations] for s in log.steps] == [
        ["discovery"] * 3 + ["validation"],
        ["discovery"] * 4 + ["validation"],
    ]
    for step in log.steps:
        n = step.budget // 5
        kinds = [c.kind for c in step.llm_calls]
        assert kinds[:n] == ["propose_experiments"] * n and kinds[n:] in ([], ["arbitrate"])
        assert [i.n_observed for i in step.iterations] == list(range(5, step.budget + 1, 5))
    assert len(proposals(llm)) == 4 + 5
    # One fit per run, of 800 iterations, on the rows left by max(2, floor(0.2 B)) = 4 and 5
    assert [(m.n, m.kwargs["niterations"]) for m in FakeRegressor.fitted] == [(16, 800), (20, 800)]
    text = trace.getvalue()
    assert text.count("Running final equation fitting") == 2
    assert "Fitting equation (policy" not in text  # upstream's fit at 20 observations


def test_log_round_trips_and_is_not_a_run_log(cell):
    log, _, _, _ = cell
    text = log.to_json()
    assert ScilabLog.from_json(text) == log
    assert ScilabLog.from_json(log.to_json(indent=1)) == log
    with pytest.raises(ValueError, match="schema"):
        RunLog.from_json(text)
    with pytest.raises(ValueError, match="schema"):
        ScilabLog.from_json(json.dumps(json.loads(text) | {"schema": 1}))


def test_original_selector_runs_upstream_s_learner():
    settings = replace(ONE, selector="original")
    record, law = run_budget(C0, 0, 10, FakeLLM(light), call_prefix="p", scilab=settings)
    assert record.status == "ok" and law is not None
    assert record.candidates == []  # upstream's learner keeps no pool to record
    assert FakeRegressor.fitted[0].n == 8
    # With 5 observations upstream holds out one row, on which R² is undefined: the PySR fit
    # is not a valid candidate, nothing else is fitted, and the run has no law
    FakeRegressor.fitted = []
    record, law = run_budget(C0, 0, 5, FakeLLM(light), call_prefix="p", scilab=settings)
    assert (record.status, law, record.error) == ("no-law", None, None)
    assert FakeRegressor.fitted[0].n == 4 and len(record.y) == 5


# The arm, and its grid


def fake_client(config: MDAConfig, cache_dir: Path, transcript: Path | None) -> FakeLLM:
    """A cell's client, built in its worker process, where PySR is faked as it is here."""
    install_fake_pysr()
    return FakeLLM(priced, pricing=PRICE, cache_dir=cache_dir, transcript=transcript)


def dead_client(config: MDAConfig, cache_dir: Path, transcript: Path | None) -> FakeLLM:
    install_fake_pysr()
    return FakeLLM([], cache_dir=cache_dir, transcript=transcript)  # cannot send


GRID_ARM = ScilabArm("scilab", scilab=replace(ONE, budgets=(5, 10)))


def without_seconds(text: str) -> dict:
    d = json.loads(text)
    for step in d["steps"]:
        step["seconds"] = 0.0
    return d


@pytest.fixture(scope="module")
def grid(tmp_path_factory) -> tuple[Path, Path]:
    """The out dir and cache of the arm on two worlds, run in two worker processes."""
    root = tmp_path_factory.mktemp("scilab-grid")
    out, cache = root / "runs" / "scilab", root / "cache"
    result = run_scilab_grid(
        GRID_ARM, [C0, C10], [0], out_dir=out, cache_dir=cache, jobs=2, client=fake_client
    )
    assert result.ok and sorted(result.done) == [(C0, 0), (C10, 0)]
    assert result.llm is not None and result.llm["calls_sent"] >= 6
    assert result.llm["cost_usd"] == pytest.approx(0.002 * result.llm["calls_sent"])
    return out, cache


def test_arm_file_is_the_paper_s_baseline():
    arm = ScilabArm.load(ROOT / "configs" / "scilab" / "scilab.json")
    assert (arm.name, arm.config, arm.scilab) == ("scilab", DEFAULTS, SCILAB_DEFAULTS)
    assert arm.description


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ({"proposer": "null"}, "unknown keys"),
        ({"scilab": {"budget": [5]}}, "budget"),
        ({"scilab": {"budgets": [5, 3]}}, "increase"),
        ({"scilab": [5]}, '"scilab" must be an object'),
        ({"config": {"n_query": 0}}, "n_query"),
        ({"description": 1}, "description"),
    ],
)
def test_invalid_arm_file_is_refused_with_its_path(tmp_path, content, message):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match=message) as e:
        ScilabArm.load(path)
    assert str(path) in str(e.value)


def test_arm_file_holds_the_fields_that_differ_and_its_hash_covers_both_configs(tmp_path):
    path = tmp_path / "cheap.json"
    path.write_text(json.dumps({"scilab": {"budgets": [5, 10]}, "config": {"n_query": 7}}))
    arm = ScilabArm.load(path)
    assert arm == ScilabArm("cheap", replace(DEFAULTS, n_query=7), ScilabConfig(budgets=(5, 10)))
    base = ScilabArm("scilab")
    assert base.digest == replace(base, name="other", description="words").digest
    assert base.digest != replace(base, scilab=replace(SCILAB_DEFAULTS, selector="original")).digest
    assert base.digest != replace(base, config=replace(DEFAULTS, llm_effort="high")).digest
    with pytest.raises(ValueError, match="invalid arm name"):
        ScilabArm("a/b")


def test_grid_writes_each_cell_s_log_trace_and_manifest(grid):
    out, cache = grid
    for world in (C0, C10):
        log = ScilabLog.from_json(cell_path(out, world, 0).read_text())
        assert (log.world, log.seed, log.scilab) == (world, 0, GRID_ARM.scilab.to_dict())
        assert [s.status for s in log.steps] == ["ok", "ok"]
        assert log.steps[0].llm_calls[0].call_id == f"scilab/{world}/s0/b05/call00/try1"
        assert (cache / "scilab" / world / "s0" / "b05" / "call00" / "try1").is_dir()
        assert (out / world / "s0.transcript.jsonl").stat().st_size > 0
        trace = (out / world / "s0.trace.txt").read_text()
        assert f"===== {world} seed 0: budget 10 =====" in trace and "Ran 5 experiments" in trace
    manifest = json.loads((out / MANIFEST).read_text())
    assert manifest["arm_hash"] == GRID_ARM.digest
    assert (manifest["baseline"], manifest["provider"], manifest["model"]) == (
        "scilab",
        "anthropic",
        DEFAULTS.llm_model,
    )
    assert manifest["scilab"] == GRID_ARM.scilab.to_dict()
    assert manifest["config"] == DEFAULTS.to_dict()
    cells = manifest["runs"][0]["cells"]
    assert len(cells) == 2
    assert all(c["status"] == "done" and c["llm"]["calls_sent"] >= 3 for c in cells.values())


def test_grid_resumes_and_replays_from_the_cache(grid, tmp_path):
    out, cache = grid
    before = {w: cell_path(out, w, 0).read_bytes() for w in (C0, C10)}
    again = run_scilab_grid(
        GRID_ARM, [C0, C10], [0], out_dir=out, cache_dir=cache, client=dead_client
    )
    assert sorted(again.skipped) == [(C0, 0), (C10, 0)] and not again.done
    assert before == {w: cell_path(out, w, 0).read_bytes() for w in (C0, C10)}
    # Into another out dir, with a client that cannot send: every reply is the cached one
    replay = run_scilab_grid(
        GRID_ARM, [C0], [0], out_dir=tmp_path / "replay", cache_dir=cache, client=dead_client
    )
    assert replay.ok and replay.llm is not None and replay.llm["calls_sent"] == 0
    assert without_seconds(cell_path(tmp_path / "replay", C0, 0).read_text()) == without_seconds(
        before[C0].decode()
    )


def test_out_dir_of_another_arm_is_refused(grid):
    out, cache = grid
    other = replace(GRID_ARM, scilab=replace(GRID_ARM.scilab, budgets=(5,)))
    with pytest.raises(GridError, match="another arm"):
        run_scilab_grid(other, [C0], [0], out_dir=out, cache_dir=cache, client=dead_client)
    # A log of another setting or cell, were the manifest lost
    text = cell_path(out, C0, 0).read_text()
    job = scilab_job(other, dead_client)
    reason = job.check(text, C0, 0)
    assert reason is not None and "SciLab settings that differ in" in reason
    assert job.check(text, C10, 0) == f"holds the cell ({C0}, 0)"
    assert scilab_job(GRID_ARM).check(text, C0, 0) is None
    assert "budgets" in job.mismatch(json.loads((out / MANIFEST).read_text()))
    assert "baseline None against 'scilab'" in job.mismatch({"proposer": "llm"})


def test_trace_is_next_to_the_log(tmp_path):
    ctx = CellContext("scilab", C0, 2, DEFAULTS, tmp_path, tmp_path / "cache")
    assert trace_path(ctx) == tmp_path / C0 / "s2.trace.txt"
    assert trace_path(ctx).parent == ctx.log_path.parent


def test_cell_run_again_appends_to_its_trace(tmp_path):
    ctx = CellContext("scilab", C0, 0, DEFAULTS, tmp_path, tmp_path / "cache")
    trace_path(ctx).parent.mkdir(parents=True)
    trace_path(ctx).write_text("what an attempt that failed printed\n")
    job = scilab_job(ScilabArm("scilab", scilab=ONE), fake_client)
    log = ScilabLog.from_json(job.run(ctx, job.build(ctx)))
    assert [s.status for s in log.steps] == ["ok"]
    trace = trace_path(ctx).read_text()
    assert trace.startswith("what an attempt that failed printed\n")
    assert f"===== {C0} seed 0: budget 5 =====" in trace


# The command line


def test_cli_runs_the_arm(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    calls: list[dict] = []

    def fake_grid(arm, worlds, seeds, **kwargs):
        calls.append({"arm": arm, "worlds": worlds, "seeds": seeds} | kwargs)
        arm = replace(arm, scilab=replace(arm.scilab, budgets=(5,), pysr_iterations=3))
        return run_scilab_grid(arm, worlds, seeds, **kwargs, client=fake_client)

    monkeypatch.setattr(mda.scilab, "run_scilab_grid", fake_grid)
    args = ["scilab", "--arm", "scilab", "--worlds", "c0", "--seeds", "0", "--budgets", "10,5"]
    assert mda.cli.main(args) == 0
    err = capsys.readouterr().err
    assert "1 done, 0 skipped, 0 failed; LLM calls: " in err
    c = calls[0]
    assert c["arm"] == replace(
        ScilabArm.load(ROOT / "configs" / "scilab" / "scilab.json"),
        scilab=replace(SCILAB_DEFAULTS, budgets=(5, 10)),
    )
    assert (c["worlds"], c["seeds"]) == ([C0], [0])
    assert (c["out_dir"], c["cache_dir"], c["jobs"]) == (Path("runs/scilab"), Path("cache"), 1)
    assert c["command"] == ["mda-impl", *args]
    assert cell_path(tmp_path / "runs" / "scilab", C0, 0).exists()

    path = str(tmp_path / "configs" / "scilab" / "scilab.json")
    more = ["scilab", "--arm", path, "--worlds", "c0", "--seeds", "0", "--out", "elsewhere"]
    assert mda.cli.main([*more, "--jobs", "2", "--cache-dir", "replies"]) == 0
    c = calls[1]
    assert c["arm"].scilab == SCILAB_DEFAULTS  # the arm file's budgets
    assert (c["out_dir"], c["cache_dir"], c["jobs"]) == (Path("elsewhere"), Path("replies"), 2)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["scilab", "--arm", "nothing"], "no SciLab arm file configs/scilab/nothing.json"),
        (["scilab", "--arm", "scilab", "--budgets", "3"], "at least 5"),
        (["scilab", "--arm", "scilab", "--worlds", "c999"], "c999"),
    ],
)
def test_cli_errors_exit_with_2(tmp_path, monkeypatch, capsys, args, message):
    monkeypatch.chdir(tmp_path)
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    assert mda.cli.main(args) == 2
    assert message in capsys.readouterr().err


def test_cli_without_credentials_stops_before_any_cell(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    assert mda.cli.main(["scilab", "--arm", "scilab", "--worlds", "c0", "--seeds", "0"]) == 2
    err = capsys.readouterr().err
    assert "arm 'scilab' cannot build its LLM client" in err and "credentials" in err
    assert not cell_path(tmp_path / "runs" / "scilab", C0, 0).exists()


# The report


def test_report_reads_the_arm_s_curve_and_passes(grid, tmp_path):
    out, _ = grid
    arm = load_arm(out)
    assert (arm.name, arm.kind, arm.budgets) == ("scilab", "scored laws", (5, 10))
    logs = {w: ScilabLog.from_json(cell_path(out, w, 0).read_text()) for w in (C0, C10)}
    assert arm.passed is not None and not arm.run_logs
    for world, log in logs.items():
        assert arm.nmsle[(world, 0)] == {s.budget: s.eval.nmsle for s in log.steps}
        assert arm.passed[(world, 0)] == {s.budget: s.eval.passed for s in log.steps}

    lines: list[str] = []
    summary = report(
        out.parent,
        tmp_path / "report",
        worlds=[C0, C10],
        seeds=[0],
        fig2a_budgets=(5, 10),
        pass_budgets=(5, 10),
        storyboard_cell=("scilab", C0, 0),
        n_boot=50,
        say=lines.append,
    )
    text = "\n".join(lines)
    assert summary["arms"]["scilab"] == {"path": str(out), "kind": "scored laws", "logs": 2}
    n_passed = sum(log.steps[1].eval.passed for log in logs.values())
    assert summary["pass_rates"]["scilab"][10]["passed"] == n_passed
    finite = [w for w, log in logs.items() if all(np.isfinite(s.eval.nmsle) for s in log.steps)]
    assert finite and summary["fig2a"]["cells"] == len(finite)
    assert summary["fig2a"]["curves"]["scilab"]["budgets"] == [5, 10]
    assert (tmp_path / "report" / "fig2a.png").stat().st_size > 0
    assert "the paper's rule, the SciLab arm being among them" in text
    assert "scilab: no run logs; not drawn" in text  # no storyboard from a SciLab log


# The real PySR: needs Julia, which `pysr` installs on first use (several minutes)


@pytest.mark.skipif(not os.environ.get("MDA_TEST_PYSR"), reason="set MDA_TEST_PYSR=1 to run PySR")
def test_real_pysr_fits_a_run():
    sys.modules.pop("pysr", None)  # the real one, not the fixture's
    settings = replace(ONE, pysr_iterations=5)
    record, law = run_budget(C0, 0, 10, FakeLLM(answer), call_prefix="p", scilab=settings)
    assert record.status == "ok" and law is not None
    (pysr,) = [c for c in record.candidates if c.source == "pysr"]
    assert np.isfinite(predict_law(pysr.law, np.array(record.x))).all()
