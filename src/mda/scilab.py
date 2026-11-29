"""The LLM-AutoSciLab ("SciLab") baseline of Fig. 2a (spec §8, D25-D29; blueprint §12).

The paper runs "the complete SciLab pipeline independently at each budget" B = 5, 10, ..., 25
(App. B.3). So one cell here is five independent runs of upstream's discovery loop, which is
vendored in `mda._vendor.autoscilab` unchanged but for its imports and three seams. A run
collects exactly B observations of its own, in batches of `batch_size`: before each batch one
LLM call updates the hypotheses and proposes search regions, and upstream's selector picks the
conditions. Then PySR and SciPy fit candidate laws, and one is chosen as the run's law.

What differs from upstream's ChemBench budget runner is what the paper says it changed, and is
all in this module, as subclasses and settings:

- the goal names no mechanism, and no symbolic fit runs before the final one (`run_budget`);
- the loop cannot score a law against the ground truth (`ScilabOracle.evaluate_law`), which
  upstream uses to choose its final law;
- the final law is chosen by the paper's common-validation selector, rebuilt from its
  description (`CommonValidationLearner`, D26). `selector="original"` keeps upstream's.

Ours as well: the prompts do not name the world unless `show_world` (D28), and the LLM is the
other arms' (`ScilabClient` adapts upstream's client interface to `mda.llm.LLMClient`), so the
replies are cached, logged and priced like theirs.

Each run's law is scored as an MDA step is (`mda.run`): RMSLE and pass on the benchmark's test
grid, nMSLE on the cell's query set. A run without a law, or whose law cannot be evaluated,
scores infinite and does not pass.

Two failures are raised and not recorded, so that the cell fails and a rerun retries it: a
request to the LLM that fails (`LLMError`), and a PySR that cannot be imported or whose fit
raises (`PySRError`). Upstream's loop would go on without the arbitration's reply, and without
the symbolic fit.

Upstream compiles the expressions the LLM and PySR write with `exec`, and so does this module,
to score them as upstream would.
"""

import contextlib
import hashlib
import io
import json
import math
import os
import re
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

from mda._vendor.autoscilab.data.store import ExperimentStore
from mda._vendor.autoscilab.equation_learner.learner import (
    EquationLearner,
    FittedEquation,
    _exponent_range_from_hypothesis,
    _exponent_range_from_slopes,
    _make_pysr_model,
    _unary_operators_from_hypothesis,
)
from mda._vendor.autoscilab.llm.client import LLMClient as UpstreamClient
from mda._vendor.autoscilab.llm.client import _normalize_bounds_payload, _schema_to_prompt
from mda._vendor.autoscilab.llm.prompts import LLMProposal
from mda._vendor.autoscilab.loop.discovery import DiscoveryConfig, DiscoveryLoop
from mda._vendor.autoscilab.oracle.base import OracleResult
from mda._vendor.autoscilab.oracle.chembench import ChemBenchOracle
from mda.arrays import Conditions, Rates
from mda.bench import (
    DIFFICULTY,
    INPUT_NAMES,
    LAW_VERSION,
    N_TEST,
    NOISE,
    TEST_SEED,
    World,
    WorldSpec,
)
from mda.config import DEFAULTS, SCILAB_DEFAULTS, MDAConfig, ScilabConfig
from mda.grid import CellContext, GridJob, GridResult, _diff, run_job
from mda.llm import JSONSchema, LLMClient, LLMError, Reply, make_llm
from mda.metrics import nmsle, passed, rmsle
from mda.run import _encode, query_set

SCHEMA = "scilab/1"  # version of the SciLab log format; `RunLog.from_json` refuses it
_ARM_NAME = re.compile(r"[A-Za-z0-9_.-]+")
_ARM_KEYS = {"description", "config", "scilab"}

# The goal of the paper's audited run (App. G.1, "SciLab agent"). Upstream's runner names the
# mechanism of a canonical world in its goal, and the world's ID in the others'
GOAL = "Discover the governing rate law for this enzyme-catalyzed biochemical reaction."
# What the prompts call the world when its ID is hidden (D28)
HIDDEN_WORLD = "chembench"
# The stream of the generator behind upstream's selector, which draws its candidate conditions
# from NumPy's global state: seeded by (cell seed, budget, stream), as `MDAAgent` seeds its own
# by (cell seed, step, stream) with streams 1 and 2, and ICL's fallback with 3 (D8, D29)
_SELECTOR_STREAM = 4
# The seed of the validation split, upstream's (`np.random.default_rng(42)` in `fit`)
_SPLIT_SEED = 42
# A candidate at or below this validation R² is not a candidate (upstream's
# `FittedEquation.is_valid`). The constant fallback is kept at it when its R² is undefined
_R2_FLOOR = -1e6
# The hypotheses upstream's loop holds before the LLM has named one
_NO_HYPOTHESIS = ("unknown", "no data yet", "no data yet — broad exploration needed")

type CandidateSource = Literal["skeleton", "power-law", "pysr", "memory", "constant"]
type RunStatus = Literal["ok", "no-law", "failed"]


class ScilabReplyError(RuntimeError):
    """Every attempt of an LLM call of the baseline gave an unusable reply (D27)."""


class PySRError(RuntimeError):
    """PySR cannot be imported, or its fit raised, so a run cannot have its symbolic fit (D26).
    Like a request to the LLM that fails, it fails the cell, which a rerun retries."""


def check_pysr() -> None:
    """Raise `PySRError` unless PySR can be imported.

    Upstream's `fit` makes this check before it fits anything, and raises `ImportError`.
    Importing `pysr` starts Julia, and installs it the first time, so what a broken set-up raises
    here need not be an `ImportError`.
    """
    try:
        from pysr import PySRRegressor  # noqa: F401
    except Exception as e:
        raise PySRError(
            f"PySR cannot be imported ({type(e).__name__}: {e}). The baseline fits its laws "
            "with it, and it needs Julia, which `pysr` installs when it is first imported (see "
            '"The LLM-AutoSciLab baseline" in the README)'
        ) from e


# The oracle


class ScilabOracle(ChemBenchOracle):
    """The benchmark's oracle as the baseline sees it: the paper's setting (medium difficulty,
    1% noise, law version `v0`), upstream's "universal" grammar, and no ground truth.

    `evaluate_law` scores nothing: the paper disables ground-truth evaluation "during discovery"
    (App. G.1), and upstream calls it on its final candidates, to prefer the one closest to the
    truth. With `show_world` off, `domain` and `domain_tags`, which upstream's prompts and
    learner read, do not name the world (D28).
    """

    def __init__(self, world: str, *, show_world: bool = SCILAB_DEFAULTS.show_world) -> None:
        super().__init__(
            domain_id=world,
            difficulty=DIFFICULTY,
            noise_level=NOISE,
            law_version=LAW_VERSION,
            grammar_mode="universal",
        )
        self.show_world = show_world
        self.n_evaluations = 0  # calls to `evaluate_law`, none of which is answered

    @property
    def domain(self) -> str:
        return super().domain if self.show_world else HIDDEN_WORLD

    @property
    def domain_tags(self) -> list[str]:
        return super().domain_tags if self.show_world else []

    def evaluate_law(self, law_str: str) -> dict[str, Any]:
        self.n_evaluations += 1
        return {
            "rmsle": float("nan"),
            "exact_accuracy": 0.0,
            "error": "ground-truth evaluation is disabled during discovery",
        }


# Laws as upstream writes them: the source of `discovered_law(C_A, ..., pH)`


def predict_law(law_str: str, X: Conditions) -> Rates:
    """The rates a law string predicts at `X`, NaN where it gives no real, finite number.

    The law is compiled as upstream's `evaluate_law` compiles it, with `np` and `math` in scope,
    and called with one condition at a time. A law that does not compile, raises, or returns a
    complex value (a negative base under a fractional power) cannot be evaluated there.
    """
    scope: dict[str, Any] = {"np": np, "math": math, "__builtins__": __builtins__}
    out = np.full(len(X), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            exec(law_str, scope)
        except Exception:
            return out
        law = scope.get("discovered_law")
        if law is None:
            return out
        for i, row in enumerate(X.tolist()):
            try:
                value = law(*row)
                if isinstance(value, complex):
                    value = value.real if value.imag == 0 else float("nan")
                out[i] = float(value)
            except Exception:
                continue
    return out


def constant_law(value: float) -> str:
    """The law that predicts `value` everywhere."""
    return f"def discovered_law({', '.join(INPUT_NAMES)}):\n    return {value!r}\n"


def validation_rows(n: int, selector: str = SCILAB_DEFAULTS.selector) -> np.ndarray:
    """Which of `n` observations are held out to score the candidate laws, as a boolean mask.

    Upstream draws `max(1, int(0.2 n))` rows with a generator seeded by 42. The common-validation
    selector draws them the same way, and at least two (App. B.3): $\\max(2, \\lfloor 0.2B
    \\rfloor)$.
    """
    least = 2 if selector == "common-validation" else 1
    n_val = max(least, int(0.2 * n))
    mask = np.zeros(n, dtype=bool)
    mask[np.random.default_rng(_SPLIT_SEED).choice(n, n_val, replace=False)] = True
    return mask


@dataclass(frozen=True)
class CandidateRecord:
    """One candidate law of a run's final selection, as the log records it."""

    source: str  # a `CandidateSource`
    form: str  # the law as upstream prints it, with its fitted constants
    law: str  # its source, `discovered_law(...)`
    r2: float  # on the validation rows, of the law as executed; what the selector ranks
    rmsle: float  # upstream's log-space error on the same rows
    fitter_r2: float | None  # the R² its fitter reported, on whichever rows that fitter used
    chosen: bool  # whether it is the run's law


class CommonValidationLearner(EquationLearner):
    """Upstream's equation learner with the paper's common-validation selector (App. B.3, D26).

    Upstream's `fit` ranks a power-law prefit by its R² on the training rows against the R² of
    the other candidates on validation rows, so that with 10 observations the prefit, seven
    exponents and an intercept on eight rows, fits exactly and wins. Here every candidate is
    fitted on the training rows of one split (`validation_rows`) and ranked by the R² of its law,
    executed as the benchmark would execute it, on the validation rows:

    - each skeleton, an expression of the LLM's with free constants, fitted by SciPy. Upstream
      fits them from 10 observations and keeps the best; here from 5, and all are candidates;
    - the power-law prefit;
    - the PySR fit, with upstream's settings;
    - the median of the training rates, which is the law when nothing else can be scored.

    `candidates` holds them in that order with their validation scores, and `sources` what each
    is. `fit` returns the best, the first on ties. The bootstrap confidence of upstream's `fit`,
    three more PySR fits whose result nothing reads after the final fit, is not computed.

    A law that gives no finite R² on the validation rows is dropped, as upstream drops a fit
    that is not valid, and a PySR fit whose model cannot predict those rows, or whose law cannot
    be exported, gives no candidate. A PySR that cannot be imported, or whose fit raises, is
    another matter: `fit` raises `PySRError`, where upstream raises for the first and goes on
    without a symbolic candidate after the second.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.candidates: list[FittedEquation] = []
        self.sources: list[str] = []
        self.fitter_r2: list[float | None] = []

    def fit(
        self,
        store: ExperimentStore,
        goal: str,
        current_hypothesis: str,
        n_iterations: int | None = None,
        n_bootstrap: int = 3,
        n_diverse_runs: int = 1,
        relevant_vars: list[str] | None = None,
        skeleton_families: list[str] | None = None,
        skeleton_priority_threshold: float | None = None,
    ) -> FittedEquation | None:
        self.skel_candidates, self.candidates, self.sources, self.fitter_r2 = [], [], [], []
        if len(store) < 5:  # as upstream
            return None
        check_pysr()  # as upstream, before anything is fitted
        X, y = store.to_arrays()
        names = list(self._oracle.parameter_names)
        val = validation_rows(len(X))
        X_train, y_train, X_val, y_val = X[~val], y[~val], X[val], y[val]
        found: list[tuple[str, FittedEquation]] = []

        # The LLM's expressions, the current hypothesis first, as upstream orders them
        skeletons = list(skeleton_families or [])
        if skeletons and current_hypothesis and current_hypothesis not in _NO_HYPOTHESIS:
            skeletons.insert(0, current_hypothesis)
        for expr in dict.fromkeys(skeletons):
            if not expr or len(expr.strip()) < 3:
                continue
            try:
                eq = self._skeleton_fit_one(expr, X_train, y_train, X_val, y_val, names, names)
            except Exception:
                continue
            if eq is not None:
                found.append(("skeleton", eq))

        # Upstream's variable filter: the prefit and PySR see the inputs the hypothesis names
        columns = [i for i, p in enumerate(names) if p in relevant_vars] if relevant_vars else []
        columns = columns or list(range(len(names)))
        seen = [names[i] for i in columns]
        if self._powerlaw_prefit_enabled:
            prefit = self._power_law_prefit(X_train[:, columns], y_train, seen, names)
            if prefit is not None:
                found.append(("power-law", prefit))

        train_store = ExperimentStore(getattr(self._oracle, "domain", ""), names)
        for row, rate in zip(X_train.tolist(), y_train.tolist(), strict=True):
            train_store.add(
                OracleResult(dict(zip(names, row, strict=True)), rate, train_store._domain, 0.0)
            )
        symbolic = self._fit_pysr(
            X_train[:, columns],
            y_train,
            X_val[:, columns],
            y_val,
            seen,
            names,
            current_hypothesis=current_hypothesis,
            exponent_range=_exponent_range_from_slopes(train_store, self._oracle)
            or _exponent_range_from_hypothesis(current_hypothesis),
            n_iterations=n_iterations if n_iterations is not None else self._n_iterations,
            n_runs=max(1, n_diverse_runs),
        )
        if symbolic is not None:
            found.append(("pysr", symbolic))

        for source, eq in found:
            scored = rescore(eq, X_val, y_val)
            if scored.is_valid():
                self._add(source, scored, fitter_r2=float(eq.r2))
        self._add("constant", constant_candidate(y_train, X_val, y_val, n_train=len(y_train)))
        self.skel_candidates = [
            c for c, s in zip(self.candidates, self.sources, strict=True) if s == "skeleton"
        ]
        self._best = max(self.candidates, key=lambda c: float(c.r2))
        return self._best

    def _add(self, source: str, eq: FittedEquation, *, fitter_r2: float | None = None) -> None:
        self.candidates.append(eq)
        self.sources.append(source)
        self.fitter_r2.append(fitter_r2)

    def _fit_pysr(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        seen: list[str],
        names: list[str],
        *,
        current_hypothesis: str,
        exponent_range: tuple[float, float],
        n_iterations: int,
        n_runs: int,
    ) -> FittedEquation | None:
        """The PySR fit of upstream's `fit`, on the given split: the `euler_e` column, the fit of
        log10(y) when the rates span three decades, the operators and exponent range drawn from
        the hypothesis, 20 populations, and the constants snapped as upstream snaps them.

        Returns None, as upstream goes on without a symbolic candidate, when the fitted model
        cannot predict the validation rows or its law cannot be exported: failures of the law
        PySR found. A model that cannot be built or fitted raises `PySRError`: that is PySR
        failing, and the run has had no symbolic fit."""
        import pandas as pd
        import sympy

        columns = [*seen, "euler_e"]
        train_df = pd.DataFrame(
            np.column_stack([X_train, np.full(len(X_train), np.e)]), columns=columns
        )
        val_df = pd.DataFrame(np.column_stack([X_val, np.full(len(X_val), np.e)]), columns=columns)
        positive = y_train[y_train > 0]
        log_space = bool(
            len(positive) == len(y_train)
            and len(positive) >= 5
            and np.log10(positive.max()) - np.log10(positive.min()) >= 3.0
        )
        target = np.log10(y_train) if log_space else y_train
        unary = _unary_operators_from_hypothesis(
            current_hypothesis,
            getattr(self._oracle, "domain", None),
            getattr(self._oracle, "domain_tags", []),
        )

        model, best_r2 = None, -np.inf
        for run in range(n_runs):
            try:
                m = _make_pysr_model(
                    n_iterations,
                    unary,
                    populations=20,
                    random_state=run * 42,
                    exponent_range=exponent_range,
                )
                m.fit(train_df, target)
            except Exception as e:
                raise PySRError(f"the PySR fit raised {type(e).__name__}: {e}") from e
            try:
                pred = np.asarray(m.predict(val_df), dtype=float)
            except Exception as e:
                print(f"[CommonValidationLearner] PySR run {run + 1} gave no predictions: {e}")
                continue
            if log_space:
                pred = np.power(10.0, np.clip(pred, -300, 300))
            r2 = self._r2(y_val, pred)
            if model is None or r2 > best_r2:
                model, best_r2 = m, r2
        if model is None:
            return None
        try:
            expr = self._snap_constants(model.sympy())
            euler = sympy.Symbol("euler_e")
            if euler in expr.free_symbols:
                expr = expr.subs(euler, sympy.E)
            if log_space:
                law = self._to_law_str(sympy.Pow(sympy.Integer(10), expr), names)
                form = f"10**({expr})"
            else:
                law, form = self._to_law_str(expr, names), str(expr)
        except Exception as e:
            print(f"[CommonValidationLearner] failed to export the PySR result: {e}")
            return None
        return FittedEquation(
            law_str=law,
            skeleton_str=form,
            r2=float(best_r2),
            rmsle=float("nan"),
            constants={},
            n_data_points=len(X_train),
            expected_form=form,
        )


def rescore(eq: FittedEquation, X_val: np.ndarray, y_val: np.ndarray) -> FittedEquation:
    """`eq` with the R² and RMSLE (upstream's) of its law, executed, on the validation rows."""
    pred = predict_law(eq.law_str, X_val)
    return replace(
        eq, r2=EquationLearner._r2(y_val, pred), rmsle=EquationLearner._rmsle(y_val, pred)
    )


def constant_candidate(
    y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, *, n_train: int
) -> FittedEquation:
    """The training-median constant, scored on the validation rows. It is always a candidate:
    where its R² is undefined (the validation rates are all equal) it ranks last."""
    value = float(np.median(y_train))
    eq = rescore(
        FittedEquation(
            law_str=constant_law(value),
            skeleton_str=repr(value),
            r2=float("nan"),
            rmsle=float("nan"),
            constants={"C0": value},
            n_data_points=n_train,
            expected_form="constant: the median of the training rates",
        ),
        X_val,
        y_val,
    )
    if not eq.is_valid():
        eq = replace(eq, r2=_R2_FLOOR, rmsle=float("inf"))
    return eq


# The LLM


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


# Upstream's `LLMProposal` as a structured-output schema (D15). The API takes no numeric or
# length constraints and no free-form keys, so the bounds name the seven inputs, and the
# constraints of upstream's model (1 to 8 regions, at most 5 alternatives, ...) are checked when
# the reply is validated against it
PROPOSAL_SCHEMA: JSONSchema = _object(
    {
        "reasoning": {"type": "string"},
        "hypothesis": {"type": "string"},
        "search_regions": {
            "type": "array",
            "items": _object(
                {
                    "bounds": _object(
                        {
                            name: {"type": "array", "items": {"type": "number"}}
                            for name in INPUT_NAMES
                        }
                    ),
                    "n_experiments": {"type": "integer"},
                    "priority": {"type": "string", "enum": ["high", "medium", "low"]},
                    "rationale": {"type": "string"},
                }
            ),
        },
        "phase": {"type": "string", "enum": ["discovery", "validation", "contradiction"]},
        "confidence": {"type": "number"},
        "done": {"type": "boolean"},
        "alternate_hypotheses": {"type": "array", "items": {"type": "string"}},
    }
)
# The structured-output schema of each reply model the baseline asks for. A model without one
# is asked for in the prompt alone, as upstream asks for all of them
STRUCTURED: dict[type[BaseModel], JSONSchema] = {LLMProposal: PROPOSAL_SCHEMA}


@dataclass(frozen=True)
class ScilabCall:
    """One LLM request of a run, as the log records it."""

    call_id: str  # its `call_id` in `LLMClient.complete`, its key in the reply cache
    request_id: str | None  # the provider's ID of the request
    kind: str  # upstream's name of the call, such as "propose_experiments" or "arbitrate"
    error: str | None  # why the reply was not used; None for the reply used


class ScilabClient(UpstreamClient):
    """Upstream's client interface, `complete` and `complete_json`, over an `LLMClient`.

    It is a subclass of upstream's client so that it can stand in for one, and builds none of
    upstream's own (OpenAI or Together): `__init__` does not call upstream's.

    The system and user prompts are upstream's, word for word: `complete_json` appends the
    reply's JSON schema to the system prompt as upstream's client does. What changes is the
    transport. A reply model with an entry in `STRUCTURED` is also requested as structured
    output (D15) when `structured_output` is on. The token cap is the client's, not upstream's
    `max_tokens`, which leaves no room for thinking. A reply that is not complete, or that does
    not validate against the reply model, is asked for again under a new call ID, up to
    `attempts` times (D27); after that `complete_json` raises `ScilabReplyError` and `complete`
    returns an empty string, which upstream's arbitration treats as no choice.

    Call IDs are `<call_prefix>/call<kk>/try<a>`: `kk` counts the calls of the run from 0.
    `calls` lists every request answered.

    A request that fails raises `LLMError`, as `LLMClient.complete` does, and `failure` keeps
    it: upstream's loop catches every exception around some of its calls, the arbitration among
    them, and goes on with a fallback, so `run_budget` raises `failure` once the loop returns.
    """

    def __init__(
        self,
        llm: LLMClient,
        *,
        call_prefix: str,
        attempts: int = SCILAB_DEFAULTS.attempts,
        structured_output: bool = DEFAULTS.structured_output,
    ) -> None:
        self.llm = llm
        self.call_prefix = call_prefix
        self.attempts = attempts
        self.structured_output = structured_output
        self.calls: list[ScilabCall] = []
        self.n_calls = 0
        self.failure: LLMError | None = None  # the first request that failed, if one did

    def complete(self, messages: list[dict], system: str, max_tokens: int | None = None) -> str:
        user, base = self._user(messages), self._next()
        for attempt in range(1, self.attempts + 1):
            call_id = f"{base}/try{attempt}"
            reply = self._send(system, user, call_id)
            if reply.ok:
                self.calls.append(ScilabCall(call_id, reply.request_id, "arbitrate", None))
                return _strip(reply.text)
            self.calls.append(ScilabCall(call_id, reply.request_id, "arbitrate", _unusable(reply)))
        return ""

    def complete_json[M: BaseModel](
        self,
        messages: list[dict],
        system: str,
        schema: type[M],
        tool_name: str = "output",
        max_tokens: int | None = None,
    ) -> M:
        user, base = self._user(messages), self._next()
        described = schema.model_json_schema()
        fields = ", ".join(f'"{k}"' for k in described.get("properties", {}))
        # The words of upstream's `LLMClient.complete_json`
        json_system = (
            f"{system}\n\n"
            f"You MUST respond with a single valid JSON object with these fields: {fields}. "
            f"Fill in every field with actual content — do NOT echo or return the schema itself."
            f"\n\nSCHEMA:\n{_schema_to_prompt(described)}"
        )
        structured = STRUCTURED.get(schema) if self.structured_output else None
        error = "no attempt was made"
        for attempt in range(1, self.attempts + 1):
            call_id = f"{base}/try{attempt}"
            reply = self._send(json_system, user, call_id, structured)
            try:
                if not reply.ok:
                    raise ValueError(_unusable(reply))
                value = schema.model_validate(
                    _normalize_bounds_payload(json.loads(_strip(reply.text)))
                )
            except ValueError as e:  # not complete, not JSON, or not the reply model
                error = " ".join(str(e).split())
                self.calls.append(ScilabCall(call_id, reply.request_id, tool_name, error))
                continue
            self.calls.append(ScilabCall(call_id, reply.request_id, tool_name, None))
            return value
        raise ScilabReplyError(
            f"{tool_name}: no usable reply in {self.attempts} attempts ({base}); the last: {error}"
        )

    def _send(
        self, system: str, user: str, call_id: str, schema: JSONSchema | None = None
    ) -> Reply:
        try:
            return self.llm.complete(system, user, schema=schema, call_id=call_id)
        except LLMError as e:
            if self.failure is None:
                self.failure = e
            raise

    def _next(self) -> str:
        base = f"{self.call_prefix}/call{self.n_calls:02d}"
        self.n_calls += 1
        return base

    @staticmethod
    def _user(messages: list[dict]) -> str:
        if len(messages) != 1 or messages[0].get("role") != "user":
            raise ValueError("the baseline sends one user message per call")
        return str(messages[0]["content"])


def _strip(text: str) -> str:
    """A reply without what upstream's client strips: thinking tags and a code fence."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json|text)?\s*", "", text)
    return re.sub(r"\s*```$", "", text)


def _unusable(reply: Any) -> str:
    detail = f" ({reply.stop_detail})" if reply.stop_detail else ""
    return f"the reply stopped with {reply.stop_reason.value}{detail}"


# One run: the loop at one budget


class ScilabLoop(DiscoveryLoop):
    """Upstream's discovery loop, on our client and, for the common-validation selector, our
    learner. It writes no result files: the cell's log holds what the run found."""

    def __init__(
        self,
        config: DiscoveryConfig,
        *,
        oracle: ScilabOracle,
        client: ScilabClient,
        selector: str = SCILAB_DEFAULTS.selector,
    ) -> None:
        super().__init__(config, oracle=oracle, llm_client=client)
        self.selector = selector
        if selector == "common-validation":
            self._eq_learner = CommonValidationLearner(
                oracle=oracle,
                n_iterations=config.pysr_n_iterations,
                powerlaw_prefit=config.powerlaw_prefit,
            )

    def _policy_fit_equations(
        self, goal, hypothesis, n_iterations, relevant_vars=None, skeleton_families=None
    ):
        learner = self._eq_learner
        if not isinstance(learner, CommonValidationLearner):
            return super()._policy_fit_equations(
                goal, hypothesis, n_iterations, relevant_vars, skeleton_families
            )
        best = learner.fit(
            self._store,
            goal,
            hypothesis,
            n_iterations=n_iterations,
            n_diverse_runs=self._cfg.n_diverse_pysr_runs,
            relevant_vars=relevant_vars,
            skeleton_families=skeleton_families,
        )
        # The best first, as upstream lists its pool
        return best, sorted(learner.candidates, key=lambda c: c is not best)

    def _validated_hypothesis_candidates(self, top_k: int = 3) -> list[FittedEquation]:
        """Upstream's memory-derived candidates. Under the common-validation selector they are
        fitted on the training rows and scored on the validation rows, as the others are."""
        learner = self._eq_learner
        if not isinstance(learner, CommonValidationLearner):
            return super()._validated_hypothesis_candidates(top_k)
        records = self._memory.get_validated_hypotheses(top_k=max(1, top_k))
        if not records or len(self._store) < 5:
            return []
        X, y = self._store.to_arrays()
        val = validation_rows(len(X))
        out: list[FittedEquation] = []
        for rec in records:
            fit = self._fit_hypothesis_expression(rec.hypothesis, X[~val], y[~val])
            if fit is None:
                continue
            eq = rescore(
                FittedEquation(
                    law_str=str(fit["law_str"]),
                    skeleton_str=str(fit["expr"]),
                    r2=float(fit["r2"]),
                    rmsle=float(fit["rmsle"]),
                    constants=dict(fit["constants"]),
                    n_data_points=int((~val).sum()),
                    expected_form=str(rec.hypothesis),
                ),
                X[val],
                y[val],
            )
            if eq.is_valid() and eq.skeleton_str.strip().lower() not in {
                c.skeleton_str.strip().lower() for c in out
            }:
                out.append(eq)
                learner._add("memory", eq, fitter_r2=float(fit["r2"]))
        return sorted(out, key=lambda c: c.rmsle)[:top_k]

    def _save_results(self, result: Any) -> None:
        return None


@dataclass(frozen=True)
class ScilabEvaluation:
    """A run's law, scored as an MDA step is (spec §7). An infinite score is a failure."""

    rmsle: float  # on the benchmark's test grid
    nmsle: float  # on the cell's query set (D11)
    passed: bool  # rmsle below the pass threshold


@dataclass(frozen=True)
class IterationRecord:
    """One outer iteration of a run: the LLM's proposal, then the batch it led to."""

    hypothesis: str  # the working hypothesis after the proposal
    alternates: list[str]  # the LLM's alternative hypotheses
    sweep: str | None  # the input upstream's warm sweep varied, overriding the LLM's regions
    phase: str  # upstream's phase: "discovery" or "validation"
    acquisition: str  # how the selector chose the batch, such as "disagree"
    n_observed: int  # observations so far, the batch included


@dataclass(frozen=True)
class BudgetRecord:
    """One run of the pipeline: everything recorded at one budget."""

    budget: int  # B, the observations the run collected, all its own
    status: str  # a `RunStatus`: "ok", "no-law" (nothing was selected) or "failed"
    error: str | None  # why a failed run failed
    x: list[list[float]]  # the conditions observed, in order
    y: list[float]  # their observed rates
    iterations: list[IterationRecord]
    candidates: list[CandidateRecord]  # the final selection's pool; empty under "original"
    law: str | None  # the run's law, `discovered_law(...)`; None when there is none
    form: str | None  # the law as upstream prints it
    llm_calls: list[ScilabCall]
    seconds: float  # wall time of the run
    eval: ScilabEvaluation


def discovery_config(
    world: str, budget: int, scilab: ScilabConfig, config: MDAConfig
) -> DiscoveryConfig:
    """Upstream's settings for one run: those of its ChemBench budget runner
    (`scripts/run_chembench_llm_autoscilab_budget.py`, through `run_llm_pipeline`), with the
    paper's changes (App. B.3, D25)."""
    return DiscoveryConfig(
        domain_id=world if scilab.show_world else HIDDEN_WORLD,
        goal=GOAL,  # the paper's; upstream's names the mechanism
        budget=budget,
        noise_level=NOISE,  # the paper's; upstream's runner uses none
        difficulty=DIFFICULTY,  # the paper's; upstream's manifest is easy
        law_version=LAW_VERSION,
        acquisition="ei",
        eq_learner_every=20,
        pysr_n_iterations=scilab.pysr_iterations,
        max_experiments_per_iter=scilab.batch_size,
        llm_model=config.llm_model,
        policy="families_v3",
        use_domain_tags=False,
        hypothesis_grammar_source="universal",
        strong_model=None,
        ensemble_mode=False,
        max_completion_tokens=config.llm_max_tokens,
        confidence_threshold=1.1,  # upstream's runner: never stop before the budget
        # The paper's: "intermediate symbolic refinement is disabled", and no ground truth
        iterative_refinement_enabled=False,
        mid_run_gt_eval=False,
    )


def selector_seed(seed: int, budget: int) -> int:
    """The seed of NumPy's global generator during the run of `budget` in a cell (D29)."""
    return int(np.random.SeedSequence([seed, budget, _SELECTOR_STREAM]).generate_state(1)[0])


def run_budget(
    world: str,
    seed: int,
    budget: int,
    llm: LLMClient,
    *,
    call_prefix: str,
    config: MDAConfig = DEFAULTS,
    scilab: ScilabConfig = SCILAB_DEFAULTS,
    trace: io.TextIOBase | None = None,
) -> tuple[BudgetRecord, str | None]:
    """Run the pipeline once, to exactly `budget` observations. Returns the run's record, not
    yet scored (its `eval` is the failure's, which `run_scilab_cell` replaces), and the law to
    score, None when the run has none.

    `call_prefix` starts the run's call IDs, `<call_prefix>/b<BB>/call<kk>/try<a>`. Upstream
    prints its progress; it goes to `trace`, or nowhere. NumPy's global generator, from which
    upstream's selector draws, is seeded for the run and restored after it. A proposal with no
    usable reply fails the run, which then has no law (D27).

    Raises `LLMError` when a request fails, also at the arbitration, where upstream's loop
    catches it and takes the candidate with the best R²; and `PySRError` when PySR cannot be
    imported, before any observation or request is made, or when its fit raises (under the
    common-validation selector: upstream's learner goes on without a symbolic candidate).
    Either fails the cell, which a rerun retries.
    """
    check_pysr()
    oracle = ScilabOracle(world, show_world=scilab.show_world)
    client = ScilabClient(
        llm,
        call_prefix=f"{call_prefix}/b{budget:02d}",
        attempts=scilab.attempts,
        structured_output=config.structured_output,
    )
    loop = ScilabLoop(
        discovery_config(world, budget, scilab, config),
        oracle=oracle,
        client=client,
        selector=scilab.selector,
    )
    sink = trace if trace is not None else io.StringIO()
    # Upstream's selector draws from NumPy's global generator, so that is the one to seed
    state = np.random.get_state()  # noqa: NPY002
    started = time.monotonic()
    status, error, best = "ok", None, None
    try:
        np.random.seed(selector_seed(seed, budget))  # noqa: NPY002
        with contextlib.redirect_stdout(sink), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            best = loop.run().best_equation
    except ScilabReplyError as e:
        status, error = "failed", str(e)
    finally:
        np.random.set_state(state)  # noqa: NPY002
    if client.failure is not None:
        # Upstream's loop caught the failure and went on without the reply
        raise client.failure
    if status == "ok" and best is None:
        status = "no-law"

    X, y = loop._store.to_arrays()
    learner = loop._eq_learner
    candidates = []
    if isinstance(learner, CommonValidationLearner):
        for eq, source, fitter in zip(
            learner.candidates, learner.sources, learner.fitter_r2, strict=True
        ):
            candidates.append(
                CandidateRecord(
                    source=source,
                    form=eq.skeleton_str,
                    law=eq.law_str,
                    r2=float(eq.r2),
                    rmsle=float(eq.rmsle),
                    fitter_r2=fitter,
                    chosen=eq is best,
                )
            )
    record = BudgetRecord(
        budget=budget,
        status=status,
        error=error,
        x=X.tolist(),
        y=y.tolist(),
        iterations=[
            IterationRecord(
                hypothesis=str(h["hypothesis"]),
                alternates=[str(a) for a in h["alternate_hypotheses"]],
                sweep=h["warm_sweep_param"],
                phase=str(h["phase"]),
                acquisition=str(h["acquisition"]),
                n_observed=int(h["oracle_calls"]),
            )
            for h in loop._history
        ],
        candidates=candidates,
        law=None if best is None else best.law_str,
        form=None if best is None else best.skeleton_str,
        llm_calls=list(client.calls),
        seconds=time.monotonic() - started,
        eval=ScilabEvaluation(float("inf"), float("inf"), False),
    )
    return record, record.law


# One cell


@dataclass(frozen=True)
class ScilabLog:
    """Everything recorded for one cell of the baseline: one independent run per budget.

    The format is that of `RunLog` where the two share a field (`world`, `seed`, `config`,
    `steps[i].budget`, `steps[i].eval` with `rmsle`, `nmsle` and `passed`, strict JSON with
    non-finite numbers as strings), and its `schema` is one `RunLog.from_json` refuses. Unlike a
    run log's, the steps share no observations: `steps[i].x` are the run's own.
    """

    world: str
    seed: int
    config: dict[str, Any]  # `MDAConfig.to_dict()`
    scilab: dict[str, Any]  # `ScilabConfig.to_dict()`
    queries: list[list[float]]  # the query set (D11)
    steps: list[BudgetRecord]
    schema: str = SCHEMA

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(_encode(asdict(self)), allow_nan=False, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> "ScilabLog":
        d = json.loads(text)
        if d.get("schema") != SCHEMA:
            raise ValueError(f"SciLab log has schema {d.get('schema')!r}, expected {SCHEMA!r}")
        return cls(
            world=d["world"],
            seed=d["seed"],
            config=d["config"],
            scilab=d["scilab"],
            queries=[[float(v) for v in row] for row in d["queries"]],
            steps=[_budget_record(r) for r in d["steps"]],
            schema=d["schema"],
        )


def _budget_record(r: dict[str, Any]) -> BudgetRecord:
    return BudgetRecord(
        budget=r["budget"],
        status=r["status"],
        error=r["error"],
        x=[[float(v) for v in row] for row in r["x"]],
        y=[float(v) for v in r["y"]],
        iterations=[IterationRecord(**i) for i in r["iterations"]],
        candidates=[
            CandidateRecord(
                source=c["source"],
                form=c["form"],
                law=c["law"],
                r2=float(c["r2"]),
                rmsle=float(c["rmsle"]),
                fitter_r2=None if c["fitter_r2"] is None else float(c["fitter_r2"]),
                chosen=c["chosen"],
            )
            for c in r["candidates"]
        ],
        law=r["law"],
        form=r["form"],
        llm_calls=[ScilabCall(**c) for c in r["llm_calls"]],
        seconds=float(r["seconds"]),
        eval=ScilabEvaluation(
            rmsle=float(r["eval"]["rmsle"]),
            nmsle=float(r["eval"]["nmsle"]),
            passed=bool(r["eval"]["passed"]),
        ),
    )


def evaluate_law(law: str | None, world: World, queries: Conditions) -> ScilabEvaluation:
    """Score a run's law as `mda.run` scores an MDA predictor: RMSLE and pass on the benchmark's
    test grid, nMSLE on `queries`, each against the noiseless truth. No law, or a law that gives
    no real, finite rate somewhere on a set, scores infinite there; a law that cannot be
    evaluated on the test grid does not pass (App. B.1)."""
    if law is None:
        return ScilabEvaluation(float("inf"), float("inf"), False)
    X_test = world.heldout(TEST_SEED, N_TEST)
    y_test, y_hat = world.truth(X_test), predict_law(law, X_test)
    return ScilabEvaluation(
        rmsle=rmsle(y_hat, y_test),
        nmsle=nmsle(predict_law(law, queries), world.truth(queries)),
        passed=passed(y_hat, y_test),
    )


def run_scilab_cell(
    world: str,
    seed: int,
    llm: LLMClient,
    *,
    call_prefix: str,
    config: MDAConfig = DEFAULTS,
    scilab: ScilabConfig = SCILAB_DEFAULTS,
    trace: io.TextIOBase | None = None,
) -> ScilabLog:
    """Run one cell of the baseline: the pipeline once per budget of `scilab.budgets`, each run
    scored on the test grid and on the cell's query set (D11), which every arm shares.

    `seed` is the replicate: it seeds the query set and the selector's draws, and is part of
    every call ID, so each replicate gets its own LLM replies. It does not change the world's
    noise (spec §1).
    """
    w = World(WorldSpec(world))
    queries = query_set(w, seed, config.n_query)
    steps = []
    for budget in scilab.budgets:
        if trace is not None:
            trace.write(f"\n===== {world} seed {seed}: budget {budget} =====\n")
        record, law = run_budget(
            world,
            seed,
            budget,
            llm,
            call_prefix=call_prefix,
            config=config,
            scilab=scilab,
            trace=trace,
        )
        steps.append(replace(record, eval=evaluate_law(law, w, queries)))
    return ScilabLog(
        world=world,
        seed=seed,
        config=config.to_dict(),
        scilab=scilab.to_dict(),
        queries=queries.tolist(),
        steps=steps,
    )


# The arm, and its grid


@dataclass(frozen=True)
class ScilabArm:
    """The baseline as an arm: the settings of every cell.

    An arm file, `configs/scilab/<name>.json`, holds `{"description": ..., "config": {...},
    "scilab": {...}}`, where `config` and `scilab` hold the `MDAConfig` and `ScilabConfig` fields
    that differ from the defaults. The name is the file's stem; it labels the out dir and starts
    the arm's call IDs.
    """

    name: str
    config: MDAConfig = DEFAULTS
    scilab: ScilabConfig = SCILAB_DEFAULTS
    description: str = ""

    def __post_init__(self) -> None:
        if not _ARM_NAME.fullmatch(self.name) or self.name in (".", ".."):
            raise ValueError(
                f"invalid arm name {self.name!r}: use letters, digits, `_`, `-` and `.`"
            )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "ScilabArm":
        """The arm in a JSON file, named after the file's stem."""
        path = Path(path)
        try:
            d = json.loads(path.read_text())
            if not isinstance(d, dict):
                raise ValueError("a SciLab arm file holds a JSON object")
            unknown = set(d) - _ARM_KEYS
            if unknown:
                raise ValueError(
                    f"unknown keys {sorted(unknown)}; a SciLab arm has {sorted(_ARM_KEYS)}"
                )
            for key in ("config", "scilab"):
                if not isinstance(d.get(key, {}), dict):
                    raise ValueError(f'"{key}" must be an object of fields')
            try:
                config = MDAConfig.from_dict(d.get("config", {}))
                scilab = ScilabConfig.from_dict(d.get("scilab", {}))
            except TypeError as e:  # an unknown field
                raise ValueError(str(e)) from e
            description = d.get("description", "")
            if not isinstance(description, str):
                raise ValueError('"description" must be a string')
            return cls(path.stem, config, scilab, description)
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from e

    @property
    def identity(self) -> dict[str, Any]:
        """What makes two runs of the arm the same: both configs."""
        return {
            "baseline": "scilab",
            "config": self.config.to_dict(),
            "scilab": self.scilab.to_dict(),
        }

    @property
    def digest(self) -> str:
        text = json.dumps(self.identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(text.encode()).hexdigest()


# Builds the LLM client of a cell from the arm's config, the reply cache and the transcript
type ClientFactory = Callable[[MDAConfig, Path, Path | None], LLMClient]


def make_client(config: MDAConfig, cache_dir: Path, transcript: Path | None) -> LLMClient:
    """The default `ClientFactory`: `make_llm`, the client of the config's provider."""
    return make_llm(config, cache_dir=cache_dir, transcript=transcript)


@dataclass(frozen=True)
class _Cell:
    """What one cell of the baseline runs with, made in its worker process."""

    llm: LLMClient


@dataclass(frozen=True)
class _Build:
    """Builds a cell's `_Cell`: sent to the worker process by value, so it must pickle, and
    `client` with it, by reference."""

    client: ClientFactory

    def __call__(self, ctx: CellContext) -> _Cell:
        return _Cell(self.client(ctx.config, ctx.cache_dir, ctx.transcript))


def trace_path(ctx: CellContext) -> Path:
    """Where a cell's trace goes: what upstream's loop prints, next to the cell's log."""
    return ctx.out_dir / ctx.world / f"s{ctx.seed}.trace.txt"


@dataclass(frozen=True)
class _Run:
    """Runs a cell: sent to the worker process by value."""

    scilab: ScilabConfig

    def __call__(self, ctx: CellContext, cell: _Cell) -> str:
        path = trace_path(ctx)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as trace:  # a retried cell appends, as its transcript does
            return run_scilab_cell(
                ctx.world,
                ctx.seed,
                cell.llm,
                call_prefix=ctx.call_prefix,
                config=ctx.config,
                scilab=self.scilab,
                trace=trace,
            ).to_json()


def scilab_job(arm: ScilabArm, client: ClientFactory = make_client) -> GridJob:
    """The grid job of the baseline, whose cells build their LLM client with `client`."""
    config, scilab = arm.config.to_dict(), arm.scilab.to_dict()

    def check(text: str, world: str, seed: int) -> str | None:
        log = ScilabLog.from_json(text)
        if (log.world, log.seed) != (world, seed):
            return f"holds the cell ({log.world}, {log.seed})"
        if log.config != config or log.scilab != scilab:
            return (
                f"written under a config that differs in {_diff(log.config, config)} and SciLab "
                f"settings that differ in {_diff(log.scilab, scilab)}"
            )
        return None

    def mismatch(manifest: dict[str, Any]) -> str:
        differ = []
        if manifest.get("baseline") != "scilab":
            differ.append(f"baseline {manifest.get('baseline')!r} against 'scilab'")
        for key, mine in (("config", config), ("scilab", scilab)):
            other = manifest.get(key)
            differ.append(
                f"{key} differing in {_diff(other if isinstance(other, dict) else {}, mine)}"
            )
        return ", ".join(differ)

    return GridJob(
        name=arm.name,
        digest=arm.digest,
        header={
            "baseline": "scilab",
            "provider": arm.config.llm_provider,
            "model": arm.config.llm_model,
            "config": config,
            "scilab": scilab,
        },
        config=arm.config,
        build=_Build(client),
        run=_Run(arm.scilab),
        check=check,
        mismatch=mismatch,
        factory=f"the SciLab arm {arm.name!r}",
        built="its LLM client",
    )


def run_scilab_grid(
    arm: ScilabArm,
    worlds: Sequence[str],
    seeds: Sequence[int],
    *,
    out_dir: str | os.PathLike[str],
    cache_dir: str | os.PathLike[str] = "cache",
    jobs: int = 1,
    command: Sequence[str] | None = None,
    progress: Callable[[str], None] | None = None,
    client: ClientFactory = make_client,
) -> GridResult:
    """Run every (world, seed) cell of the baseline that `out_dir` does not hold yet, as
    `mda.grid.run_grid` runs an MDA arm: in parallel, resumable, with a manifest.

    A cell is the arm's five runs, so it takes minutes: each run ends with a PySR fit, which
    needs Julia (`pysr` installs it on first use). `client(config, cache_dir, transcript)` builds
    the LLM client of each cell in its worker process; the first is also built in this process
    before any cell starts, so that a client that cannot be built stops the run with
    `GridError`. Next to each log, `s<seed>.trace.txt` holds what upstream's loop printed.
    """
    return run_job(
        scilab_job(arm, client),
        worlds,
        seeds,
        out_dir=out_dir,
        cache_dir=cache_dir,
        jobs=jobs,
        command=command,
        progress=progress,
    )
