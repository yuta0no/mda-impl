"""The two in-context-learning (ICL) baselines (spec §8, D16; blueprint §10).

The LLM forecasts the rates at a cell's query conditions (`mda.run.query_set`, D11) from the
observations alone, with no model, and is scored by nMSLE on them, at each budget B:

- **ICL (+MDA design)**, `design="mda"`, replays an MDA arm's run logs: at budget B it sees the
  first B observations of the cell's history. The paper reuses "MDA's data" without naming an
  arm; we replay the hybrid arm, its primary one, by default.
- **ICL (+LLM design)**, `design="llm"`, starts from the passive data D0 and lets the LLM choose
  each further condition, one at a time, before observing it as `run_cell` does.

The forecast prompt is the paper's generic ICL forecaster template (App. G.2,
`prompts/icl_forecast.txt`) with the ChemBench world description of `prompts/chem_propose.txt`.
The design prompt (`prompts/icl_design.txt`) is ours, modelled on the paper's design prompts for
its other benchmarks. Replies use structured outputs (D15). A request whose reply is unusable
(not `ok`, or not in the format asked for) is made again once, with the error appended (D16);
after that a design is a random condition and a forecast a failure, an infinite nMSLE.

`run_icl_grid` runs an ICL arm over worlds × seeds with the grid's machinery (`mda.grid.run_job`):
in parallel, resumable, with a manifest. For ICL (+MDA design), whose prompts are known before any
reply, it can first send every first-attempt forecast through the Message Batches API at half
price (`mda.llm.run_batch`), after which the cells replay them from the reply cache.
"""

import hashlib
import json
import math
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np

from mda.arrays import Condition, Conditions, Queries, QueryRates, Rates
from mda.bench import BOUNDS, INPUT_NAMES, World, WorldSpec
from mda.config import DEFAULTS, ICL_DEFAULTS, ICLConfig, MDAConfig
from mda.design import random_design
from mda.grid import (
    MANIFEST,
    CellContext,
    GridError,
    GridJob,
    GridResult,
    _diff,
    cell_path,
    run_job,
)
from mda.llm import BatchCall, JSONSchema, LLMClient, Reply, Request, make_llm, run_batch
from mda.metrics import nmsle
from mda.propose import WORLD_DESCRIPTION, _experiment_lines, _num
from mda.run import RunLog, _encode, passive_design, query_set

type ICLDesign = Literal["mda", "llm"]  # who chose the observations: MDA, or the LLM itself
type DesignHow = Literal[
    "llm", "retry", "random"
]  # LLM at the first attempt, after a retry, or not
type ForecastHow = Literal["llm", "retry", "failed"]

SCHEMA = "icl/1"  # version of the ICL log format; `RunLog.from_json` refuses it
_ARM_NAME = re.compile(r"[A-Za-z0-9_.-]+")
_ARM_KEYS = {"description", "design", "config", "icl"}
# Stream of the per-step generator of a random fallback condition, seeded by (cell seed, step,
# stream) as in `MDAAgent`, whose fits and designs use streams 1 and 2
_FALLBACK_STREAM = 3


class ICLReplyError(ValueError):
    """A reply that is not in the format the prompt asks for. The message says why, and is what
    a retry appends to the prompt."""


# The prompts (D16)

PROMPTS = Path(__file__).parent / "prompts"
FORECAST_TEMPLATE = PROMPTS / "icl_forecast.txt"  # App. G.2, verbatim
DESIGN_TEMPLATE = PROMPTS / "icl_design.txt"  # ours

# What a retry appends to the prompt, after a blank line. The paper's ICL prompts for its other
# benchmarks append the error to their one format-only retry; these are its words, from the glucose
# forecast and design prompts (App. G)
FORECAST_RETRY = "Previous output failed schema validation: {error}."
DESIGN_RETRY = "Invalid previous selection: {error}"


def _world_description() -> str:
    """The world description of `chem_propose.txt` without its last sentence, which asks for an
    algebraic law: the ICL baselines build no model."""
    head, sep, _ = WORLD_DESCRIPTION.partition(" Discover an algebraic law")
    if not sep or not head.endswith("."):
        raise ValueError("unexpected world description in chem_propose.txt")
    return head


WORLD = _world_description()


@dataclass(frozen=True)
class _ForecastTemplate:
    system: str
    experiments: str  # "Observed experiments (inputs -> outcome):"
    request: str  # "Predict the outcome for each of these <Q> new inputs, ...:"
    reply: str  # 'Return JSON: {"predictions": [...]}'


def _load_forecast_template(text: str) -> _ForecastTemplate:
    """The fixed lines of the forecaster template (App. G.2), checking its layout: a `SYSTEM:`
    block, a `USER (...)` line with the placeholder of the problem description, the experiments
    header with its placeholder line, then the request with its example query lines and the
    reply format. Placeholder and example lines are not sent."""
    blocks = [b.split("\n") for b in text.strip("\n").split("\n\n")]
    shape = [len(b) for b in blocks]
    if shape != [2, 2, 2, 5]:
        raise ValueError(f"unexpected layout of {FORECAST_TEMPLATE.name}: block sizes {shape}")
    system, (user, description), (experiments, rows), (request, q0, q1, more, reply) = blocks
    ok = (
        system[0] == "SYSTEM:"
        and user.startswith("USER (")
        and description.startswith("<")
        and rows.startswith("  <")
        and request.count("<Q>") == 1
        and q0 == "  [0] <inputs>"
        and q1 == "  [1] <inputs>"
        and more.strip() == "..."
        and '"predictions"' in reply
    )
    if not ok:
        raise ValueError(f"unexpected layout of {FORECAST_TEMPLATE.name}")
    return _ForecastTemplate(system[1], experiments, request, reply)


@dataclass(frozen=True)
class _DesignTemplate:
    system: str
    request: str  # "Choose one new experiment ..."
    experiments: str  # "Observed experiments (inputs -> r0):"
    bounds: str  # "Input bounds ...:"
    reply: str  # 'Reply exactly as {...}.'


def _load_design_template(text: str) -> _DesignTemplate:
    """The fixed lines of our design template, laid out as `chem_propose.txt` is: a `SYSTEM:`
    block, a `USER (...)` line with the placeholder of the world description, then the request,
    the experiments, the input bounds and the reply format, each placeholder line indented."""
    blocks = [b.split("\n") for b in text.strip("\n").split("\n\n")]
    shape = [len(b) for b in blocks]
    if shape != [2, 2, 1, 2, 2, 1]:
        raise ValueError(f"unexpected layout of {DESIGN_TEMPLATE.name}: block sizes {shape}")
    system, (user, description), (request,), (experiments, rows), (bounds, lines), (reply,) = blocks
    ok = (
        system[0] == "SYSTEM:"
        and user.startswith("USER (")
        and description == "<world description>"
        and rows.startswith("  <")
        and lines.startswith("  <")
        and all(f'"{name}"' in reply for name in INPUT_NAMES)
    )
    if not ok:
        raise ValueError(f"unexpected layout of {DESIGN_TEMPLATE.name}")
    return _DesignTemplate(system[1], request, experiments, bounds, reply)


_FORECAST = _load_forecast_template(FORECAST_TEMPLATE.read_text())
_DESIGN = _load_design_template(DESIGN_TEMPLATE.read_text())
FORECAST_SYSTEM = _FORECAST.system
DESIGN_SYSTEM = _DESIGN.system

# Structured outputs (D15), one schema per kind of reply. The API takes no numeric or length
# constraints, so the number of predictions and the bounds are checked when a reply is parsed
FORECAST_SCHEMA: JSONSchema = {
    "type": "object",
    "properties": {"predictions": {"type": "array", "items": {"type": "number"}}},
    "required": ["predictions"],
    "additionalProperties": False,
}
DESIGN_SCHEMA: JSONSchema = {
    "type": "object",
    "properties": {name: {"type": "number"} for name in INPUT_NAMES},
    "required": list(INPUT_NAMES),
    "additionalProperties": False,
}


def render_forecast_prompt(X: Conditions, y: Rates, queries: Queries) -> str:
    """The user prompt of the forecaster (App. G.2): the world description, the observations in
    data order, and the query conditions numbered from 0, in the number format of the proposer's
    prompt (4 significant digits, spec §9)."""
    t = _FORECAST
    query_lines = [f"  [{i}] {_inputs(q)}" for i, q in enumerate(queries)]
    return "\n\n".join(
        [
            WORLD,
            "\n".join([t.experiments, *_experiment_lines(X, y)]),
            "\n".join([t.request.replace("<Q>", str(len(queries))), *query_lines, t.reply]),
        ]
    )


def render_design_prompt(X: Conditions, y: Rates) -> str:
    """The user prompt of the ICL (+LLM design) arm's design request: the world description, the
    request, the observations in data order and the input bounds."""
    t = _DESIGN
    bounds = [
        f"  {name} in [{_num(lo)}, {_num(hi)}]"
        for name, (lo, hi) in zip(INPUT_NAMES, BOUNDS, strict=True)
    ]
    return "\n\n".join(
        [
            WORLD,
            t.request,
            "\n".join([t.experiments, *_experiment_lines(X, y)]),
            "\n".join([t.bounds, *bounds]),
            t.reply,
        ]
    )


def _inputs(x: Condition) -> str:
    return ", ".join(f"{name}={_num(v)}" for name, v in zip(INPUT_NAMES, x, strict=True))


# Parsing replies


def parse_forecast(text: str, n: int) -> Rates:
    """The predictions of a forecast reply, which must hold `n` finite numbers.

    The first JSON object in the text with a `predictions` key is used, so a reply in a code
    fence or with prose around it is accepted. Raises `ICLReplyError` otherwise."""
    reply = _first_object(text, "predictions")
    p = reply["predictions"]
    if not isinstance(p, list):
        raise ICLReplyError('"predictions" is not a list')
    if len(p) != n:
        raise ICLReplyError(f"expected {n} predictions, got {len(p)}")
    for i, v in enumerate(p):
        if not _is_finite_number(v):
            raise ICLReplyError(f"prediction [{i}] is not a finite number: {v!r}")
    return np.array(p, dtype=float)


def parse_design(text: str) -> Condition:
    """The condition of a design reply: one finite number per input, inside the input bounds.

    The first JSON object in the text with a `C_A` key is used. Raises `ICLReplyError` for a
    missing, extra or non-numeric input, or one outside its bounds."""
    reply = _first_object(text, INPUT_NAMES[0])
    missing = [name for name in INPUT_NAMES if name not in reply]
    if missing:
        raise ICLReplyError(f"missing inputs {missing}")
    extra = sorted(set(reply) - set(INPUT_NAMES))
    if extra:
        raise ICLReplyError(f"unknown inputs {extra}")
    for name in INPUT_NAMES:
        if not _is_finite_number(reply[name]):
            raise ICLReplyError(f"{name} is not a finite number: {reply[name]!r}")
    x = np.array([reply[name] for name in INPUT_NAMES], dtype=float)
    # The value is shown as the reply gave it: at the prompt's 4 significant digits, T=368.04
    # would read as its bound, 368
    outside = [
        f"{name}={reply[name]!r} is outside [{_num(lo)}, {_num(hi)}]"
        for name, v, (lo, hi) in zip(INPUT_NAMES, x, BOUNDS, strict=True)
        if not lo <= v <= hi
    ]
    if outside:
        raise ICLReplyError("; ".join(outside))
    return x


def _is_finite_number(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, int | float):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:  # an integer of more than 308 digits, too large for a float
        return False


def _first_object(text: str, key: str) -> dict[str, Any]:
    """The first JSON object in `text` that has `key`, decoding at every `{` as
    `mda.hypothesis.parse_hypotheses` does."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(text, start)
        except (ValueError, RecursionError):
            pass
        else:
            if isinstance(obj, dict) and key in obj:
                return obj
        start = text.find("{", start + 1)
    raise ICLReplyError(f'the reply has no JSON object with "{key}"')


def _unusable(reply: Reply) -> str:
    """Why a reply that is not `ok` cannot be used, as a retry reports it."""
    detail = f" ({reply.stop_detail})" if reply.stop_detail else ""
    return f"the reply stopped with {reply.stop_reason.value}{detail}"


# Requests, with the retry (D16, D17)


@dataclass(frozen=True)
class ICLCall:
    """One LLM request of an ICL step, as the log records it."""

    call_id: str  # the request's `call_id` in `LLMClient.complete`, its key in the reply cache
    request_id: str | None  # the provider's ID of the request
    error: str | None  # why the reply was not used; None for the reply used


def _ask[T](
    llm: LLMClient,
    system: str,
    user: str,
    schema: JSONSchema | None,
    *,
    call_base: str,
    attempts: int,
    parse: Callable[[str], T],
    retry: str,
) -> tuple[T | None, list[ICLCall]]:
    """Make the request, and again with the last error appended, up to `attempts` times, until a
    reply parses. Call IDs are `<call_base>/try<a>`. Returns the parsed reply, or None, and every
    request made. `LLMError`, a request that failed, is raised."""
    calls: list[ICLCall] = []
    prompt = user
    for attempt in range(1, attempts + 1):
        call_id = f"{call_base}/try{attempt}"
        reply = llm.complete(system, prompt, schema=schema, call_id=call_id)
        try:
            if not reply.ok:
                raise ICLReplyError(_unusable(reply))
            value = parse(reply.text)
        except ICLReplyError as e:
            calls.append(ICLCall(call_id, reply.request_id, str(e)))
            prompt = f"{user}\n\n{retry.format(error=e)}"
            continue
        calls.append(ICLCall(call_id, reply.request_id, None))
        return value, calls
    return None, calls


def forecast_request(
    X: Conditions, y: Rates, queries: Queries, config: MDAConfig = DEFAULTS
) -> Request:
    """The first attempt of a forecast: what `forecast` sends, and what the batch path sends."""
    schema = FORECAST_SCHEMA if config.structured_output else None
    return Request(FORECAST_SYSTEM, render_forecast_prompt(X, y, queries), schema)


def forecast(
    llm: LLMClient,
    X: Conditions,
    y: Rates,
    queries: Queries,
    *,
    call_base: str,
    config: MDAConfig = DEFAULTS,
    icl: ICLConfig = ICL_DEFAULTS,
) -> tuple[QueryRates | None, ForecastHow, list[ICLCall]]:
    """Ask the LLM for the rates at `queries` given the observations (X, y).

    Returns the predictions, or None when no attempt of `icl.attempts` gave a usable reply;
    how they were obtained ("llm" at the first attempt, "retry" later, or "failed"); and the
    requests made."""
    r = forecast_request(X, y, queries, config)
    predictions, calls = _ask(
        llm,
        r.system,
        r.user,
        r.schema,
        call_base=call_base,
        attempts=icl.attempts,
        parse=lambda text: parse_forecast(text, len(queries)),
        retry=FORECAST_RETRY,
    )
    if predictions is None:
        return None, "failed", calls
    return predictions, "llm" if len(calls) == 1 else "retry", calls


def choose_condition(
    llm: LLMClient,
    X: Conditions,
    y: Rates,
    *,
    call_base: str,
    rng: np.random.Generator,
    config: MDAConfig = DEFAULTS,
    icl: ICLConfig = ICL_DEFAULTS,
) -> tuple[Condition, DesignHow, list[ICLCall]]:
    """Ask the LLM for the next condition given the observations (X, y) (D16).

    Returns the condition; how it was chosen ("llm" at the first attempt, "retry" later, or
    "random" when no attempt of `icl.attempts` gave a condition inside the bounds, in which
    case it is `random_design(rng)`); and the requests made."""
    schema = DESIGN_SCHEMA if config.structured_output else None
    x, calls = _ask(
        llm,
        DESIGN_SYSTEM,
        render_design_prompt(X, y),
        schema,
        call_base=call_base,
        attempts=icl.attempts,
        parse=parse_design,
        retry=DESIGN_RETRY,
    )
    if x is None:
        return random_design(rng), "random", calls
    return x, "llm" if len(calls) == 1 else "retry", calls


# The run log


@dataclass(frozen=True)
class ICLEvaluation:
    nmsle: float  # on the cell's query set (D11); infinite for a failed forecast


@dataclass(frozen=True)
class ForecastRecord:
    """The forecast at one budget."""

    budget: int  # B: the forecast saw the first B observations of the cell
    predictions: list[float] | None  # one per query condition; None for a failed forecast
    how: str  # "llm", "retry" or "failed"
    calls: list[ICLCall]
    eval: ICLEvaluation


@dataclass(frozen=True)
class DesignRecord:
    """One condition chosen by the LLM (ICL (+LLM design) only), and its observation."""

    budget: int  # B once this observation is added
    x: list[float]
    y: float
    how: str  # "llm", "retry" or "random"
    calls: list[ICLCall]


@dataclass(frozen=True)
class ICLLog:
    """Everything recorded for one cell of an ICL arm.

    `x` and `y` are the cell's observations, D0 first; the forecast at budget B saw the first B.
    For ICL (+MDA design) they are the first observations of the source log, which `source`
    names with its hash; for ICL (+LLM design), D0 then the conditions of `designs`. `steps` has
    one forecast per budget, in increasing order. The format is that of `RunLog` where the two
    share a field (`world`, `seed`, `config`, `steps[i].budget`, `steps[i].eval.nmsle`, strict JSON
    with non-finite numbers as strings), and its `schema` is one `RunLog.from_json` refuses.
    """

    world: str
    seed: int
    design: str  # "mda" or "llm"
    config: dict[str, Any]  # `MDAConfig.to_dict()`
    icl: dict[str, Any]  # `ICLConfig.to_dict()`
    source: dict[str, Any] | None  # the replayed log: its dir, its arm's hash, its SHA-256
    x: list[list[float]]
    y: list[float]
    queries: list[list[float]]  # the query set (D11)
    designs: list[DesignRecord]
    steps: list[ForecastRecord]
    schema: str = SCHEMA

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(_encode(asdict(self)), allow_nan=False, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> "ICLLog":
        d = json.loads(text)
        if d.get("schema") != SCHEMA:
            raise ValueError(f"ICL log has schema {d.get('schema')!r}, expected {SCHEMA!r}")
        return cls(
            world=d["world"],
            seed=d["seed"],
            design=d["design"],
            config=d["config"],
            icl=d["icl"],
            source=d["source"],
            x=[[float(v) for v in row] for row in d["x"]],
            y=[float(v) for v in d["y"]],
            queries=[[float(v) for v in row] for row in d["queries"]],
            designs=[
                DesignRecord(
                    budget=r["budget"],
                    x=[float(v) for v in r["x"]],
                    y=float(r["y"]),
                    how=r["how"],
                    calls=[ICLCall(**c) for c in r["calls"]],
                )
                for r in d["designs"]
            ],
            steps=[
                ForecastRecord(
                    budget=r["budget"],
                    predictions=None
                    if r["predictions"] is None
                    else [float(v) for v in r["predictions"]],
                    how=r["how"],
                    calls=[ICLCall(**c) for c in r["calls"]],
                    eval=ICLEvaluation(nmsle=float(r["eval"]["nmsle"])),
                )
                for r in d["steps"]
            ],
            schema=d["schema"],
        )


# One cell


def budgets(config: MDAConfig = DEFAULTS, icl: ICLConfig = ICL_DEFAULTS) -> tuple[int, ...]:
    """The budgets of the forecasts: `icl.budgets`, or every B from len(D0) to
    len(D0) + n_active."""
    n0 = len(config.passive_c_a)
    return icl.budgets if icl.budgets is not None else tuple(range(n0, n0 + config.n_active + 1))


def run_icl_cell(
    world: str,
    seed: int,
    design: ICLDesign,
    llm: LLMClient,
    *,
    call_prefix: str,
    config: MDAConfig = DEFAULTS,
    icl: ICLConfig = ICL_DEFAULTS,
    history: tuple[Conditions, Rates] | None = None,
    source: dict[str, Any] | None = None,
) -> ICLLog:
    """Run one cell of an ICL baseline and return its log, with a forecast at each budget.

    For `design="mda"`, `history` is the observations to replay, D0 first, at least as many as
    the largest budget, and `source` describes where they come from, for the log. For
    `design="llm"`, the LLM chooses each condition after D0 until the largest budget is reached
    (D16), and each is observed as `run_cell` observes it.

    Call IDs are `<call_prefix>/forecast<BB>/try<a>` for the forecast at budget BB and
    `<call_prefix>/design<kk>/try<a>` for the kk-th condition chosen, from 01, so they do not
    depend on which budgets are forecast. A rerun with the same reply cache replays every reply.
    """
    w = World(WorldSpec(world))
    bs = budgets(config, icl)
    n0 = len(config.passive_c_a)
    if bs[0] < n0 or bs[-1] > n0 + config.n_active:
        raise ValueError(f"budgets {bs} are not within [{n0}, {n0 + config.n_active}]")
    queries = query_set(w, seed, config.n_query)
    truth = w.truth(queries)
    steps: list[ForecastRecord] = []
    designs: list[DesignRecord] = []

    def forecast_at(X: Conditions, y: Rates) -> None:
        b = len(y)
        predictions, how, calls = forecast(
            llm, X, y, queries, call_base=f"{call_prefix}/forecast{b:02d}", config=config, icl=icl
        )
        score = float("inf") if predictions is None else nmsle(predictions, truth)
        steps.append(
            ForecastRecord(
                budget=b,
                predictions=None if predictions is None else predictions.tolist(),
                how=how,
                calls=calls,
                eval=ICLEvaluation(score),
            )
        )

    if design == "mda":
        if history is None:
            raise ValueError("ICL (+MDA design) replays a history: pass `history`")
        X, y = history
        if len(y) < bs[-1]:
            raise ValueError(f"the history has {len(y)} observations, fewer than B = {bs[-1]}")
        X, y = X[: bs[-1]], y[: bs[-1]]
        for b in bs:
            forecast_at(X[:b], y[:b])
    elif design == "llm":
        if history is not None:
            raise ValueError("ICL (+LLM design) chooses its own observations: pass no `history`")
        X = passive_design(config)
        y = np.array([w.observe(x) for x in X])
        if n0 in bs:
            forecast_at(X, y)
        for k in range(1, bs[-1] - n0 + 1):
            rng = np.random.default_rng([seed, k, _FALLBACK_STREAM])
            x, how, calls = choose_condition(
                llm, X, y, call_base=f"{call_prefix}/design{k:02d}", rng=rng, config=config, icl=icl
            )
            r = w.observe(x)
            X, y = np.vstack([X, x]), np.append(y, r)
            designs.append(DesignRecord(len(y), x.tolist(), r, how, calls))
            if len(y) in bs:
                forecast_at(X, y)
    else:
        raise ValueError(f"unknown ICL design {design!r}")
    return ICLLog(
        world=world,
        seed=seed,
        design=design,
        config=config.to_dict(),
        icl=icl.to_dict(),
        source=source,
        x=X.tolist(),
        y=y.tolist(),
        queries=queries.tolist(),
        designs=designs,
        steps=steps,
    )


def forecast_calls(
    world: str,
    seed: int,
    history: tuple[Conditions, Rates],
    *,
    call_prefix: str,
    config: MDAConfig = DEFAULTS,
    icl: ICLConfig = ICL_DEFAULTS,
) -> list[BatchCall]:
    """The first attempt of every forecast of an ICL (+MDA design) cell, as `run_icl_cell` makes
    it: the requests the batch path sends."""
    queries = query_set(World(WorldSpec(world)), seed, config.n_query)
    X, y = history
    return [
        BatchCall(
            f"{call_prefix}/forecast{b:02d}/try1", forecast_request(X[:b], y[:b], queries, config)
        )
        for b in budgets(config, icl)
    ]


# Source logs (ICL (+MDA design))


@dataclass(frozen=True)
class Source:
    """The out dir of the MDA arm that ICL (+MDA design) replays."""

    dir: Path
    arm_hash: str  # its manifest's `arm_hash`
    proposer: str  # its proposer kind

    @classmethod
    def read(cls, path: str | os.PathLike[str]) -> "Source":
        """The MDA out dir at `path`. Raises `GridError` if it has no readable manifest of an MDA
        arm."""
        path = Path(path)
        try:
            manifest = json.loads((path / MANIFEST).read_text())
            return cls(path, manifest["arm_hash"], manifest["proposer"])
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise GridError(
                f"{path} is not the out dir of an MDA arm: its {MANIFEST} cannot be read as one "
                f"({e!r})"
            ) from e

    def history(self, world: str, seed: int) -> tuple[Conditions, Rates, str]:
        """The observations of a cell's log, D0 first, and the log's SHA-256."""
        text = cell_path(self.dir, world, seed).read_text()
        log = RunLog.from_json(text)
        if (log.world, log.seed) != (world, seed):
            raise ValueError(f"the log of ({world}, {seed}) holds ({log.world}, {log.seed})")
        X = [*log.x0, *(s.x for s in log.steps[1:])]
        y = [*log.y0, *(s.y for s in log.steps[1:])]
        if any(v is None for v in X) or any(v is None for v in y):
            raise ValueError(f"the log of ({world}, {seed}) has a step without an observation")
        return np.array(X, dtype=float), np.array(y, dtype=float), _sha256(text)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# The arm


@dataclass(frozen=True)
class ICLArm:
    """One ICL arm: who designs, and the settings of every cell.

    An arm file, `configs/icl/<name>.json`, holds `{"description": ..., "design": "mda" | "llm",
    "config": {...}, "icl": {...}}`, where `config` and `icl` hold the `MDAConfig` and
    `ICLConfig` fields that differ from the defaults. The name is the file's stem; it labels the
    out dir and starts the arm's call IDs.
    """

    name: str
    design: ICLDesign
    config: MDAConfig = DEFAULTS
    icl: ICLConfig = ICL_DEFAULTS
    description: str = ""

    def __post_init__(self) -> None:
        if not _ARM_NAME.fullmatch(self.name) or self.name in (".", ".."):
            raise ValueError(
                f"invalid arm name {self.name!r}: use letters, digits, `_`, `-` and `.`"
            )
        if self.design not in get_args(ICLDesign.__value__):
            raise ValueError(f'design must be "mda" or "llm", got {self.design!r}')
        n0 = len(self.config.passive_c_a)
        bs = budgets(self.config, self.icl)
        if bs[0] < n0 or bs[-1] > n0 + self.config.n_active:
            raise ValueError(
                f"budgets {list(bs)} are not within [{n0}, {n0 + self.config.n_active}]"
            )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "ICLArm":
        """The arm in a JSON file, named after the file's stem."""
        path = Path(path)
        try:
            d = json.loads(path.read_text())
            if not isinstance(d, dict):
                raise ValueError("an ICL arm file holds a JSON object")
            unknown = set(d) - _ARM_KEYS
            if unknown:
                raise ValueError(
                    f"unknown keys {sorted(unknown)}; an ICL arm has {sorted(_ARM_KEYS)}"
                )
            for key in ("config", "icl"):
                if not isinstance(d.get(key, {}), dict):
                    raise ValueError(f'"{key}" must be an object of fields')
            try:
                config = MDAConfig.from_dict(d.get("config", {}))
                icl = ICLConfig.from_dict(d.get("icl", {}))
            except TypeError as e:  # an unknown field
                raise ValueError(str(e)) from e
            description = d.get("description", "")
            if not isinstance(description, str):
                raise ValueError('"description" must be a string')
            design = d.get("design")
            if design not in get_args(ICLDesign.__value__):
                raise ValueError(f'"design" must be "mda" or "llm", got {design!r}')
            return cls(path.stem, design, config, icl, description)
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from e

    def identity(self, source: Source | None) -> dict[str, Any]:
        """What makes two runs of the arm the same: the design, both configs and, for ICL (+MDA
        design), the hash of the arm whose logs it replays."""
        return {
            "baseline": "icl",
            "design": self.design,
            "config": self.config.to_dict(),
            "icl": self.icl.to_dict(),
            "source_arm_hash": None if source is None else source.arm_hash,
        }

    def digest(self, source: Source | None) -> str:
        text = json.dumps(
            self.identity(source), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class _Cell:
    """What one cell of an ICL arm runs with, made in its worker process."""

    llm: LLMClient
    history: tuple[Conditions, Rates] | None
    source: dict[str, Any] | None


# Builds the LLM client of a cell, or of the batch step (no transcript), from the arm's config,
# the reply cache and the transcript
type ClientFactory = Callable[[MDAConfig, Path, Path | None], LLMClient]


def make_client(config: MDAConfig, cache_dir: Path, transcript: Path | None) -> LLMClient:
    """The default `ClientFactory`: `make_llm`, the client of the config's provider."""
    return make_llm(config, cache_dir=cache_dir, transcript=transcript)


@dataclass(frozen=True)
class _Build:
    """Builds a cell's `_Cell`: sent to the worker process by value, so it must pickle, and
    `client` with it, by reference."""

    design: ICLDesign
    source: Source | None
    client: ClientFactory

    def __call__(self, ctx: CellContext) -> _Cell:
        history, described = None, None
        if self.source is not None:
            X, y, digest = self.source.history(ctx.world, ctx.seed)
            history = (X, y)
            described = {
                "dir": str(self.source.dir),
                "arm_hash": self.source.arm_hash,
                "log_sha256": digest,
            }
        llm = self.client(ctx.config, ctx.cache_dir, ctx.transcript)
        return _Cell(llm, history, described)


@dataclass(frozen=True)
class _Run:
    """Runs a cell: sent to the worker process by value."""

    design: ICLDesign
    icl: ICLConfig

    def __call__(self, ctx: CellContext, cell: _Cell) -> str:
        return run_icl_cell(
            ctx.world,
            ctx.seed,
            self.design,
            cell.llm,
            call_prefix=ctx.call_prefix,
            config=ctx.config,
            icl=self.icl,
            history=cell.history,
            source=cell.source,
        ).to_json()


def icl_job(arm: ICLArm, source: Source | None, client: ClientFactory = make_client) -> GridJob:
    """The grid job of an ICL arm, replaying `source` for ICL (+MDA design), whose cells build
    their LLM client with `client`."""
    if (arm.design == "mda") != (source is not None):
        raise ValueError("ICL (+MDA design) needs a source out dir, and ICL (+LLM design) none")
    config, icl = arm.config.to_dict(), arm.icl.to_dict()

    def check(text: str, world: str, seed: int) -> str | None:
        log = ICLLog.from_json(text)
        if (log.world, log.seed) != (world, seed):
            return f"holds the cell ({log.world}, {log.seed})"
        if log.design != arm.design:
            return f"was written by the {log.design!r} design"
        if log.config != config or log.icl != icl:
            return (
                f"written under a config that differs in {_diff(log.config, config)} and ICL "
                f"settings that differ in {_diff(log.icl, icl)}"
            )
        if source is not None:
            digest = source.history(world, seed)[2]
            if log.source is None or log.source.get("log_sha256") != digest:
                return f"replayed a log of {source.dir} that has changed since"
        return None

    def mismatch(manifest: dict[str, Any]) -> str:
        theirs = {k: manifest.get(k) for k in ("baseline", "design", "source")}
        ours = {"baseline": "icl", "design": arm.design, "source": _source_header(source)}
        differ = [f"{k} {theirs[k]!r} against {ours[k]!r}" for k in ours if theirs[k] != ours[k]]
        for key, mine in (("config", config), ("icl", icl)):
            other = manifest.get(key)
            fields = _diff(other if isinstance(other, dict) else {}, mine)
            if fields:
                differ.append(f"{key} differing in {fields}")
        return ", ".join(differ) or "only the arm hash differs"

    return GridJob(
        name=arm.name,
        digest=arm.digest(source),
        header={
            "baseline": "icl",
            "design": arm.design,
            "provider": arm.config.llm_provider,
            "model": arm.config.llm_model,
            "config": config,
            "icl": icl,
            "source": _source_header(source),
        },
        config=arm.config,
        build=_Build(arm.design, source, client),
        run=_Run(arm.design, arm.icl),
        check=check,
        mismatch=mismatch,
        factory=f"the ICL arm {arm.name!r}",
        built="its LLM client",
    )


def _source_header(source: Source | None) -> dict[str, Any] | None:
    return None if source is None else {"arm_hash": source.arm_hash, "proposer": source.proposer}


def run_icl_grid(
    arm: ICLArm,
    worlds: Sequence[str],
    seeds: Sequence[int],
    *,
    out_dir: str | os.PathLike[str],
    source: str | os.PathLike[str] | None = None,
    cache_dir: str | os.PathLike[str] = "cache",
    jobs: int = 1,
    batch: bool = False,
    poll_interval: float = 60.0,
    command: Sequence[str] | None = None,
    progress: Callable[[str], None] | None = None,
    client: ClientFactory = make_client,
) -> GridResult:
    """Run every (world, seed) cell of an ICL arm that `out_dir` does not hold yet, as
    `mda.grid.run_grid` runs an MDA arm: in parallel, resumable, with a manifest.

    ICL (+MDA design) replays the logs of the MDA out dir `source`, which must hold a log of every
    cell requested with at least as many observations as the largest budget; a missing or short
    log stops the run before anything is written. A cell already done is redone only if its source
    log has changed, which stops the run as an out dir of another arm does. The source dir is
    recorded in the run's manifest entry, and each log records the hash of the log it replayed.

    With `batch`, the first attempt of every forecast of the cells to run that is not yet in the
    reply cache is first sent through the Message Batches API at half price (`run_batch`), polled
    every `poll_interval` seconds, and stored in the cache; the cells then replay those replies,
    and send only retries and requests the batch left unanswered. The batch's totals are recorded
    in the run's manifest entry as `batch`. Only ICL (+MDA design) can batch: the other arm's
    prompts depend on its earlier replies.

    `client(config, cache_dir, transcript)` builds the LLM client of each cell, in its worker
    process, and of the batch step, without a transcript; the default is `make_llm`'s. For
    `jobs > 1` it must be a module-level function. The cells' first client is also built in this
    process before any cell starts, so that a client that cannot be built (no API key, a model
    without a price) stops the run with `GridError`.
    """
    if batch and arm.design != "mda":
        raise ValueError("only ICL (+MDA design) can batch: its prompts are known in advance")
    src: Source | None = None
    if arm.design == "mda":
        if source is None:
            raise ValueError("ICL (+MDA design) needs the out dir of the MDA arm it replays")
        src = Source.read(source)
        _check_sources(src, arm, worlds, seeds)
    elif source is not None:
        raise ValueError("ICL (+LLM design) replays no source")
    job = icl_job(arm, src, client)

    before_cells = None
    if batch:
        assert src is not None
        say = progress if progress is not None else (lambda _: None)

        def before_cells(contexts: list[CellContext]) -> dict[str, Any]:
            assert src is not None
            calls = []
            for ctx in contexts:
                X, y, _ = src.history(ctx.world, ctx.seed)
                calls += forecast_calls(
                    ctx.world,
                    ctx.seed,
                    (X, y),
                    call_prefix=ctx.call_prefix,
                    config=arm.config,
                    icl=arm.icl,
                )
            llm = client(arm.config, Path(cache_dir), None)
            return run_batch(
                llm,
                calls,
                state_dir=Path(out_dir) / "batches",
                poll_interval=poll_interval,
                progress=say,
            )

    return run_job(
        job,
        worlds,
        seeds,
        out_dir=out_dir,
        cache_dir=cache_dir,
        jobs=jobs,
        command=command,
        progress=progress,
        before_cells=before_cells,
        run_info=None if src is None else {"source": str(src.dir)},
    )


def _check_sources(src: Source, arm: ICLArm, worlds: Sequence[str], seeds: Sequence[int]) -> None:
    """Raise `GridError` unless `src` holds a readable log of every cell with enough
    observations."""
    need = budgets(arm.config, arm.icl)[-1]
    problems = []
    for world in dict.fromkeys(worlds):
        for seed in dict.fromkeys(seeds):
            try:
                _, y, _ = src.history(world, seed)
            except FileNotFoundError:
                problems.append(f"{cell_path(src.dir, world, seed)}: missing")
                continue
            except (ValueError, KeyError, TypeError) as e:
                problems.append(f"{cell_path(src.dir, world, seed)}: cannot be read ({e!r})")
                continue
            if len(y) < need:
                problems.append(
                    f"{cell_path(src.dir, world, seed)}: {len(y)} observations, fewer than B = {need}"
                )
    if problems:
        raise GridError(
            f"{src.dir} cannot be replayed for every cell requested:\n  " + "\n  ".join(problems)
        )
