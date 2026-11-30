import json
import re
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import mda.cli
from mda.analysis import cohort, grid_cells, load_arm
from mda.bench import BOUNDS, INPUT_NAMES, World, WorldSpec
from mda.config import DEFAULTS, ICL_DEFAULTS, ICLConfig
from mda.design import random_design
from mda.grid import MANIFEST, Arm, GridError, cell_path, run_grid
from mda.icl import (
    DESIGN_RETRY,
    DESIGN_SCHEMA,
    DESIGN_SYSTEM,
    DESIGN_TEMPLATE,
    FORECAST_RETRY,
    FORECAST_SCHEMA,
    FORECAST_SYSTEM,
    FORECAST_TEMPLATE,
    WORLD,
    ICLArm,
    ICLCall,
    ICLLog,
    ICLReplyError,
    Source,
    _load_design_template,
    _load_forecast_template,
    budgets,
    choose_condition,
    forecast,
    forecast_calls,
    parse_design,
    parse_forecast,
    render_design_prompt,
    render_forecast_prompt,
    run_icl_cell,
    run_icl_grid,
)
from mda.llm import (
    FakeLLM,
    LLMError,
    Pricing,
    Rates,
    Reply,
    Request,
    StopReason,
    Usage,
    run_batch,
)
from mda.metrics import nmsle
from mda.propose import WORLD_DESCRIPTION
from mda.run import RunLog, passive_design, query_set

ROOT = Path(__file__).resolve().parents[1]
C0, C1 = "c0_michaelis_menten", "c1_competitive_inhibition"
# Two active experiments: budgets 3, 4 and 5. The source arm's cells stop early and fit fast
SMALL = replace(DEFAULTS, n_active=2)
SOURCE_CONFIG = replace(SMALL, n_starts=1, n_evals=9)
# Priced, so that totals and the batch discount show
PRICE = Pricing(Rates(1.0, 2.0, 0.0, 0.0))
USAGE = Usage(input_tokens=1000, output_tokens=500)  # $0.002 per reply at PRICE


# A fake LLM that answers both kinds of request


def answer(request: Request) -> Reply:
    """A usable reply to either request: the mean of the observed rates at every query, or a
    condition that depends on the number of observations."""
    rates = [float(v) for v in re.findall(r"r0=(\S+)", request.user)]
    if request.system == FORECAST_SYSTEM:
        q = len(re.findall(r"^  \[\d+\] ", request.user, re.MULTILINE))
        text = json.dumps({"predictions": [round(sum(rates) / len(rates), 6)] * q})
    else:
        b = len(rates)
        x = dict(zip(INPUT_NAMES, [0.1 * b, 1, 2, 0, 1, 300 + b, 7], strict=True))
        text = json.dumps(x)
    return Reply(text, StopReason.END_TURN, USAGE, "fake", request_id=f"req{len(rates)}")


def fake_client(config, cache_dir, transcript) -> FakeLLM:
    """A `ClientFactory` for the grid, imported by reference in the worker processes."""
    return FakeLLM(answer, pricing=PRICE, cache_dir=cache_dir, transcript=transcript)


def mute_client(config, cache_dir, transcript) -> FakeLLM:
    """A client that cannot send: a rerun with it must replay everything from the cache."""
    return FakeLLM([], pricing=PRICE, cache_dir=cache_dir, transcript=transcript)


def unusable(stop: StopReason = StopReason.MAX_TOKENS, detail: str | None = None) -> Reply:
    return Reply('{"predictions": [1', stop, Usage(), "fake", stop_detail=detail)


def d0(world: str = C0) -> tuple[np.ndarray, np.ndarray]:
    w = World(WorldSpec(world))
    X = passive_design()
    return X, np.array([w.observe(x) for x in X])


def snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


# The prompts

FORECAST_PROMPT = """\
An enzyme catalyses a reaction with initial rate r0 [mM/min]. Controllable inputs: C_A [substrate, mM], C_I [inhibitor, mM], C_B [2nd substrate, mM], C_P [product, mM], Enz [enzyme, mg/mL], T [K], pH.

Observed experiments (inputs -> outcome):
  C_A=0.03, C_I=0, C_B=1, C_P=0, Enz=1, T=310, pH=7 -> r0=1.169
  C_A=3, C_I=0, C_B=1, C_P=0, Enz=1, T=310, pH=7 -> r0=4.834

Predict the outcome for each of these 2 new inputs, using ONLY the information above:
  [0] C_A=12.84, C_I=6.881, C_B=0.0374, C_P=18.84, Enz=0.523, T=311.7, pH=5.742
  [1] C_A=1, C_I=2, C_B=3, C_P=4, Enz=5, T=300, pH=8
Return JSON: {"predictions": [<one number per input, in the same order>]}"""

DESIGN_PROMPT = """\
An enzyme catalyses a reaction with initial rate r0 [mM/min]. Controllable inputs: C_A [substrate, mM], C_I [inhibitor, mM], C_B [2nd substrate, mM], C_P [product, mM], Enz [enzyme, mg/mL], T [K], pH.

Choose one new experiment that should most improve prediction of r0 across diverse future input conditions. The held-out evaluation conditions are not shown.

Observed experiments (inputs -> r0):
  C_A=0.03, C_I=0, C_B=1, C_P=0, Enz=1, T=310, pH=7 -> r0=1.169
  C_A=3, C_I=0, C_B=1, C_P=0, Enz=1, T=310, pH=7 -> r0=4.834

Input bounds (every input must lie within them):
  C_A in [0.01, 100]
  C_I in [0, 50]
  C_B in [0.01, 100]
  C_P in [0, 20]
  Enz in [0.01, 10]
  T in [278, 368]
  pH in [4, 10]

Reply exactly as {"C_A": number, "C_I": number, "C_B": number, "C_P": number, "Enz": number, "T": number, "pH": number}."""

X2 = np.array([[0.03, 0, 1, 0, 1, 310, 7], [3, 0, 1, 0, 1, 310, 7]], dtype=float)
Y2 = np.array([1.16874916, 4.834])
Q2 = np.array([[12.844, 6.8812, 0.0374, 18.84, 0.523, 311.66, 5.7419], [1, 2, 3, 4, 5, 300, 8]])

# App. G.2 of the paper, `prompts/boxing_icl.txt` of its source: the file must stay verbatim
PAPER_FORECASTER = """\
SYSTEM:
You are a careful quantitative forecaster. Output only the requested JSON.

USER (the in-context-learning baseline that produces the l_icl curves: forecast held-out outcomes from the data table alone, with no model):
<one-line domain / problem description>

Observed experiments (inputs -> outcome):
  <(inputs) -> outcome, one line per collected experiment>

Predict the outcome for each of these <Q> new inputs, using ONLY the information above:
  [0] <inputs>
  [1] <inputs>
  ...
Return JSON: {"predictions": [<one number per input, in the same order>]}
"""


def test_forecast_template_is_the_papers_verbatim():
    assert FORECAST_TEMPLATE.read_text() == PAPER_FORECASTER


def test_forecast_prompt_snapshot():
    assert render_forecast_prompt(X2, Y2, Q2) == FORECAST_PROMPT
    assert FORECAST_SYSTEM == (
        "You are a careful quantitative forecaster. Output only the requested JSON."
    )


def test_design_prompt_snapshot():
    assert render_design_prompt(X2, Y2) == DESIGN_PROMPT
    assert DESIGN_TEMPLATE.read_text().splitlines()[1] == DESIGN_SYSTEM
    assert DESIGN_SYSTEM.startswith("You are an enzyme kineticist choosing the next assay")


def test_world_description_is_the_proposers_without_the_request_for_a_law():
    # The first two sentences of chem_propose.txt's description, as they are there
    assert WORLD_DESCRIPTION.startswith(WORLD + " Discover an algebraic law r0 = f(")
    assert WORLD.endswith("Enz [enzyme, mg/mL], T [K], pH.")
    assert "law" not in WORLD


def test_fixed_lines_of_every_prompt_are_the_templates():
    # Every line of the template but the placeholders and the USER line is sent, in order
    for template, rendered in (
        (FORECAST_TEMPLATE, render_forecast_prompt(X2, Y2, Q2)),
        (DESIGN_TEMPLATE, render_design_prompt(X2, Y2)),
    ):
        lines = template.read_text().splitlines()
        fixed = [
            line.replace("<Q>", "2")
            for line in lines[3:]
            if line and not line.startswith(("USER (", "<", "  <", "  [0] <", "  [1] <", "  ..."))
        ]
        sent = rendered.splitlines()
        positions = [sent.index(line) for line in fixed]
        assert positions == sorted(positions), template.name


@pytest.mark.parametrize(
    "edit",
    [
        lambda t: t.replace("SYSTEM:\n", "SYS:\n"),
        lambda t: t.replace("\n\nObserved", "\nObserved"),
        lambda t: t.replace("<Q>", "Q"),
        lambda t: t.replace("  [1] <inputs>\n", ""),
        lambda t: t.replace('"predictions"', '"forecasts"'),
        lambda t: t.replace("<one-line", "one-line"),
    ],
)
def test_forecast_template_layout_is_checked(edit):
    text = edit(PAPER_FORECASTER)
    assert text != PAPER_FORECASTER
    with pytest.raises(ValueError, match="layout"):
        _load_forecast_template(text)


@pytest.mark.parametrize(
    "edit",
    [
        lambda t: t.replace("SYSTEM:\n", "SYS:\n"),
        lambda t: t.replace("\n\nInput bounds", "\nInput bounds"),
        lambda t: t.replace('"pH": number', '"PH": number'),
        lambda t: t.replace("<world description>", "world description"),
        lambda t: t.replace("  <one line per input", "  one line per input"),
    ],
)
def test_design_template_layout_is_checked(edit):
    original = DESIGN_TEMPLATE.read_text()
    text = edit(original)
    assert text != original
    with pytest.raises(ValueError, match="layout"):
        _load_design_template(text)


def test_schemas_ask_for_the_reply_formats():
    assert FORECAST_SCHEMA["required"] == ["predictions"]
    assert FORECAST_SCHEMA["properties"]["predictions"]["items"] == {"type": "number"}
    assert DESIGN_SCHEMA["required"] == list(INPUT_NAMES)
    assert DESIGN_SCHEMA["additionalProperties"] is False
    assert parse_forecast('{"predictions": [1, 2.5]}', 2).tolist() == [1.0, 2.5]


# Parsing


@pytest.mark.parametrize(
    "text",
    [
        '{"predictions": [1, 2.5, 3e-2]}',
        'Here you go:\n```json\n{"predictions": [1, 2.5, 0.03]}\n```',
        '{"note": "x"} then {"predictions": [1, 2.5, 0.03], "extra": 1}',
    ],
)
def test_forecast_reply_is_parsed(text):
    assert parse_forecast(text, 3).tolist() == [1.0, 2.5, 0.03]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("no json", "no JSON object"),
        ('{"forecasts": [1, 2, 3]}', "no JSON object"),
        ('{"predictions": 3}', "not a list"),
        ('{"predictions": [1, 2]}', "expected 3 predictions, got 2"),
        ('{"predictions": [1, 2, 3, 4]}', "expected 3 predictions, got 4"),
        ('{"predictions": [1, "2", 3]}', r"prediction \[1\] is not a finite number: '2'"),
        ('{"predictions": [1, 2, true]}', r"prediction \[2\]"),
        ('{"predictions": [NaN, 2, 3]}', r"prediction \[0\]"),
        ('{"predictions": [1, Infinity, 3]}', r"prediction \[1\]"),
        ('{"predictions": [1, null, 3]}', r"prediction \[1\]"),
        # An integer too large for a float, which `math.isfinite` cannot take
        pytest.param(f'{{"predictions": [1, {10**400}, 3]}}', r"prediction \[1\]", id="huge int"),
    ],
)
def test_malformed_forecast_reply_is_refused(text, message):
    with pytest.raises(ICLReplyError, match=message):
        parse_forecast(text, 3)


CONDITION = {"C_A": 1, "C_I": 0, "C_B": 100, "C_P": 20, "Enz": 0.5, "T": 278, "pH": 7.5}


def test_design_reply_is_parsed_with_bounds_inclusive():
    x = parse_design("Next:\n" + json.dumps(CONDITION))
    assert x.tolist() == [1.0, 0.0, 100.0, 20.0, 0.5, 278.0, 7.5]
    assert parse_design(
        json.dumps(dict(zip(INPUT_NAMES, BOUNDS[:, 0], strict=True)))
    ).tolist() == list(BOUNDS[:, 0])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"C_A": 0.009}, r"C_A=0.009 is outside \[0.01, 100\]"),
        ({"C_A": 100.5}, r"C_A=100.5 is outside"),
        ({"C_I": -1}, r"C_I=-1 is outside \[0, 50\]"),
        ({"T": 400, "pH": 3}, r"T=400 is outside \[278, 368\]; pH=3 is outside \[4, 10\]"),
        ({"Enz": "1"}, "Enz is not a finite number"),
        ({"Enz": None}, "Enz is not a finite number"),
        ({"pH": True}, "pH is not a finite number"),
        ({"extra": 1}, r"unknown inputs \['extra'\]"),
        pytest.param({"Enz": 10**400}, "Enz is not a finite number", id="huge int"),
        # Shown as the reply gave them: at the prompt's 4 digits they would read as their bounds
        ({"T": 368.04}, r"T=368.04 is outside \[278, 368\]"),
        ({"C_A": 100.00001}, r"C_A=100.00001 is outside \[0.01, 100\]"),
    ],
)
def test_malformed_design_reply_is_refused(change, message):
    with pytest.raises(ICLReplyError, match=message):
        parse_design(json.dumps(CONDITION | change))


def test_design_reply_missing_an_input_is_refused():
    reply = {k: v for k, v in CONDITION.items() if k != "T"}
    with pytest.raises(ICLReplyError, match=r"missing inputs \['T'\]"):
        parse_design(json.dumps(reply))
    with pytest.raises(ICLReplyError, match="no JSON object"):
        parse_design(json.dumps({k: v for k, v in CONDITION.items() if k != "C_A"}))


# Requests and retries


def test_forecast_sends_the_prompt_with_the_schema_and_call_id():
    llm = FakeLLM([json.dumps({"predictions": [1, 2]})])
    predictions, how, calls = forecast(llm, X2, Y2, Q2, call_base="arm/w/s0/forecast02")
    assert predictions is not None and predictions.tolist() == [1.0, 2.0] and how == "llm"
    assert calls == [ICLCall("arm/w/s0/forecast02/try1", None, None)]
    assert llm.requests == [Request(FORECAST_SYSTEM, FORECAST_PROMPT, FORECAST_SCHEMA)]
    off = replace(DEFAULTS, structured_output=False)
    llm = FakeLLM([json.dumps({"predictions": [1, 2]})])
    forecast(llm, X2, Y2, Q2, call_base="b", config=off)
    assert llm.requests[0].schema is None


@pytest.mark.parametrize(
    ("first", "error"),
    [
        (unusable(), "the reply stopped with max_tokens"),
        (unusable(StopReason.REFUSAL, "cyber"), "the reply stopped with refusal (cyber)"),
        (unusable(StopReason.OTHER, "pause_turn"), "the reply stopped with other (pause_turn)"),
        ('{"predictions": [1]}', "expected 2 predictions, got 1"),
        ("not json", 'the reply has no JSON object with "predictions"'),
        pytest.param(
            f'{{"predictions": [{10**400}, 2]}}',
            f"prediction [0] is not a finite number: {10**400}",
            id="huge int",
        ),
    ],
)
def test_unusable_forecast_is_retried_with_the_error_appended(first, error):
    llm = FakeLLM([first, '{"predictions": [3, 4]}'])
    predictions, how, calls = forecast(llm, X2, Y2, Q2, call_base="a/forecast02")
    assert predictions is not None and predictions.tolist() == [3.0, 4.0] and how == "retry"
    assert calls == [
        ICLCall("a/forecast02/try1", None, error),
        ICLCall("a/forecast02/try2", None, None),
    ]
    retry = llm.requests[1]
    assert retry.user == FORECAST_PROMPT + "\n\n" + FORECAST_RETRY.format(error=error)
    assert (retry.system, retry.schema) == (FORECAST_SYSTEM, FORECAST_SCHEMA)


@pytest.mark.parametrize("attempts", [1, 2, 3])
def test_forecast_fails_after_the_attempts(attempts):
    llm = FakeLLM([unusable()] * attempts)
    icl = ICLConfig(attempts=attempts)
    predictions, how, calls = forecast(llm, X2, Y2, Q2, call_base="a", icl=icl)
    assert (predictions, how) == (None, "failed")
    assert [c.call_id for c in calls] == [f"a/try{i}" for i in range(1, attempts + 1)]
    assert all(c.error for c in calls) and len(llm.requests) == attempts
    # Each retry appends the last error once, not every error so far
    assert all(r.user.count("Previous output") == (i > 0) for i, r in enumerate(llm.requests))


def test_failed_request_is_raised():
    llm = FakeLLM([LLMError("connection reset")])
    with pytest.raises(LLMError):
        forecast(llm, X2, Y2, Q2, call_base="a")
    with pytest.raises(LLMError):
        choose_condition(
            FakeLLM([LLMError("x")]), X2, Y2, call_base="a", rng=np.random.default_rng(0)
        )


def test_design_sends_the_prompt_and_parses_the_condition():
    llm = FakeLLM([json.dumps(CONDITION)])
    x, how, calls = choose_condition(
        llm, X2, Y2, call_base="arm/w/s0/design01", rng=np.random.default_rng(0)
    )
    assert x.tolist() == [CONDITION[n] for n in INPUT_NAMES] and how == "llm"
    assert calls == [ICLCall("arm/w/s0/design01/try1", None, None)]
    assert llm.requests == [Request(DESIGN_SYSTEM, DESIGN_PROMPT, DESIGN_SCHEMA)]
    llm = FakeLLM([json.dumps(CONDITION)])
    choose_condition(
        llm,
        X2,
        Y2,
        call_base="b",
        rng=np.random.default_rng(0),
        config=replace(DEFAULTS, structured_output=False),
    )
    assert llm.requests[0].schema is None


def test_design_outside_the_bounds_is_retried_with_the_error_appended():
    llm = FakeLLM([json.dumps(CONDITION | {"C_A": 500}), json.dumps(CONDITION)])
    x, how, calls = choose_condition(llm, X2, Y2, call_base="d", rng=np.random.default_rng(0))
    assert x[0] == 1.0 and how == "retry"
    error = r"C_A=500 is outside [0.01, 100]"
    assert calls == [ICLCall("d/try1", None, error), ICLCall("d/try2", None, None)]
    assert llm.requests[1].user == DESIGN_PROMPT + "\n\n" + DESIGN_RETRY.format(error=error)
    assert DESIGN_RETRY.format(error=error) == "Invalid previous selection: " + error


def test_design_falls_back_to_a_random_condition_after_one_retry():
    llm = FakeLLM([unusable(), json.dumps(CONDITION | {"pH": 11})])
    x, how, calls = choose_condition(
        llm, X2, Y2, call_base="d", rng=np.random.default_rng([4, 2, 3])
    )
    assert how == "random" and len(calls) == 2 and len(llm.requests) == 2
    assert x.tolist() == random_design(np.random.default_rng([4, 2, 3])).tolist()
    assert np.all((BOUNDS[:, 0] <= x) & (x <= BOUNDS[:, 1]))


def test_default_settings_follow_the_spec():
    # D16: one format-only retry; every budget from 3 to 25 (blueprint §10)
    assert ICLConfig(budgets=None, attempts=2) == ICL_DEFAULTS
    assert budgets() == tuple(range(3, 26))
    assert budgets(SMALL) == (3, 4, 5)
    assert budgets(icl=ICLConfig(budgets=(5, 10, 15, 20, 25))) == (5, 10, 15, 20, 25)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"budgets": ()}, "positive integers"),
        ({"budgets": (0, 3)}, "positive integers"),
        ({"budgets": (5, 3)}, "increase"),
        ({"budgets": (3, 3)}, "increase"),
        ({"attempts": 0}, "positive"),
    ],
)
def test_invalid_icl_settings_are_refused(fields, message):
    with pytest.raises(ValueError, match=message):
        ICLConfig(**fields)


# One cell


@pytest.fixture(scope="module")
def source(tmp_path_factory) -> Path:
    """The out dir of an MDA arm with 5 observations per cell, standing in for the hybrid arm."""
    out = tmp_path_factory.mktemp("source") / "hybrid"
    assert run_grid(Arm("hybrid", "null", SOURCE_CONFIG), [C0, C1], [0, 1], out_dir=out).ok
    return out


def history(source: Path, world: str = C0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    X, y, _ = Source.read(source).history(world, seed)
    return X, y


def test_mda_design_cell_forecasts_each_prefix_of_the_history(source):
    X, y = history(source)
    llm = FakeLLM(answer)
    log = run_icl_cell(C0, 0, "mda", llm, call_prefix="icl-mda/c0/s0", config=SMALL, history=(X, y))
    w = World(WorldSpec(C0))
    queries = query_set(w, 0)
    assert log.queries == queries.tolist() and len(queries) == 60
    assert log.x == X.tolist() and log.y == y.tolist() and log.designs == []
    assert [s.budget for s in log.steps] == [3, 4, 5]
    for step, request in zip(log.steps, llm.requests, strict=True):
        b = step.budget
        # The b-th forecast saw exactly the first b observations, and every query
        assert request.user == render_forecast_prompt(X[:b], y[:b], queries)
        assert step.calls == [ICLCall(f"icl-mda/c0/s0/forecast{b:02d}/try1", f"req{b}", None)]
        assert step.how == "llm" and step.predictions is not None
        assert step.eval.nmsle == nmsle(np.array(step.predictions), w.truth(queries))
        # The mean of the rates the prompt shows, with 4 significant digits
        shown = [float(f"{v:.4g}") for v in y[:b]]
        assert step.predictions == [round(sum(shown) / b, 6)] * 60


def test_failed_forecast_scores_infinite_and_the_log_is_strict_json(source):
    X, y = history(source)

    def script(request: Request) -> Reply | str:
        b = request.user.count(" -> r0=")
        return unusable() if b == 4 else answer(request)

    log = run_icl_cell(C0, 0, "mda", FakeLLM(script), call_prefix="p", config=SMALL, history=(X, y))
    failed = log.steps[1]
    assert (failed.budget, failed.how, failed.predictions) == (4, "failed", None)
    assert failed.eval.nmsle == float("inf")
    assert [c.error for c in failed.calls] == ["the reply stopped with max_tokens"] * 2
    text = log.to_json()
    d = json.loads(text)
    assert d["steps"][1]["eval"]["nmsle"] == "inf"
    assert ICLLog.from_json(text) == log
    # The contract with the analysis: world, seed, and steps of budget and eval.nmsle
    assert (d["world"], d["seed"]) == (C0, 0)
    assert [(s["budget"], set(s["eval"])) for s in d["steps"]] == [
        (b, {"nmsle"}) for b in (3, 4, 5)
    ]
    assert d["schema"] == "icl/1"
    with pytest.raises(ValueError, match="schema"):
        RunLog.from_json(text)


def test_budgets_choose_the_forecasts_and_keep_their_call_ids(source):
    X, y = history(source)
    llm = FakeLLM(answer)
    icl = ICLConfig(budgets=(3, 5))
    log = run_icl_cell(C0, 0, "mda", llm, call_prefix="p", config=SMALL, icl=icl, history=(X, y))
    assert [s.budget for s in log.steps] == [3, 5]
    assert [s.calls[0].call_id for s in log.steps] == ["p/forecast03/try1", "p/forecast05/try1"]
    assert log.icl == {"budgets": [3, 5], "attempts": 2}


@pytest.mark.parametrize(
    ("icl", "config", "message"),
    [
        (ICLConfig(budgets=(2, 3)), SMALL, r"not within \[3, 5\]"),
        (ICLConfig(budgets=(6,)), SMALL, r"not within \[3, 5\]"),
    ],
)
def test_budgets_outside_the_cell_are_refused(source, icl, config, message):
    with pytest.raises(ValueError, match=message):
        run_icl_cell(C0, 0, "llm", FakeLLM(answer), call_prefix="p", config=config, icl=icl)
    with pytest.raises(ValueError, match=message):
        ICLArm("a", "llm", config, icl)


def test_mda_design_needs_a_long_enough_history(source):
    X, y = history(source)
    with pytest.raises(ValueError, match="fewer than B = 5"):
        run_icl_cell(
            C0, 0, "mda", FakeLLM(answer), call_prefix="p", config=SMALL, history=(X[:4], y[:4])
        )
    with pytest.raises(ValueError, match="pass `history`"):
        run_icl_cell(C0, 0, "mda", FakeLLM(answer), call_prefix="p", config=SMALL)
    with pytest.raises(ValueError, match="pass no `history`"):
        run_icl_cell(C0, 0, "llm", FakeLLM(answer), call_prefix="p", config=SMALL, history=(X, y))


def test_llm_design_cell_observes_each_chosen_condition():
    llm = FakeLLM(answer)
    log = run_icl_cell(C1, 2, "llm", llm, call_prefix="icl-llm/c1/s2", config=SMALL)
    w = World(WorldSpec(C1))
    X0, y0 = d0(C1)
    assert log.x[:3] == X0.tolist() and log.y[:3] == y0.tolist()
    assert [r.budget for r in log.designs] == [4, 5]
    for k, r in enumerate(log.designs, start=1):
        assert r.x == [0.1 * (2 + k), 1, 2, 0, 1, 302 + k, 7]
        assert r.y == w.observe(np.array(r.x)) and log.x[2 + k] == r.x and log.y[2 + k] == r.y
        assert r.how == "llm" and r.calls == [
            ICLCall(f"icl-llm/c1/s2/design{k:02d}/try1", f"req{2 + k}", None)
        ]
    # Forecast at B = 3, design 1, forecast at B = 4, design 2, forecast at B = 5; each request
    # sees every observation so far
    kinds = [(r.system, r.user.count(" -> r0=")) for r in llm.requests]
    assert kinds == [
        (FORECAST_SYSTEM, 3),
        (DESIGN_SYSTEM, 3),
        (FORECAST_SYSTEM, 4),
        (DESIGN_SYSTEM, 4),
        (FORECAST_SYSTEM, 5),
    ]
    X, y = np.array(log.x), np.array(log.y)
    assert llm.requests[3].user == render_design_prompt(X[:4], y[:4])
    queries = query_set(w, 2)
    assert llm.requests[4].user == render_forecast_prompt(X, y, queries)
    assert [s.eval.nmsle for s in log.steps] == [
        nmsle(np.array(s.predictions), w.truth(queries)) for s in log.steps
    ]


def test_llm_design_designs_only_up_to_the_largest_budget():
    llm = FakeLLM(answer)
    log = run_icl_cell(
        C0, 0, "llm", llm, call_prefix="p", config=SMALL, icl=ICLConfig(budgets=(4,))
    )
    assert [s.budget for s in log.steps] == [4] and len(log.designs) == 1
    assert [r.system for r in llm.requests] == [DESIGN_SYSTEM, FORECAST_SYSTEM]


def test_llm_design_fallback_is_recorded_and_seeded_by_cell_and_step():
    def script(request: Request) -> Reply | str:
        if request.system == DESIGN_SYSTEM and request.user.count(" -> r0=") == 4:
            return json.dumps(CONDITION | {"T": 500})
        return answer(request)

    log = run_icl_cell(C0, 7, "llm", FakeLLM(script), call_prefix="p", config=SMALL)
    second = log.designs[1]
    assert second.how == "random"
    assert [c.error for c in second.calls] == [r"T=500 is outside [278, 368]"] * 2
    assert second.x == random_design(np.random.default_rng([7, 2, 3])).tolist()
    assert second.y == World(WorldSpec(C0)).observe(np.array(second.x))


def test_cell_is_replayed_from_the_cache(tmp_path, source):
    X, y = history(source)
    for design, hist in (("mda", (X, y)), ("llm", None)):
        first = FakeLLM(answer, cache_dir=tmp_path)
        a = run_icl_cell(
            C0, 0, design, first, call_prefix=f"x-{design}", config=SMALL, history=hist
        )
        again = FakeLLM([], cache_dir=tmp_path)
        b = run_icl_cell(
            C0, 0, design, again, call_prefix=f"x-{design}", config=SMALL, history=hist
        )
        assert a.to_json() == b.to_json() and again.requests == [] and again.n_cached > 0


# The grid


def icl_arm(design: str, name: str | None = None, **icl) -> ICLArm:
    return ICLArm(name or f"icl-{design}", design, SMALL, ICLConfig(**icl))  # ty: ignore[invalid-argument-type]


def test_icl_arms_in_configs_load():
    mda = ICLArm.load(ROOT / "configs" / "icl" / "icl-mda.json")
    llm = ICLArm.load(ROOT / "configs" / "icl" / "icl-llm.json")
    assert (mda.name, mda.design, mda.config, mda.icl) == ("icl-mda", "mda", DEFAULTS, ICL_DEFAULTS)
    assert (llm.name, llm.design, llm.config, llm.icl) == ("icl-llm", "llm", DEFAULTS, ICL_DEFAULTS)
    assert mda.description and llm.description


def test_mda_arm_digests_are_unchanged():
    # The ICL settings live outside MDAConfig, so the hash of every MDA arm, and with it the
    # out dirs written before this branch, stay as they were. These are the digests on `main`
    digests = {p.stem: Arm.load(p).digest for p in sorted((ROOT / "configs").glob("*.json"))}
    assert digests == {
        "fixed": "6f49bcb1bf5528478d93c5d5e9abf688fc66a83af088fda7695194fbe2266f0b",
        "fixed-random": "7fc4062ee35d8d881e15c5ce9f3d8e580056b53a5fca7f22ce829867282d7a2a",
        "hybrid": "95e0b883fd8839e5435a6b1400d4da8dc2794e37ea35dc0d9db7f170578b6b93",
        "hybrid-random": "955eb0f5455ddb338cd135dbdddf4a14a9902b7c23ee5bce3356210807c436a3",
        # The model-size sweep: the hybrid arm on three sizes of Qwen3.5, served by vLLM
        "hybrid-qwen3.5-4b": "5428d0beec5e755427eb5a1c5809e87c439309676b832a11ef010024f96b2d79",
        "hybrid-qwen3.5-9b": "30bfcadb2d2e3367afac6e36acea1f31ebc91163e29494f8a1385992dd0e1b17",
        "hybrid-qwen3.5-27b": "8967e8ef714c30886dd541a50a12dcecbe9265eceee60073a81afca435681fb5",
    }


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ({"design": "both"}, '"design" must be'),
        ({}, '"design" must be'),
        ({"design": "llm", "proposer": "null"}, "unknown keys"),
        ({"design": "llm", "icl": {"budget": [5]}}, "budget"),
        ({"design": "llm", "icl": {"budgets": [5, 30]}}, "not within"),
        ({"design": "llm", "config": {"n_query": 0}}, "n_query"),
        ({"design": "llm", "description": 1}, "description"),
    ],
)
def test_invalid_icl_arm_file_is_refused_with_its_path(tmp_path, content, message):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match=message) as e:
        ICLArm.load(path)
    assert str(path) in str(e.value)


def test_icl_arm_file_holds_the_fields_that_differ(tmp_path):
    path = tmp_path / "cheap.json"
    path.write_text(json.dumps({"design": "mda", "icl": {"budgets": [5, 10]}}))
    assert ICLArm.load(path) == ICLArm("cheap", "mda", DEFAULTS, ICLConfig(budgets=(5, 10)))


def test_mda_design_grid_runs_in_workers_and_replays_from_the_cache(tmp_path, source):
    out, cache = tmp_path / "icl-mda", tmp_path / "cache"
    arm = icl_arm("mda")
    result = run_icl_grid(
        arm,
        [C0, C1],
        [0, 1],
        out_dir=out,
        source=source,
        cache_dir=cache,
        jobs=2,
        client=fake_client,
    )
    assert result.ok and sorted(result.done) == [(C0, 0), (C0, 1), (C1, 0), (C1, 1)]
    assert result.llm is not None and result.llm["calls_sent"] == 12
    assert result.llm["cost_usd"] == pytest.approx(12 * 0.002)
    for world in (C0, C1):
        for seed in (0, 1):
            X, y = history(source, world, seed)
            expected = run_icl_cell(
                world,
                seed,
                "mda",
                FakeLLM(answer),
                call_prefix=f"icl-mda/{world}/s{seed}",
                config=SMALL,
                history=(X, y),
                source={
                    "dir": str(source),
                    "arm_hash": Source.read(source).arm_hash,
                    "log_sha256": Source.read(source).history(world, seed)[2],
                },
            )
            assert cell_path(out, world, seed).read_text() == expected.to_json()
            transcript = out / world / f"s{seed}.transcript.jsonl"
            assert [
                json.loads(line)["call_id"] for line in transcript.read_text().splitlines()
            ] == [f"icl-mda/{world}/s{seed}/forecast{b:02d}/try1" for b in (3, 4, 5)]
    manifest = json.loads((out / MANIFEST).read_text())
    assert (manifest["baseline"], manifest["design"], manifest["icl"]) == (
        "icl",
        "mda",
        {"budgets": None, "attempts": 2},
    )
    assert manifest["source"] == {"arm_hash": Source.read(source).arm_hash, "proposer": "null"}
    assert manifest["arm_hash"] == arm.digest(Source.read(source))
    assert manifest["runs"][0]["source"] == str(source)
    assert manifest["runs"][0]["cells"][f"{C0}/s0"]["llm"]["calls_sent"] == 3

    # Into another out dir, with a client that cannot send: every reply comes from the cache
    before = snapshot(cache)
    again = run_icl_grid(
        arm,
        [C0, C1],
        [0, 1],
        out_dir=tmp_path / "again",
        source=source,
        cache_dir=cache,
        client=mute_client,
    )
    assert again.ok and again.llm is not None
    assert (again.llm["calls_sent"], again.llm["calls_cached"], again.llm["cost_usd"]) == (
        0,
        12,
        0.0,
    )
    assert snapshot(cache) == before
    for world in (C0, C1):
        for seed in (0, 1):
            assert (
                cell_path(tmp_path / "again", world, seed).read_bytes()
                == cell_path(out, world, seed).read_bytes()
            )


def test_llm_design_grid_runs_and_replays_from_the_cache(tmp_path):
    out, cache = tmp_path / "icl-llm", tmp_path / "cache"
    arm = icl_arm("llm")
    result = run_icl_grid(
        arm, [C0], [0, 1], out_dir=out, cache_dir=cache, jobs=2, client=fake_client
    )
    assert result.ok and result.llm is not None and result.llm["calls_sent"] == 2 * 5
    log = ICLLog.from_json(cell_path(out, C0, 1).read_text())
    assert log == run_icl_cell(
        C0, 1, "llm", FakeLLM(answer), call_prefix=f"icl-llm/{C0}/s1", config=SMALL
    )
    manifest = json.loads((out / MANIFEST).read_text())
    assert (manifest["design"], manifest["source"]) == ("llm", None) and "source" not in manifest[
        "runs"
    ][0]
    again = run_icl_grid(
        arm, [C0], [0, 1], out_dir=tmp_path / "again", cache_dir=cache, client=mute_client
    )
    assert again.ok and again.llm is not None and again.llm["calls_cached"] == 10
    assert cell_path(tmp_path / "again", C0, 1).read_bytes() == cell_path(out, C0, 1).read_bytes()


def test_grid_resumes_and_refuses_what_disagrees(tmp_path, source):
    out = tmp_path / "out"
    arm = icl_arm("mda")
    run = lambda a=arm, **k: run_icl_grid(  # noqa: E731
        a,
        [C0],
        [0, 1],
        out_dir=out,
        source=k.pop("src", source),
        cache_dir=tmp_path / "c",
        client=fake_client,
        **k,
    )
    assert run().done == ((C0, 0), (C0, 1))
    assert run().skipped == ((C0, 0), (C0, 1))
    before = snapshot(out)
    # Other budgets are another arm
    with pytest.raises(GridError, match=r"icl differing in \['budgets'\]"):
        run(icl_arm("mda", budgets=(3, 5)))
    # Another design, and nothing said of the settings, which are the same
    with pytest.raises(GridError, match="design 'mda' against 'llm'") as e:
        run_icl_grid(icl_arm("llm", "icl-mda"), [C0], [0], out_dir=out, client=fake_client)
    assert "differing in" not in str(e.value)
    # An MDA arm in the ICL out dir, and the ICL arm in an MDA out dir
    with pytest.raises(GridError, match="another arm"):
        run_grid(Arm("x", "null", SMALL), [C0], [0], out_dir=out)
    with pytest.raises(GridError, match="another arm"):
        run_icl_grid(arm, [C0], [0], out_dir=source, source=source, client=fake_client)
    assert snapshot(out) == before

    # The source's log of one cell changed since (a rerun of the source arm, say): the same arm,
    # so only the hash of the log replayed tells, and the cell is refused rather than skipped
    changed = tmp_path / "changed"
    shutil.copytree(source, changed)
    path = cell_path(changed, C0, 1)
    log = json.loads(path.read_text())
    log["y0"][0] *= 1.5
    path.write_text(json.dumps(log))
    with pytest.raises(GridError, match=r"s1.json: replayed a log of .*changed that has changed"):
        run(src=changed)
    assert snapshot(out) == before


def test_missing_or_short_source_logs_stop_the_run_before_anything_is_written(tmp_path, source):
    out = tmp_path / "out"
    with pytest.raises(GridError, match=r"c93_fractal_competitive/s0.json: missing"):
        run_icl_grid(
            icl_arm("mda"),
            [C0, "c93_fractal_competitive"],
            [0],
            out_dir=out,
            source=source,
            client=fake_client,
        )
    with pytest.raises(GridError, match="5 observations, fewer than B = 25"):
        run_icl_grid(
            ICLArm("icl-mda", "mda"), [C0], [0], out_dir=out, source=source, client=fake_client
        )
    with pytest.raises(GridError, match="not the out dir of an MDA arm"):
        run_icl_grid(
            icl_arm("mda"), [C0], [0], out_dir=out, source=tmp_path / "nowhere", client=fake_client
        )
    assert not out.exists()


def half_a_log(path: Path) -> None:
    path.write_text(path.read_text()[:100])


def another_cells_log(path: Path) -> None:
    path.write_text(path.with_name("s0.json").read_text())


def step_without_an_observation(path: Path) -> None:
    log = json.loads(path.read_text())
    log["steps"][1]["x"] = None
    path.write_text(json.dumps(log))


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (half_a_log, r"s1.json: cannot be read \(JSONDecodeError"),
        (another_cells_log, r"s1.json: cannot be read .*holds \(c0_michaelis_menten, 0\)"),
        (step_without_an_observation, r"s1.json: cannot be read .*a step without an observation"),
    ],
)
def test_unreadable_source_log_stops_the_run_before_anything_is_written(
    tmp_path, source, damage, message
):
    damaged = tmp_path / "hybrid"
    shutil.copytree(source, damaged)
    damage(cell_path(damaged, C0, 1))
    out = tmp_path / "out"
    with pytest.raises(GridError, match=message):
        run_icl_grid(
            icl_arm("mda"),
            [C0],
            [0, 1],
            out_dir=out,
            source=damaged,
            cache_dir=tmp_path / "c",
            client=fake_client,
        )
    assert not out.exists()


def test_source_must_be_an_mda_arms_out_dir(tmp_path, source):
    icl_out = tmp_path / "icl"
    run_icl_grid(
        icl_arm("llm"), [C0], [0], out_dir=icl_out, cache_dir=tmp_path / "c", client=fake_client
    )
    with pytest.raises(GridError, match="not the out dir of an MDA arm"):
        Source.read(icl_out)


@pytest.mark.parametrize(
    ("design", "kwargs", "message"),
    [
        ("llm", {"batch": True}, "only ICL \\(\\+MDA design\\) can batch"),
        ("mda", {}, "needs the out dir"),
        ("llm", {"source": "x"}, "replays no source"),
    ],
)
def test_invalid_icl_runs_are_refused(tmp_path, design, kwargs, message):
    with pytest.raises(ValueError, match=message):
        run_icl_grid(
            icl_arm(design), [C0], [0], out_dir=tmp_path / "out", client=fake_client, **kwargs
        )
    assert not (tmp_path / "out").exists()


def test_client_that_cannot_be_built_stops_the_run(tmp_path, no_credentials):
    with pytest.raises(
        GridError, match="cannot build its LLM client: ValueError: no Anthropic credentials"
    ):
        run_icl_grid(icl_arm("llm"), [C0], [0], out_dir=tmp_path / "out")
    assert list((tmp_path / "out").iterdir()) == [tmp_path / "out" / ".lock"]


def corrupt_log(field: str, value) -> object:
    def corrupt(out: Path) -> None:
        path = cell_path(out, C0, 1)
        log = json.loads(path.read_text())
        log[field] = value
        path.write_text(json.dumps(log))

    return corrupt


def truncate_log(out: Path) -> None:
    path = cell_path(out, C0, 1)
    path.write_text(path.read_text()[:100])


@pytest.mark.parametrize(
    ("corrupt", "message"),
    [
        (corrupt_log("seed", 0), r"holds the cell \(c0_michaelis_menten, 0\)"),
        (corrupt_log("design", "llm"), "written by the 'llm' design"),
        (
            corrupt_log("icl", {"budgets": [3, 5], "attempts": 2}),
            r"ICL settings that differ in \['budgets'\]",
        ),
        (
            corrupt_log("config", SMALL.to_dict() | {"n_query": 59}),
            r"config that differs in \['n_query'\]",
        ),
        (corrupt_log("schema", 1), "cannot be read"),
        (truncate_log, "cannot be read"),
    ],
)
def test_a_log_that_disagrees_is_refused_before_any_cell_runs(tmp_path, source, corrupt, message):
    out = tmp_path / "out"
    run = lambda: run_icl_grid(  # noqa: E731
        icl_arm("mda"),
        [C0],
        [0, 1],
        out_dir=out,
        source=source,
        cache_dir=tmp_path / "c",
        client=fake_client,
    )
    assert run().ok
    corrupt(out)
    before = snapshot(out)
    with pytest.raises(GridError, match=message):
        run()
    assert snapshot(out) == before


def test_mda_design_log_records_only_the_observations_forecast(source):
    X, y = history(source)
    icl = ICLConfig(budgets=(3, 4))
    log = run_icl_cell(
        C0, 0, "mda", FakeLLM(answer), call_prefix="p", config=SMALL, icl=icl, history=(X, y)
    )
    assert log.x == X[:4].tolist() and log.y == y[:4].tolist() and len(y) == 5


def test_arm_digest_covers_the_design_the_settings_and_the_source_arm():
    arm = icl_arm("mda")
    a, b = Source(Path("a"), "h1", "llm"), Source(Path("elsewhere"), "h1", "llm")
    assert arm.digest(a) == arm.digest(b)  # the source arm, not where its out dir is
    assert arm.digest(a) != arm.digest(Source(Path("a"), "h2", "llm"))
    assert arm.digest(a) != arm.digest(None)
    assert arm.digest(a) != icl_arm("mda", budgets=(3, 5)).digest(a)
    assert arm.digest(a) != replace(arm, config=replace(SMALL, llm_effort="low")).digest(a)
    assert arm.digest(a) != replace(arm, design="llm").digest(a)
    assert arm.digest(a) == replace(arm, name="renamed", description="x").digest(a)


def test_batch_reply_does_not_replace_one_a_run_cached_meanwhile(tmp_path):
    llm = FakeLLM(lambda r: "from the batch", cache_dir=tmp_path)
    llm.batch_polls = 1

    def meanwhile(_seconds: float) -> None:
        # While the batch runs, a run of its own sends one of its calls and caches the reply
        FakeLLM(["sent alone"], cache_dir=tmp_path).complete("sys", "user 0", call_id="b/c0/try1")

    totals = run_batch(llm, batch_calls(2), state_dir=tmp_path / "s", sleep=meanwhile)
    assert totals["calls_batched"] == 1
    replay = FakeLLM([], cache_dir=tmp_path)
    assert replay.complete("sys", "user 0", call_id="b/c0/try1").text == "sent alone"
    assert replay.complete("sys", "user 1", call_id="b/c1/try1").text == "from the batch"


def test_batch_cache_entry_has_the_fields_of_a_synchronous_one(tmp_path):
    batched = FakeLLM(lambda r: "a", cache_dir=tmp_path / "batch")
    run_batch(batched, batch_calls(1), state_dir=tmp_path / "s", sleep=lambda _: None)
    sync = FakeLLM(["a"], cache_dir=tmp_path / "sync")
    sync.complete("sys", "user 0", call_id="b/c0/try1")
    entries = [
        json.loads(next((tmp_path / d / "b" / "c0" / "try1").glob("*.json")).read_text())
        for d in ("batch", "sync")
    ]
    assert entries[0].pop("batch_id") == "fakebatch_1"
    for e in entries:
        e.pop("created")
    assert entries[0] == entries[1]


def test_a_job_whose_runner_cannot_reach_a_worker_is_refused(tmp_path):
    from mda.grid import run_job
    from mda.icl import icl_job

    job = replace(icl_job(icl_arm("llm"), None, fake_client), run=lambda ctx, cell: "")
    with pytest.raises(GridError, match="cannot be sent to a worker process"):
        run_job(job, [C0], [0, 1], out_dir=tmp_path / "out", jobs=2)
    assert not (tmp_path / "out").exists()


# The batch path


def test_batch_fills_the_cache_and_the_cells_replay_it(tmp_path, source):
    cache = tmp_path / "cache"
    sync = run_icl_grid(
        icl_arm("mda"),
        [C0, C1],
        [0],
        out_dir=tmp_path / "sync",
        source=source,
        cache_dir=tmp_path / "sync-cache",
        client=fake_client,
    )
    out = tmp_path / "batch"
    result = run_icl_grid(
        icl_arm("mda"),
        [C0, C1],
        [0],
        out_dir=out,
        source=source,
        cache_dir=cache,
        batch=True,
        poll_interval=0.0,
        client=fake_client,
    )
    assert result.ok and result.batch is not None and result.llm is not None
    assert (result.batch["calls_batched"], result.batch["calls_failed"]) == (6, 0)
    assert result.batch["cost_usd"] == pytest.approx(6 * 0.002 * 0.5)  # half price
    assert result.batch["input_tokens"] == 6000 and len(result.batch["batches"]) == 1
    assert (result.llm["calls_sent"], result.llm["calls_cached"]) == (0, 6)
    assert sync.llm is not None and sync.llm["calls_sent"] == 6
    # The same logs as without the batch
    for world in (C0, C1):
        assert (
            cell_path(out, world, 0).read_bytes()
            == cell_path(tmp_path / "sync", world, 0).read_bytes()
        )
    manifest = json.loads((out / MANIFEST).read_text())
    assert manifest["runs"][0]["batch"] == result.batch
    state = json.loads((out / "batches" / "fakebatch_1.json").read_text())
    assert (state["status"], state["stored"], state["failed"]) == ("collected", 6, 0)
    # Nothing left to send: a rerun into another out dir submits no batch
    again = run_icl_grid(
        icl_arm("mda"),
        [C0, C1],
        [0],
        out_dir=tmp_path / "again",
        source=source,
        cache_dir=cache,
        batch=True,
        client=mute_client,
    )
    assert (
        again.batch is not None
        and again.batch["batches"] == []
        and again.batch["calls_batched"] == 0
    )


def no_client(config, cache_dir, transcript) -> FakeLLM:
    raise AssertionError("no client is needed when no cell is left to run")


def test_batch_step_is_skipped_when_no_cell_is_left_to_run(tmp_path, source):
    out = tmp_path / "out"
    run = lambda client: run_icl_grid(  # noqa: E731
        icl_arm("mda"),
        [C0],
        [0],
        out_dir=out,
        source=source,
        cache_dir=tmp_path / "c",
        batch=True,
        poll_interval=0.0,
        client=client,
    )
    first = run(fake_client)
    assert first.batch is not None and first.batch["calls_batched"] == 3
    # Every cell is done: no batch step, so no client is built and no batch submitted
    again = run(no_client)
    assert again.skipped == ((C0, 0),) and again.batch is None
    runs = json.loads((out / MANIFEST).read_text())["runs"]
    assert "batch" in runs[0] and "batch" not in runs[1]
    assert [p.name for p in (out / "batches").iterdir()] == ["fakebatch_1.json"]


def test_batch_matches_the_synchronous_requests(tmp_path, source):
    X, y = history(source)
    calls = forecast_calls(C0, 0, (X, y), call_prefix="p", config=SMALL)
    sync = FakeLLM(answer)
    run_icl_cell(C0, 0, "mda", sync, call_prefix="p", config=SMALL, history=(X, y))
    assert [c.request for c in calls] == sync.requests
    assert [c.call_id for c in calls] == [
        "p/forecast03/try1",
        "p/forecast04/try1",
        "p/forecast05/try1",
    ]


def batch_calls(n: int) -> list:
    from mda.llm import BatchCall

    return [BatchCall(f"b/c{i}/try1", Request("sys", f"user {i}")) for i in range(n)]


def test_run_batch_stores_replies_under_the_synchronous_keys_at_half_price(tmp_path):
    llm = FakeLLM(
        lambda r: Reply("ok " + r.user, StopReason.END_TURN, USAGE, "fake"),
        pricing=PRICE,
        cache_dir=tmp_path,
    )
    llm.complete("sys", "user 0", call_id="b/c0/try1")  # already cached: not batched
    totals = run_batch(
        llm, batch_calls(5), state_dir=tmp_path / "state", max_requests=2, poll_interval=0.0
    )
    assert totals["calls_batched"] == 4 and len(totals["batches"]) == 2
    assert [r.user for r in llm.batched] == ["user 1", "user 2", "user 3", "user 4"]
    assert totals["cost_usd"] == pytest.approx(4 * 0.001)
    replay = FakeLLM([], pricing=PRICE, cache_dir=tmp_path)
    for i in range(1, 5):
        reply = replay.complete("sys", f"user {i}", call_id=f"b/c{i}/try1")
        assert reply.cached and reply.text == f"ok user {i}" and reply.cost == pytest.approx(0.001)
    entry = json.loads(next((tmp_path / "b" / "c1" / "try1").glob("*.json")).read_text())
    assert entry["batch_id"] == "fakebatch_1" and entry["request"]["user"] == "user 1"


def test_run_batch_leaves_unanswered_requests_to_the_synchronous_path(tmp_path):
    def script(r: Request):
        if r.user == "user 1":
            return RuntimeError("overloaded")
        if r.user == "user 2":
            return unusable()
        return "fine"

    llm = FakeLLM(script, cache_dir=tmp_path)
    totals = run_batch(llm, batch_calls(3), state_dir=tmp_path / "s", poll_interval=0.0)
    assert (totals["calls_batched"], totals["calls_failed"]) == (2, 1)
    # The unusable reply is cached, as `complete` caches it; the errored one is sent again
    assert not llm.complete("sys", "user 2", call_id="b/c2/try1").ok
    sync = FakeLLM(["now fine"], cache_dir=tmp_path)
    assert (
        sync.complete("sys", "user 1", call_id="b/c1/try1").text == "now fine" and sync.n_sent == 1
    )


def test_run_batch_counts_a_request_without_a_result_as_unanswered(tmp_path):
    class Lossy(FakeLLM):
        """A provider whose results leave one request out."""

        def _batch_results(self, batch_id: str) -> dict[str, Reply | str]:
            results = super()._batch_results(batch_id)
            del results["r00001"]
            return results

    llm = Lossy(lambda r: "from the batch", cache_dir=tmp_path)
    totals = run_batch(llm, batch_calls(3), state_dir=tmp_path / "s", poll_interval=0.0)
    assert (totals["calls_batched"], totals["calls_failed"]) == (2, 1)
    state = json.loads((tmp_path / "s" / "fakebatch_1.json").read_text())
    assert (state["status"], state["stored"], state["failed"]) == ("collected", 2, 1)
    # The request left out is not in the cache, so a run sends it on its own
    sync = FakeLLM(["sent alone"], cache_dir=tmp_path)
    assert sync.complete("sys", "user 1", call_id="b/c1/try1").text == "sent alone"
    assert sync.complete("sys", "user 0", call_id="b/c0/try1").text == "from the batch"
    assert (sync.n_sent, sync.n_cached) == (1, 1)


def test_run_batch_waits_for_the_batch_to_end(tmp_path):
    llm = FakeLLM(lambda r: "ok", cache_dir=tmp_path)
    llm.batch_polls = 3
    slept: list[float] = []
    totals = run_batch(
        llm, batch_calls(2), state_dir=tmp_path / "s", poll_interval=7.0, sleep=slept.append
    )
    assert slept == [7, 7, 7] and totals["calls_batched"] == 2


def test_batch_left_by_a_killed_run_is_collected_not_resubmitted(tmp_path):
    llm = FakeLLM(lambda r: "ok", cache_dir=tmp_path)
    llm.batch_polls = 1

    def killed(_seconds: float) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_batch(llm, batch_calls(3), state_dir=tmp_path / "s", sleep=killed)
    state = json.loads((tmp_path / "s" / "fakebatch_1.json").read_text())
    assert state["status"] == "submitted" and len(state["requests"]) == 3
    # The next run, with one call more: the first three come from the batch already submitted
    totals = run_batch(llm, batch_calls(4), state_dir=tmp_path / "s", sleep=lambda _: None)
    assert totals["batches"] == ["fakebatch_1", "fakebatch_2"]  # the earlier batch first
    assert [r.user for r in llm.batched] == ["user 0", "user 1", "user 2", "user 3"]
    assert totals["calls_batched"] == 4


def test_run_batch_needs_a_cache():
    with pytest.raises(ValueError, match="cache_dir"):
        run_batch(FakeLLM([]), batch_calls(1), state_dir="unused")


# The report (`mda.analysis`)


def fails_at_four(config, cache_dir, transcript) -> FakeLLM:
    """A client whose forecast from 4 observations is cut short at every attempt."""

    def script(request: Request) -> Reply:
        cut = request.system == FORECAST_SYSTEM and request.user.count(" -> r0=") == 4
        return unusable() if cut else answer(request)

    return FakeLLM(script, pricing=PRICE, cache_dir=cache_dir, transcript=transcript)


def test_report_loads_the_out_dirs_of_both_arms(tmp_path, source):
    # The contract with `mda.analysis` (blueprint §9 and §10), on out dirs as `run_icl_grid`
    # writes them: with a manifest, transcripts, the batch's state dir, and a failed forecast
    runs = tmp_path / "runs"
    assert run_icl_grid(
        icl_arm("mda"),
        [C0, C1],
        [0, 1],
        out_dir=runs / "icl-mda",
        source=source,
        cache_dir=tmp_path / "c",
        batch=True,
        poll_interval=0.0,
        client=fails_at_four,
    ).ok
    assert run_icl_grid(
        icl_arm("llm", budgets=(3, 5)),
        [C0],
        [0, 1],
        out_dir=runs / "icl-llm",
        cache_dir=tmp_path / "c",
        client=fake_client,
    ).ok
    assert (runs / "icl-mda" / "batches" / "fakebatch_1.json").is_file()

    every = grid_cells([C0, C1], [0, 1])
    arms = {}
    for name, cells, bs in (("icl-mda", every, (3, 4, 5)), ("icl-llm", every[:2], (3, 5))):
        arm = arms[name] = load_arm(runs / name)
        assert (arm.name, arm.cells, arm.budgets) == (name, cells, bs)
        assert arm.passed is None and arm.kind == "nMSLE curves"  # an ICL log has no passes
        for world, seed in cells:
            log = ICLLog.from_json(cell_path(runs / name, world, seed).read_text())
            assert arm.nmsle[world, seed] == {s.budget: s.eval.nmsle for s in log.steps}
    # The failed forecast is the string "inf" in the log, and infinite here
    assert [curve[4] for curve in arms["icl-mda"].nmsle.values()] == [float("inf")] * 4
    assert all(np.isfinite(curve[b]) for curve in arms["icl-mda"].nmsle.values() for b in (3, 5))

    # Compared with the arm it replayed and with the other baseline: the cells where each is
    # finite at the budgets it has
    hybrid = load_arm(source)
    assert hybrid.passed is not None and hybrid.name == "hybrid"
    group = [hybrid, arms["icl-mda"], arms["icl-llm"]]
    assert cohort(group, every, (3, 5)) == every[:2]  # icl-llm ran C0 alone
    assert cohort(group[:2], every, (3, 5)) == every
    assert cohort(group[:2], every, (3, 4, 5)) == []  # every icl-mda cell failed at B = 4


# The command line


def test_cli_runs_both_arms(tmp_path, monkeypatch, capsys, source):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    shutil.copytree(source, tmp_path / "runs" / "hybrid")
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    calls: list[dict] = []

    def fake_grid(arm, worlds, seeds, **kwargs):
        calls.append({"arm": arm, "worlds": worlds, "seeds": seeds} | kwargs)
        return run_icl_grid(arm, worlds, seeds, **kwargs, client=fake_client)

    monkeypatch.setattr(mda.cli, "run_icl_grid", fake_grid)
    assert (
        mda.cli.main(
            [
                "icl",
                "--arm",
                "icl-mda",
                "--worlds",
                "c0",
                "--seeds",
                "0",
                "--budgets",
                "5,3,4",
                "--batch",
                "--poll",
                "0",
            ]
        )
        == 0
    )
    err = capsys.readouterr().err
    assert "1 done, 0 skipped, 0 failed; batch: 3 replies stored, 0 unanswered" in err
    assert "LLM calls: 0 sent, 3 replayed from the cache" in err
    c = calls[0]
    assert c["arm"].icl.budgets == (3, 4, 5) and c["source"] == Path("runs/hybrid")
    assert c["out_dir"] == Path("runs/icl-mda") and c["batch"] and c["poll_interval"] == 0
    assert cell_path(tmp_path / "runs" / "icl-mda", C0, 0).exists()

    assert (
        mda.cli.main(
            [
                "icl",
                "--arm",
                "configs/icl/icl-llm.json",
                "--worlds",
                "c0",
                "--seeds",
                "1",
                "--budgets",
                "3,4",
                "--out",
                "x",
            ]
        )
        == 0
    )
    assert calls[1]["source"] is None and calls[1]["out_dir"] == Path("x")
    assert cell_path(tmp_path / "x", C0, 1).exists()


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["icl", "--arm", "nope"], "no ICL arm file configs/icl/nope.json"),
        (["icl", "--arm", "icl-llm", "--batch"], "only ICL"),
        (["icl", "--arm", "icl-llm", "--budgets", "3,30"], "not within"),
        (["icl", "--arm", "icl-mda", "--source", "nowhere"], "not the out dir of an MDA arm"),
    ],
)
def test_cli_reports_errors_with_status_2(tmp_path, monkeypatch, capsys, argv, message):
    monkeypatch.chdir(tmp_path)
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    assert mda.cli.main(argv) == 2
    assert message in capsys.readouterr().err


def test_cli_exits_1_when_the_batch_fails(tmp_path, monkeypatch, capsys):
    def failing(*args, **kwargs):
        raise LLMError("batch expired")

    monkeypatch.chdir(tmp_path)
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    monkeypatch.setattr(mda.cli, "run_icl_grid", failing)
    assert mda.cli.main(["icl", "--arm", "icl-mda", "--batch"]) == 1
    assert (
        "batch failed: batch expired; rerun the same command to resume" in capsys.readouterr().err
    )
