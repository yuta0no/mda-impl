"""`MDAConfig`: every hyperparameter of the ChemBench experiment, in one place.

Each field cites the paper (arXiv:2608.09696v5) or a default of ours from
`docs/chembench-spec.md` (D1-D20). The other modules take these values as arguments and never
hard-code them; their keyword defaults come from `DEFAULTS`, so a call that names no value uses
the same one as the primary arm.

This module imports nothing from `mda`, so every other module can import it. The option types
(`Residual`, `Space`, `Provider`, ...) are defined here for the same reason.
"""

from dataclasses import asdict, dataclass, fields
from typing import Any, Literal, TypeAliasType, get_args, get_origin

type Residual = Literal["whitened", "log1p"]  # the residual whose sum of squares is the RSS (D1)
type Bic = Literal["profiled", "fixed"]  # the noise scale of the BIC (spec §3)
type Check = Literal["cached", "prequential"]  # the predictive-check variant (D5)
type Design = Literal["cma", "random"]  # how the next condition is chosen (spec §6)
type Space = Literal["raw", "log1p"]  # the space in which V(a) compares predictions (D9)
# The LLM providers that `mda.llm.make_llm` has a client for (spec §9): Claude through the
# Anthropic API, or a model served locally by vLLM
type Provider = Literal["anthropic", "vllm"]
# How the LLM-AutoSciLab baseline chooses its final law among its candidates (D26)
type ScilabSelector = Literal["common-validation", "original"]
# The reasoning-effort levels `llm_effort` can name. Providers name and scale theirs differently,
# and each takes its own. Claude's are `ClaudeEffort`, and its client refuses the others when it
# is built. vLLM's API takes them all (`reasoning_effort`) and leaves them to the chat template
# of the model it serves: "none" turns thinking off, and Qwen3.8, which has "low", "medium" and
# "xhigh", fails a request at any other
type Effort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
# Claude's effort levels (`output_config.effort`)
type ClaudeEffort = Literal["low", "medium", "high", "xhigh", "max"]


@dataclass(frozen=True)
class MDAConfig:
    """The hyperparameters of one arm. The defaults are the primary arm (spec §8)."""

    # Protocol (spec §1)
    # Passive data D0: one observation per C_A, the other inputs held at `passive_rest` (App. B.2)
    passive_c_a: tuple[float, ...] = (0.03, 0.3, 3.0)
    passive_rest: tuple[float, ...] = (0.0, 1.0, 0.0, 1.0, 310.0, 7.0)  # C_I, C_B, C_P, Enz, T, pH
    n_active: int = 22  # K, the active experiments after D0, one per round (§4.1)

    # Fitting (spec §3)
    rho: float = 0.03  # relative noise scale of the whitening (App. A.6.3, eq. 46)
    sigma_floor: float = 0.01  # absolute floor of the whitening scale (App. A.6.3, eq. 46)
    residual: Residual = "whitened"  # D1
    # Random starts per fit, on top of the warm start (D8). At least one: a new candidate has no
    # warm start, and `fit` needs a start
    n_starts: int = 8
    log_span: float = 100.0  # bounds spanning more than two decades are fitted in log space (D8)

    # Model weights (spec §3)
    bic: Bic = "profiled"  # the headline configuration; "fixed" is the tau = 1 control (App. B.4)
    rss_floor: float = 1e-12  # floor of RSS / N in the profiled-scale BIC (D2)
    lam: float = 0.0  # structure prior p(m) ∝ exp(-lam C_m): none in the BIC arm (Table 2)

    # Pool (spec §4)
    n_init: int = 12  # N_init, laws requested from the LLM at initialisation (Alg. 11, App. B.2)
    n_new: int = 6  # N_new, laws requested per expansion (Alg. 12, App. B.2)
    n_max: int = 24  # N_max, the pool cap (Alg. 10, App. B.2)
    n_min: int = 6  # N_min, the cap once the fit is adequate (Alg. 10, App. B.2)
    tau_c: float = 0.9  # the cap drops when the largest weight exceeds this (App. B.2)
    tau_fit: float = 0.05  # ... and the MAP model's median relative residual is at most this

    # Update (spec §5)
    tau_e: float = 0.05  # expand when the predictive-check error e* exceeds this (D3)
    r_m: int = 1  # R_m, model-search rounds per update: one gated expansion (D4)
    n_e_max: int | None = None  # N_e^max, the cap on expansions per cell; None is no cap (D4)
    check: Check = "cached"  # what the executed ChemBench agent did (App. A.8, D5)
    backtest: bool = True  # the prequential check also scores the stored data (Alg. 13)
    rel_floor: float = 0.01  # floor c of the relative error (D5)

    # Design (spec §6)
    design: Design = "cma"  # "random" is the random-design control (App. B.4)
    n_evals: int = 48  # objective evaluations per design (App. B.2)
    sigma0: float = 0.3  # initial CMA-ES step size in the unit box (D10)
    design_space: Space = "raw"  # D9

    # Evaluation (spec §7)
    n_query: int = 60  # size of the held-out query set of a (world, seed) cell (D11)

    # LLM (spec §9); read by `mda.llm` and the proposer
    # Who serves `llm_model`, chosen here and never guessed from the model's name. It equals the
    # client's `provider`, which is part of the reply-cache key
    llm_provider: Provider = "anthropic"
    llm_model: str = "claude-haiku-5-5"
    llm_effort: Effort = "medium"  # the paper's model ran at medium reasoning effort
    # Room for adaptive thinking plus a reply of up to 12 hypotheses. Thinking tokens count
    # against this cap, and a non-streaming request to Claude must stay under the Anthropic
    # SDK's ~21K-token limit
    llm_max_tokens: int = 16_000
    # Each provider's SDK retries 408, 409, 429, 5xx and connection errors with exponential
    # backoff. Their default of 2 retries is short for an unattended run of several hours
    llm_max_retries: int = 5
    max_attempts: int = 3  # attempts per proposer call before going on without candidates (D14)
    structured_output: bool = True  # request the hypotheses JSON schema (D15)
    prompt_phase: bool = True  # include the budget/phase line in the expansion prompt (D6)

    def __post_init__(self) -> None:
        # Type annotations are not checked at runtime, so check each option field against the
        # values its `Literal` alias lists
        for f in fields(self):
            if isinstance(f.type, TypeAliasType) and get_origin(f.type.__value__) is Literal:
                allowed = get_args(f.type.__value__)
                if getattr(self, f.name) not in allowed:
                    raise ValueError(
                        f"{f.name} must be one of {allowed}, got {getattr(self, f.name)!r}"
                    )
        positive = (
            "rho",
            "sigma_floor",
            "n_starts",
            "log_span",
            "rss_floor",
            "rel_floor",
            "sigma0",
            "n_evals",
            "n_min",
            "n_query",
            "llm_max_tokens",
            "max_attempts",
        )
        non_negative = ("n_active", "n_init", "n_new", "r_m", "tau_e", "tau_fit")
        for name in positive:
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        for name in non_negative:
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} must be non-negative, got {getattr(self, name)}")
        if self.n_e_max is not None and self.n_e_max < 0:
            raise ValueError(f"n_e_max must be non-negative or None, got {self.n_e_max}")
        if self.n_min > self.n_max:
            raise ValueError(f"n_min ({self.n_min}) exceeds n_max ({self.n_max})")
        if not self.passive_c_a:
            raise ValueError("passive_c_a is empty: the agent needs passive data to start from")
        if len(self.passive_rest) != 6:
            raise ValueError(f"passive_rest holds the 6 inputs after C_A, got {self.passive_rest}")

    def to_dict(self) -> dict[str, Any]:
        """The fields as JSON-compatible values, for run logs and manifests."""
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MDAConfig":
        """The config that `to_dict` wrote. Missing fields take their defaults; unknown ones raise."""
        fields: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
        return cls(**fields)


DEFAULTS = MDAConfig()
"""The primary arm. Keyword defaults across `mda` read their values from it."""


@dataclass(frozen=True)
class ICLConfig:
    """The settings of the two ICL baselines that `MDAConfig` does not hold (spec §8, D16).

    An ICL arm holds an `MDAConfig` too, for what it shares with MDA: the passive data, `n_active`,
    `n_query`, the `llm_*` settings and `structured_output`. These fields are kept out of
    `MDAConfig` so that adding them leaves the config, and so the hash, of every MDA arm unchanged.
    """

    # The budgets B at which the LLM forecasts the query set, in increasing order. None is every B
    # from len(D0) to len(D0) + n_active, as for MDA; the paper's figure shows 5, 10, ..., 25
    budgets: tuple[int, ...] | None = None
    # Attempts per ICL request, a design or a forecast: one format-only retry, after which a
    # design is a random condition and a forecast a failure (D16)
    attempts: int = 2

    def __post_init__(self) -> None:
        if self.budgets is not None:
            b = self.budgets
            if not b or any(not isinstance(v, int) or v < 1 for v in b):
                raise ValueError(f"budgets must be positive integers, got {b}")
            if list(b) != sorted(set(b)):
                raise ValueError(f"budgets must increase, without repeats, got {b}")
        if not self.attempts > 0:
            raise ValueError(f"attempts must be positive, got {self.attempts}")

    def to_dict(self) -> dict[str, Any]:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ICLConfig":
        """The config that `to_dict` wrote. Missing fields take their defaults; unknown ones raise."""
        fields: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
        return cls(**fields)


ICL_DEFAULTS = ICLConfig()
"""The ICL baselines as blueprint §10 plans them: a forecast at every budget."""


@dataclass(frozen=True)
class ScilabConfig:
    """The settings of the LLM-AutoSciLab baseline that `MDAConfig` does not hold (spec §8,
    D25-D29).

    A SciLab arm holds an `MDAConfig` too, for what it shares with MDA: `n_query`, the `llm_*`
    settings and `structured_output`. These fields are kept out of `MDAConfig` for the reason
    `ICLConfig`'s are: adding them there would change the hash of every MDA arm.
    """

    # The budgets B, in increasing order. Each is an independent run of the whole pipeline that
    # collects exactly B observations of its own, without D0 (App. B.3)
    budgets: tuple[int, ...] = (5, 10, 15, 20, 25)
    # Experiments per outer iteration: one LLM proposal, then this many conditions. Upstream's
    # ChemBench budget runner uses 5 (`--max-per-iter`), which the paper's account of the warm
    # sweeps implies (D25)
    batch_size: int = 5
    # Iterations of the one PySR fit that ends a run (App. B.3)
    pysr_iterations: int = 800
    # "common-validation": every candidate law is scored on one validation split, the paper's
    # correction and the curve of Fig. 2a. "original": upstream's selector, which compares a
    # power law's training score with the other candidates' validation scores (App. B.3, D26)
    selector: ScilabSelector = "common-validation"
    # Attempts per LLM call, as upstream's client makes (`max_retries`). After them, a proposal
    # that is still unusable fails the run of that budget (D27)
    attempts: int = 3
    # Whether the prompts name the world, as upstream's do: its ID names the mechanism, such as
    # `c10_mm_competitive_arrhenius` (D28)
    show_world: bool = False

    def __post_init__(self) -> None:
        b = self.budgets
        if not b or any(not isinstance(v, int) or isinstance(v, bool) for v in b):
            raise ValueError(f"budgets must be integers, got {b}")
        if list(b) != sorted(set(b)):
            raise ValueError(f"budgets must increase, without repeats, got {b}")
        # Upstream's learner fits nothing on fewer than 5 observations
        if b[0] < 5:
            raise ValueError(f"budgets must be at least 5, got {b}")
        for name in ("batch_size", "pysr_iterations", "attempts"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        allowed = get_args(ScilabSelector.__value__)
        if self.selector not in allowed:
            raise ValueError(f"selector must be one of {allowed}, got {self.selector!r}")
        if not isinstance(self.show_world, bool):
            raise ValueError(f"show_world must be true or false, got {self.show_world!r}")

    def to_dict(self) -> dict[str, Any]:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ScilabConfig":
        """The config that `to_dict` wrote. Missing fields take their defaults; unknown ones raise."""
        fields: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
        return cls(**fields)


SCILAB_DEFAULTS = ScilabConfig()
"""The LLM-AutoSciLab baseline as the paper ran it (App. B.3), with our defaults D25-D29."""
