# Implementation blueprint

This blueprint lists what remains to reproduce the Model Discovery Agent (MDA) experiment on ChemBench ([arXiv:2608.09696v5](https://arxiv.org/abs/2608.09696), §4.1 and App. B), and which branch implements each part. [chembench-spec.md](./chembench-spec.md) gives the paper's settings and our defaults where the paper is silent (D1–D20); this file refers to it as "spec §n".

**In scope:**

- the primary MDA arm (hybrid seed library + LLM, BIC weights, CMA-ES design);
- the fixed-library, random-design, fixed-scale-BIC and SMC controls;
- both ICL baselines;
- the LLM-AutoSciLab baseline, rerun at $B \in \{5, 10, 15, 20, 25\}$ (Fig. 2a);
- pass rates and nMSLE curves that can be compared with the paper.

**Out of scope:**

- GlucoseBench, NeuronBench and BoxingGym;
- particle filters and synthetic likelihoods, which only latent dynamics need.

LLM-AutoSciLab was out of scope until `feat/scilab` (§12): Fig. 2a needs its curve and its cohort, which the paper's reported numbers cannot give ([api-cost-estimation.md](./api-cost-estimation.md)).

## Current state

This is `main` with branches 1 to 10 of the plan merged, the last two being `feat/analysis` (#16) and `feat/icl` (#17), and with `feat/scilab` (12). `feat/smc` (11) and `exp/chembench` (13) remain.

| Module | Contents | Merged in |
| --- | --- | --- |
| `mda.bench` | `World` (`observe`, `truth`, `heldout`), `to_unit` and `from_unit`, benchmark constants | `feat/chembench` (#1) |
| `mda.metrics` | `rmsle`, `nmsle`, `passed` | `feat/chembench` (#1) |
| `mda.arrays` | jaxtyping aliases | `feat/chembench` (#1), `feat/posterior` |
| `mda.hypothesis` | `Hypothesis`, `Param`, `Model`, `compile_hypothesis`, `normalise_expr`, `parse_hypotheses` | `feat/hypothesis` (#4), `feat/fit` (#8), `feat/posterior` |
| `mda.fit` | `fit` and `FitResult`, `sigma`, `residuals`, `relative_residuals`, `residual_input_spearman` | `feat/fit` (#8) |
| `mda.library` | `SEED_LIBRARY`, the 9 seed laws with the D7 bounds, and `SEED_BY_WORLD`, mapping each canonical world to its seed | `feat/library` (#9) |
| `mda.pool` | `Candidate`, `Origin` and `Pool`: `add` with exact-expression dedupe, `refit`, `keep`, and the per-model arrays `rss`, `n_free` and `fit_err` | `feat/posterior` |
| `mda.posterior` | `bic_profiled`, `bic_fixed`, `log_prior`, `log_weights`, `weights`, `prune_top`, `adaptive_cap` | `feat/posterior` |
| `mda.design` | `between_model_variance`, `cma_design`, `random_design` | `feat/design` |
| `mda.llm` | `LLMClient` (the provider-neutral base), `ClaudeLLM`, `FakeLLM`, `Reply`, `StopReason`, `Usage`, `Pricing`, `ReplyCache`; `HYPOTHESES_SCHEMA` in `mda.hypothesis`; `make_llm`, the client of a config's provider | `feat/llm-client`, `feat/runner` |
| `tools/llm_check.py` | Counts proposer-prompt tokens, or makes one real call; renders the prompts with `mda.propose` since `feat/proposer` | `feat/llm-client`, `feat/proposer` |
| `mda.config` | `MDAConfig`, every hyperparameter with its source, and `DEFAULTS`, from which the other modules read their keyword defaults | `feat/agent` |
| `mda.propose` | The `Proposer` protocol, `Proposal`, `CallRecord` and `NullProposer` | `feat/agent` |
| `mda.propose` | `LLMProposer`, `llm_proposer`, and the prompt: `render_prompt`, `SYSTEM_PROMPT`, `map_index`, `correlated_input` | `feat/proposer` |
| `mda.agent` | `MDAAgent` (Alg. 2): `design`, `update_state`, `get_model`, `get_predictor` | `feat/agent` |
| `mda.run` | `run_cell` (Alg. 1), `RunLog` and its JSON format, `passive_design`, `query_set` | `feat/agent` |
| `mda.grid` | `Arm`, the proposer registry `PROPOSERS` (`"null"` and `"llm"`) and `CellContext`, `run_grid` (parallel, resumable, with a manifest), `select_worlds` | `feat/runner` |
| `mda.cli` | The `mda-impl` command: `mda-impl run` | `feat/runner` |
| `mda.icl` | The two ICL baselines: `run_icl_cell`, `ICLLog` (schema `icl/1`), `ICLArm`, `run_icl_grid`, the prompts (`render_forecast_prompt`, `render_design_prompt`), the parsers and their retries, `Source` | `feat/icl` |
| `mda.grid` | `GridJob` and `run_job`: the grid's machinery for any kind of arm, which `run_grid` (MDA) and `run_icl_grid` (ICL) use | `feat/icl` |
| `mda.llm` | `run_batch`, `BatchCall` and `BATCH_DISCOUNT`: requests sent through the Message Batches API into the reply cache; `LLMClient.cache_key` | `feat/icl` |
| `mda.config` | `ICLConfig` and `ICL_DEFAULTS`, the ICL baselines' own settings | `feat/icl` |
| `mda.cli` | `mda-impl icl` | `feat/icl` |
| `configs/icl/` | The ICL arm files: `icl-mda.json` and `icl-llm.json` | `feat/icl` |
| `mda.analysis` | `load_arm` (run logs, or any log with per-step nMSLE), `cohort`, `aggregate_nmsle`, `aggregate_pass`, `pass_difference`, `paired_ratio` (D19), the world bootstrap (D21), `storyboard`, the figures (Figs. 2a, 2b, 6, 7) and `report` | `feat/analysis` |
| `mda.cli` | `mda-impl report` | `feat/analysis` |
| `configs/` | Arm files: `fixed.json`, the fixed-library arm, and `hybrid.json`, the hybrid arm, each with its random-design twin, `fixed-random.json` and `hybrid-random.json` | `feat/runner` |
| `prompts/chem_propose.txt` | The proposer prompt, verbatim from App. G.1 | — |
| `prompts/icl_forecast.txt`, `prompts/icl_design.txt` | The ICL forecaster, verbatim from App. G.2, and our ICL design prompt; `prompts/README.md` says which words are whose | `feat/icl` |
| `mda.scilab` | The LLM-AutoSciLab baseline: `run_scilab_cell`, `run_budget`, `ScilabLog` (schema `scilab/1`), `ScilabArm`, `run_scilab_grid`; `ScilabOracle`, `ScilabClient`, `ScilabLoop` and `CommonValidationLearner`, which run upstream's loop as the paper did; `predict_law` and `evaluate_law` | `feat/scilab` |
| `mda._vendor.autoscilab` | Upstream's pipeline beside its oracle: `loop/`, `equation_learner/`, `al/`, `data/` and `llm/`, with three seams (the directory's README) | `feat/scilab` |
| `mda.config` | `ScilabConfig` and `SCILAB_DEFAULTS`, the baseline's own settings | `feat/scilab` |
| `mda.cli` | `mda-impl scilab` | `feat/scilab` |
| `mda.analysis` | Fig. 2a's SciLab curve and cohort, the passes of a log that records them, and the hybrid/SciLab ratio at $B = 20$ and 25 | `feat/scilab` |
| `configs/scilab/` | The baseline's arm file, `scilab.json` | `feat/scilab` |
| CI | pre-commit, ty, and pytest on Python 3.12 and 3.13 | `dev/ci` (#2), `dev/ty` (#3) |
| Tooling | ty as a pre-commit hook, and the Development section of the README | `dev/ty-precommit` (#5) |

## Target layout

```text
src/mda/
  bench.py, metrics.py, arrays.py, hypothesis.py, fit.py, library.py   done
  pool.py, posterior.py, design.py                                     done
  config.py     feat/agent        MDAConfig: every hyperparameter, each citing the paper or a D-number (done)
  agent.py      feat/agent        MDAAgent: init, design, update_state, get_model, get_predictor (Alg. 2) (done)
  propose.py    feat/agent        Proposer protocol and NullProposer (done)
                feat/proposer     LLMProposer: prompt rendering, parse, dedupe, retry (done)
  llm.py        feat/llm-client   LLM clients, reply cache, transcripts, usage and cost (done)
  run.py        feat/agent        run_cell: Alg. 1 for one (world, seed), with a JSON run log (done)
  grid.py       feat/runner       run_grid: one arm over worlds × seeds, in parallel, resumable, with a manifest (done)
  cli.py        feat/runner       the mda-impl command: run (done)
                feat/analysis     mda-impl report (done)
                feat/icl          mda-impl icl (done)
                feat/scilab       mda-impl scilab (done)
  smc.py        feat/smc          tempered-SMC evidence (control arm)
  icl.py        feat/icl          ICL (+MDA design) and ICL (+LLM design) (done)
  scilab.py     feat/scilab       LLM-AutoSciLab baseline: the vendored upstream loop, the paper's corrections, its log and grid job (done)
  _vendor/      feat/chembench    upstream LLM-AutoSciLab: the ChemBench oracle (done)
                feat/scilab       upstream LLM-AutoSciLab: its discovery loop, equation learner, selector and prompts (done)
  analysis.py   feat/analysis     aggregation, world bootstrap, figures and tables (done)
configs/        arm files: fixed.json, hybrid.json and their random-design twins (feat/runner, done); icl/ (feat/icl, done); scilab/ (feat/scilab, done); the other arms' (feat/smc, exp/chembench)
runs/, cache/   generated run logs and LLM replies; git-ignored
```

One `update_state` call, in the primary arm:

```mermaid
flowchart LR
    obs["observe y at x"] --> chk["predictive check e*"]
    chk --> add["D ← D ∪ {(x, y)}"]
    add --> fit["refit pool, BIC weights, prune to cap"]
    fit --> gate{"e* > τ_e ?"}
    gate -- yes --> llm["LLM proposes 6 laws"] --> fit2["refit, reweight, prune"] --> adapt
    gate -- no --> adapt["adaptive cap: 6 or 24"]
    adapt --> design["CMA-ES maximises V(a) → next x"]
```

## Branch plan

```mermaid
flowchart TD
    main(["main"]) --> fit["feat/fit (done)"]
    fit --> library["feat/library (done)"]
    fit --> posterior["feat/posterior (done)"]
    main --> design["feat/design (done)"]
    main --> llmc["feat/llm-client (done)"]
    library --> agent["feat/agent (done)"]
    posterior --> agent
    design --> agent
    agent --> runner["feat/runner (done)"]
    agent --> proposer["feat/proposer (done)"]
    llmc --> proposer
    runner --> analysis["feat/analysis (done)"]
    runner --> icl["feat/icl (done)"]
    llmc --> icl
    icl --> scilab["feat/scilab (done)"]
    analysis --> scilab
    posterior --> smc["feat/smc"]
    design --> smc
    proposer --> exp["exp/chembench"]
    analysis --> exp
    icl --> exp
    smc --> exp
    scilab --> exp
```

There are three tracks, which can proceed in parallel:

- **Numerics:** `feat/fit`, `feat/library`, `feat/posterior`, `feat/design`, `feat/agent` and `feat/runner` (done).
- **LLM:** `feat/llm-client` and `feat/proposer` (done). `feat/runner` gives the hybrid arm its registry entry and `configs/hybrid.json`. The M2 pilot remains, then the 171-cell run.
- **Evaluation:** `feat/analysis`, `feat/icl` and `feat/scilab` (done), then `feat/smc`. `feat/analysis`, `feat/icl` and `feat/smc` build on the run-log schema from `feat/agent`, which is fixed: `mda.run.RunLog`, schema 1. `feat/scilab` builds on the grid job of `feat/icl` and on the Fig. 2a code of `feat/analysis`. The baselines' pilots remain (§10, §12), then their 171-cell runs.

| # | Branch | Scope | Depends on | Milestone |
| --- | --- | --- | --- | --- |
| 1 | `feat/fit` (done) | Bounded multistart least squares and residual diagnostics | main | M1 |
| 2 | `feat/library` (done) | The 9 canonical seed laws | `feat/fit` | M1 |
| 3 | `feat/posterior` (done) | Pool, BIC, weights, pruning, adaptive cap | `feat/fit` | M1 |
| 4 | `feat/design` (done) | $V(a)$, CMA-ES, random design | main | M1 |
| 5 | `feat/agent` (done) | MDA agent loop, predictive check, one-cell runner | 2, 3, 4 | M1 |
| 6 | `feat/runner` (done) | Grid runner, CLI, arm configs | 5 | M1 |
| 7 | `feat/llm-client` (done) | LLM clients, reply cache, cost accounting | main | M2 |
| 8 | `feat/proposer` (done) | LLM proposer and the hybrid arm's client | 5, 7 | M2 |
| 9 | `feat/analysis` (done) | Aggregation, bootstrap, figures | 6 | M3 |
| 10 | `feat/icl` (done) | ICL baselines | 6, 7 | M3 |
| 11 | `feat/smc` | Tempered-SMC control | 3, 4 | M3 |
| 12 | `feat/scilab` (done) | LLM-AutoSciLab baseline, with the paper's common-validation selector | 7, 9, 10 | M3 |
| 13 | `exp/chembench` | Frozen configs, full runs, results write-up | 8, 9, 10, 11, 12 | M4 |

### 1. `feat/fit` (done)

- **Scope.** `mda/fit.py`, as built:
  - `sigma(y)`: the whitening scale $\max(0.03\lvert y\rvert, 0.01)$.
  - `residuals(y, y_hat, residual)`: the residuals whose squares sum to the RSS, `"whitened"` by default or `"log1p"` (D1).
  - `fit(h, X, y, *, rng, n_starts, warm_start, residual, f)` → `FitResult(theta, rss, y_hat, ok)`, using bounded multistart `scipy.optimize.least_squares` (spec §3, D8). A parameter with `low > 0` whose bounds span more than two decades is optimised, and its starts are drawn, in log space. One with `low == high` is held fixed. `f` takes an already compiled hypothesis, so that a refit does not compile it again.
  - `relative_residuals(y, y_hat, c)` (D5).
  - `residual_input_spearman(X, y, y_hat)`: the residual–input Spearman correlations used in the prompt (D6), one per input in the order of `INPUT_NAMES`. A correlation is 0 when the input or the residual is constant, and all seven are NaN when any residual is non-finite.
  - `Model`, the type of a compiled hypothesis, added to `mda/hypothesis.py`.
- **Constants.** $\rho$, $\sigma_{\mathrm{floor}}$, $c$ and the two-decade threshold were module constants of `mda/fit.py`. Since `feat/agent` they are the `MDAConfig` fields `rho`, `sigma_floor`, `rel_floor` and `log_span`, and `fit` and `residuals` take $\rho$, $\sigma_{\mathrm{floor}}$ and the threshold as arguments.
- **Dependencies.** `scipy`, added with `uv add`.
- **Tests.** `tests/test_fit.py` covers the five cases planned for this branch, then the starts and the error handling:
  - Recovers known constants from noiseless Michaelis–Menten and Hill data.
  - Never leaves the bounds.
  - Non-finite predictions give `ok=False` and `rss=inf` instead of raising.
  - Deterministic for a given RNG; a warm start is used when given.
  - The all-zero $D_0$ of the activator worlds (`c67`, `c78`, `c92`) does not crash.
  - Starts for wide bounds are drawn in log space, random starts rescue a stuck warm start, and ties go to the warm start.
  - Linear-space parameters raise no warnings, and caller errors raise instead of returning `ok=False`.
- **Measured.** A seed law fits on 25 points in tens of milliseconds: about 40 ms at the median, with 8 random starts and a warm start.

### 2. `feat/library` (done)

- **Scope.** `mda/library.py`, as built:
  - `SEED_LIBRARY`: a tuple of the 9 `Hypothesis` objects in spec §2, with the D7 bounds as module constants (`KCAT`, `K_MM`, `HILL_N`, `EA`).
  - `SEED_BY_WORLD`: a read-only mapping from each canonical world ID to its seed, in the order of `canonical_worlds()`.
  - The parameter names are the vendored oracle's, so fitted values compare with a world's constants by name.
- **Tests.** `tests/test_library.py`:
  - All 9 compile, and their names and expressions are unique.
  - Each canonical world's `v0`/medium constants fall within the bounds. This checks the bounds; it is not used to tune them.
  - Each seed at its world's constants reproduces `World.truth`.
  - Fitting each seed to 25 noiseless `World.truth` points (8 random starts) gives RMSLE < 0.05 on `heldout(42, 1000)`.
- **Done when** the fixed-library arm can represent all 9 canonical worlds.

### 3. `feat/posterior` (done)

- **Scope.** As built:
  - `mda/pool.py`:
    - `Candidate`: a hypothesis, its compiled function, its dedupe key, its `origin` (the enum `Origin`: `SEED`, `INIT` or `EXPAND`), `added_at` (the number of observations $B$ when it was added), its fit, and `fit_err`, the in-sample median relative residual of that fit. `n_free` is $C_m$: the parameters with `low < high` (D20).
    - `Pool.add(hypotheses, origin, added_at=B)`: drops exact-expression duplicates (D13), both of the pool and within the batch, and returns the candidates it added. They have no fit until the next `refit`.
    - `Pool.refit(X, y, rng=...)`: fits every candidate to all the data, with 8 random starts and a warm start from the candidate's previous estimate (D8).
    - `Pool.keep(indices)` removes the other candidates. The per-model arrays `rss`, `n_free` and `fit_err` follow the pool order; `rss` and `fit_err` raise while a candidate has no fit.
  - `mda/posterior.py`, which works on per-model arrays and does not import `Pool`:
    - `bic_profiled` with the RSS floor (D2), `bic_fixed`, and `log_prior(n_params, lam)`.
    - `log_weights` and `weights`: the softmax of $-\mathrm{BIC}_m / 2 + \log p(m)$ and its logarithm (spec §3).
    - `prune_top(log_w, n)` returns the indices of the kept models, in pool order, and their renormalised log weights. It ranks log weights because a weight far behind the best underflows to exactly 0, which is routine under the fixed-scale BIC. Ranking the weights would then drop models by pool position, the newest proposals first, instead of by fit.
    - `adaptive_cap(w, fit_err)` returns 6 or 24 (spec §4).
  - `normalise_expr` in `mda/hypothesis.py`: the dedupe key. It shares the comment and whitespace handling of `compile_hypothesis`.
  - Models with non-finite RSS get BIC = inf and weight 0, and are pruned first. When no model has a finite RSS, every weight is 0.
- **Constants.** `N_STARTS` in `mda/pool.py`, and `RSS_FLOOR`, `TAU_C`, `TAU_FIT`, `N_MIN` and `N_MAX` in `mda/posterior.py`, were module constants. Since `feat/agent` they are the `MDAConfig` fields `n_starts`, `rss_floor`, `tau_c`, `tau_fit`, `n_min` and `n_max`. The functions take them as arguments.
- **Tests.** `tests/test_posterior.py`, `tests/test_pool.py` and the `normalise_expr` cases in `tests/test_hypothesis.py` cover the six cases planned for this branch, then the pool's bookkeeping:
  - BIC values against hand computation.
  - Weights sum to 1, and their order is consistent with BIC.
  - $\mathrm{RSS} = 0$ does not produce NaN: exact fits tie, and the parameter count decides between them.
  - Pruning keeps the largest weights. Non-finite models go first, even among weights that underflow to 0.
  - The cap thresholds behave correctly just above and below 0.9 and 0.05.
  - Dedupe ignores formatting but treats a renamed parameter as a new expression.
  - `n_free` leaves out fixed parameters, and a law with one held fixed is ahead of the same law with it free by $\sqrt{N}$.
  - `refit` is deterministic for a given RNG, warm-starts from the previous estimate, and leaves the pool unchanged when a fit raises.
  - On 25 observations of `c1_competitive_inhibition`, the seed pool's weights match Alg. 9 written out per model for both BIC variants, the true seed has weight above 0.99, and the cap drops to 6.
- **Measured.** Refitting the 9 seeds on 25 points takes about half a second.
- **Done when** `Pool.refit(D)` followed by `weights` reproduces Alg. 9 for both BIC variants.

### 4. `feat/design` (done)

- **Scope.** `mda/design.py`, as built:
  - `between_model_variance(U, weights, predictors, *, space)`: $V(a)$ for a batch of unit-box designs (spec §6). It maps `U` to natural units with `from_unit` and compares the predictions on the raw rate by default, or on $\log(1 + y)$ (D9). It takes the weights and one predictor per model, a callable from conditions to rates, and does not import `Pool`, so the SMC control can pass predictors that average over particles. Models with weight 0 are skipped. $V$ is NaN where it is undefined: where a model with positive weight predicts a non-finite value, or where $V$ overflows. An unknown `space` raises `ValueError` before any model is evaluated.
  - `cma_design(weights, predictors, *, rng, n_evals=48, sigma0=0.3, space)` returns the next condition in natural units (D10). pycma runs with its termination criteria ignored, so it always makes exactly `n_evals` evaluations; with the default population of 9, the sixth generation is cut to 3 points and not told to pycma. It returns the best point evaluated, ties going to the earliest, and never a NaN point. When $V$ is NaN at every point evaluated, it raises `DesignError`. pycma samples through `rng`, so it neither reads nor reseeds the global NumPy random state.
  - `random_design(rng)`: uniform in the unit box, the distribution of `World.heldout`.
  - Building the predictors from a pool is left to `feat/agent`: `lambda X, c=c: c.f(c.fit.theta, X)` for each candidate `c`.
- **Constants.** `N_EVALS` and `SIGMA0` were module constants of `mda/design.py`. Since `feat/agent` they are the `MDAConfig` fields `n_evals` and `sigma0`. The functions take them as arguments.
- **Dependencies.** `cma`, added with `uv add`.
- **Tests.** `tests/test_design.py` covers the four cases planned for this branch, then the edge cases:
  - $V$ matches hand computation in both spaces. $V = 0$ when all models agree or one model has weight 1, and $V \ge 0$ otherwise.
  - Exactly `n_evals` objective evaluations, also when that is not a multiple of the population size and when $V$ is flat, with every point inside the bounds.
  - On a toy two-model pool that disagrees only at high $C_A$, the design moves to high $C_A$.
  - On two seeds that both explain $D_0$ of `c1_competitive_inhibition`, the design beats the best of 48 uniform points in all of 10 seeds, with a median $V$ ratio of 4.4. This is the test that tells a working search from a broken one: 48 uniform points would pass the toy test.
  - pycma's own proposals stay inside the unit box, the best point evaluated is the one returned, and ties go to the earliest.
  - Deterministic for a given seed, and independent of the global random state, which it leaves unchanged.
  - Zero-weight models are never evaluated. Points where $V$ is undefined are never chosen, and the search retreats from them. When no point is defined, `DesignError` is raised after the full budget.
  - Each of these was checked by breaking `cma_design` on purpose: minimising $V$, never updating pycma, dropping the bounds, returning the final mean, reversing the tie rule, ranking NaN points first, returning a point when none is defined, letting a later generation replace a better earlier point, keeping an overflowing $V$ as infinite, and not validating `space`. At least one test fails for each.
- **Measured.** A design for a 24-model pool of seed laws takes about 10 ms.

### 5. `feat/agent` (done)

- **Scope.** As built:
  - `mda/config.py`: `MDAConfig`, a frozen dataclass with every value in spec §1–6 and D1–D15, each field commented with the paper location or the D-number it comes from. `DEFAULTS` is the primary arm.
    - It took over the module constants of `mda/fit.py`, `mda/pool.py`, `mda/posterior.py`, `mda/design.py` and `mda/llm.py`. Those modules now read their keyword defaults from `DEFAULTS`, and `fit`, `residuals` and `Pool.refit` take $\rho$, $\sigma_{\mathrm{floor}}$ and the two-decade threshold as arguments.
    - The module imports nothing from `mda`, so every module can import it. It also holds the option types (`Residual`, `Bic`, `Check`, `Design`, `Space`, `ClaudeEffort`).
    - `to_dict` and `from_dict` convert to and from JSON-compatible values, for run logs and arm configs. Values that make no sense raise `ValueError`.
    - The fields `n_init`, `n_new`, `max_attempts`, `structured_output` and `prompt_phase` are there for `feat/proposer`, which reads them.
  - `mda/propose.py`: the `Proposer` protocol and `NullProposer`. The signature differs from the one planned, `propose(kind, pool, D, budget_left) -> list[Hypothesis]`, in three ways:
    - It is `propose(kind, pool, X, y, *, weights, budget_left)`. The weights identify the MAP form, which the D6 prompt fields refer to. At initialisation the pool holds the unfitted library and `weights` is `None`.
    - `pool` is a sequence of `Candidate`s, not the `Pool`: the agent passes a snapshot (a tuple), its data as arrays marked read-only, and a copy of its weights. A proposer therefore changes the pool only through the hypotheses it returns.
    - It returns a `Proposal(hypotheses, calls)`, where `calls` holds one `CallRecord(call_id, request_id)` per LLM request. This is how the LLM call IDs reach the run log.
  - `mda/agent.py`: `MDAAgent`, Alg. 2. The constructor is `init`: `MDAAgent(X0, y0, seed=..., config=..., proposer=..., library=SEED_LIBRARY)`.
    - Initialisation (Alg. 11): the library plus one `"init"` proposal, fitted, weighted and pruned to $N_{\max}$. The adaptive cap is first applied by an update. An empty pool raises `ValueError`.
    - `update_state(x, y)`: the predictive check; the datum joins the data and the pool is refitted, reweighted and pruned to $N_{\max}$; up to $R_m$ expansion rounds while $e^* > \tau_e$ and $n_e < N_e^{\max}$ (D4); then the adaptive cap (Alg. 10). After a round, $e^*$ is the in-sample error of the new MAP model. A round counts towards $n_e$ whatever it adds. The pool is rescored only when a round added something, so `NullProposer` costs no extra fits.
    - The predictive check (D5). `"cached"` is the MAP model's in-sample median relative residual from the preceding fit, and does not look at the new datum. `"prequential"` is Alg. 13: the relative error of the MAP model's prediction at the new point, in a median with the stored data's errors when `backtest` is on. A check that cannot be evaluated is infinite, which asks for candidates.
    - The cap is chosen afresh at the end of every update: within an update the pool is pruned to $N_{\max}$, not to the previous update's cap. When the cap is below the pool size, the models with the largest weights are kept and refitted. Discarded models do not come back.
    - `design()` maximises $V(a)$ with `cma_design`, or draws `random_design` in the random-design arm. On `DesignError` it falls back to a random design and sets `last_design` to `"fallback"`, which the run log records.
    - `get_model()` is the current-data MAP candidate and `get_predictor()` its plug-in predictor. When no candidate has a finite fit, every weight is 0, `map_index` is `None`, and the predictor is the first candidate's, whose non-finite predictions score as a failure.
    - Each step's fits and each design draw from generators seeded by (cell seed, step, stream) (D8). A cell is therefore reproducible, and `design()` returns the same condition until the next update.
    - Public state is for reading. Every public name (`X`, `y`, `pool`, `weights`, `log_weights`, `bic`, `map_index`, `cap`, `n_e`, `step`, `info`, `last_design`, `seed`, `config`, `proposer`) is a property without a setter over a private attribute, so assigning to one raises `AttributeError`. `X` and `y` are copies of the caller's arrays, marked read-only; `pool` is a tuple of the frozen candidates; the per-model arrays are copies. `FitResult` marks its `theta` and `y_hat` read-only as well, since a candidate's fit is shared by every snapshot. Only `update_state` and `design` change the agent.
  - `mda/run.py`: `run_cell(world, seed, config, proposer) -> RunLog` (Alg. 1), with `passive_design` ($D_0$) and `query_set` (D11: seeded by the CRC-32 of `"<world>:<seed>"`).
    - It evaluates the predictor after the initialisation and after every update, so at every $B$ from 3 to 25: RMSLE and pass on the test grid (`TEST_SEED` and `N_TEST`, now in `mda.bench`), and nMSLE on the query set.
    - `RunLog` (schema 1) holds the world, the seed, the proposer's class name, the config, $D_0$, and one `StepRecord` per $B$: $x$, $y$, how $x$ was chosen (`"cma"`, `"random"` or `"fallback"`), $e^*$, `n_added`, $n_e$, the cap, the MAP index, the LLM calls, the evaluation, and a pool snapshot (name, expression, parameter names, $\hat\theta$, RSS, BIC, weight, `fit_err`, origin, `added_at`). `expanded` is `n_added > 0`.
    - `to_json` writes strict JSON: a non-finite number becomes the string `"inf"`, `"-inf"` or `"nan"`, which `from_json` reads back.
- **Tests.** `tests/test_config.py`, `tests/test_agent.py` and `tests/test_run.py` cover the four cases planned for this branch, then the rest:
  - With `NullProposer`, the pool never expands.
  - With a fake proposer, the pool expands exactly when $e^* > \tau_e$, respecting $R_m$, $N_e^{\max}$ and the cap.
  - The run log has 23 evaluation points and survives a JSON round trip.
  - A smoke run on `c0_michaelis_menten` with the fixed library passes at $B = 25$. It uses 2 random starts per fit instead of 8, which keeps it under 10 seconds with the tests' runtime type checks.
  - The config's defaults match the spec, value by value, and every keyword default in `fit`, `pool`, `posterior`, `design` and `llm` equals the config's.
  - The cached check reacts to a surprise one update later and the prequential one at once; with back-testing, the stored data outvote a single surprising point.
  - The cap drops only when one model is dominant and fits, by the configured $\tau_c$ and $\tau_{\mathrm{fit}}$, and it is decided on the pool as the update leaves it, after any expansion. The best models are kept and refitted, and a later, higher cap does not restore the others.
  - The gate uses the configured $\tau_e$, and an error equal to it does not expand. An expansion call is shown the fits and weights of the data it is given. Ties for the largest weight go to the candidate added first.
  - The pool is refitted once per update, once more after a round that adds candidates, and once more after the cap removes some. The config's settings reach `Pool.refit`.
  - `design()` returns what `cma_design` returns for the pool's weights and plug-in predictors, under the configured settings and the step's generator. In the state tested, each setting and the pairing of weights with predictors change that design. The random arm returns the generator's first uniform draw.
  - A law that is finite only at the temperature of $D_0$ leaves $V(a)$ undefined: the design falls back to a random condition, in the agent and, with a proposer that supplies such a law, in a run log. The fallback is not the random arm's draw, because CMA-ES has already drawn from the generator.
  - A pool without a finite fit does not crash, and new candidates rescue it.
  - A cell is reproducible for a given seed, and the global random state is neither used nor changed. The fits of step $k$ equal those of a pool refitted with a generator seeded by (seed, $k$, 1), and the designs use (seed, $k$, 2).
  - The agent is given the cell's config and seed and the observations the log records. The logged MAP model (expression, parameter names, $\hat\theta$) reproduces the logged RMSLE, nMSLE and pass at every step of five logs, each on its own cell's query set. A cell that passes on the test grid and not on its query set is recorded as passed.
  - A log replayed through a fresh agent, from its config, seed, $D_0$ and observations, matches it field by field and design by design, in a run where the cap drops and in one where every update expands.
  - Public state is read-only: no public name is a plain attribute or has a setter, a write to `X`, `y` or a fit's arrays raises, and a proposer that tries to change everything it is given leaves the run identical to one with a proposer that does not. Removing any one of these guards, in 13 ways, fails a test.
  - These were checked by breaking `agent.py` and `run.py` on purpose, one edit at a time, in three rounds.
    - The first 62 edits: inverting the gate, ignoring $R_m$ or $N_e^{\max}$, skipping the adaptive cap, pruning an expansion to the previous cap, ignoring a config value, scoring on the wrong set, and so on.
    - Then 42 chosen by an independent review of the tests. The first version of the tests stayed green under 32 of its 35 edits that change behaviour, mostly in values that reach the results: a `passed` that is always true, a query set that ignores the seed, weights paired with the wrong predictors in the design, a cap decided on the previous update's error, logged values that differ from the agent's.
    - Then 30 more, after the tests were tightened in response.
    - At least one test now fails for every edit but three, which change nothing observable: pruning to the previous cap at the start of an update, when the pool is already within it; logging $N_{\max}$ or $N_{\min}$ according to the cap, which is always one of the two; and assigning the sorted BICs by weight rank, which is the same order when $\lambda = 0$.
    - Two refactors that keep the behaviour, importing `mda.design` as a module and giving the agent `__slots__`, leave every test green. The first version failed four tests under them.
- **Measured.**
  - The fixed-library arm passes on all 27 canonical cells (9 worlds × 3 seeds) at $B = 15$ and at $B = 25$, with every default: the M1 check, ahead of `feat/runner`. In each cell the stable passes start between $B = 3$ and $B = 13$.
  - On seed 0 of all 57 worlds, the fixed-library arm passes 17 at $B = 15$ and 18 at $B = 25$, with no crash, no design fallback and no non-finite score. The random-design, fixed-scale-BIC, prequential-check and `log1p` configs also ran without error on four worlds each.
  - A fixed-library cell takes about 11 s on one core: 6 s on a canonical world where the cap drops early, and up to 17 s elsewhere.
  - On `c0_michaelis_menten` the MAP model at $B = 25$ is the Arrhenius seed, not Michaelis–Menten, in all three seeds. Its temperature factor absorbs part of the oracle's background factor, which the observations contain and the scores do not (README, "Benchmark behaviour"). The cell still passes, at an RMSLE near 0.02.
- **Done when** one cell runs end to end with no API calls. Done.

### 6. `feat/runner` (done)

- **Scope.** As built:
  - `mda/grid.py`:
    - `Arm(name, proposer, config, description="")`, read by `Arm.load(path)` from an arm file, `{"description": ..., "proposer": "<kind>", "config": {...}}`. `config` holds the `MDAConfig` fields that differ from the defaults and is read with `MDAConfig.from_dict`. The name is the file's stem. It labels the out dir and starts the arm's LLM call IDs, so it must be a single call-ID segment. An unknown key, proposer kind or config field raises `ValueError` naming the file. `Arm.digest` is the SHA-256 of the proposer kind and the full config as canonical JSON; the name and description are not in it.
    - `PROPOSERS`, the proposer registry, maps a proposer kind to a factory `(CellContext) -> Proposer`. `"null"` gives `NullProposer`, the fixed-library arm. `"llm"` gives `llm_proposer(ctx.config, call_prefix=ctx.call_prefix, cache_dir=ctx.cache_dir, transcript=ctx.transcript)`, the hybrid arm: an `LLMProposer` over the client of the cell's config, built in the worker. `CellContext` holds the arm name, world, seed, config, out dir and cache dir, and derives `call_prefix` (`<arm>/<world>/s<seed>`, D17), `log_path` and `transcript` (`<out>/<world>/s<seed>.transcript.jsonl`).
    - `run_grid(arm, worlds, seeds, *, out_dir, cache_dir="cache", jobs=1, command=None, progress=None) -> GridResult(done, skipped, failed, llm)`:
      - Cells run in parallel, never split: each runs from start to end as one task of a `ProcessPoolExecutor`, so its LLM call IDs belong to one worker (§7). With `jobs=1` the cells run in this process.
      - The factory runs in the worker. It is sent there by reference, as a module-level function, and builds the proposer, whose LLM client cannot be pickled (§7). A factory that cannot be sent, such as a lambda, raises `GridError` before any cell starts when `jobs > 1`. Workers are spawned, not forked: a worker starts from a fresh interpreter, whatever threads the parent has.
      - A cell's log is the text of `RunLog.to_json()`, so it is the same at any `jobs`. It is written to a temporary file in the same directory and renamed, so a killed run leaves no partial log.
      - Resume: a cell is skipped when its log exists, loads, holds that cell and has the arm's config.
      - Before any cell starts, and only when there is a cell to run, the factory builds the proposer of the first cell to run in this process, which is then dropped. If that raises, as for a model without a price in `PRICING` or no API key, `run_grid` raises `GridError` naming the arm and the error, and the manifest gets no new entry. A factory that fails only for a later cell fails that cell alone, as before. Building the `"llm"` kind sends and writes nothing. `ClaudeLLM` raises `ValueError` when the client it builds itself has no credentials (no API key, auth token or profile), because `anthropic.Anthropic()` (SDK 2.6.0) builds without any and only fails at the first request; a client passed in is not checked.
      - Anything in the out dir that disagrees with the arm stops the run before any cell starts, with a `GridError` that names it, and nothing in the out dir changes. This covers a manifest of another arm (by hash), a manifest that cannot be read, logs without a manifest, and a log of a requested cell that cannot be read, holds another cell or has another config. Logs without a manifest are refused because a log records its config but not its proposer kind, and two arms can share a config: the fixed and hybrid arms do. An out dir holds one arm: nothing is overwritten or mixed, and the user moves or deletes the old results.
      - A cell that raises (any `Exception`; an interrupt still stops the run) is recorded with its traceback in the result and the manifest, and the other cells go on. It leaves no log, so the next run retries it. A worker that dies fails the cells it had not finished.
      - The out dir is locked (`flock` on `<out>/.lock`) while a run uses it: a second run on it would send the same LLM calls.
      - Workers start with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` at 1, unless they are already set. See Measured for why this is a precaution and not a fix.
    - The manifest, `<out>/manifest.json`, records the arm once: `arm_hash`, `proposer`, `provider` (`config.llm_provider`), `model` (`config.llm_model`) and the full `config`. Then `runs` gets one entry per invocation: the arm name, start and finish times, the git SHA of the code's checkout and whether its tree was dirty, the versions of Python, `mda-impl` and its runtime dependencies, the command line, worlds, seeds, `jobs`, the cache dir, the number of cells skipped, and for each cell run its status, seconds and, if it failed, its traceback. A resumed run adds an entry and leaves the earlier ones as they were, so cells run under another commit stay visible. A cell whose proposer has an LLM client (`proposer.llm`, an `LLMClient`) also gets `llm`, the client's running totals, whether the cell is done or failed: `calls_sent`, `calls_cached`, the four `Usage` token counts and `cost_usd`. The run's entry gets their sum under `llm`, which `GridResult.llm` carries. They count what that invocation sent and paid: a reply replayed from the cache is counted in `calls_cached` and adds no tokens or cost. A cell of the `"null"` kind records none of this. The manifest is written atomically at the start, after each cell and at the end, so a killed run keeps its entry with the cells done so far.
    - `select_worlds(spec)`: `all` (57), `canonical` (9), `compound` (48), or a comma-separated list of world IDs, which can be shortened to their number (`c0`).
  - `mda/cli.py`: the `mda-impl` command, through `mda.main`, which imports it when called. `mda-impl run --arm <name or path.json> --worlds all --seeds 0,1,2 --out runs/<arm> --cache-dir cache --jobs 1`, where every value shown is the default but the arm. It uses subcommands, so `mda-impl report` (`feat/analysis`) can join it. It loads `.env`, and a variable already set wins. Paths are relative to the current directory, the repository root. The exit status is 0 when every cell is done, 1 when a cell failed (rerun the same command to retry it), and 2 for a usage error, a refused out dir or a proposer that cannot be built. The summary line ends with the run's LLM totals when its cells had an LLM client, such as `2 done, 0 skipped, 0 failed; LLM calls: 4 sent, 0 replayed from the cache, 23,200 input and 800 output tokens, $0.0131`, and is unchanged otherwise.
  - `configs/fixed.json`, the fixed-library arm: proposer `"null"`, no config field changed. `configs/hybrid.json`, the hybrid arm: proposer `"llm"`, no config field changed. `configs/fixed-random.json` and `configs/hybrid-random.json` are the same two arms with `design` set to `"random"`, which gives {CMA-ES, random design} × {fixed, hybrid}. The second is the paper's random-design control (Fig. 7); the first is not an arm of the paper. In a cell the two random-design arms observe the same conditions, as the paper's random arms do (Fig. 7 caption), because a random condition depends on the cell's seed and the step and not on the pool. The README's "Running the experiment" section shows the commands.
  - The LLM provider is chosen by a config field, `MDAConfig.llm_provider` (a `Provider` literal, only `"anthropic"` so far), never from the model's name. `mda.llm.make_llm(config, *, cache_dir=None, transcript=None)` builds the client of that provider with the config's `llm_*` fields, and is the one place where a provider becomes a client; `feat/icl` will use it too. Its dispatch ends in `assert_never`, so a provider added to `Provider` without a client fails `ty`. The value is the client's `provider`, which is part of the reply-cache key. The model is chosen by `llm_model` in the arm file, and needs an entry in `PRICING`. Adding the field changed `MDAConfig.to_dict()`, so logs written before it are refused as another config.
  - `tools/llm_check.py` builds its client with `make_llm(DEFAULTS, ...)`.

- **Tests.** `tests/test_grid.py` covers the three cases planned for this branch, then the rest. Its cells stop after the initialisation (`n_active=0`, one random start per fit): the grid only moves logs around, and the seed still changes each log.
  - The CLI runs a 2-cell grid into the default out dir, and a rerun reports both cells as skipped.
  - Resume runs only the cells without a log, `run_cell` is not called for the others, and their logs are left byte for byte.
  - Every arm file in `configs/` loads, `fixed.json` is the null proposer with the default config, and `hybrid.json` the `"llm"` proposer with the default config. `fixed-random.json` and `hybrid-random.json` are those two with only `design` changed, to `"random"`.
  - The logs written in this process and in two worker processes equal `run_cell(...).to_json()` byte for byte.
  - A test proposer kind, registered in the test module, is built in a worker process, not in the test's, with the cell's arm, world, seed, config, out dir and cache dir, its call prefix, log and transcript paths, and single-threaded BLAS. The environment of the test's process is restored afterwards.
  - A cell whose proposer raises `LLMError`, in a worker or in this process, is recorded with its traceback in the result and the manifest, leaves no log, and does not stop the other cells. The CLI then exits with 1, and the next run retries that cell alone.
  - Each kind of disagreement is refused before any cell runs, leaving the out dir byte for byte as it was. These are a manifest of another config or another proposer kind, an unreadable manifest, logs without a manifest, and a log that is truncated, of another schema, of another cell or of another config. Through the CLI the refusal exits with 2. An arm that is renamed but otherwise the same resumes.
  - A run interrupted at the moment of publishing a log leaves no log and no temporary file, and the next run runs that cell.
  - The manifest records the arm's hash, proposer, provider, model and config, and per run the git SHA and dirty flag as `git` reports them, the package versions, command line, worlds, seeds, jobs, cache dir and the status and time of each cell. A resumed run under another SHA adds an entry and keeps the first one unchanged.
  - Arm files and names that are invalid are rejected. The digest changes with the proposer kind and with config fields, and not with the name or description. World selection and the CLI's parsing work, a locked out dir is refused, a factory that cannot reach a worker is refused, and an invalid grid is rejected before anything is written.
  - A probe that waits until two cells' proposers have been built shows that two workers run cells at once.
  - The `"llm"` kind, given a cell's context, builds an `LLMProposer` over a `ClaudeLLM` with the cell's config, the call prefix `<arm>/<world>/s<seed>`, the cell's cache dir and the transcript `<out>/<world>/s<seed>.transcript.jsonl`, and sends nothing; the factory survives `pickle`. In `tests/test_llm.py`, `make_llm` passes each `llm_*` field, the cache dir and the transcript to the client, and every value of `Provider` gives a client whose `provider` is that value.
  - An LLM arm end to end, with no API: a test kind whose factory is the `"llm"` kind's over a `FakeLLM`, on two worker processes and two cells of `c93_fractal_competitive` with two experiments each. The call IDs in the log and the transcript are `<arm>/<world>/s<seed>/call00/try1`, `call00/try2` (the first reply is cut at `max_tokens`), `call01/try1` and so on; each has one cache entry under its call ID, and the out dir holds the logs, the transcripts and the manifest. The `"llm"` kind itself, its client swapped for one that cannot send, then runs into a new out dir with the same cache: every reply is replayed, the cache is unchanged, and the logs are identical byte for byte.
  - LLM totals: the `"fake-llm"` kind's replies have token counts and a price. Each cell's `llm` in the manifest equals what its transcript adds up to, for a cell that fails after its first call too; the run's `llm` and `GridResult.llm` are the sums over the cells; a replay into another out dir reports every call as cached, with no tokens or cost; the null arm's manifest has no `llm`. The CLI's summary line gives the totals for an LLM arm, both sent and replayed, and is unchanged for the fixed arm and a run with nothing to do.
  - The pre-run check: an `"llm"` arm with an unpriced model, or with no credentials in the environment and none on disk, raises `GridError` naming the arm and the cause before any cell runs, leaving only the lock in a new out dir; through the CLI each exits with 2 and one line. In `tests/test_llm.py`, `ClaudeLLM` refuses to build its own client without credentials, accepts an auth token alone, and does not check a client passed in. A refused run leaves an existing out dir byte for byte. A resumed run with nothing to do builds nothing, so it needs no credentials. A factory that fails for a later cell fails that cell alone. The probe skips its rendezvous when built in the test's process for the check.
  - Each of these was checked by breaking `grid.py` and `cli.py` on purpose, one edit at a time, 54 edits in all. The edits covered:
    - resume: rerunning completed cells, or skipping without checking a log's cell, its config or whether it can be read;
    - what reaches a cell: the wrong seed, world, config or cache dir;
    - writes: a non-atomic log write, or a temporary file left behind;
    - failures: swallowed as success, killing the grid, counted as done, an interrupt recorded as a failure, or the wrong exit status;
    - the manifest and the hash: each manifest field, overwriting earlier runs, a hash without the config or without the proposer kind, skipping the manifest checks;
    - workers: running serially or on one worker whatever `jobs`, BLAS settings not set or not restored;
    - the lock, the pickling check, call prefix, transcript and log paths, world selection, arm validation, and the CLI's seeds, default out dir, `.env`, arm path and recorded command.

    The first version of the tests failed for 53 of them. The one that survived ran every cell on one worker whatever `jobs` was, which the rendezvous test above was added for. At least one test now fails for every edit.

    The LLM totals and the pre-run check were checked the same way, with 14 more edits: totals not summed over cells, replayed calls counted as sent or their tokens counted, a failed cell's totals dropped, totals missing from a cell's entry, the run's entry or `GridResult`, null cells given an empty `llm`, the summary line without the cost or the prompt-cache tokens, the check skipped, run with nothing to do, run after the manifest's new entry is written, or its message without the error. Each failed a test.
- **Measured.**
  - M1, the fixed-library arm on all 171 cells with `mda-impl run --arm fixed --jobs 24`, on a 48-core machine shared with other jobs (load average about 15): 1 min 57 s wall time and 2,589 s of CPU. Cells took 8 to 25 s each, with a median of 15 s. No cell failed. No design fell back to a random condition, and no score was non-finite.
  - Pass counts over the 171 cells: 53 at $B = 15$ (31.0%), 54 at $B = 20$ and 54 at $B = 25$ (31.6%). All 27 canonical-world cells pass at $B = 15$, $B = 20$ and $B = 25$. Seed 0 alone gives 17 at $B = 15$ and 18 at $B = 25$, the counts §5 measured with `run_cell`. Three logs from the grid, recomputed with `run_cell` in a single process with the default BLAS threads, were identical byte for byte.
  - Running the same command again skipped all 171 cells in 1.2 s and left every log unchanged.
  - BLAS: one process starts 95 threads, two OpenBLAS pools of 47 (numpy's and scipy's) and the main thread. They do not oversubscribe the cores: 24 cells in parallel took 15.9 s with the default BLAS threads and 15.6 s with `OPENBLAS_NUM_THREADS=1`, with the same per-cell times, because a cell's matrices are too small for OpenBLAS to use more than one thread. The workers are single-threaded anyway, which saves the idle threads and keeps the results independent of the thread count.
  - `tests/test_grid.py` adds about 16 s to the test suite.
- **Done when** milestone M1 is reached. Done.

### 7. `feat/llm-client` (done)

- **Scope.** As built, in `mda/llm.py`:
  - `LLMClient`, an abstract base class, so that other providers (GPT, a local model) can be added later as subclasses. Since `feat/runner`, a new provider is also a value of `Provider` in `mda.config` and a case in `make_llm` (§6). A subclass sets `provider`, implements `_send(Request) -> Reply` and `model`, adds its generation settings to `settings()`, and may implement `count_tokens`. A subclass missing any of the first three fails when it is constructed. The base class provides the rest for every provider:
    - `complete(system, user, *, schema=None, call_id=None) -> Reply`. A `Reply` has `text`, `stop_reason`, `usage`, `model`, `request_id`, `stop_detail`, `cost` and `cached`. A reply replayed from the cache has `cached=True` and keeps the usage and cost of the call that produced it.
    - `StopReason` maps each provider's stop reasons onto `END_TURN`, `MAX_TOKENS`, `REFUSAL` and `OTHER`. `Reply.ok` is false for all but `END_TURN`. Unusable replies are returned, not raised: handling them (D14) is the caller's job. Failed requests raise `LLMError`.
    - The reply cache (D17), `ReplyCache`: `<cache_dir>/<call_id>/<hash>.json`, where the hash covers the provider settings (model, effort, `max_tokens`) and the request (system, user, schema). Only calls with a `call_id` are cached. A `call_id` is `/`-separated segments of letters, digits, `_`, `-` and `.`; anything else raises `ValueError`, with or without a cache. Entries are written atomically, and unusable replies are cached too, so a rerun replays the same sequence of attempts.
    - JSONL transcripts, with one line per call, cache hits included. A line has `time`, `call_id`, `settings`, `request`, `reply` and `latency_s`; a cache entry has the same `settings`, `request` and `reply`. A failed request leaves no line.
    - Running totals `usage`, `cost`, `n_sent` and `n_cached`. Cache hits cost nothing.
    - A client can be shared between threads: the totals and the transcript stay consistent, and concurrent calls for the same cache entry send only once, the others waiting for that reply. Calls for different entries run in parallel.
    - A client cannot be pickled, so with multiprocessing (`feat/runner`) each worker builds its own. Workers can share a cache directory, and each should write its own transcript. Nothing stops two processes from sending the same call at the same time, so the runner must give each cell, and so each `call_id`, to one worker.
  - `ClaudeLLM`: the Messages API, `claude-haiku-5-5` at `effort="medium"` with adaptive thinking, and `output_config.format` when a schema is given (D15). There is no temperature (spec §9). It joins the text blocks and skips thinking blocks, and `count_tokens` uses the free endpoint.
  - `Pricing` and `Rates`, with Haiku 5.5's two rate cards (\$0.10 / \$0.50 per MTok, or \$0.50 / \$2.50 for prompts over 100K tokens) and cache multipliers of 1.25x for writes and 0.1x for reads.
  - `FakeLLM`: scripted replies (texts, full `Reply` objects or exceptions), or a function of the request. It records the requests that reach it.
  - `HYPOTHESES_SCHEMA` in `mda/hypothesis.py`: the `chem_propose.txt` reply format as a structured-output JSON schema.
- **Constants.** `DEFAULT_MODEL`, `DEFAULT_EFFORT`, `DEFAULT_MAX_TOKENS` (16,000, thinking included; non-streaming requests must stay under the SDK's limit of about 21K) and `DEFAULT_MAX_RETRIES` (5: SDK retries with exponential backoff) were module constants of `mda/llm.py`. Since `feat/agent` they are the `MDAConfig` fields `llm_model`, `llm_effort`, `llm_max_tokens` and `llm_max_retries`, from which `ClaudeLLM` reads its defaults.
- **Tests.** `tests/test_llm.py` runs `ClaudeLLM` against an `httpx2.MockTransport`, so the real SDK builds the requests and parses the replies, and no test calls the API:
  - The base class through a third backend defined in the test file, written as a new provider's would be: it gets the cache, the transcript and the totals, and its own setting enters the cache key.
  - A cache hit makes no network call, including from a new client as in a rerun. A cached reply equals the original in every field but `cached`. The system prompt, user prompt, schema, call ID, model, effort and `max_tokens` are each part of the key. Errors are not cached, and a corrupt entry is a miss.
  - The cache key of a fixed request is pinned to a fixed value, so a change that would orphan existing caches fails a test. The contents of a cache entry and of a transcript line are checked field by field.
  - `max_tokens`, `refusal` (with its category and explanation, either of which the API can leave out) and other stop reasons are surfaced. HTTP errors and connection failures raise `LLMError`, which keeps the API's message and the SDK's exception as its cause.
  - Cost arithmetic, including the long-prompt tier and the client totals, which stay exact when threads share a client.
  - Threads making the same call send it once, a waiting call sends its own if the first one fails, and calls for different cache entries are in flight together.
  - The whole request body, for `complete` and for `count_tokens`: the model, `max_tokens`, the effort, the schema in `output_config.format`, and nothing else, so no sampling parameters. A model other than the default reaches both requests.
  - The fake API's replies are validated against the SDK's own `Message` type, so a hand-written reply cannot drift from the real shape unnoticed.
  - A reply that follows `HYPOTHESES_SCHEMA` is one that `parse_hypotheses` accepts.
- **Measured.** With `tools/llm_check.py`, on the stand-in prompts it rendered before `feat/proposer`, the initialisation prompt is 504 tokens and the largest expansion prompt 3,512 (929 and 3,937 with the schema); see [api-cost-estimation.md](./api-cost-estimation.md). One real initialisation call returned 12 valid hypotheses with 0 rejected, using 2,711 output tokens and costing \$0.0015. Run again, it was replayed from the cache.
- **Done when** a single real call made by hand succeeds and is cached. Done.

### 8. `feat/proposer` (done)

- **Scope.** `mda/propose.py`, as built, implementing `Proposer.propose(kind, pool, X, y, *, weights, budget_left) -> Proposal` (§5):
  - `render_prompt(kind, pool, X, y, *, weights, budget_left, n, tau_fit, phase)` and `SYSTEM_PROMPT`: the user and system prompts of `chem_propose.txt`. The module reads the template when it is imported and splits it into its fixed lines; a file without the expected layout raises, so every fixed word of a prompt is the file's. The init prompt is the world description, the experiments and the request for $N$ laws. The expand prompt adds the refining section and, with `phase`, the budget/phase line. Spec §9 records how the D6 fields are filled: number formats, the order and form of the listed laws, failed fits, and the rule for each form's correlated input.
  - `map_index(weights)`, the MAP candidate as `MDAAgent` chooses it (the largest weight, the first on ties, none when every weight is 0), and `correlated_input(X, y, y_hat)`, the input a residual correlates with most. Each listed form shows its own (App. G: "which input each residual correlates most with"), and the best form's line adds the template's advice, reworded for one input: "consider a factor in that variable".
  - `LLMProposer(llm, *, call_prefix, config=DEFAULTS)`. `propose` asks for $N$ = `n_init` at initialisation and `n_new` at an expansion, and calls `llm.complete(SYSTEM_PROMPT, user, schema=..., call_id=...)` with `HYPOTHESES_SCHEMA` when `structured_output` is on (D15). Then `parse_hypotheses`, dedupe against the pool and within the reply by the pool's key (`normalise_expr`, D13), and the first $N$ in reply order. Invalid laws and duplicates therefore take no place.
  - Retries (D14). A reply is unusable when it is not `ok` (`max_tokens`, a refusal or another stop reason) or raises `ProposalParseError`. The call is then made again, up to `max_attempts` attempts, after which the proposal is empty and, at initialisation, the pool is the seed library. A reply that parses is not retried, even when none of its laws is valid and new. `LLMError`, a request that failed, is raised.
  - Call IDs are `<call_prefix>/call<kk>/try<a>`, such as `hybrid/c0_michaelis_menten/s0/call03/try1`: `kk` is the index of the `propose` call in the cell, 00 at initialisation, and `a` the attempt, from 1. `Proposal.calls` has one `CallRecord(call_id, request_id)` per attempt, in order. A call asking for 0 laws makes no request and still takes its index. One instance serves one cell: a first call that is not `"init"`, or a second `"init"`, raises `RuntimeError`, so a proposer reused across cells cannot write into another cell's cache entries.
  - One config per cell. A proposer that reads hyperparameters holds its `MDAConfig` as `config`, as `LLMProposer` does. `MDAAgent` compares it with its own when it is built (`_check_config` in `mda/agent.py`) and raises `ValueError`, naming the fields that differ, before the proposer is asked anything. The config in the run log is therefore the one the proposer used. A proposer without a `config`, such as `NullProposer`, is not checked.
  - `llm_proposer(config, *, call_prefix, cache_dir=None, transcript=None)`: an `LLMProposer` over the client that `make_llm` builds for the config (§6). A client cannot be pickled, so the `"llm"` kind of `feat/runner` calls it in each worker, with `call_prefix = "<arm>/<world>/s<seed>"`. This branch built it as `claude_proposer`, over a `ClaudeLLM` made in place; `feat/runner` replaced it when the provider became a config field.
  - `tools/llm_check.py` renders its prompts with `render_prompt`: the init prompt on $D_0$ of one world, and an expansion with no budget left, on 25 observations and a pool of 24 fitted forms.
  - No new `MDAConfig` field: the request sizes, the retry limit and the D6 and D15 switches are the existing `n_init`, `n_new`, `max_attempts`, `prompt_phase` and `structured_output`, with `tau_fit` for the phase. The 4 significant digits of the prompt's numbers are part of its format (spec §9), a module constant.
- **Deviation from the paper.** The correlation hint follows App. G's prose, not the template, which the paper describes inconsistently. Against the template as printed: an input for every form and not only the best, one input and never several, and the advice reworded and on the best form's line. See spec D6, §9 and §11, "Correlation hint".
- **Remaining.**
  - The pilot: run the hybrid arm on about 6 worlds × 1 seed, record tokens and cost (the manifest's `llm` totals, §6), and update [api-cost-estimation.md](./api-cost-estimation.md) with the measured numbers before the full run. Its token counts are still those of the stand-in prompts.
- **Tests.** `tests/test_propose.py`, 94 tests in about 7 s; `tests/test_llm_check.py`, 4 tests in about 3 s; one test of `tests/test_agent.py` for the config rule; and two rows of `tests/test_config.py` for the keyword defaults of `render_prompt`:
  - Snapshots of a rendered init prompt and of an expand prompt whose pool has a MAP form that is not the one with the smallest residual, a failed fit, a form written over two lines with a comment, a tie at weight 0, and forms whose inputs tie, two-way and three-way, with negative correlations among them.
  - The fixed lines of every prompt, read from the template file by the test without the module's parser, are the template's, in its order, with only the placeholders filled: for init, for expand, and for expand without the phase line.
  - Every D6 field and switch: the experiments in data order with 4 significant digits; the forms by weight with ties in pool order; the MAP rule, also against a real agent whose two best weights tie; no best form and the `explore` phase when no fit is finite; each form's input taken from its own residual, whichever form is the best; the one-input rule with signs, ties, constant and non-finite residuals, and on the signed residual of the rate rather than of the log rate; no input on a failed fit, even one with finite predictions; the advice on the MAP form's line only, in its reworded form, never on another form's line and never as a separate line, and none without a MAP form or without a correlated input; a MAP form with a failed fit, which the agent cannot give, marked without advice; the phase against `tau_fit` on both sides and at equality; the budget; $N$; and each config switch reaching the request.
  - Parsing, dedupe against the pool (up to formatting, at init and at expansion) and within the reply, a renamed parameter kept as new, and the cap applied after dedupe and after invalid laws are dropped.
  - Retries: each unusable kind is retried under a new call ID with the same request; attempts run out at `max_attempts` (1, 2 and 4) with every attempt recorded; a reply that is empty, all invalid or all duplicates is not retried; `LLMError` is raised; and an initial batch that is unusable, or usable and empty, leaves the agent with the seed library.
  - Call IDs and `CallRecord`s over a sequence of calls with retries, checked against the client's transcript; the one-cell guard; and $N = 0$, at init and at expansion.
  - A `run_cell` of the hybrid arm with `LLMProposer(FakeLLM(...))` on `c93_fractal_competitive`, 2 experiments: the log shows each step's calls and request IDs, one retried attempt included, the laws added with their origin and budget, and prompts built from the agent's data, pool and budget. Rerun against the same cache directory, it sends no request and gives an identical log.
  - `llm_proposer` passes each `llm_*` field, the cache directory and the transcript to the client.
  - The template's layout: 13 edits to the file's text, each of which the loader refuses (two parts merged, a missing header, marker or placeholder, no `N` or two).
  - A prompt at full size, 25 observations and 24 forms of which 21 have weight 0: every observation is listed in data order, the forms at the same weight keep the pool's order, and a form's input is taken from all of the data. The residuals have 4 significant digits, like the experiments.
  - One config per cell: the agent refuses a proposer that holds another config, in `MDAAgent` and in `run_cell`, before any request, and names the fields that differ. An equal config held by another object is accepted.
  - `tools/llm_check.py` without the API: its two prompts have the sizes it reports (3 observations and no pool; 25 observations, 24 forms and no budget left), `count` counts each with and without the schema and sends nothing, and `call` sends one request, replays it from the cache and stops on an unusable reply.
  - These were checked by breaking `propose.py` on purpose, one edit at a time, in two rounds. In the first, 69 edits, at least one test failed for every one, among them: the cap before dedupe, $N$ swapped between the two kinds or off by one, a call ID reused across attempts or differing between runs, a call index that skips calls with $N = 0$, retrying a usable reply, not retrying a reply that is not `ok` or does not parse, one attempt too few or too many, a lost request ID or attempt record, a swallowed `LLMError`, the MAP form taken last on ties, by residual or when every weight is 0, a prompt part present at init or missing at expansion, `prompt_phase`, `structured_output` or `tau_fit` ignored, the phase decided by `<` or by another form's residual, the budget off by one, the hint with one or three inputs, zero correlations, signed ranking, ties to the later input, another form's residual or the log rate, the forms in pool order, written as the LLM wrote them or with a failed fit shown as a residual, 6 significant digits, no dedupe or dedupe on the raw expression, and `claude_proposer` (now `llm_proposer`) dropping any of its settings. Two of these survived the first version of the tests (the hint on the log rate, and an init prompt that lists the pool when given weights), and the tests were tightened. The hint then changed from the best form's one or two inputs to one input on every form's line, and 15 edits to the changed logic followed, each failing at least one test: two inputs shown, the best form's input on every line, a line's input from the first or the previous form's residual, the advice from another form, without a best form, without a correlated input or dropped, zero correlations kept, NaN ranked first, signed ranking, ties to the later input, an input on a failed fit, an input only on the best form's line, and the input on the log rate. The test of a failed fit with finite predictions was written for this round: a failed fit's predictions are usually non-finite, which would hide an input shown on its line. The advice then moved from a line of its own onto the best form's line, and 9 edits to that followed, each failing at least one test: the separate line still emitted, the advice on every form's line, on the first-listed form without a best form, without a correlated input, dropped, or in the template's wording, and the marker `(current best form)` lost, on the last-listed form, or on the first-listed form without a best form.
  - A later review made 115 more edits to `propose.py`. The tests failed for 97. Of the other 18, three change nothing observable: replacing every `N` of the request line, which has one; deciding a failed fit by `fit.ok`, which `Pool.refit` keeps in step with a non-finite `fit_err`; and dropping the finite check in `correlated_input`, since a NaN never ranks first. The other 15 showed what the tests did not look at: the loader's layout checks (4 edits), the digits of the residuals (3), a prompt longer than 5 observations and 13 forms (an unstable sort, which keeps the pool's order on 4 forms and often not on 9 or more; the experiments cut to 20; the forms cut to 12; a form's input taken from the first 5 observations), more weights than forms, the advice given only to a best form holding more than half of the weight, a pool form with a failed fit left out of the dedupe, and a call for 0 laws that does not count in `n_calls`. The tests of the template's layout and of the full-size prompt above, and one case each in the tests of the advice, the dedupe, the weights and $N = 0$, were added for these, and each of the 15 now fails at least one. So do 8 edits to the config check and 15 to `tools/llm_check.py`.
- **Done when** milestone M2 is reached. The branch's part is done: a hybrid cell runs end to end on `FakeLLM` and replays from the cache. The arm config came with `feat/runner` (§6); the pilot remains (above).

### 9. `feat/analysis` (done)

- **Scope.** As built:
  - `mda/analysis.py`, the numbers:
    - `load_arm(out_dir)` reads an arm's out dir, `<out>/<world>/s<seed>.json`, into `ArmLogs`: each cell's nMSLE per budget and, when its logs are `RunLog`s, its passes. It needs only `world`, `seed` and, per step, `budget` and `eval.nmsle`, with non-finite numbers as the strings `"inf"`, `"-inf"` and `"nan"`, and no manifest. This is the contract with `feat/icl`, whose logs are not `RunLog`s: they have another `schema`, no passes and no pool, and may be evaluated at only some budgets. Such an arm has `passed = None`, and asking it for passes raises. A log that holds another cell than its path, has steps out of order or cannot be read raises `ValueError` naming the file, and so does an out dir that mixes `RunLog`s with other logs. An out dir without logs raises `FileNotFoundError`. Transcripts, the manifest and temporary files are not read.
    - `nmsle_values` and `pass_values` lay an arm out as cells × budgets. A cell without a log, or a log without the budget, is NaN in the first and a failure in the second.
    - `cohort(arms, cells, budgets)`: the cells where every arm has a finite nMSLE at every budget shown at which it was evaluated (D23). An infinite or NaN nMSLE, or a missing log, takes the cell out for every arm.
    - `aggregate_nmsle(values, worlds, budgets, how=...)`: `"world"`, the arithmetic mean over the seeds of a world then the geometric mean over worlds (Figs. 2a and 6), or `"cell"`, the geometric mean over cells (Fig. 7). `aggregate_pass`: the mean over the seeds of a world, then over worlds. `pass_difference` (D22) and `paired_ratio` (D19, `method="log-ratio"`; its alternative, the ratio of the aggregated curves, is `method="curve-ratio"`). Each returns an `Estimate`: the value, interval and cell and world counts at each budget. The nMSLE functions refuse a non-finite or non-positive value rather than aggregate it, so a cohort is taken first.
    - The world bootstrap (D21): `world_resamples(n_worlds, n_boot, seed)` gives how often each world is drawn in each replicate, and each statistic is a weighted sum over worlds, so the 5,000 replicates cost one matrix product. Percentile intervals. The draws depend only on the number of worlds and the seed, so arms on one cohort share them and a report is reproducible.
    - `storyboard(log, budgets)`: what Fig. 2b draws of one cell (D24): the weights of the five laws with the largest peak weight and of all others, the expansions with the number of new models retained after pruning, nMSLE and the pool size.
  - `mda/analysis.py`, the figures. `plot_fig2a`, `plot_storyboard`, `plot_fig6` and `plot_fig7` follow the paper's figures: the same curves, axes, log scales, budgets and panel layout, Fig. 2b's second axis included, so that ours and the paper's compare side by side. Each curve has its 95% band. Colours come from the dataviz reference palette, each set checked with its validator (the first palette tried for Fig. 2a failed, blue against violet); line styles and markers differ as well. Matplotlib is imported to draw, as a `Figure` outside pyplot, so drawing touches no global backend.
  - `report(runs_dir, out_dir, ...)` runs it all for the out dirs under a runs dir. It prints, and writes to `summary.txt`, the arms found and their log counts; the pass rates at $B$ = 15, 20 and 25 over all cells, with the canonical and compound counts; Fig. 2a's cohort and curves; the storyboard's expansions and pool sizes; for Fig. 6, the hybrid minus fixed pass rate and the paired hybrid/fixed nMSLE ratio at $B = 15$, over all worlds and over the 48 compound ones; and for Fig. 7, the CMA-ES/random ratio per backend. The paper's values are printed next to ours where spec §8 has them. `summary.json` holds every number with its interval. An arm without logs is named and left out of what needs it; a backend of Fig. 7 with one of its two arms is drawn in one panel. An arm run to fewer budgets than Fig. 6 or 7 shows is drawn at the budgets it has, and a contrast at a budget where one of its two arms was not evaluated is left out, each with a line saying so (D23).
  - `mda-impl report` in `mda/cli.py`, a subparser added next to `run`: `--runs runs --out reports --worlds all --seeds 0,1,2`, the arms of each figure (`--fig2a hybrid,icl-mda,icl-llm`, `--fig6 hybrid,fixed`, `--fig7 LABEL=CMA,RANDOM`, repeated, default `BIC (fitted τ)=hybrid,hybrid-random`, `SMC=smc,smc-random` and `BIC, fixed library=fixed,fixed-random`), the budgets (`--fig2a-budgets 5,10,15,20,25`, `--control-budgets 3-15`, `--storyboard hybrid/c10/0`, `--storyboard-budgets 3-15`, `--budget 15`), the bootstrap (`--n-boot 5000`, `--level 0.95`, `--boot-seed 0`), `--ratio log-ratio|curve-ratio` and `--format png`. An arm is an out-dir name under `--runs` or a path. A log that cannot be read exits with 2. `reports/` is git-ignored.
  - `mda.arrays` gains `CellScores`, `CellPasses`, `Curve` and `Resamples`.
- **Settings.** The report's settings (replicates, interval level, bootstrap seed, budgets, arms) are named defaults in `mda/analysis.py`, citing spec §7, §8 and D19–D24, and function arguments and CLI options; they are not `MDAConfig` fields. They change no run, and a new `MDAConfig` field would change `to_dict()` and so every arm's hash, after which the existing out dirs refuse to resume (§6).
- **Arm names.** `icl-mda` and `icl-llm` are the names of the ICL arm files (`configs/icl/`, §10), whose default out dirs are `runs/icl-mda` and `runs/icl-llm`; `scilab` is the SciLab arm file's (`configs/scilab/`, §12), the second of Fig. 2a's four defaults since `feat/scilab`. `smc` and `smc-random` (`feat/smc`, as planned in §11) are still the defaults' guesses at out-dir names; another name is passed with `--fig2a` or `--fig7`.
- **Dependencies.** `matplotlib`, added with `uv add`. pycma imports `matplotlib.pyplot` when matplotlib is installed (`cma/s.py`), so since this branch every process that imports `mda.design`, a grid worker included, also imports pyplot: about 0.3 s once per process, against 8 to 25 s per cell. The backend resolves to Agg on a headless machine. `import mda` alone still imports nothing.
- **Tests.** `tests/test_analysis.py`, 59 tests in about 18 s, covers the three cases planned for this branch, then the rest:
  - Aggregation on toy logs against hand computation: the seed mean within world then the geometric mean over worlds, the geometric mean over cells, pass rates with unequal seeds, the pass difference, and both paired-ratio estimators, which differ on the toy data.
  - The bootstrap is reproducible for a seed, and changes with it while the estimate does not; it uses 5,000 replicates and seed 0 by default; it draws every world with replacement, each world bringing all its cells; its interval equals the one obtained by drawing worlds, gathering their cells and recomputing the statistic from scratch (300 replicates, unequal seeds per world, a 90% level); one world gives a degenerate interval; and two arms on one cohort share the draws. The intervals of the pass rate, the pass difference and both paired ratios equal the same resampling written out, at replicates, a level and a seed that are not the defaults.
  - Infinite errors: an infinite, NaN, missing or absent-budget nMSLE leaves the cohort for every arm; the aggregates refuse infinite, NaN, zero and negative values; an infinite error and a missing log are failures in the pass rate over all cells.
  - The `feat/icl` contract: a minimal ICL-shaped log (another schema, which `RunLog.from_json` refuses, no passes, `"inf"` and `"nan"` strings, a subset of the budgets) loads, aggregates, constrains the cohort only at its budgets, and enters Fig. 2a through `report` and the CLI, while asking it for passes raises.
  - Loading refuses, naming the file, a truncated log, a log of another cell, without steps, with budgets out of order or without `eval.nmsle`, a `RunLog` of the current schema that does not parse, and an out dir mixing the two kinds; it ignores transcripts, temporary files and the manifest.
  - The storyboard: on a hand-built log, the five laws by peak weight with the tie rule, one law whatever its formatting, all other laws summed, expansions counting only the new models retained (0 included) and not the initialisation, the pool size and nMSLE, a budget range, and laws sharing a name. On a hybrid cell run on a `FakeLLM` that expands at every update, the expansions and their counts against the log's pools, and the figure is drawn.
  - `report` on a runs dir of toy arms: the missing arms named, pass counts, Fig. 2a's cohort with an ICL arm at two budgets, the pass difference over all and compound worlds, a Fig. 7 backend in one panel, and every output file. With no arms, it draws nothing and says so. The CLI passes each option through, writes PDF as well as PNG, rejects malformed options with status 2, and exits with 2 on an unreadable log. `mda.analysis` and `mda.cli` import without matplotlib.
  - Every estimate of a report, recomputed from the logs of a larger runs dir: 8 worlds × 3 seeds, four arms of run logs and an ICL-shaped one, with a missing log, a log outside the grid and three cells that are not finite. Each equals its estimator on the cells, budgets and ratio method it should use, at the report's replicates, level and seed, and every interval draws its worlds with those replicates and that seed. The pass-rate table has the budgets asked for and the canonical and compound counts.
  - Arms with fewer budgets than a figure shows: with the fixed arm stopped at $B = 8$, the report exits with 0, draws that arm at $B$ = 3 to 8 in Figs. 6 and 7 and the others at every budget, and leaves out, with a line, the contrasts at $B = 15$; at $B = 8$ they are there. An arm evaluated at none of a figure's budgets is not drawn, and a figure none of whose arms has them is not written.
  - These were checked by breaking `analysis.py` and the report's part of `cli.py` on purpose, one edit at a time, 58 edits in all: loading (no cell check, budgets out of order, every log parsed as a `RunLog`, mixed out dirs, a curves-only arm given empty passes), the matrices and the cohort (a missing budget counted finite or passed, an ICL arm not refused passes, every budget required of every arm, any finite budget enough, one arm only), the bootstrap (a world never drawn, draws without replacement or too few, the seed ignored, swapped or fixed quantiles, the estimate taken from the replicates), the estimators (geometric over seeds, arithmetic over worlds, the cell mean per world, pooled pass rates, the sign of the difference, D19 as a ratio of means or reversed, the curve ratio geometric within worlds), the storyboard (ranked by total weight, keyed by raw expression or by name, the other laws dropped, the initialisation or every `expand` model counted, the cap for the pool size, the budgets ignored), and the report and CLI (the compound subset, Fig. 2a's cohort or budgets, a budget range end). The first version of the tests failed for 42. The 16 that survived: duplicate budgets accepted; a null nMSLE read as 0; worlds indexed in order of appearance, which made the intervals depend on the order of the cells; the cell mean's replicates divided by the number of worlds; the pass difference pooled over cells; the storyboard's total-weight tiebreak dropped; the pass rate over the cells that have a log; Fig. 6's pass rates on the nMSLE cohort; Fig. 7 aggregated per world; and the ratio method, bootstrap seed, level, contrast budget, storyboard budgets and control budgets not reaching the report from the CLI. Tests were added for each. One of them found a bug: a storyboard cell with an infinite nMSLE wrote `Infinity` into `summary.json`, which is not strict JSON, and the report raised; non-finite numbers are now the strings of a run log. Leaving them as they were is a 59th edit. Each of the 17 now fails at least one test.
  - A later review made 41 more edits, where the tests looked thin, and 22 survived. They were: the report's replicates, level and seed dropped from any estimate but Fig. 6's ratio, or inside `aggregate_pass` and `pass_difference`; Fig. 7's ratio on the figure's cohort, with the default estimator or at the default budget; the canonical and compound counts swapped; `pass_budgets`, `--worlds`, `--seeds`, `--fig6` and the arm of `--storyboard` ignored; an arm given by a relative path looked up under the runs dir; and the log count taken over every log, not those of the grid. The review also found a bug: an arm with fewer budgets than Fig. 6 or 7 shows stopped the report with status 2 and no summary, because the cohort asks an arm only for the budgets it has (D23) while the curves and contrasts asked it for all of them. The fix draws each arm at the budgets it has. Tests were added with it: the two items above, the intervals of the pass rate, the pass difference and the paired ratios, and a CLI test in which each of those options changes the summary. All 41 edits now fail at least one test. So do 12 edits that undo the fix part by part, and 8 of the kinds that had survived, made where the review had not tried them.
- **Measured.**
  - The M1 logs were made again on this branch, with `mda-impl run --arm fixed --jobs 24` and `--arm fixed-random --jobs 24`: 171 cells each, none failed, in 1 min 25 s and 1 min 22 s of wall time. `mda-impl report` on them takes about 4 s, most of it in drawing.
  - The fixed arm passes 53 of 171 cells at $B = 15$ (31.0%, 95% CI 19.3 to 43.3), 54 at $B = 20$ and 54 at $B = 25$, and all 27 canonical cells at each: §6's counts. `fixed-random` passes 55, 55 and 58.
  - In Fig. 6's aggregation, the fixed arm's nMSLE is 0.486 at $B = 3$, 0.086 at $B = 5$ and 0.0219 (0.0087 to 0.053) at $B = 15$, and its pass rate 0.310 at $B = 15$. The paper's Fig. 6 grey curve, read off the figure, is about 0.49, 0.05 and 0.023, with a pass rate of about 0.31.
  - At $B = 15$, the fixed/fixed-random nMSLE ratio (D19) is 1.04 (0.84 to 1.28): CMA-ES does not beat random design with the fixed library, on its 171 cells. This pair is not in the paper; its Fig. 7 contrast is the hybrid arm's, 0.314.
  - Two runs of the report give the same numbers to the last digit. The figures were drawn from these logs, and the storyboard from a hybrid cell of `c10_mm_competitive_arrhenius` on a `FakeLLM` that proposes the true law at $B = 9$, and looked at.


### 10. `feat/icl` (done)

- **Scope.** As built:
  - `mda/icl.py`, the two baselines (spec §8, D16). The LLM forecasts the rates at a cell's 60 query conditions (`query_set`, D11, shared with every arm) from the observations alone, and is scored by nMSLE on them.
    - `run_icl_cell(world, seed, design, llm, *, call_prefix, config, icl, history=None, source=None) -> ICLLog`. With `design="mda"`, ICL (+MDA design), the forecast at budget $B$ sees the first $B$ observations of `history`, a cell's MDA history. With `design="llm"`, ICL (+LLM design), it starts from $D_0$; the LLM chooses each further condition (`choose_condition`), which is observed as `run_cell` observes it, until the largest budget, with a forecast (`forecast`) at each budget on the way.
    - The prompts (D16). `render_forecast_prompt` is the paper's generic ICL forecaster (App. G.2, `prompts/icl_forecast.txt`, verbatim) with the world description of `chem_propose.txt` less its last sentence, which asks for a law; the observations as in the proposer's prompt (data order, 4 significant digits); and the queries numbered from 0. `render_design_prompt` is ours (`prompts/icl_design.txt`), modelled on the paper's GlucoseBench and NeuronBench design prompts: the world description, the request, the observations and the input bounds. Both templates are read when the module is imported and their layout checked, as `chem_propose.txt` is, so every fixed word sent is the file's. `prompts/README.md` records which words are the paper's and which ours.
    - Structured outputs (D15) with one schema per kind of reply, `FORECAST_SCHEMA` and `DESIGN_SCHEMA`, when `structured_output` is on. The API takes no numeric or length constraints, so `parse_forecast` checks the count and that each prediction is a finite number, and `parse_design` that each input is a finite number inside its bounds (inclusive), with no input missing or unknown. Both take the first JSON object in the reply that has the expected key, as `parse_hypotheses` does.
    - Retries and fallbacks (D16). A reply is unusable when it is not `ok` or does not parse. The request is then made again with the error appended after a blank line, in the words of the paper's glucose ICL prompts (`Previous output failed schema validation: <error>.`, `Invalid previous selection: <error>`), up to `ICLConfig.attempts` = 2 attempts. A design still unusable is `random_design` seeded by (cell seed, step, 3); a forecast still unusable is a failure, with no predictions and an infinite nMSLE. `LLMError` is raised.
    - Call IDs are `<arm>/<world>/s<seed>/forecast<BB>/try<a>` and `.../design<kk>/try<a>` (D17): by budget and by step, so they do not depend on which budgets are forecast, and a cheap run's replies are replayed by a fuller one.
    - `ICLLog`, schema `"icl/1"`, which `RunLog.from_json` refuses: `world`, `seed`, `design`, `config`, `icl`, `source` (the replayed log's dir, its arm's hash and its SHA-256), the observations `x` and `y` ($D_0$ first; the forecast at $B$ saw the first $B$), the `queries`, `designs` (each condition the LLM chose, its observation, `how`: `llm`, `retry` or `random`, and its calls) and `steps`, one per budget in increasing order: `budget`, `predictions` (or none), `how` (`llm`, `retry` or `failed`), the calls, each an `ICLCall(call_id, request_id, error)` with the reason a reply was rejected, and `eval.nmsle`. Non-finite numbers are written as `mda.run` writes them. This is the contract with `feat/analysis`: `world`, `seed`, and `steps` of `budget` and `eval.nmsle`.
    - `ICLArm(name, design, config, icl, description)`, read by `ICLArm.load` from `configs/icl/<name>.json`, `{"description", "design": "mda" | "llm", "config": {...}, "icl": {...}}`, with the `MDAConfig` and `ICLConfig` fields that differ from the defaults. `configs/icl/icl-mda.json` and `icl-llm.json` change none. Its identity, hashed into the manifest's `arm_hash`, is the design, both configs and, for ICL (+MDA design), the source arm's hash.
    - `run_icl_grid(arm, worlds, seeds, *, out_dir, source, cache_dir, jobs, batch, poll_interval, command, progress, client)`. For ICL (+MDA design), `Source.read(source)` reads the MDA out dir's manifest, and every requested cell must have a readable log there with enough observations, or the run stops with `GridError` before anything is written. The source dir goes into the run's manifest entry, and each log records the SHA-256 of the log it replayed: a cell whose source log has changed since is refused on resume, as a log of another config is. `client(config, cache_dir, transcript)` builds each cell's LLM client in its worker, `make_llm`'s by default.
  - **How the ICL arms run on the grid.** `mda/grid.py` gains `GridJob` and `run_job`, and `run_grid` is now `run_job` over the job of an MDA arm; the ICL arms are other jobs. A job holds the arm's name, hash, manifest header and config; `build(ctx)` and `run(ctx, built)`, which run in the cell's worker and must pickle; `check(text, world, seed)`, which says whether a cell's log is done under this arm; and how to name a mismatch. So the ICL arms keep everything `run_grid` gives the MDA arms: cells in parallel, each owning its call IDs; atomic log writes; resume; the manifest with each cell's LLM totals; the pre-run check (the first cell's client and source log are built in this process before any cell, so a missing API key or an unpriced model stops the run with status 2); the out-dir lock; refusal of an out dir of another arm. Nothing of `run_grid`'s behaviour changed: its tests pass unchanged, and the four arm files' `Arm.digest` values equal `main`'s (pinned in a test). The ICL manifest records `baseline: "icl"`, `design`, `provider`, `model`, `config`, `icl` and `source` (the source arm's hash and proposer kind).
  - **Where the ICL settings live.** `ICLConfig` in `mda/config.py`, beside `MDAConfig`: `budgets` (None, every $B$ from $|D_0|$ to $|D_0| + K$; the paper's figure shows 5, 10, …, 25) and `attempts` (2). An ICL arm also holds an `MDAConfig`, for what it shares with MDA: the passive data, `n_active`, `n_query`, the `llm_*` settings and `structured_output`; the MDA fields it does not use are ignored. A new `MDAConfig` field would have changed every MDA arm's hash, so existing out dirs would refuse to resume.
  - **The Message Batches path.** `mda.llm.run_batch(llm, calls, *, state_dir, poll_interval, max_requests, progress, sleep)` sends `BatchCall(call_id, request)`s through the provider's batch interface and stores each reply in the reply cache under the call ID and key (`LLMClient.cache_key`) that `complete` would use, with its cost at `BATCH_DISCOUNT` (half price). Calls already cached are not sent. A request the batch does not answer (errored, canceled, expired) is left out, so the run sends it at the full price; an unusable reply is cached, as `complete` caches it. Each batch is written to `state_dir/<batch id>.json` as soon as it is submitted, with each request's call ID and key, so a run killed while waiting is collected, not paid twice, by the next. `ClaudeLLM` implements the interface with `messages.batches.create`, `retrieve` and `results` (anthropic 2.6.0), whose requests carry the same parameters as a single call (`_params`), and `FakeLLM` answers a batch from its script. `run_icl_grid(batch=True)`, ICL (+MDA design) only, runs it over the first attempt of every forecast of the cells to run (`forecast_calls`, built from `forecast_request`, the request `forecast` sends), in `<out>/batches/`, before the cells start; the cells then replay the replies. The batch's totals go into the run's manifest entry as `batch` and into `GridResult.batch`. ICL (+LLM design) cannot batch: each prompt depends on the replies before it.
  - `mda-impl icl --arm <name or path> [--source runs/hybrid] [--budgets 5,10,...] [--batch] [--poll 60]`, with `--worlds`, `--seeds`, `--out`, `--cache-dir` and `--jobs` as for `run`. `--budgets` replaces the arm's `budgets`, which makes it another arm, so it takes its own `--out`. The exit status is that of `run`, and 1 when the batch step fails (rerun to resume). The summary line adds the batch's totals.
- **Deviations and choices to confirm.**
  - Forecasts get the same single format-only retry as designs (2 attempts), not D14's 3: the paper's glucose ICL forecaster has one schema-only retry, and D16 names one for designs.
  - A retry appends the error, as the paper's design prompts for its other benchmarks do, where `LLMProposer` resends the same request.
  - The world description drops its last sentence, which asks for a law.
  - An out-of-bounds condition is retried, then replaced by a random one, rather than clipped.
  - The ICL settings are in `ICLConfig`, not `MDAConfig` (above).
- **Tests.** `tests/test_icl.py`, 123 tests in about 15 s; two batch tests in `tests/test_llm.py`; two in `tests/test_config.py`. The whole suite, with `feat/analysis` merged into this branch, is 987 tests:
  - Snapshots of a forecast and a design prompt; every fixed line of each template sent, in order; the forecast template equal to the paper's text; the world description; 11 edits to the templates' layout, each refused.
  - Parsing forecasts (code fences, prose, ints; wrong count, non-numbers, booleans, NaN, infinities, null, an integer too large for a float) and designs (bounds inclusive on both sides, out of bounds, missing, unknown and non-numeric inputs). An out-of-bounds value is named in the error as the reply gave it, not at the prompt's 4 digits, where 368.04 would read as its bound.
  - Retries on `FakeLLM`: each unusable kind (`max_tokens`, refusal, other, parse errors) retried once under a new call ID with the error appended once, attempts running out at 1, 2 and 3, `LLMError` raised, the random fallback seeded by (seed, step, 3), the schema off without `structured_output`.
  - Cells: ICL (+MDA design) sends each prefix of the history with the cell's query set and scores each forecast's nMSLE; a failed forecast is `"inf"` in strict JSON and the log round-trips and is refused by `RunLog.from_json`; budgets choose the forecasts and keep their call IDs; ICL (+LLM design) observes each chosen condition, interleaves designs and forecasts, designs only up to the largest budget, and records a fallback; a cell rerun on the same cache sends nothing and gives an identical log.
  - The grid: both arms on two worker processes, each log equal to `run_icl_cell`'s and its transcript's call IDs as expected, then replayed into a new out dir by a client that cannot send, byte for byte with the cache unchanged; the manifest's fields and each cell's totals; resume; refusals (other budgets, another design, an MDA out dir, a changed source log, missing or short source logs, a source log that is cut short, is another cell's or has a step without an observation, a source that is not an MDA out dir, no credentials) leaving the out dir as it was.
  - The batch path: the cells replay a batch and write the same logs as without it, at half the cost; nothing is resubmitted once cached; requests match the synchronous ones; chunking; unanswered requests left to the synchronous path; polling; a batch left by a killed run is collected and not resubmitted; a request the results leave out counts as unanswered; no batch step, and no client, when no cell is left to run. In `tests/test_llm.py`, `ClaudeLLM` against a mocked transport: the batch's request body, polling, JSONL results in any order, errored and expired results, and the stored replies replayed by a synchronous client; a failed submission raises `LLMError`.
  - The CLI, both arms, its defaults, `--budgets`, `--batch`, and its errors.
  - The report (§9): `mda.analysis.load_arm` reads the out dirs of both arms as `run_icl_grid` writes them, one of them with the batch's state dir and a forecast that failed (`"inf"`), as nMSLE curves without passes, and `cohort` compares them with the arm replayed.
  - The four MDA arm files' digests, pinned to `main`'s; the ICL arm's digest, which covers the design, both configs and the source arm's hash, not the source's path, name or description; a log in the out dir of another cell, design, config or ICL setting, or unreadable, refused before any cell runs.
  - These were checked by breaking `icl.py`, `llm.py`, `grid.py` and `cli.py` on purpose, one edit at a time, 62 edits, run on a copy of the code: the retry (not appended, appended twice, same call ID, a reply that is not `ok` accepted, one attempt too few), `how` never `retry`, the fallback's seed, a failed forecast scored NaN, the prefix off by one, the query set's seed, each parsing rule, the world description, the query numbering, each schema switch, designs past the largest budget, the forecast at $|D_0|$ skipped, the call IDs, each resume check, the digest's parts, the source checks, the batch's requests, discount, skipping of cached and in-flight calls, state file, polling, chunking, request parameters and request IDs, the grid's `before_cells`, `batch` record, run info, header, pickling checks and log check, and the CLI's defaults, budgets, exit status, summary and arm directory. The first version of the tests failed for 55. The 7 that survived were the history not cut to the largest budget, the log checks of the cell, the design and the ICL settings (the manifest's hash already refuses the last), the source arm's hash in the digest, a batch reply replacing one cached meanwhile, and the batch cache entry's `settings`. A further survivor was hidden: the pickling check of `run` was reported caught only because `test_grid.py`'s manifest test fails in a copy outside git. A test was added for each of these 8, and each edit now fails one. A review of the finished branch then made 8 more edits, of which 5 survived: a source log of another cell, a source step without an observation, an unreadable source log, the batch step run with no cell left, and a batch result left out. Each has a test now, and so has each of that review's three fixes: a prediction that is an integer too large for a float, which crashed the cell instead of being retried; the out-of-bounds value rounded in the retry line; and the manifest mismatch naming settings that do not differ.
- **Remaining.**
  - Token counts of the real prompts (`count_tokens`) and a pilot: a few cells of each arm, with the batch, to measure tokens, cost and how often replies are unusable, and update [api-cost-estimation.md](./api-cost-estimation.md). Not done: no API calls were made on this branch.
  - ICL (+MDA design) needs the hybrid arm's logs, which do not exist yet.

### 11. `feat/smc`

- **Scope.** `mda/smc.py`:
  - Adaptive-tempering SMC per Alg. 6, with 100 particles per structure, random-walk Metropolis that rejects out-of-bounds proposals, and the D18 settings.
  - $p(m) \propto e^{-2C_m}$.
  - $\bar\mu_m(a)$ averaged over particles in $V(a)$.
  - A `--arm smc` config.
- **Tests.**
  - On a one-parameter toy model, $\log Z$ matches numerical quadrature.
  - The ESS stays at or above $\eta N$ after each rung.
  - Particles never leave the bounds.

### 12. `feat/scilab` (done)

Fig. 2a has a fourth curve, "SciLab: common validation", and restricts every method to the cells where that baseline can be evaluated at every budget (spec §7). The paper ran "the complete SciLab pipeline" with a few changes (App. B.3), so this branch runs upstream's code, not a rewrite of it.

- **Scope.** As built:
  - **Vendored code.** `src/mda/_vendor/autoscilab/` gains the modules upstream's ChemBench pipeline uses, from the commit the oracle already comes from: `loop/discovery.py`, `equation_learner/learner.py`, `al/selector.py` and `al/gp_model.py`, `data/store.py`, and `llm/agent.py`, `memory.py`, `prompts.py` and `client.py`, about 8,200 lines. `diff -ru` against upstream shows the relative imports and three seams, each marked `mda-impl:` and listed in the directory's README: `together` and `get_oracle` are imported where they are used, so neither the `together` package nor upstream's other oracles are needed, and `DiscoveryLoop.__init__` accepts an LLM client. Upstream's own client (OpenAI or Together) is never built. Everything else we change is in `mda/scilab.py`.
  - **`mda/scilab.py`**, ours:
    - `run_budget(world, seed, budget, llm, *, call_prefix, config, scilab, trace)`: one run of upstream's `DiscoveryLoop`, to exactly `budget` observations of its own. `discovery_config` holds its settings (D25): those of upstream's ChemBench budget runner (batches of 5, each after one LLM proposal; no domain tags; the universal grammar; no ensemble, no consultant, no early stop; an 800-iteration final PySR fit), the benchmark setting of every arm (medium difficulty, 1% noise, `v0`), and the paper's changes: its goal, which names no mechanism, and no symbolic fit before the final one.
    - `ScilabOracle`, the benchmark's oracle as the loop sees it. Its `evaluate_law` scores nothing: upstream's loop asks for the ground-truth RMSLE of its final candidates and submits the one closest to the truth, which the paper disables. With `show_world` off, its `domain` is `chembench`, so the `DOMAIN:` line of every prompt does not name the mechanism (D28).
    - `CommonValidationLearner`, the paper's selector rebuilt from its description, as a subclass of upstream's `EquationLearner` (D26). One split per run (`validation_rows`: upstream's draw, with $\max(2, \lfloor 0.2B \rfloor)$ validation rows); each of the LLM's skeletons, the power-law prefit and the PySR fit on the training rows, with upstream's own fitting code and PySR settings; then every candidate scored on the validation rows as an executable law (`predict_law`, which runs a law as the benchmark's `evaluate_law` does). The median of the training rates is always a candidate. `ScilabLoop`, a subclass of `DiscoveryLoop`, hands the whole pool to upstream's arbitration, fits memory-derived candidates on the same split, and writes no result files. `selector="original"` leaves upstream's learner in place.
    - `ScilabClient`, upstream's client interface (`complete`, `complete_json`) over `mda.llm.LLMClient`, so the baseline has the other arms' model, reply cache, transcripts and cost accounting. The prompts are upstream's, word for word, the schema appended to the system prompt included; the proposal is also requested as structured output (`PROPOSAL_SCHEMA`, D15). A reply that is incomplete or not valid for upstream's reply model is asked for again under a new call ID, up to `attempts` = 3 (D27). Call IDs are `<arm>/<world>/s<seed>/b<BB>/call<kk>/try<a>` (D17).
    - `run_scilab_cell(world, seed, llm, *, call_prefix, config, scilab, trace) -> ScilabLog`: the run of each budget, then `evaluate_law`, which scores the run's law as `mda.run` scores an MDA predictor: RMSLE and pass on the test grid, nMSLE on the cell's query set (D11), against the noiseless truth. A run without a law, or whose law gives no real, finite rate somewhere on a set, scores infinite there and does not pass.
    - Replicates (D29). The seed is part of every call ID, and seeds NumPy's global generator for the run, from which upstream's selector draws; the generator is restored afterwards. Upstream draws a run's first batch from a generator of its own with a fixed seed, so the first five conditions of a world are the same in every replicate.
    - A failed run. A proposal with no usable reply after its attempts raises in upstream's loop. Here it ends the run of that budget, which is recorded as `failed` with the error, no law and infinite scores; the cell's other budgets run. `LLMError`, a request that failed, is raised, and fails the cell as for every arm.
    - `ScilabLog`, schema `"scilab/1"`, which `RunLog.from_json` refuses: `world`, `seed`, `config`, `scilab`, the `queries`, and `steps`, one `BudgetRecord` per budget: `budget`, `status` (`ok`, `no-law` or `failed`), `error`, the run's observations `x` and `y`, its `iterations` (hypothesis, alternatives, the input a warm sweep varied, phase, acquisition), the `candidates` of the final selection (source, form, law, validation $R^2$ and RMSLE, the $R^2$ its fitter reported, `chosen`), the `law` submitted and its `form`, the `llm_calls`, `seconds`, and `eval` with `rmsle`, `nmsle` and `passed`. This is the contract of §9 with `eval.passed` added. Unlike the other arms' logs, it is not reproducible to the byte: it records wall time, and PySR is not deterministic.
    - `ScilabArm(name, config, scilab, description)`, read from `configs/scilab/<name>.json`, `{"description", "config": {...}, "scilab": {...}}`; its hash covers both configs. `run_scilab_grid(arm, worlds, seeds, *, out_dir, cache_dir, jobs, command, progress, client)` is a `GridJob` (§10), so the arm has what the others have: cells in parallel, each owning its call IDs; atomic log writes; resume; the manifest, with `baseline: "scilab"` and each cell's LLM totals; the pre-run check of the client; the out-dir lock; refusal of an out dir of another arm. Next to each log, `s<seed>.trace.txt` holds what upstream's loop printed.
  - **Settings.** `ScilabConfig` in `mda/config.py`, beside `ICLConfig`: `budgets` (5, 10, 15, 20, 25), `batch_size` (5), `pysr_iterations` (800), `selector` (`"common-validation"`), `attempts` (3) and `show_world` (false). An arm also holds an `MDAConfig`, of which the baseline uses `n_query`, the `llm_*` fields and `structured_output`.
  - **CLI.** `mda-impl scilab --arm <name or path> [--budgets 5,10,...]`, with `--worlds`, `--seeds`, `--out`, `--cache-dir` and `--jobs` as for `run`. It imports `mda.scilab` when called, so the other commands do not load scikit-learn, pandas and sympy.
  - **Analysis.** `scilab` is the second of Fig. 2a's default arms, drawn as "SciLab: common validation". `load_arm` reads the passes of a log whose every step has `eval.passed`, so the report gives the baseline's pass rates next to the paper's 15.8%; such an arm is of kind "scored laws", and has no storyboard. The cohort is D23's as before, and the report says whether the SciLab arm is among the arms that define it. Under Fig. 2a the report adds the paired hybrid/SciLab nMSLE ratio at $B = 20$ and 25 (D19), next to the paper's 0.00624 and 0.00351. The fourth line is yellow, the palette's fourth hue: no four hues of the palette pass its validator on all pairs, so the four pass on adjacent pairs in the legend's order, and differ in line style and marker.
- **Deviations and choices to confirm.** Spec D25 to D29. In short:
  - The paper's selector code is not published, so `CommonValidationLearner` is our reading of a commented-out paragraph (D26). The reading that every fitted skeleton is a candidate rests on the paper's count of scored laws.
  - The prompts hide the world's ID, which upstream shows and the paper does not mention (D28).
  - The baseline is scored by `mda.metrics`, as every arm is. A law that predicts a rate at or below $-1$ anywhere on a set is therefore not evaluable there, where upstream's scorer takes absolute values (README, "MDA vs ChemBench"). PySR writes such laws at small budgets, so our cohort may be smaller than the paper's 115 cells for this reason alone.
  - The bootstrap confidence of upstream's fit is skipped under the common-validation selector: nothing reads it after the final fit, and it costs three more PySR fits.
  - `selector="original"` is upstream's learner at this commit, not the paper's "original selector" runs: at $B = 5$ it yields no law, where the paper reports 9 passes.
- **Dependencies.** `pysr`, `scikit-learn`, `pandas`, `sympy`, `rich` and `pydantic`, added with `uv add`. `pysr` needs Julia and downloads it when first imported: about 3 minutes and 1.5 GB (README). No test and no other command imports it.
- **Tests.** `tests/test_scilab.py`, 74 tests in about 40 s, most of it the SciPy fits of the skeletons at $B = 5$; four tests in `tests/test_analysis.py` and two in `tests/test_config.py`. The whole suite, with `main` merged into this branch, is 1,067 tests. The LLM is a `FakeLLM` and PySR a fake regressor, put in `sys.modules` in the tests' process and in the grid's workers, which records how it was built and what it was fitted on:
  - Settings: the defaults against the spec, validation, the round trip; `discovery_config` field by field, with each `ScilabConfig` and `MDAConfig` value reaching it.
  - The oracle: the benchmark's observations, no ground truth (the benchmark's own scorer would answer the same call), the world hidden unless shown.
  - Laws: `predict_law` on a law that raises, divides by zero or turns complex at one condition, and on text that is not a law; `evaluate_law` against `mda.metrics` on the test grid and the query set.
  - The split: 2, 2, 3, 4 and 5 validation rows, the rows upstream's generator draws.
  - The selector, on 10 hand-built observations of a saturating law: upstream's learner returns the power law that fits its eight training rows exactly, the defect the paper describes; ours scores every candidate on the same two rows, as the law executed, and returns the saturating skeleton. Also: PySR's settings, the variable filter, the fit of $\log_{10} y$ when the rates span three decades, skeletons from 5 observations, and the constant when nothing else can be scored.
  - The client: upstream's system prompt and schema text, the structured-output schema with the fields of upstream's reply model, each unusable kind retried under a new call ID, the attempts running out at 1, 2 and 4, replies read as upstream reads them (a code fence, bounds as objects), the free-text call.
  - A cell at budgets 5, 10 and 15: exactly $B$ observations, the benchmark's own, in batches of five; the warm sweeps and phases of the paper's account; one proposal per batch and at most one arbitration, with their call IDs; prompts that are upstream's, with the paper's goal and without the world's ID; the law chosen on the validation rows and scored like an MDA step; no choice by ground truth in the trace.
  - Reproducibility, the seed's effect from the second batch on, and the global generator left as it was; a failed proposal failing its budget alone; a recovered one; `LLMError` raised; the log's round trip and strict JSON; upstream's selector, with no law at $B = 5$.
  - The arm file and its errors, the hash, the grid on two worker processes (logs, traces, transcripts, cache entries, the manifest and its totals), resume, a replay into another out dir by a client that cannot send, and the refusal of another arm's out dir.
  - The CLI: its defaults, `--budgets`, `--out`, `--jobs`, its errors, and no credentials.
  - The report on the grid's out dir and on toy logs: the passes, the kind, the cohort with a cell that is not finite and one that stopped early, the curve, the pass rates over all cells, the contrast at both budgets with the report's bootstrap and ratio method, and no storyboard from a SciLab log.
  - One test runs the real PySR, when `MDA_TEST_PYSR` is set.
  - These were checked by breaking `scilab.py` and the baseline's part of `analysis.py` and `cli.py` on purpose, one edit at a time, 91 edits, each run on a copy of the code: the split (its size, its floor of two rows, its seed), each fit on every row or on the validation rows, no rescoring, the worst candidate, the constant dropped, as a mean or from every row, the skeleton gate at 10 rows, PySR's settings and filter, the oracle scoring laws, showing or always hiding the world, without noise, easy or with the per-world grammar, each field of `discovery_config`, the client's attempts, call IDs, schema switch, parsing and counter, the run's seeding and its restore, a failed proposal raised, call IDs without the budget, each setting not reaching the run, the pool cut to the best, the evaluation on the wrong set, complex values kept, a failing condition scored 0, the cell's query set and seed, the arm's hash, the job's log checks, the trace and the transcript, the log's schema check, the report's passes, kinds, schema mixing, storyboard guard, contrast (budgets, direction, cohort, ratio method, bootstrap), cohort line and defaults, and the CLI's budgets, out dir and arm directory. The first version of the tests failed for 81. The 9 that survived: the current hypothesis not fitted as a skeleton; the constant taken from every row (the two medians coincided on the test's data); `attempts` and `structured_output` not reaching a run; upstream's loop saving its own results under the current directory; a cell's query set drawn for seed 0 or without `n_query`; the cell's seed not passed to its runs; and the contrast's bootstrap settings (with two worlds the interval is the same at 90% and 95%). One edit had not applied. A test was added for each, and all 91 now fail one.
- **Measured.** No API call was made on this branch.
  - Prompt sizes, from the vendored loop on a stub client: the system prompt with its schema is 6,375 characters, and the user prompt 4,900 before any data and 8,400 with 20 observations.
  - One 800-iteration PySR fit takes about a minute of wall time and two of CPU on the development machine, for 3, 8 or 20 training rows. Julia took 3 minutes to install.
  - One cell of `c10_mm_competitive_arrhenius` with the real PySR and a scripted LLM that names the world's law among three hypotheses: 355 s for the five runs (64 to 79 s each), 15 proposals and 2 arbitrations. The law's skeleton is chosen and passes from $B = 10$ on. At $B = 5$ no candidate has a positive validation $R^2$, the PySR law is submitted, and it predicts a rate below $-1$ on the test grid: an infinite score, the first deviation above.
  - Three cells on three worker processes, each with its own Julia, ran without interference.
- **Remaining.**
  - A pilot with the API: a few cells, to measure tokens, cost, how often replies are unusable and how many laws cannot be evaluated, and to update [api-cost-estimation.md](./api-cost-estimation.md). It is also the first test of `PROPOSAL_SCHEMA` against the API's structured-output rules.
  - The 171 cells, then the report with the hybrid and ICL arms.

### 13. `exp/chembench`

- **Scope.** This branch holds no library code. It records:
  - the frozen configs for every arm;
  - the commands used;
  - summary CSVs and figures;
  - `docs/results-chembench.md`, which compares our numbers side by side with the paper's (spec §8) and explains the deviations: the LLM model, the cohort, and every D-default that matters.
- **Raw data.** Raw run logs stay out of git.

## Milestones

| Milestone | Reached when | Check against the paper |
| --- | --- | --- |
| M1: MDA without an LLM (reached) | The fixed-library arm runs on all 171 cells with no API cost | Every canonical-world cell passes at $B = 15$ (Fig. 6). Reached: 27 of 27, and 53 of the 171 cells (§6) |
| M2: Hybrid MDA | The pilot's cost is measured, then all 171 cells run | Pass rate near 74.9% at $B = 20$ and 78.4% at $B = 25$. The pool trajectory looks like Fig. 2b: expansions are rare and the cap drops to 6 once the fit is adequate |
| M3: Baselines and controls | The random-design, fixed-scale-BIC, SMC, ICL and LLM-AutoSciLab arms run | Hybrid minus fixed pass rate at $B = 15$ is about +33 points. The CMA-ES/random nMSE ratio is below 1 under both backends. ICL and LLM-AutoSciLab are worse than MDA; the baseline passes about 16% of the cells at $B = 20$ and 25 |
| M4: Write-up | `docs/results-chembench.md` is merged | Every number in spec §8 is reproduced, or the difference is explained |

The paper's numbers come from GPT-5.6-Luna, and ours from Claude Haiku 5.5, so matching the trends and orders of magnitude is the realistic target. Matching to the last digit is not.

## Conventions

- **Branches.** `feat/<name>` for library code, `dev/<name>` for tooling and docs, `exp/<name>` for experiment runs and results. Each branch is cut from `main` after its dependencies merge, and becomes one PR into `main` with CI green (pre-commit, ty, pytest).
- **Commits.** Messages start with `add:`, `update:`, `fix:` or `rm:`, as in the existing history.
- **Hyperparameters.** Every hyperparameter lives in `MDAConfig` (the ICL baselines' own, in `ICLConfig`, §10; the SciLab baseline's, in `ScilabConfig`, §12), never inline, with a comment citing the paper location or a D-number from the spec. Functions take the values as arguments, and read their keyword defaults from `mda.config.DEFAULTS`. A new field also goes into `tests/test_config.py`, which checks every default against the spec. When a default changes, update the spec in the same PR.
- **Tests.** Tests never call the Claude API, and need no Julia; use `FakeLLM` or a fake `Proposer`, and the fake PySR regressor of `tests/test_scilab.py`. Array-typed functions use the jaxtyping aliases in `mda.arrays`, so pytest checks shapes at run time.
- **Dependencies.** Add them with `uv add`, in the branch that first needs them: `scipy` (`feat/fit`, added), `cma` (`feat/design`, added), `matplotlib` (`feat/analysis`, added); `pysr`, `scikit-learn`, `pandas`, `sympy`, `rich` and `pydantic` (`feat/scilab`, added).
- **Vendored code.** `src/mda/_vendor` stays identical to upstream but for the changes its README lists: relative imports and, since `feat/scilab`, three seams. What we change in the baseline's behaviour lives in `mda/scilab.py`, as subclasses.

## Cost and compute

- **API.** The hybrid arm makes at most 23 proposer calls per cell (1 at initialisation and up to 22 expansions, D4), over 171 cells. The estimate in [api-cost-estimation.md](./api-cost-estimation.md) stands until the M2 pilot replaces it with measured usage. Only the fixed-library arm makes no calls. ICL (+MDA design) makes 23 forecast calls per cell and ICL (+LLM design) 23 forecasts and 22 designs, plus one retry for each unusable reply (§10); the first sends its first attempts through the Message Batches API at half price. LLM-AutoSciLab makes 15 proposal calls and up to 5 arbitration calls per cell, over its five runs (§12). The random-design, fixed-scale-BIC and SMC controls make their own expansion calls; the paper's fixed-scale arms reuse the paired arm's initialisation reply (Fig. 7 caption) instead of making a new call.
- **CPU.** Each update refits at most 24 models with 9 starts each (8 random starts and a warm start) on at most 25 points, and runs 48 CMA-ES evaluations of $V(a)$. A seed law fits in about 40 ms, so refitting a full pool takes about a second, and longer when the laws have more parameters. A whole fixed-library cell, 9 seeds and 22 updates, was measured at about 11 s on one core, so that arm's 171 cells take about half an hour of CPU. This is cheap, so parallelise across cells, not within them. SMC costs about 100 particles × rungs × moves per model per update, which is why the paper limits it to a 12-world cohort (D12). LLM-AutoSciLab is the costly arm: each of its 855 runs ends with an 800-iteration PySR fit, about a minute of wall time and two of CPU, so about 30 CPU-hours for the grid (§12, [api-cost-estimation.md](./api-cost-estimation.md)).

## Future to-dos

These are not scheduled in the branch plan, and no milestone needs them.

### Looser duplicate matching

- **Now.** `normalise_expr` gives two expressions the same dedupe key when they differ only in whitespace, comments, redundant parentheses or the spelling of a number (D13). Parentheses that change the grouping (`a*(b*c)` against `a*b*c`) and a different operand order (`Km + C_A` against `C_A + Km`) make a new expression, so the weight of one law can split between such copies (spec §11, "Near-duplicates").
- **Change.** Build the key with a recursive pass over the AST, in place of `ast.unparse`:
  - Flatten nested `+` chains into one sum and nested `*` chains into one product. This removes the grouping differences.
  - Sort the operands of each sum and product by their own keys. This removes the ordering differences.
  - Leave `**` and function calls as they are, and canonicalise only their arguments.
- **Options.** How far to take `-` and `/` decides the size of the change:
  - Without them, `a - b + c` and `c + a - b` stay distinct, as do `a*b/c` and `a/c*b`.
  - With them, a subtraction becomes a sum of signed terms, and a division a product of numerator and denominator factors.
  - Pulling the sign out of products also merges `-a*b`, `-(a*b)` and `a*(-b)`.
- **Cost.** An estimate, not prototyped: about 30 lines without `-` and `/`, and 40 to 60 with them, plus tests. Only `normalise_expr` changes. `Pool` treats the key as an opaque string, and each candidate still evaluates its own expression, so floating-point differences between the merged forms do not matter.
- **Not covered.** Both of these cost considerably more:
  - Algebraic rewrites, such as `Km*(1 + C_I/Ki)` against `Km + Km*C_I/Ki`, or `C_A*C_A` against `C_A**2`. They need sympy, or a numerical comparison of the two functions at random points.
  - Renamed parameters. Once operands are sorted, the canonical order depends on the names, so renaming needs its own handling.
- **Spec.** The paper matches exact expressions (D13), so adopting this is a deviation from it. Update D13 in the same PR.
