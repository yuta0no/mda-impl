# MDA on ChemBench: implementation spec

This file collects what the MDA paper specifies for the ChemBench experiment, and the defaults we choose where it says nothing. [blueprint.md](./blueprint.md) says which branch implements each part.

Source: [arXiv:2608.09696](https://arxiv.org/abs/2608.09696) **v5**, read from the TeX source. References such as "Alg. 8" or "App. B.2" point to that version. Section, figure and algorithm numbers were recomputed from that source after dropping its commented-out blocks, so they should match the PDF.

## 1. Protocol

Sources: Alg. 1 (agent–environment interface), §4.1, App. B.1 and B.2.

| Item | Value | Source |
| --- | --- | --- |
| Worlds | 57 (`mda.bench.list_worlds()`): 9 canonical, 48 compound | §4.1 |
| Difficulty, noise | medium, 1% multiplicative | App. B.1 |
| Law version | `v0`. The paper does not say which; `mda.bench` pins it (see README) | — |
| Replicates | 3 seeds per world, so 171 (world, seed) cells. The seed changes fitting, design search and the held-out query set, not the noise draw | App. B.1 |
| Passive data $D_0$ | 3 points: $C_A \in \{0.03, 0.3, 3\}$ with $(C_I, C_B, C_P, \mathrm{Enz}, T, \mathrm{pH}) = (0, 1, 0, 1, 310, 7)$ | App. B.2 |
| Active experiments | $K = 22$, batch size 1 | §4.1 |
| Budget $B$ | total number of observations, $B = 3 + k$, so $B \in \{3, \dots, 25\}$ | Fig. 2 |
| Evaluation | after every update, giving a learning curve | App. A.1 |

One cell runs:

```text
agent = MDA.init(llm, context, D0)
evaluate(agent.get_predictor())          # B = 3
for k in 1..22:
    x = agent.design()
    y = world.observe(x)
    agent.update_state(x, y)
    evaluate(agent.get_predictor())      # B = 3 + k
```

## 2. Hypotheses and the seed library

A hypothesis is an algebraic rate law $r_0 = f(C_A, C_I, C_B, C_P, \mathrm{Enz}, T, \mathrm{pH}; \theta)$ whose parameters have names and bounds. This is the JSON format of the proposer prompt, and `mda.hypothesis` already parses and compiles it. The parameter prior is uniform over the declared bounds (App. A.4).

The seed library is "nine canonical executable laws" (App. B.2). We take these to be the forms of the nine canonical benchmark worlds, which `mda.bench.canonical_worlds()` returns (the benchmark excludes `c4_ph_activity`). Parameter names are those of the vendored oracle, so fitted values compare with a world's constants by name:

| Seed | `expr` |
| --- | --- |
| Michaelis–Menten | `kcat*Enz*C_A/(Km + C_A)` |
| Competitive inhibition | `kcat*Enz*C_A/(Km*(1 + C_I/Ki) + C_A)` |
| Product inhibition | `kcat*Enz*C_A/(Km*(1 + C_P/Kp) + C_A)` |
| Arrhenius | `kcat_ref*exp(-Ea/8.314*(1/T - 1/310))*Enz*C_A/(Km + C_A)` |
| Ping-pong bisubstrate | `kcat*Enz*C_A*C_B/(KmA*C_B + KmB*C_A + C_A*C_B)` |
| Uncompetitive inhibition | `kcat*Enz*C_A/(Km + C_A*(1 + C_I/Ki))` |
| Substrate inhibition | `kcat*Enz*C_A/(Km + C_A + C_A**2/Ki)` |
| Hill | `kcat*Enz*C_A**n/(K_half**n + C_A**n)` |
| Noncompetitive inhibition | `kcat*Enz*C_A/((1 + C_I/Ki)*(Km + C_A))` |

The paper gives no parameter bounds for the seeds; see [D7](#10-where-the-paper-is-silent).

## 3. Fitting and model weights

The primary arm uses point estimates and BIC weights. Sources: App. A.6.3 (BIC approximation, Alg. 8), App. A.8 (Alg. 9), App. B.2.

- **Point estimate.** $\hat\theta_m = \arg\min_\theta \mathrm{RSS}_m(\theta)$ over the declared bounds, by bounded multistart nonlinear least squares. Every model is refitted on all data at every update.
- **Whitened residuals.** $\mathrm{RSS}_m(\theta) = \sum_n \big((y_n - \hat y_n(\theta)) / \sigma_n\big)^2$ with $\sigma_n = \max(\rho |y_n|, \sigma_{\mathrm{floor}})$, $\rho = 0.03$, $\sigma_{\mathrm{floor}} = 0.01$.
- **Profiled-scale BIC** (the headline configuration): $\mathrm{BIC}_m = N \log(\mathrm{RSS}_m / N) + C_m \log N$, where $C_m$ is the number of free parameters ([D20](#10-where-the-paper-is-silent)).
- **Fixed-scale BIC** ($\tau = 1$, a control): $\mathrm{BIC}_m = \mathrm{RSS}_m + C_m \log N$.
- **Weights.** $p(m \mid D) = \mathrm{softmax}_m(-\mathrm{BIC}_m / 2 + \log p(m))$ with $p(m) \propto e^{-\lambda C_m}$ and $\lambda = 0$ for the BIC arm (Table 2).
- **Pruning.** Keep the $N_m$ models with the largest weights and renormalise. A model whose RSS is not finite has weight 0 and is pruned first.
- **Prediction.** Take the current-data MAP structure $\hat m = \arg\max_m p(m \mid D)$ and predict $f_{\hat m}(x; \hat\theta_{\hat m})$ (§4.1; `get-model` and `get-predictor` in Alg. 2). There is no model averaging.

## 4. Pool management

- **Initialisation (Alg. 11).** The pool starts as the 9 seeds plus one LLM call requesting $N_{\mathrm{init}} = 12$ laws, using the prompt without its refining section. Proposals that fail validation are dropped: they do not compile or their bounds are invalid. Exact-expression duplicates are removed, so the initial pool has at most 21 models. If the pool ends up empty, retry within a limit or report failure.
- **Expansion (Alg. 12).** One LLM call requests $N_{\mathrm{new}} = 6$ "residual-directed" proposals. Its prompt adds the refining section: the forms already in the pool, each with its median relative residual and the input that residual correlates with most, and for the best form the advice to consider a factor in that input ([D6](#10-where-the-paper-is-silent), [§9](#9-llm)). It also adds the remaining budget and phase. The new candidates are fitted, and the next model-posterior call rescores and prunes the whole pool. After initialisation, this is the only LLM call.
- **Adaptive cap (Alg. 10; App. B.2, "Adaptive pool size and pruning").** The cap is chosen at the end of each update, and not at initialisation. After each update, the cap drops to $N_{\min} = 6$ when two conditions hold: the largest weight exceeds $\tau_c = 0.9$, and the MAP model's median relative fit residual is at most $\tau_{\mathrm{fit}} = 0.05$. The 6 models with the largest weights are kept and the pool is refitted. Otherwise the cap is $N_{\max} = 24$. Raising the cap again does not restore discarded models.

## 5. Update step

Sources: Alg. 2 (`update-state`) and Alg. 13 (`predictive-check`).

```text
update_state(x, y):
    e = predictive_check(x, y)                # which fit it uses: see D5
    D = D ∪ {(x, y)}
    refit every model, recompute weights, prune to N_max
    for i in 1..R_m:
        if e <= tau_e or n_e >= N_e_max: break
        pool += llm.expand(pool, D, context, N_new=6)
        refit, reweight, prune to N_max
        n_e += 1
        e = in-sample check of the refitted MAP model
    adapt_and_prune()
```

A round counts towards $n_e$ whatever the proposer returns, and a round that adds nothing leaves the fits as they are. Within an update the pool is pruned to $N_{\max}$: `adapt_and_prune` then chooses the cap of this update (§4), so the cap of one update does not bind the next.

The per-datum relative error is $r_j = |F(y_j) - \hat F(x_j)| / \max(|F(y_j)|, c)$. Then $e^*$ is the median of $r_j$ over the new datum and, with back-testing (on by default), over the stored data. Expansion happens when $e^* > \tau_e$.

In Alg. 13, the new datum is scored prequentially by the fit made before it arrived. The paper notes that the executed ChemBench agent did something else (App. A.8). It gated its first expansion on residuals cached from the preceding fit, then refitted on all data and rechecked if it expanded again. So a surprising observation can trigger expansion one update later.

## 6. Experiment design

Sources: App. B.2 (the objective $V(a)$) and App. A.9 (Alg. 14).

$$V(a) = \sum_m p(m \mid D) \Big(\bar\mu_m(a) - \sum_{m'} p(m' \mid D)\, \bar\mu_{m'}(a)\Big)^2$$

In the BIC arm, $\bar\mu_m(a) = f_m(a; \hat\theta_m)$. $V(a)$ is the model-disagreement surrogate for expected information gain, without the noise whitening.

- **Optimiser.** CMA-ES with 48 objective evaluations per round on the normalised 7-d box. The paper says the "concentration and enzyme axes are mapped logarithmically and temperature and pH linearly". `mda.bench.to_unit` and `from_unit` follow the benchmark instead: $C_A$, $C_B$ and $\mathrm{Enz}$ are logarithmic, and $C_I$ and $C_P$ are linear because their lower bound is 0. Batch size is 1, and the pool is refitted before the next design.
- **Random-design control.** Draw uniformly in the unit box, the same distribution as `World.heldout`.
- **Non-finite predictions.** The paper does not say how $V(a)$ treats them. Models with weight 0 are left out of $V(a)$, so a pruned or unfittable model cannot affect it. $V(a)$ is undefined where a model with positive weight predicts a non-finite value, or where the predictions are so large that $V(a)$ overflows. CMA-ES ranks such a point below every other and never returns it. If $V(a)$ is undefined at all 48 points, the design step raises `DesignError`, and the agent falls back to a random design and records it in the run log.

## 7. Evaluation and reporting

Sources: App. B.1, App. B.4, Fig. 2 caption.

- **RMSLE and pass.** `mda.metrics.rmsle` is computed on the benchmark's fixed test grid, `World.heldout(42, 1000)`, the set `evaluate_law` uses. A cell passes when RMSLE < 0.05. A law that cannot be evaluated over the test range counts as a failure.
- **nMSLE.** `mda.metrics.nmsle` is computed on a held-out query set per (world, seed). The visible text only says that the seed changes the query conditions. A commented-out paragraph of the source gives its size as 60.
- **Aggregation.** For the main curve (Fig. 2a), average over seeds within a world arithmetically, then take the geometric mean over worlds. 95% intervals come from 5,000 world-bootstrap replicates ([D21](#10-where-the-paper-is-silent)). Pass rates use all 171 cells, with failures counted: a cell without a log, or whose log lacks the budget, is a failure too. The paper reports paired ratios between methods with world-bootstrap intervals, but does not give the estimator; see D19. Pass-rate differences are paired the same way (D22). The controls figure (Fig. 7) aggregates differently: geometric means over worlds and replicates, that is over cells, still bootstrapping worlds.
- **Cohort.** The paper's nMSLE curve uses 115 cells in 54 worlds: those where the corrected LLM-AutoSciLab is evaluable at every budget. We report nMSLE on the cells where every compared method is finite, and say so ([D23](#10-where-the-paper-is-silent)). With the SciLab arm among them (blueprint §12) this is the paper's rule, made a little stricter: a cell where another arm is not finite leaves too. It will not be the paper's 115 cells, since our baseline runs on another LLM and PySR is not deterministic. Without the SciLab arm it is not the paper's cohort at all, and the report says which of the two it drew. An infinite or NaN nMSLE, which `mda.metrics` gives a predictor that cannot be evaluated, therefore removes the cell from the nMSLE cohort of every method compared, and is a failure in the pass rate.
- **Fig. 2b.** One cell's posterior: stacked normalised BIC weights of the five laws "attaining the most posterior mass" and of all others, the expansions marked with the number of new models retained after pruning, and below, nMSLE and the live-pool size after each update. [D24](#10-where-the-paper-is-silent) settles which laws and what counts.
- **Implementation.** `mda.analysis` and `mda-impl report` (blueprint §9).

## 8. Arms and the paper's numbers

| Arm | What differs from the primary arm | Paper result |
| --- | --- | --- |
| MDA hybrid (primary) | — | Pass rate 74.9% at $B = 20$ and 78.4% at $B = 25$, over all 171 cells |
| Fixed library | 9 seeds only, no LLM calls, no expansion | At $B = 15$, hybrid minus fixed pass rate is +33.3 points (95% CI +22.8 to +43.9), and +39.6 points on the 48 out-of-library worlds. The hybrid/fixed nMSE ratio is 0.059. Both arms pass every cell of the 9 canonical worlds |
| Random design | Designs drawn uniformly | At 15 observations, the CMA-ES/random nMSE ratio is 0.314 under BIC and 0.132 under SMC |
| Fixed-scale BIC | $\tau = 1$ | Better than profiled-scale BIC at small budgets, similar at 15 observations |
| SMC control | Tempered SMC evidence with 100 particles per structure; $p(m) \propto e^{-2C_m}$; $\bar\mu_m$ averaged over particles | BIC+CMA vs SMC+CMA nMSE ratio is 0.334 |
| ICL (+MDA design) | The LLM predicts the query outcomes from a prefix of MDA's history (the hybrid arm's), with no model | Worse than MDA, and slightly worse than ICL (+LLM design) |
| ICL (+LLM design) | Starts from $D_0$; the LLM picks all 22 experiments, then predicts | Worse than MDA |
| LLM-AutoSciLab | Another agent: an LLM proposes hypotheses and search regions, a selector picks the conditions, PySR and SciPy fit the laws. The whole pipeline is rerun at each $B \in \{5, 10, 15, 20, 25\}$, each run collecting $B$ observations of its own, with the common-validation selector (D25–D29) | 15.8% pass at $B = 20$ and 25, over all 171 cells. MDA/SciLab paired nMSLE ratio 0.00624 (95% CI 0.00263 to 0.0158) at $B = 20$ and 0.00351 (0.00152 to 0.00830) at $B = 25$ |

The controls in Fig. 7 (random design, fixed-scale BIC, SMC) use 12 predeclared worlds × 3 seeds, with 3 + 12 observations. The paper does not name the 12 worlds.

Table 1 reports MDA's RMSLE at $B = 15$ on three worlds: 0.002 (Michaelis–Menten), 0.033 (MM + competitive inhibition + Arrhenius) and 0.115 (fractal kinetics, a fail).

## 9. LLM

- **Paper.** GPT-5.6-Luna at medium reasoning effort. Temperature and the number of samples are not stated.
- **Ours.** Claude Haiku 5.5 (`claude-haiku-5-5`) at medium effort, as decided in [api-cost-estimation.md](./api-cost-estimation.md). Haiku 5.5 rejects non-default sampling parameters, so we set no temperature, and the effort is set explicitly. Adaptive thinking is on (Haiku 5.5's default), and `max_tokens` is 16,000, which includes the thinking tokens. Replies use structured outputs (D15). The provider is a config field of its own, `llm_provider`, never inferred from the model's name; `"anthropic"` is the only one so far. `mda.llm.make_llm` builds the client of a config's provider, with its model and settings, and is the one place where a provider becomes a client.
- **Prompt.** [`src/mda/prompts/chem_propose.txt`](../src/mda/prompts/chem_propose.txt) is App. G.1, verbatim. The paper has no ChemBench prompt for the ICL baselines: their forecast prompt is its generic ICL forecaster (App. G.2, verbatim in `icl_forecast.txt`) and their design prompt (`icl_design.txt`) is ours ([D16](#10-where-the-paper-is-silent); [`prompts/README.md`](../src/mda/prompts/README.md) says which words are whose).
- **Baseline prompts.** LLM-AutoSciLab's prompts are upstream's, sent as its code builds them (`mda._vendor.autoscilab.llm.prompts`), with one change the paper names: the goal is "Discover the governing rate law for this enzyme-catalyzed biochemical reaction." (App. G.1, "SciLab agent"), where upstream's runner names the mechanism. The system prompt is the one the paper prints there: the vendored text equals the paper's but for the paper's ASCII spelling of a few symbols. The user prompt holds the goal, the inputs with upstream's "universal" grammar of mechanism families, the data table and upstream's hints. [D27](#10-where-the-paper-is-silent) and [D28](#10-where-the-paper-is-silent) settle the reply format and whether the world is named.
- **Rendering** (`mda.propose.render_prompt`, D6). The template shows the prompt's parts with placeholders and leaves their format open. We settle it as follows, with no tunable value:
  - **Fixed wording.** Every line of the template except three kinds is sent as it is: the `USER (...)` line that describes the parts, the lines in square brackets that say when a part is present, and the indented lines in angle brackets that stand for content. The inline placeholders `N`, `<B>` and `<explore|refine>` are filled. Parts are separated by a blank line. Our own wording is limited to the content lines below, which reuse the template's phrases, with one rewording: "that variable" for "those variable(s)" (Forms).
  - **Parts.** The world description, the experiments, then, at an expansion only, the refining section and the budget/phase line, then the request for $N$ laws with the expression language. The init prompt therefore lists no pool: at initialisation the pool is the unfitted seed library, and the reply is deduplicated against it. With `prompt_phase` off, the budget/phase line is left out.
  - **Experiments.** One line per observation, in the order of the data ($D_0$ first): `  C_A=.., C_I=.., C_B=.., C_P=.., Enz=.., T=.., pH=.. -> r0=..`, as in the template. Every number in the prompt has 4 significant digits (Python's `.4g`, so `310`, `0.03105`, `1.235e+04`). The observations carry 1% noise, so a fifth digit would be noise, and rounding to four moves a value by at most 0.05%.
  - **Forms.** Every candidate of the pool, one per line, as `  <form> -- median relative residual <x>; its residual correlates most with <input>`, where `<x>` is the in-sample median relative residual of D5 and `<input>` is the form's own correlated input (below). The MAP model's line adds the template's advice for the current best form and ends in `(current best form)`: `  <form> -- median relative residual <x>; its residual correlates most with <input> -- consider a factor in that variable (current best form)`. "Consider a factor in that variable" is our rewording of the template's "consider a factor in those variable(s)", because there is one input. The form is the candidate's dedupe key (`normalise_expr`, D13): one line whatever the LLM's formatting, and exactly what counts as re-proposing it. Names, bounds and weights are not shown. The forms are in order of decreasing weight, ties in pool order, so the MAP model comes first. A form whose residual correlates with no input shows only its residual, and on the MAP model's line no advice either. A form whose fit failed (its RSS is not finite) shows `-- fit failed (no finite prediction on the data)` in place of a residual, and no input or advice. The MAP model's fit cannot fail, since a model whose fit failed has weight 0.
  - **MAP model.** The agent's: the largest weight, the candidate added first on ties, and none when every weight is 0 because no candidate has a finite fit.
  - **Correlated input.** For each form with a finite fit, the one input with the largest absolute Spearman correlation between that form's signed residual $y - \hat y$ and the input (`residual_input_spearman`), leaving out correlations of 0 or NaN, which come from a constant input, a constant residual or a non-finite one. Ties go to the input earlier in the order of the template. None when no input correlates.
  - **Deviation from the template.** The template's placeholder asks, for the current best form only, "which input(s) its residual correlates most with -- consider a factor in those variable(s)". App. G's prose has the proposer see "which input each residual correlates most with". We follow the prose, so against the template as printed we differ in three ways: an input is shown for every form, not only the best; one input, never several; and the advice is reworded and sits on the best form's line. [§11](#11-inconsistencies-and-pitfalls-in-the-paper), "Correlation hint", records the inconsistency.
  - **Budget and phase.** The budget is the number of experiments still to run, $K - k$ after the $k$-th observation, so 0 at the last update. The phase is `refine` when the MAP model's median relative residual is at most $\tau_{\mathrm{fit}}$, and `explore` otherwise, including when there is no MAP model.
  - **$N$.** $N_{\mathrm{init}}$ at initialisation and $N_{\mathrm{new}}$ at an expansion. A call asking for 0 laws sends no request.
- **Replies** (`mda.propose.LLMProposer`, D13, D14). The valid hypotheses of a reply are deduplicated against the pool and within the reply by their key, then the first $N$ kept in reply order, so invalid laws and duplicates take no place. A reply is unusable, and retried, only when it is not complete (`max_tokens`, a refusal or another stop reason) or has no hypotheses list. A reply that parses is the call's answer even when none of its laws is valid and new.

## 10. Where the paper is silent

Each default below is ours. In code, put it in `MDAConfig` with a comment naming its ID; the ICL baselines' own settings (D16) are in `ICLConfig`, and the LLM-AutoSciLab baseline's (D25–D29) in `ScilabConfig`, both beside it in `mda.config`.

| ID | Open question | Our default | Alternative to keep behind a flag |
| --- | --- | --- | --- |
| D1 | Which residual is fitted? App. A.6.3 whitens raw residuals, but App. B.2 says both arms "fit residuals in log-rate space" | The whitened raw residual $(y - \hat y)/\sigma_n$. With $\rho = 0.03$, it approximates a scaled log-space residual once $\lvert y\rvert \gg 0.3$ | `log1p` residuals |
| D2 | Profiled BIC is $-\infty$ when $\mathrm{RSS} = 0$, which happens at $B = 3$ whenever $C_m \ge 3$ | Floor $\mathrm{RSS}/N$ at $10^{-12}$, so the exact fits tie and $C_m \log N$ decides between them | — |
| D3 | Expansion threshold $\tau_e$ | 0.05, the scale used by $\tau_{\mathrm{fit}}$ and the pass threshold | — |
| D4 | $R_m$ and $N_e^{\max}$ | $R_m = 1$ and $N_e^{\max} = \infty$: at most 22 expansions per cell, the 23 calls per cell that [api-cost-estimation.md](./api-cost-estimation.md) assumes | — |
| D5 | Which predictive-check variant, which target $F$, and which floor $c$? | The variant the executed ChemBench agent used: cached residuals from the preceding fit, that is the MAP model's in-sample median relative residual, which the new datum does not enter. Relative error on the raw rate ($F(y) = y$) with $c = 0.01$. Back-testing (Alg. 13) applies to the prequential variant only | The prequential variant of Alg. 13 |
| D6 | Prompt fields the template leaves open | Residual list: each pool form with its in-sample median relative residual and the one input with the largest absolute Spearman correlation between that form's signed residual and the input in unit coordinates, leaving out correlations of 0; the MAP model first, its line adding the template's advice, reworded for one input as "consider a factor in that variable", and ending in `(current best form)`. This deviates from the template, which names one or more inputs for the current best form only, in three ways: an input for every form, never more than one, and the advice reworded on the best form's line. It follows App. G's prose, "which input each residual correlates most with" ([§11](#11-inconsistencies-and-pitfalls-in-the-paper)). Budget: $K - k$. Phase: `refine` if the MAP model's median relative residual is at most $\tau_{\mathrm{fit}}$, otherwise `explore`. The details, such as number formats and failed fits, are in [§9](#9-llm) | Omit the phase line, which the template marks as optional |
| D7 | Seed-law parameter bounds | Set from physical scales and the input box, not from the worlds' constants: `kcat` and `kcat_ref` $[10^{-3}, 10^{3}]$; `Km`, `Ki`, `Kp`, `KmA`, `KmB`, `K_half` $[10^{-3}, 10^{3}]$ mM; `n` $[0.1, 8]$; `Ea` $[10^{3}, 2 \times 10^{5}]$ J/mol. A test then checks, without tuning, that the nine canonical worlds' constants fall inside | — |
| D8 | Multistart settings | `scipy.optimize.least_squares` (`method="trf"`) with bounds. Parameters whose bounds span more than two decades are optimised in log space. 8 starts drawn from the bounds, plus a warm start from the previous step's $\hat\theta$. The RNG is seeded by (cell seed, step, stream), with one stream for the fits of a step and one for its design | — |
| D9 | In which space is $V(a)$ computed? | Raw rate, as written in App. B.2 | $\log(1 + y)$, which weights low-rate regions more |
| D10 | CMA-ES settings | pycma with mean at the box centre, $\sigma_0 = 0.3$, default population size (9 in 7-d) and bounds $[0, 1]^7$, stopped after exactly 48 evaluations: 5 generations of 9 and 3 points of a sixth, ignoring pycma's own termination criteria. Return the best point evaluated, not the final mean | — |
| D11 | Query-set seeding | 60 conditions from `World.heldout`, seeded from (world, seed) with `zlib.crc32` of `"<world>:<seed>"` (not the salted `hash`). All arms share them, and the seed is independent of the fitting and design RNG | — |
| D12 | The 12 control worlds are not named | Run the controls on all 57 worlds if compute allows. Otherwise, fix a list of 12 in a config file before running | — |
| D13 | What counts as a duplicate | Exact expression after normalising formatting only: strip comments and whitespace, then `ast.unparse(ast.parse(expr))`. Renaming a parameter makes a new expression, as in the paper | — |
| D14 | Unusable LLM replies (`ProposalParseError`, or a `stop_reason` other than a normal end: `max_tokens`, `refusal` or any other) | Up to 3 attempts per call, all logged. After that, continue without new candidates; at initialisation, the 9 seeds | — |
| D15 | Output format | Structured outputs (`output_config.format`) with the hypotheses JSON schema, leaving the prompt text unchanged. `parse_hypotheses` still validates every expression | The plain prompt, as in the paper |
| D16 | ICL prompts, retries and fallbacks | **Forecast** (both baselines): the paper's generic ICL forecaster template (App. G.2, verbatim in `prompts/icl_forecast.txt`), its problem description being the world description of `chem_propose.txt` without the last sentence, which asks for a law. The observations are listed as in the proposer prompt (§9: data order, 4 significant digits), then the 60 query conditions of the cell (D11), numbered from 0, and the reply is `{"predictions": [60 numbers]}`. **Design** (ICL (+LLM design)): our prompt, `prompts/icl_design.txt`, modelled on the paper's GlucoseBench and NeuronBench design prompts: the world description, a request for one new experiment that most improves prediction across future conditions (the queries are not shown), the observations and the input bounds; the reply is one number per input, `{"C_A": .., ..., "pH": ..}`. Both use structured outputs (D15), with the count and the bounds checked in code, since the API takes no numeric constraints. **Retries.** A reply is unusable when it is not complete (`max_tokens`, a refusal, another stop reason) or not in the format asked for: no JSON object with the expected key, the wrong number of predictions, a value that is not a finite number, an input missing or unknown, or a condition outside the bounds (inclusive). Each request gets one format-only retry, 2 attempts in all (`ICLConfig.attempts`), for designs as the paper says and for forecasts too: the paper's ICL forecast prompts for GlucoseBench have the same one schema-only retry, and D14's 3 attempts are for the proposer. The retry is the same request with the error appended after a blank line, in the paper's words from its glucose prompts: `Previous output failed schema validation: <error>.` for a forecast, `Invalid previous selection: <error>` for a design. **Fallbacks.** A design still unusable becomes a random condition, `random_design` seeded by (cell seed, step, 3), recorded as `random`. A forecast still unusable is a failure: no predictions and an infinite nMSLE, recorded as `failed`. A usable forecast is scored as it is, so a prediction at or below -1 also scores infinite (`mda.metrics.nmsle`). **Budgets.** A forecast at every $B$ from 3 to 25 by default (`ICLConfig.budgets`); ICL (+LLM design) designs only up to the largest budget | Clip an out-of-bounds condition instead of retrying it |
| D17 | Reproducibility of LLM calls | Cache each reply keyed by (arm, world, seed, call index, attempt, hash of the prompt and the model settings), so a rerun replays the reply instead of querying again. The attempt is in the key so that a D14 retry is a new query, not a replay of the unusable reply | — |
| D18 | SMC settings not given: target ESS fraction $\eta$, moves per rung $R_p$, rung cap $J_p$ | $\eta = 0.5$, $R_p = 5$, $J_p = 100$. Proposals outside the bounds are rejected. The proposal scale is half the per-coordinate particle standard deviation, floored at $10^{-3}$ before scaling (Alg. 6 caption) | — |
| D19 | Estimator for paired ratios between two methods | Average the paired log-ratios of the seeds within each world, take the mean over worlds, exponentiate, and bootstrap worlds | Ratio of the two methods' aggregated curves |
| D20 | Does a parameter whose bounds coincide count towards $C_m$? | No. $C_m$ counts the free parameters, those with `low < high`. The fit holds a parameter with `low == high` fixed, so it adds no flexibility to penalise | — |
| D21 | Which world-bootstrap interval? | Percentile interval of 5,000 replicates. A replicate draws as many worlds as there are, with replacement, and each world drawn brings all of its cells in the set aggregated. The draws depend only on the number of worlds and a seed (0 by default), so every arm aggregated on one cohort shares them, and a report is reproducible. These settings change no run, so they are report options (`mda.analysis`, `mda-impl report`), not `MDAConfig` fields | — |
| D22 | Estimator for the difference of two pass rates (Fig. 6 caption: "+33.3 points") | Per world, the mean pass of A's seeds minus that of B's; the mean over worlds, in percentage points; bootstrap worlds (D21). Over all cells of the grid, a missing log counting as a failure. With 3 seeds in every world this is the difference of the two pass rates over all cells | — |
| D23 | Cohort, curves and contrasts when a method is evaluated at only some budgets, or a log is missing | A cell is in when every method compared has a finite nMSLE at every budget shown at which that method was evaluated in some cell; a missing log, or a log without such a budget, is not finite. So an ICL arm evaluated at B = 5, 10, …, 25 constrains only those budgets. A paired ratio at one budget uses the cells finite in both methods at that budget. Fig. 7 uses one cohort for all of its arms and budgets. A method's curve, of nMSLE or of the pass rate, is drawn at the budgets shown at which the method was evaluated in some cell, in Figs. 6 and 7 as in Fig. 2a, so an arm run with fewer experiments than a figure shows has a shorter curve. A contrast at a budget at which one of its two methods was evaluated in no cell is not computed, the pass-rate difference included: a pass rate of 0 there would be a run that stopped earlier, not a failure | — |
| D24 | Fig. 2b: which laws are "the five attaining the most posterior mass", and what is counted | A law is its dedupe key (D13), named after its first appearance. The five with the largest peak weight over the budgets shown, ties broken by total weight and then by first appearance (the paper's legend order matches peak weight, not total weight). An expansion is an update whose proposer added candidates before pruning (`n_added > 0`); the initialisation is not marked. Its label counts the candidates of origin `expand` added at that budget that are still in the pool after the update, which may be 0. The pool size is the number of candidates after the update | — |
| D25 | Which LLM-AutoSciLab pipeline? App. B.3 runs "the complete SciLab pipeline" and gives no configuration | Upstream's code at the commit of our oracle, vendored, under the settings of its own ChemBench budget runner (`scripts/run_chembench_llm_autoscilab_budget.py`): batches of 5 experiments, each after one LLM proposal; no domain tags; the "universal" grammar; no ensemble and no consultant; no early stop; an 800-iteration final PySR fit. On the paper's benchmark setting (medium difficulty, 1% noise, law version `v0`; upstream's runner uses easy and no noise) and with the paper's changes: its generic goal (§9), no symbolic fit before the final one, and no ground-truth evaluation during a run. A run collects exactly $B$ observations of its own: $D_0$ is not used. Batches of 5 reproduce the paper's account of the warm sweeps, which override the LLM's regions for the only batch at $B = 5$, both at $B = 10$, the first two at $B = 15$ and the first three at $B = 20$ | — |
| D26 | The common-validation selector. The paper's code is not published; its description is a commented-out paragraph of App. B.3 | Rebuilt from that description, as a subclass of upstream's learner (`mda.scilab.CommonValidationLearner`). One split per run, drawn as upstream draws its own (a generator seeded with 42), with $\max(2, \lfloor 0.2B \rfloor)$ validation observations. The power-law prefit, the PySR fit and the LLM's skeletons are fitted on the other rows. Every candidate is then scored as an executable law on the validation rows, by upstream's $R^2$ on the raw rate, and the highest is the best; upstream's last step is unchanged, an LLM call that picks among the candidates with $R^2 \ge 0.7$ when there are two or more. Skeletons are fitted from $B = 5$ (upstream: from 10), and every one that fits is a candidate (upstream keeps the best; the paper's 4,009 scored laws over 855 runs, 4.7 per run, need more than one, which is our reading). The median of the training rates is always a candidate, and ranks last where its $R^2$ is undefined. Memory-derived candidates use the same split; none arises at these budgets. The bootstrap confidence of upstream's fit, three more PySR fits whose result nothing reads after the final fit, is not computed | `selector="original"`: upstream's learner as it is, which ranks the prefit by its training $R^2$. At $B = 5$ it holds out one row, where $R^2$ is undefined, and the run ends without a law |
| D27 | Replies of the baseline's LLM calls | The prompt asks for JSON with the reply's schema, as upstream's client does, and the proposal is also requested as structured output (D15) with a schema of the same fields, the bounds naming the seven inputs. A reply that is not complete, not JSON or not valid for upstream's reply model (1 to 8 regions, at most 5 alternatives, ...) is asked for again under a new call ID, up to 3 attempts, upstream's `max_retries`. A proposal still unusable fails the run of that budget, as it raises in upstream: no law, infinite scores, not passed. An arbitration without a usable reply leaves the candidate with the best validation $R^2$, upstream's fallback. The token cap is the arm's `llm_max_tokens`, not upstream's (4,096, and 16 for the arbitration), which leave no room for thinking | The prompt alone (`structured_output` off) |
| D28 | Does the baseline see which world it is in? Upstream prints `DOMAIN: <world ID>` in every prompt, and the ID names the mechanism (`c10_mm_competitive_arrhenius`). The paper's run had the generic goal, the universal grammar and "no domain tags"; it does not say whether the ID was shown | Hidden: the prompts say `DOMAIN: chembench`, and the oracle the loop holds reports no tags. A baseline that can read the mechanism off its prompt is not discovering it | `show_world=true`: upstream's prompt |
| D29 | Replicates of the baseline. The paper's seed changes "SciLab's controller trajectory"; upstream has no seed argument | The replicate is part of every call ID, so each replicate has its own LLM replies. NumPy's global generator, from which upstream's selector draws its candidate conditions, is seeded by (cell seed, budget, stream 4) for a run and restored after it. Two things are upstream's and stay: a run's first batch comes from a Latin hypercube with a fixed seed, so the first five conditions of a world are the same in every replicate and at every budget; and PySR runs with a fixed `random_state` but not in its deterministic mode, so a rerun can find other laws. The log records the laws, and a finished cell is not rerun | — |

## 11. Inconsistencies and pitfalls in the paper

- **Pass threshold.** The AutoSciLab paper's text says 0.01, but its code and the MDA paper use 0.05 (App. B.1).
- **Empty initial batch.** App. B.2 says that in the Fig. 2b storyboard, five new expressions take the pool "from nine to 14" at $B = 6$. A pool of 9 after initialisation suggests that none of the 12 initial proposals survived in that run. This is our reading, not something the paper states, but the code must handle an empty initial batch either way.
- **SMC bounds.** The paper's NumPy SMC fitter clipped proposals at the bounds. That violates detailed balance (Alg. 6 caption), so our implementation must reject out-of-bounds proposals instead.
- **Data-dependent bounds.** The proposer chooses bounds after seeing the data, which inflates evidence (App. A.4 footnote). The weights are approximate predictive weights, not calibrated posterior probabilities.
- **Correlation hint.** The template (App. G.1) asks, on its placeholder line, for the "per-form median relative residual; and, for the current best form, which input(s) its residual correlates most with -- consider a factor in those variable(s)": inputs for the current best form only, one or more, with the advice to consider a factor in them. The prose that introduces it (App. G, "MDA proposer") has the proposer see "the forms already tried together with their residuals (so it does not re-propose dead ends, plus which input each residual correlates most with) and the remaining budget and phase": one input for each residual, so for every form. The two disagree on which forms get an input (the best form only, or every form) and on how many (one or more, or one). Neither says which correlation is used, on which data, or with what threshold, and the paper does not say which of the two its runs used. We follow the prose: one input for every form with a finite fit. The advice stays on the best form's line only, as the template ties it to the best form, worded "consider a factor in that variable" because there is one input. Against the template as printed, this deviates in three ways: an input for every form, not only the best; one input, never several; and the advice reworded and on the best form's line ([D6](#10-where-the-paper-is-silent), §9).
- **Near-duplicates.** Exact-expression matching does not merge equivalent laws, so weight can split between near-duplicates (App. B.2).
- **Baseline bug.** The upstream LLM-AutoSciLab selector compared training scores against validation scores. The paper fixed this for its baseline runs (App. B.3).
- **Baseline's use of the ground truth.** Beyond the selector bug, upstream's loop asks the benchmark for the ground-truth RMSLE of its final candidates and submits the one closest to the truth when that RMSLE is below 0.1; mid-run it does the same when a fit looks strong. The paper's run has ground-truth evaluation "disabled during discovery" (App. G.1). Ours gives the loop an oracle that scores nothing (`mda.scilab.ScilabOracle`).
- **Baseline's knowledge of the world.** Upstream's runner puts the mechanism's name in the goal of a canonical world and the world's ID in the others', and every prompt has a `DOMAIN:` line with the ID. The paper replaces the goal; the ID is ours to hide (D28).
- **Baseline's skeleton fits.** Upstream's system prompt tells the LLM to name free constants `C0`, `C1`, `alpha`, `beta`, `gamma`, ..., and its skeleton fitter treats `alpha`, `beta`, `gamma` and `delta` as built-in names, so a hypothesis that uses them is never fitted. Its fits also bound every constant to $[10^{-8}, 10^{7}]$. Both are upstream's and unchanged.
- **Benchmark defects.** The upstream ChemBench defects listed in the [README](../README.md#upstream-code-defects) apply to every arm.
