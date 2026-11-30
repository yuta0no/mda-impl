# API cost estimation

## TL;DR

For the ChemBench experiment, *conservative estimate* of API cost is <$100 if we use Claude Haiku 5.5 with medium effort.

| Arm | Calls per cell | Estimate | Measured on the 171 cells |
| --- | --- | --- | --- |
| MDA (hybrid) | 23 at most; 5.8 on average | $21 | **$1.92** |
| ICL (+MDA design) | 23, plus 0.7 retries | $4, or $2 through the Message Batches API | **$6.08**, through the Batches API |
| ICL (+LLM design) | 45, plus 0.9 retries | $8 | **$18.44** |
| LLM-AutoSciLab | 18 on average, over five runs | $15, and about 30 CPU-hours for PySR | **$4.03**, and about 40 CPU-hours |
| Total | | about $50 | **$30.47** |

The four arms of Fig. 2a are measured, on 2026-11-29 and 30; the sections below say where each estimate was off. The controls of Figs. 6 and 7 are not estimated here. One of them has run: the hybrid arm with random designs cost **\$1.29** for 716 calls on the 171 cells, 4.2 calls per cell ([experiments/hybrid-random](../experiments/hybrid-random/README.md)), which brings the API cost so far to \$31.76. The fixed-library arm and its random-design twin have run as well and make no LLM call ([experiments/fixed](../experiments/fixed/README.md), [experiments/fixed-random](../experiments/fixed-random/README.md)).


The hybrid arm's pilot (6 cells, 2026-11-29, [experiments/pilot-hybrid](../experiments/pilot-hybrid/README.md)) measured \$0.055 for 30 calls: about 3,000 input and 3,100 output tokens per call, not the 2,000 and 10,000 assumed below, and no unusable reply. Projected to 171 cells that is about \$2, with a ceiling of about \$7.5 if every cell made all 23 calls.

The full run (171 cells, 2026-11-29, [experiments/hybrid-full](../experiments/hybrid-full/README.md)) cost **\$1.92** for 995 calls, the pilot's included: 3.0 M input and 3.2 M output tokens, 5.8 calls per cell on average, and again no unusable reply. The sections below keep the assumptions the estimate was made with.


## Overview

MDA utilises LLMs to expand the model space by prompting an LLM to propose one or more novel models conditioned on the observations and context.
This means we need to pay the API credit to run experiments with MDA.
Since it is important to get a grasp of the estimated API cost before running experiment, we calculate the API cost necessary for the ChemBench experiment with baselines in this section.

Note that while the original paper uses GPT5.6 Luna. In this work, we use Claude Haiku 5.5 as an alternative for some reasons, and Haiku's API cost is $0.10 (input) / $0.50 (output) per 1M tokens for prompts up to 100K tokens ([source](https://platform.claude.com/docs/en/models/haiku-5-5/overview)).

The prompt provided to the LLM can be found in [./src/mda/prompts/chem_propose.txt](../src/mda/prompts/chem_propose.txt). Its size depends on the history length and the pool. Measured with Anthropic's official `count_tokens` endpoint for `claude-haiku-5-5` (`uv run python tools/llm_check.py count`), on the stand-in prompts that the tool rendered from the template before `feat/proposer` added the real renderer (`mda.propose.render_prompt`):

| Prompt | Input tokens | With the structured-output schema (D15) |
| --- | --- | --- |
| Initialisation: 3 observations, no refining section | 504 | 929 |
| Largest expansion: 25 observations, a full pool of 24 forms | 3,512 | 3,937 |

These counts have not been repeated on the real prompts, which the tool now renders. In characters, system prompt included, the stand-in prompts were 953 (initialisation) and 5,566 (largest expansion), and the real ones are 947 and 6,643, so the largest expansion is about 19% longer: each of its 24 forms also names the input its residual correlates with most. The M2 pilot will measure the real prompts' tokens.

So the 2,000 input tokens per prompt assumed below is a middle value, not an upper bound. Even if every call used the largest prompt, input would total $3{,}937 \times 23 \times 3 \times 57 \simeq 15.5$ M tokens, about \$1.55, so output still dominates the cost.

A single real initialisation call on the stand-in prompt (12 hypotheses requested, medium effort, structured output) used 929 input and 2,711 output tokens, thinking included, and cost \$0.0015. That is well under the 10,000 output tokens per prompt assumed below, but it is one sample; the M2 pilot will replace both assumptions with measured averages.

For ChemBench, MDA is initialised with three scaler rate observations in $D_0$, which are created by varying $C_A \in \{0.03, 0.3, 3\}$ and holding the other terms constant. It then actively selects $K = 22$ additional experiments.
The hypothesis space is initialised with 9 canonical mechanisms plus up to 12 valid, nonduplicate LLM proposals (= MDA starts with 21 hypothesis at maximum); later triggered calls request six candidates, with a live-pool cap of 24.


## Main experiment with MDA

input: $2,000 (tok / prompt) \times 23 (prompt / seed) \times 3 (seed / world) \times 57 (world) \simeq 8,000,000 (tokens)$

output: $10,000 (tok / prompt) \times 23 (prompt / seed) \times 3 (seed / world) \times 57 (world) \simeq 40,000,000 (tokens)$

total cost: $\simeq$ $21

**Note**: LLMs can propose hypotheses in an invalid format. Individually invalid hypotheses are simply discarded (MDA keeps "up to 12 valid, nonduplicate" proposals), so only responses that are unusable as a whole (e.g., unparseable JSON or output truncated at max_tokens) require a new call. If each proposal call is attempted at most N times in total, the worst-case proposal cost is N times the single-attempt estimate.


## Baseline costs

**ICL-based baselines**: To compute NMSLE, the original paper used only 60 heldout points, rather than the entire held-out 1000 points.
This reduces the cost for ICL-based baselines.

input: $5,000 (\mathrm{tok / prompt}) \times 23 (\mathrm{prompt / seed}) \times 3 (\mathrm{seed / world}) \times 57 (\mathrm{world}) \simeq 20,000,000 (\mathrm{tokens})$

output: $1,000 (\mathrm{tok / prompt}) \times 23 (\mathrm{prompt / seed}) \times 3 (\mathrm{seed / world}) \times 57 (\mathrm{world}) \simeq 4,000,000 (\mathrm{tokens})$

total cost:

(ICL-MDA) $\simeq$ $4, or about $2 with `mda-impl icl --batch`, which sends the first attempt of every forecast through the Message Batches API at half price (retries go at the full price)

(ICL-LLM) $\simeq$ $8 (more costly because additionally needs API to experiment selection)

**Measured** (171 cells each, 2026-11-29 and 30, [experiments/baselines](../experiments/baselines/README.md)). Both arms cost about three times their estimate. The input was as assumed, but a forecast's output was not: the forecaster thinks before it lists its 60 numbers, and thinking is billed as output.

| | ICL (+MDA design) | ICL (+LLM design) |
| --- | --- | --- |
| Requests | 3,933 forecasts through the Batches API and 120 retries | 3,933 forecasts, 3,762 designs and 157 retries |
| Input tokens per forecast | 4,770 | 4,630 |
| Output tokens per forecast, thinking included | 4,910 | 7,630 |
| Tokens per design call | | 1,420 in, 220 out |
| Cost | **\$6.08**, of which \$0.27 for the retries at full price | **\$18.44** |

- The same forecast prompt draws about 55% more output on the LLM's own designs than on MDA's. We have not looked into why.
- A reply is unusable when it does not hold exactly 60 predictions (most often 59) or stops at `max_tokens` (16,000): 3.1% of the first attempts on MDA's designs and 4.0% on the LLM's. Each is asked once more (`ICLConfig.attempts` = 2), which is the retries' cost.
- ICL (+LLM design) could not use the Batches API: each design depends on the observations before it. Its forecasts could have, once the cell's designs are made: they are \$17.49 of the \$18.44, and the designs \$0.95. `--batch` does not do this; it is for ICL (+MDA design) only.

**LLM-AutoSciLab** (`mda-impl scilab`, [blueprint](./blueprint.md) §12). The paper reruns the whole pipeline at each budget $B \in \{5, 10, 15, 20, 25\}$ (App. B.3), so one cell is five independent runs, which together collect $5 + 10 + 15 + 20 + 25 = 75$ observations.

A run collects its observations in batches of five. Before each batch, one LLM call updates the working hypothesis (a primary law plus 2 to 5 alternatives) and proposes search regions; the active-learning module then selects the five conditions within them. After the last batch, PySR and SciPy fit the candidate laws, and one more LLM call arbitrates between the candidates that fit well enough (validation $R^2 \ge 0.7$), when there are two or more. Equations are fitted with PySR rather than by the LLM. With the intermediate symbolic refinement disabled, as in the paper, nothing else calls the LLM: the upstream loop's analysis and validation calls need an earlier fit.

| Calls | Per run at budget $B$ | Per cell | 171 cells |
| --- | --- | --- | --- |
| Proposals | $B / 5$ | 15 | 2,565 |
| Arbitrations | at most 1 | at most 5 | at most 855 |

Prompt sizes, measured by running the vendored loop on a stub client, with no API call. The system prompt with its reply schema is 6,375 characters. The user prompt is 4,900 characters before any data and 8,400 with 20 observations: the goal, the universal mechanism grammar (most of it), the data table and the slope hints. This is mostly prose, so we assume 4,500 input tokens per proposal, an upper guess (the proposer prompts above, which are mostly numbers, run at 1.6 to 1.9 characters per token), and 2,000 per arbitration. Output is assumed at 10,000 tokens per proposal, as for the proposer, and 2,000 per arbitration, whose reply is one integer after the thinking.

input: $(4{,}500 \times 15 + 2{,}000 \times 5) (\mathrm{tok / cell}) \times 171 (\mathrm{cell}) \simeq 13{,}300{,}000 (\mathrm{tokens})$

output: $(10{,}000 \times 15 + 2{,}000 \times 5) (\mathrm{tok / cell}) \times 171 (\mathrm{cell}) \simeq 27{,}400{,}000 (\mathrm{tokens})$

total cost: $\simeq$ $15

**Measured** (171 cells, 2026-11-29 and 30, [experiments/baselines](../experiments/baselines/README.md)): **\$4.03** for 3,080 requests, 19.4 M input and 4.2 M output tokens. A proposal reads more than assumed and writes far less: 6,950 input and 1,560 output tokens on average, against 4,500 and 10,000. An arbitration takes 2,580 and 150, against 2,000 and 2,000, and 445 were made of the 855 possible. 64 runs made one proposal more than $B / 5$, and 6 replies were unusable and asked again.

An unusable reply is asked again, up to 3 attempts per call as upstream does, so the worst case is three times this. None of these calls can go through the Message Batches API: each prompt depends on the observations the replies before it led to.

**Compute.** For this baseline the API is the smaller cost. PySR needs Julia, which `pysr` downloads on first use: about 3 minutes and 1.5 GB of disk, of which 1.1 GB goes into the virtual environment and the rest into the Julia depot. Each run ends with one 800-iteration fit of 20 populations on at most 20 training points. Measured on the development machine (48 cores, shared), one fit takes about a minute of wall time and two minutes of CPU, whatever the number of points (56 s with 3, 58 s with 8, 83 s with 20, the last including Julia's start-up): PySR runs in its serial mode, and Julia's own threads add a second core. The 855 runs therefore take about 30 CPU-hours, and a cell about 6 minutes on two cores, so `--jobs 16` finishes the grid in about an hour on that machine. The estimate counts the fits alone; the LLM's replies add their latency, and the SciPy fits of the LLM's hypotheses a few seconds per run.

Measured: the 168 cells of the full run took 39 CPU-hours and 110 minutes at `--jobs 16`. A cell took 10 minutes, on 3 workers as on 16, of which about 2 waiting for the LLM.

In the MDA paper the baseline is evaluated at budgets far below its original setting ($B = 60$) and reaches a 15.8% pass rate against MDA's 78.4% at $B = 25$. We first planned to quote those numbers and not rerun it. But Fig. 2a needs more than the numbers: its SciLab curve is drawn from the baseline's own predictions on each cell's query set, and its cohort is the cells where the baseline can be evaluated at every budget, so neither can be rebuilt without the runs.
