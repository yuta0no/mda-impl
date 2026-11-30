# Baselines: the two ICL arms and LLM-AutoSciLab

The three baselines of Fig. 2a, each run as a pilot and then on the full grid of 171 cells ([blueprint](../../docs/blueprint.md) §10 and §12). This page is about the runs: what was run, what it cost and how the calls went. The results next to the hybrid arm's are in [experiments/fig2](../fig2/README.md).

| Arm | What it does | Calls per cell |
| --- | --- | --- |
| `icl-mda`, ICL (+MDA design) | The LLM forecasts the rate at the 60 query conditions from the first $B$ observations of the hybrid arm's history, for every $B$ from 3 to 25 | 23 forecasts |
| `icl-llm`, ICL (+LLM design) | The same forecaster, but the LLM also chooses each of the 22 experiments | 23 forecasts and 22 designs |
| `scilab`, LLM-AutoSciLab | The public pipeline, rerun from nothing at each $B \in \{5, 10, 15, 20, 25\}$: the LLM proposes hypotheses and search regions, PySR and SciPy fit the laws, and the common-validation selector submits one | 15 proposals or a few more, and up to 5 arbitrations |

## Runs

- **Arms.** `configs/icl/icl-mda.json`, `configs/icl/icl-llm.json` and `configs/scilab/scilab.json`, unchanged: `claude-haiku-5-5`, medium effort, structured output. An unusable reply is asked again once by the ICL arms and up to twice by LLM-AutoSciLab.
- **Grid.** All 57 worlds × seeds 0, 1, 2. Out dirs `runs/icl-mda`, `runs/icl-llm` and `runs/scilab`, reply cache `cache/`, in the `mda-impl-chembench` worktree.
- **Source of ICL (+MDA design).** The hybrid arm's full run, `runs/hybrid` (arm hash `95e0b883fd88…`, [experiments/hybrid-full](../hybrid-full/README.md)).
- **Pilots.** Each is a subset of its arm's grid, so the full run resumed from it. The ICL pilots took seed 0 of the hybrid pilot's six worlds; the LLM-AutoSciLab pilot, seed 0 of three of them, since its cells take ten minutes each.
- **Code.** `exp/chembench` at `a62fe33`, with a clean tree, for all six runs.
- **When.** 2026-11-29, 23:45 UTC, to 2026-11-30, 01:53 UTC, on the shared 48-core machine.

```bash
# Pilots
uv run mda-impl icl --arm icl-mda --source runs/hybrid --worlds c0,c8,c10,c27,c69,c93 --seeds 0 --batch --jobs 6
uv run mda-impl icl --arm icl-llm --worlds c0,c8,c10,c27,c69,c93 --seeds 0 --jobs 6
uv run mda-impl scilab --arm scilab --worlds c0,c10,c93 --seeds 0 --jobs 3

# Full grids, each resuming from its pilot
uv run mda-impl icl --arm icl-mda --source runs/hybrid --batch --jobs 24   # 165 cells run, 6 skipped
uv run mda-impl icl --arm icl-llm --jobs 24                                # 165 cells run, 6 skipped
uv run mda-impl scilab --arm scilab --jobs 16                              # 168 cells run, 3 skipped
```

LLM-AutoSciLab needs Julia for PySR (README, "Julia"); `JULIA_DEPOT_PATH` named a depot outside the home directory.

## Cost and time

Pilot and full run together, 171 cells per arm. No cell failed in any of the six runs.

| | ICL (+MDA design) | ICL (+LLM design) | LLM-AutoSciLab |
| --- | --- | --- | --- |
| Requests | 4,053 | 7,852 | 3,080 |
| Input tokens | 19,343,933 | 24,294,798 | 19,447,331 |
| Output tokens, thinking included | 19,908,657 | 32,025,655 | 4,164,266 |
| API cost | **\$6.08** | **\$18.44** | **\$4.03** |
| of which the pilot | \$0.19 | \$0.59 | \$0.08 |
| Estimate before the runs | \$2 | \$8 | \$15 |
| Wall time of the full run | 9 min, `--jobs 24` | 101 min, `--jobs 24` | 110 min, `--jobs 16` |
| Time per cell, median | seconds: the replies are in the cache | 12 min | 10 min |

The three cost \$28.55, against \$25 estimated. With the hybrid arm's \$1.92, the four arms of Fig. 2a cost **\$30.47**.

- **ICL (+MDA design).** 3,933 first attempts went through the Message Batches API at half price (\$5.81), and 120 retries at the full price (\$0.27). The batch of the full run, 3,795 requests, came back within the 9 minutes.
- **ICL (+LLM design).** The forecasts are \$17.49 of the cost and the designs \$0.95. A cell's calls follow one another, each design waiting for the observation before it, so a cell takes 12 minutes and up to 27.
- **LLM-AutoSciLab.** 2,635 proposals (\$3.88) and 445 arbitrations (\$0.15). 64 of the 855 runs made one proposal more than $B / 5$: a late batch gave 4 conditions, and one more call filled the budget. The compute is the larger cost: 39 CPU-hours for the 168 cells of the full run, against 30 estimated for the PySR fits alone. A cell took 10 minutes, on the pilot's 3 workers as on the full run's 16: about 2 of them waiting for the LLM, and the rest computing in its five runs, where the estimate had 6 minutes for the PySR fits.

**Why the estimates were off.** Mostly the output sizes ([api-cost-estimation.md](../../docs/api-cost-estimation.md) has the assumptions).

| Per request, on average | Input tokens | Assumed | Output tokens, thinking included | Assumed |
| --- | --- | --- | --- | --- |
| Forecast, on MDA's designs | 4,770 | 5,000 | 4,910 | 1,000 |
| Forecast, on the LLM's designs | 4,630 | 5,000 | 7,630 | 1,000 |
| Design | 1,420 | | 220 | |
| LLM-AutoSciLab proposal | 6,950 | 4,500 | 1,560 | 10,000 |
| LLM-AutoSciLab arbitration | 2,580 | 2,000 | 150 | 2,000 |

- The forecaster thinks before it lists its 60 numbers, and thinking is billed as output. Its replies are about half as long again on the LLM's designs as on MDA's.
- An LLM-AutoSciLab proposal is longer to read and much shorter to write than assumed. An arbitration's answer is one integer: its median output is 3 tokens.
- The estimate gave ICL (+LLM design) twice the cost of the other ICL arm for its design calls. They turned out cheap; its forecasts are what cost more.

## How the calls went

**ICL forecasts.** A reply is unusable when it does not hold exactly 60 predictions, or when it stops at `max_tokens` (16,000). It is then asked again once, with the error appended.

| | ICL (+MDA design) | ICL (+LLM design) |
| --- | --- | --- |
| Forecast requests | 4,053 | 4,090 |
| Unusable replies | 125 | 176 |
| of them, not 60 predictions (55 to 64; 59 most often) | 124 | 132 |
| of them, stopped at `max_tokens` | 1 | 44 |
| Forecasts used from the first attempt | 3,813 | 3,776 |
| Forecasts used from the second | 115 | 138 |
| Forecasts with no score, of 3,933 | 5, in 4 cells | 19, in 13 cells |
| of them, at a budget of Fig. 2a | 0 | 3, in 2 cells |

A forecast with no score has an infinite nMSLE (spec §7), so it takes its cell out of a cohort that includes its budget. Two cells leave Fig. 2a's cohort this way: `c94_metal_act_competitive` seed 2, and `c35_hill_noncompetitive` seed 2, which LLM-AutoSciLab leaves out as well.

**ICL designs.** All 3,762 design replies were usable on the first attempt: each named a condition inside the bounds, and none was replaced by a random one.

**LLM-AutoSciLab.** 6 of the 3,080 replies were unusable, all of them proposals, and each was fine when asked again:

- 3 stopped at `max_tokens`.
- 2 named a search region with 0 experiments, which the pipeline's schema refuses.
- 1 was refused by the API, with the category `reasoning_extraction`. The same request was answered on its second attempt.

All 855 runs (171 cells × 5 budgets) submitted a law. `PROPOSAL_SCHEMA` was accepted by the API's structured outputs from the first call, which no test could check before the pilot.

## What the baselines submitted

**ICL.** The two arms forecast from the same three observations at $B = 3$, and their errors agree there: the geometric mean of the cells' nMSLE is 0.61 in one and 0.62 in the other. They part as the designs come in ([experiments/fig2](../fig2/README.md)). The designs differ in kind:

- The LLM changes few inputs at a time. On average 4.3 of the 6 inputs other than $C_A$ are left at their value in $D_0$, and 65% of its conditions leave 5 or all 6 there. 79% of its conditions have no inhibitor and 85% no product.
- MDA's CMA-ES designs move all seven inputs at once: none of its 3,762 conditions leaves an input at its starting value.

**LLM-AutoSciLab.** Which candidate the selector submitted, and how it did:

| Budget | LLM skeleton, fitted | PySR law | Power law | Constant | Cells passed | Laws that cannot be evaluated |
| --- | --- | --- | --- | --- | --- | --- |
| $B = 5$ | 131 (15 pass) | 16 (0) | 0 | 24 (0) | 15 | 4 |
| $B = 10$ | 132 (37) | 30 (0) | 7 (0) | 2 (0) | 37 | 8 |
| $B = 15$ | 117 (42) | 26 (2) | 23 (0) | 5 (0) | 44 | 4 |
| $B = 20$ | 107 (50) | 40 (4) | 19 (0) | 5 (0) | 54 | 7 |
| $B = 25$ | 102 (39) | 58 (3) | 10 (0) | 1 (0) | 42 | 2 |

- **Nearly every pass is an LLM skeleton.** A PySR law is submitted more often as the budget grows, in 58 cells at $B = 25$, and passes in 3 of them.
- **Every law that cannot be evaluated is PySR's.** Such a law has no log error at some query condition, so its nMSLE is infinite (spec §7). This happens in 25 of the 855 runs, in 23 cells. The other 148 cells have a finite error at every budget; the paper's baseline has 115 such cells.
- **The budgets are independent runs, so a cell's outcome moves between them.** 31 cells pass at $B = 20$ and fail at $B = 25$, 15 of them with a PySR law where the run at 20 submitted a skeleton; 19 go the other way. 93 cells pass at some budget, 17 at each of $B$ = 15, 20 and 25, and 6 at all five.

## Outputs

The logs, transcripts and manifests are in `runs/` (local, git-ignored), and the report with all four arms in `reports/fig2/`.
