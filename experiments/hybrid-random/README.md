# Full run: hybrid arm with random design

The random-design twin of the primary arm, on the full grid of 171 cells: the same agent, but each condition is drawn at random instead of chosen by CMA-ES to maximise $V(a)$ (spec §8, Fig. 7). With the hybrid arm of [experiments/hybrid-full](../hybrid-full/README.md) it gives the paper's contrast between the two designs under the BIC backend with a fitted scale.

## Run

- **Arm.** `configs/hybrid-random.json`, unchanged: the hybrid arm with `design` set to `"random"`. `claude-haiku-5-5`, medium effort, structured output.
- **Grid.** All 57 worlds × seeds 0, 1, 2, to $B = 25$ as the hybrid arm. Out dir `runs/hybrid-random`, reply cache `cache/`, in the `mda-impl-chembench` worktree.
- **Pilot.** Seed 0 of the hybrid pilot's six worlds, a subset of the grid, from which the full run resumed.
- **Code.** `exp/chembench` at `66ca5b9`, with a clean tree, for both runs. The arm's hash is `955eb0f5455d…`.
- **When.** 2026-11-30, 12:38 to 12:55 UTC, on the shared 48-core machine.

```bash
uv run mda-impl run --arm hybrid-random --worlds c0,c8,c10,c27,c69,c93 --seeds 0 --jobs 6   # the pilot
uv run mda-impl run --arm hybrid-random --jobs 24                                          # 165 cells run, 6 skipped
uv run mda-impl report --format png,pdf --out reports/fig7
```

## Cost and time

| | Pilot (6 cells) | Full run (165 cells) | Together (171 cells) |
| --- | --- | --- | --- |
| Cells failed | 0 | 0 | 0 |
| LLM calls sent | 25 | 691 | 716 |
| Input tokens | 64,535 | 1,891,678 | 1,956,213 |
| Output tokens, thinking included | 76,938 | 2,117,333 | 2,194,271 |
| API cost | \$0.04 | \$1.25 | **\$1.29** |
| Wall time | 3 min 21 s, `--jobs 6` | 12 min 38 s, `--jobs 24` | |

- **Unusable replies: none.** Each of the 716 calls ended normally on its first attempt.
- **Calls per cell.** 4.2 on average, with a median of 3 and a maximum of 19. 57 cells made the initialisation call alone. The hybrid arm made 5.8 per cell (995 calls, \$1.92): with random designs the agent expands less often, 3.2 times per cell against 4.8.
- **Per cell.** 62 s at the median and 334 s at most.

## The two designs (Fig. 7)

The paired nMSLE ratio, CMA-ES over random, on the cells where both arms are finite at that budget. The paper gives this contrast at $B = 15$, from 12 worlds × 3 seeds that it does not name, run to 15 observations (spec §8). Ours is from all 57 worlds × 3 seeds, run to 25.

| Budget | nMSLE ratio, CMA-ES / random | Cells | Paper |
| --- | --- | --- | --- |
| $B = 5$ | 1.17 (0.644 to 2.12) | 168 | |
| $B = 10$ | 0.234 (0.132 to 0.399) | 170 | |
| $B = 15$ | **0.508 (0.292 to 0.866)** | 170 | 0.314 (0.127 to 0.698) |
| $B = 20$ | 0.522 (0.310 to 0.857) | 171 | |
| $B = 25$ | 0.872 (0.559 to 1.33) | 171 | |

- **At the paper's budget the two agree.** CMA-ES designs give about half the error of random ones at $B = 15$, and the interval is below 1. The paper's ratio is inside our interval and ours inside the paper's. The worlds differ, so the digits were not expected to match.
- **The gain is largest near $B = 10$,** where the error is a quarter of the random design's, and it shrinks after that. At $B = 25$ the ratio's interval includes 1, though CMA-ES still passes more cells there (below).
- **At $B = 5$ the two do not differ.** Only two conditions have been chosen by then.

The curves of Fig. 7, as geometric means over the 160 cells where both arms are finite at every budget from 3 to 15:

| Budget | CMA-ES | Random |
| --- | --- | --- |
| $B = 5$ | 0.0716 (0.0316 to 0.156) | 0.0614 (0.0250 to 0.148) |
| $B = 10$ | 0.00267 (0.00122 to 0.00583) | 0.00978 (0.00408 to 0.0234) |
| $B = 15$ | 0.000925 (0.000514 to 0.00173) | 0.00161 (0.000753 to 0.00353) |

## Pass rates

Over all 171 cells, with 95% world-bootstrap intervals. The difference is paired: CMA-ES minus random, in points.

| Budget | Random design | CMA-ES (hybrid arm) | Difference |
| --- | --- | --- | --- |
| $B = 15$ | 102, 59.6% (49.7 to 69.6) | 124, 72.5% (63.2 to 81.3) | +12.9 (+5.3 to +20.5) |
| $B = 20$ | 113, 66.1% (56.1 to 75.4) | 137, 80.1% (71.3 to 87.7) | +14.0 (+5.8 to +22.2) |
| $B = 25$ | 132, 77.2% (68.4 to 85.4) | 146, 85.4% (78.4 to 91.8) | +8.2 (+1.8 to +15.2) |

- CMA-ES passes more cells at each budget, and each interval of the difference is above 0.
- Every canonical cell passes under both designs. The whole difference is in the out-of-library worlds: 75, 86 and 105 of 144 with random designs, against 97, 110 and 119.
- For this arm the paper's contrast is the nMSLE ratio alone (spec §8), so there is no pass rate of the paper's to set beside these.

## Milestone

This is one of the controls of M3 (blueprint, "Milestones"): the CMA-ES/random nMSLE ratio is below 1 under the BIC backend with a fitted scale. The fixed-library arm of Fig. 6 ran after this one ([experiments/fixed](../fixed/README.md)), and then the same contrast under the fixed library ([experiments/fixed-random](../fixed-random/README.md)). The contrast under SMC has not run.

## Outputs

The logs and the manifest are in `runs/hybrid-random/`, and the report in `reports/fig7/` (both local, git-ignored). The ratios at budgets other than 15, and the paired pass differences, are from `mda.analysis.paired_ratio` and `pass_difference` on the two out dirs, with the report's settings (5,000 world-bootstrap replicates, seed 0).

The arm is published in the snapshot `random-design` of the results site, in `web/results/random-design/` (blueprint §13, "Publishing"):

```bash
uv run mda-impl report --format png,pdf --out reports/random-design --site web/results/random-design --title "Figs. 2 and 7: the three baselines and random design"
```

- **On the site.** <https://yuta0no.github.io/mda-impl/snapshot.html?s=random-design>, The front page draws its results from the newest snapshot, which was this one until [`fixed-library`](../fixed/README.md) ("Outputs").
- **What it holds.** 67 files, 2.6 MB: the four arms of Fig. 2a as in the snapshot `fig2`, with the same numbers, and this arm: its pass rates, each cell's curve, and Fig. 7 with the ratio at $B = 15$. The ratios at the other budgets and the paired pass differences are on this page alone.
- **New since `fig2`.** Each world's true law, the laws the hybrid arm ends with and their fitted constants, and the error of the constants in the canonical worlds (spec D30). `fig2` was written before the report had them, and a snapshot is not rewritten.
- **Code.** The report was run at `f7308c7` with a clean tree, after `main` (with `feat/site-constants` and `feat/vllm-client`) was merged into this branch.
