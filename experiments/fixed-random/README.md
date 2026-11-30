# Full run: fixed-library arm with random design

The random-design twin of the fixed-library arm, on the full grid of 171 cells: the nine seed laws alone, no LLM call, and each condition drawn at random instead of chosen by CMA-ES to maximise $V(a)$ (spec §8). With the fixed-library arm of [experiments/fixed](../fixed/README.md) it is the second backend of our Fig. 7, "BIC, fixed library". The paper has no such arm: its Fig. 7 sets the two designs against each other under the hybrid library alone, so there is no number of the paper's to set beside these.

## Run

- **Arm.** `configs/fixed-random.json`, unchanged: the fixed-library arm with `design` set to `"random"`.
- **Grid.** All 57 worlds × seeds 0, 1, 2, to $B = 25$. Out dir `runs/fixed-random`, in the `mda-impl-chembench` worktree.
- **Pilot.** Seed 0 of the hybrid pilot's six worlds, a subset of the grid, from which the full run resumed.
- **Code.** `exp/chembench` at `f17169b`, with a clean tree, for both runs. The arm's hash is `7fc4062ee35d…`.
- **When.** 2026-11-30, 16:07 to 16:09 UTC, on the shared 48-core machine.

```bash
uv run mda-impl run --arm fixed-random --worlds c0,c8,c10,c27,c69,c93 --seeds 0 --jobs 6   # the pilot
uv run mda-impl run --arm fixed-random --jobs 24                                          # 165 cells run, 6 skipped
uv run mda-impl report --format png,pdf --out reports/fig7-fixed
```

## Cost and time

- **No API cost.** The arm makes no LLM call.
- **Time.** The pilot took 13 s on 6 workers and the full run 1 min 19 s on 24. A cell takes 9 s at the median and 23 s at most, 29 minutes of computing over the 171 cells.
- **No cell failed,** and every cell has a finite nMSLE at every budget of Fig. 2a.
- **The same data as the other random-design arm.** A random design does not look at the pool, so in each of the 171 cells this arm and the hybrid arm with random designs ([experiments/hybrid-random](../hybrid-random/README.md)) ran the same 22 conditions and observed the same rates. The two differ in their laws alone.

## The two designs under the fixed library (Fig. 7)

The paired nMSLE ratio, CMA-ES over random, on the cells where both arms are finite at that budget, which is all 171 at each of these budgets.

| Budget | All cells | Canonical cells (27) | Out-of-library cells (144) |
| --- | --- | --- | --- |
| $B = 5$ | 0.637 (0.434 to 0.941) | 2.82 (0.706 to 10.8) | 0.482 (0.350 to 0.660) |
| $B = 10$ | 0.691 (0.542 to 0.868) | 0.977 (0.511 to 1.96) | 0.647 (0.510 to 0.823) |
| $B = 15$ | **1.04 (0.844 to 1.28)** | 1.59 (1.05 to 2.46) | 0.961 (0.768 to 1.20) |
| $B = 20$ | 1.19 (0.954 to 1.48) | 1.71 (0.954 to 3.37) | 1.11 (0.886 to 1.38) |
| $B = 25$ | 1.47 (1.19 to 1.85) | 2.35 (1.14 to 5.09) | 1.35 (1.10 to 1.66) |

- **At $B = 15$ the two designs do not differ:** a ratio of 1.04, with an interval on both sides of 1. Under the hybrid library the same contrast is 0.508 (0.292 to 0.866).
- **CMA-ES designs help early.** At $B = 5$ and 10 they give about a third less error, and the interval is below 1. The gain is in the out-of-library worlds.
- **Late, random designs have the lower error.** At $B = 25$ the error with CMA-ES designs is 1.47 times that with random ones, with an interval above 1, in the canonical and in the out-of-library worlds alike.
- **Why has not been tested.** One reading: with nine laws and no new ones, the pool soon settles on one law, and $V(a)$ then says little about where to observe next, while random conditions keep covering the input box: they are drawn from the same distribution as the query conditions (`mda.design.random_design`).

The curves of Fig. 7, as geometric means over the 160 cells where the four arms drawn are finite at every budget from 3 to 15:

| Budget | Fixed library, CMA-ES | Fixed library, random |
| --- | --- | --- |
| $B = 5$ | 0.0450 (0.0182 to 0.106) | 0.0734 (0.0283 to 0.192) |
| $B = 10$ | 0.0159 (0.00591 to 0.0417) | 0.0230 (0.00867 to 0.0605) |
| $B = 15$ | 0.0154 (0.00584 to 0.0395) | 0.0152 (0.00570 to 0.0399) |

Adding this arm leaves the cohort of Fig. 7 at the same 160 cells, and the hybrid library's curves and ratio as they were.

## Pass rates

Over all 171 cells, with 95% world-bootstrap intervals. The difference is paired: CMA-ES minus random, in points.

| Budget | Random design | CMA-ES (fixed arm) | Difference |
| --- | --- | --- | --- |
| $B = 15$ | 55, 32.2% (20.5 to 43.9) | 53, 31.0% (19.3 to 43.3) | −1.2 (−5.3 to +1.8) |
| $B = 20$ | 55, 32.2% (21.1 to 43.9) | 54, 31.6% (19.3 to 43.9) | −0.6 (−4.1 to +2.9) |
| $B = 25$ | 58, 33.9% (22.2 to 46.2) | 54, 31.6% (19.3 to 43.9) | −2.3 (−7.0 to +1.2) |

- **The design does not change the pass rate of the fixed library.** Each interval of the difference includes 0.
- Every canonical cell passes under both designs. Outside the library the random design passes 28, 28 and 31 of the 144 cells, against 26, 27 and 27.
- At $B = 25$ the two pass the same 26 out-of-library cells but for six: random designs alone pass five, in `c48_sinh_competitive` and `c50_sinh_noncompetitive`, and CMA-ES alone one, in `c35_hill_noncompetitive`.

The four MDA arms side by side, as the share of the 171 cells passed at $B = 15$, 20 and 25:

| | CMA-ES designs | Random designs |
| --- | --- | --- |
| Hybrid library | 72.5%, 80.1%, 85.4% | 59.6%, 66.1%, 77.2% |
| Fixed library | 31.0%, 31.6%, 31.6% | 32.2%, 32.2%, 33.9% |

For the pass rate the library matters far more than the design, and the design changes it under the hybrid library alone.

## Milestone

This completes the two-by-two of library and design, which goes beyond M3 (blueprint, "Milestones"): the paper's claim, that the CMA-ES/random nMSLE ratio is below 1, is about the hybrid library, where it holds ([experiments/hybrid-random](../hybrid-random/README.md)). Under the fixed library it holds up to $B = 10$ and not after. Of the paper's controls, the fixed-scale BIC arm and the SMC arms have not run.

## Outputs

The logs and the manifest are in `runs/fixed-random/`, and the report in `reports/fig7-fixed/` (both local, git-ignored). The ratios at budgets other than 15, those of the canonical and the out-of-library cells, and the paired pass differences are from `mda.analysis.paired_ratio` and `pass_difference` on the two out dirs, with the report's settings (5,000 world-bootstrap replicates, seed 0).

The arm is published in the snapshot `fixed-random` of the results site, in `web/results/fixed-random/` (blueprint §13, "Publishing"):

```bash
uv run mda-impl report --format png,pdf --out reports/fixed-random --site web/results/fixed-random --title "Figs. 2, 6 and 7: the baselines, and both libraries under both designs"
```

- **On the site.** <https://yuta0no.github.io/mda-impl/snapshot.html?s=fixed-random>, once the snapshot is in `main`. It is then the newest, so the front page draws its results from it.
- **What it holds.** 69 files, 3.2 MB: everything of the snapshot `fixed-library`, with the same numbers, and this arm. New are the fixed library's curve among the random designs of Fig. 7, its ratio at $B = 15$, the arm's pass rates, each cell's curve, and the error of its fitted constants. The ratios at the other budgets and by kind of world are on this page alone.
- **Code.** The report was run at `3230db6` with a clean tree.
