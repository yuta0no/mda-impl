# Full run: fixed-library arm

The fixed-library arm on the full grid of 171 cells: the same agent as the hybrid arm, with the nine seed laws alone, no LLM call and no expansion (spec §8, Fig. 6). Set against the hybrid arm of [experiments/hybrid-full](../hybrid-full/README.md), it measures what the laws proposed by the LLM add, at the start and at the expansions together.

## Run

- **Arm.** `configs/fixed.json`, unchanged: the proposer `"null"` and every default of the config. The designs are chosen by CMA-ES, as in the hybrid arm.
- **Grid.** All 57 worlds × seeds 0, 1, 2, to $B = 25$ as the hybrid arm. Out dir `runs/fixed`, in the `mda-impl-chembench` worktree.
- **Pilot.** Seed 0 of the hybrid pilot's six worlds, a subset of the grid, from which the full run resumed.
- **Code.** `exp/chembench` at `964a25a`, with a clean tree, for both runs. The arm's hash is `6f49bcb1bf55…`.
- **When.** 2026-11-30, 14:34 to 14:36 UTC, on the shared 48-core machine.

```bash
uv run mda-impl run --arm fixed --worlds c0,c8,c10,c27,c69,c93 --seeds 0 --jobs 6   # the pilot
uv run mda-impl run --arm fixed --jobs 24                                          # 165 cells run, 6 skipped
uv run mda-impl report --format png,pdf --out reports/fig6
```

## Cost and time

- **No API cost.** The arm makes no LLM call.
- **Time.** The pilot took 15 s on 6 workers and the full run 1 min 19 s on 24. A cell takes 10 s at the median and 15 s at most, 29 minutes of computing over the 171 cells.
- **No cell failed,** and every cell has a finite nMSLE at every budget.

## The gain from LLM-proposed laws (Fig. 6)

The paper gives four numbers for this figure, all at $B = 15$, from the same grid as ours: the 57 worlds with three seeds each.

| Contrast at $B = 15$ | Ours | Paper |
| --- | --- | --- |
| Pass rate, hybrid minus fixed, all 171 cells | **+41.5 points (+31.0 to +52.6)** | +33.3 points (+22.8 to +43.9) |
| Pass rate, hybrid minus fixed, the 144 out-of-library cells | +49.3 points (+38.2 to +61.1) | +39.6 points (+27.8 to +51.4) |
| nMSLE ratio, hybrid / fixed, all cells | **0.0546 (0.0274 to 0.109)**, 170 cells | 0.059 (0.032 to 0.109) |
| nMSLE ratio, hybrid / fixed, out-of-library cells | 0.0322 (0.0155 to 0.0652), 143 cells | 0.0356 (0.0185 to 0.0681) |

- **The error ratios agree with the paper's.** Each is within 10% of the paper's value, with nearly the same interval: the hybrid arm has about a twentieth of the fixed library's error over all cells, and about a thirtieth outside the library.
- **The gain in pass rate is 8 to 10 points larger than the paper's.** Each estimate is inside the other's interval.
- **Both arms pass every cell of the nine canonical worlds,** as in the paper.

The same contrasts at other budgets, which the paper does not give. The ratio is over the cells where both arms are finite at that budget, and the pass difference over all 171 cells.

| Budget | nMSLE ratio, hybrid / fixed | Cells | Pass rate, hybrid minus fixed (points) |
| --- | --- | --- | --- |
| $B = 5$ | 1.55 (1.05 to 2.32) | 170 | −2.9 (−7.6 to +1.8) |
| $B = 10$ | 0.155 (0.0842 to 0.277) | 171 | +25.7 (+16.4 to +35.1) |
| $B = 15$ | 0.0546 (0.0274 to 0.109) | 170 | +41.5 (+31.0 to +52.6) |
| $B = 20$ | 0.0328 (0.0151 to 0.0703) | 171 | +48.5 (+36.8 to +60.2) |
| $B = 25$ | 0.0258 (0.0118 to 0.0559) | 171 | +53.8 (+42.1 to +65.5) |

- **The gain grows with the budget.** The fixed library stops improving near $B = 10$, and the hybrid arm goes on: at $B = 25$ it has about a fortieth of the error and passes 54 points more cells.
- **At $B = 5$ the fixed library has the lower error,** by a factor of 1.55 with an interval above 1. The cause has not been looked into. The hybrid arm's pool is larger at that point: the nine seed laws and those the LLM proposed at the start.

The curves of Fig. 6, as geometric means over the 163 cells where both arms are finite at every budget from 3 to 15. The 8 cells left out are the hybrid arm's.

| Budget | Hybrid | Fixed library |
| --- | --- | --- |
| $B = 5$ | 0.220 (0.102 to 0.438) | 0.0863 (0.0364 to 0.192) |
| $B = 10$ | 0.00788 (0.00344 to 0.0176) | 0.0232 (0.00887 to 0.0582) |
| $B = 15$ | 0.00238 (0.00121 to 0.00485) | 0.0218 (0.00863 to 0.0530) |

## Pass rates

Over all 171 cells, with 95% world-bootstrap intervals.

| Budget | Fixed library | Hybrid |
| --- | --- | --- |
| $B = 15$ | 53, 31.0% (19.3 to 43.3) | 124, 72.5% (63.2 to 81.3) |
| $B = 20$ | 54, 31.6% (19.3 to 43.9) | 137, 80.1% (71.3 to 87.7) |
| $B = 25$ | 54, 31.6% (19.3 to 43.9) | 146, 85.4% (78.4 to 91.8) |

- **The fixed library's pass rate is flat.** It passes 53 cells at $B = 11$ and 54 at $B = 25$.
- **Its passes outside the library are in nine worlds.** It passes 26, 27 and 27 of the 144 out-of-library cells, all of them in `c25_pingpong_competitive`, `c34_hill_uncompetitive`, `c35_hill_noncompetitive`, `c36_hill_product`, `c49_sinh_uncompetitive`, `c51_sinh_product`, `c68_anticoop_hill`, `c69_fractal_kinetics` and `c70_mixed_inhibition`. In the other 39 out-of-library worlds it passes no cell at these budgets.
- **The hybrid arm passes nearly all of the cells the fixed library passes.** The exception is `c51_sinh_product` seed 0 at $B = 15$ and 20; at $B = 25$ there is none.

## Fitted constants

In the 27 canonical cells the law of the true form is always in the fixed arm's pool, and has the largest weight in 24 of them from $B = 10$ on. The median error of its constants against the benchmark's is 1.89% at $B = 15$ and 1.71% at $B = 25$ (spec D30); the hybrid arm's is 2.04% and 1.10%.

## Milestone

This is the Fig. 6 control of M3 (blueprint, "Milestones"): the hybrid arm passes 41.5 points more cells than the fixed library at $B = 15$, where the paper has about 33, and the nMSLE ratio is the paper's. Of the other controls, the hybrid arm with random designs has run ([experiments/hybrid-random](../hybrid-random/README.md)); the fixed-library arm with random designs, the fixed-scale BIC arm and the SMC arms have not.

## Outputs

The logs and the manifest are in `runs/fixed/`, and the report in `reports/fig6/` (both local, git-ignored). The contrasts at budgets other than 15 are from `mda.analysis.paired_ratio` and `pass_difference` on the two out dirs, with the report's settings (5,000 world-bootstrap replicates, seed 0).

The arm is published in the snapshot `fixed-library` of the results site, in `web/results/fixed-library/` (blueprint §13, "Publishing"):

```bash
uv run mda-impl report --format png,pdf --out reports/fixed-library --site web/results/fixed-library --title "Figs. 2, 6 and 7: the baselines, the fixed library and random design"
```

- **On the site.** <https://yuta0no.github.io/mda-impl/snapshot.html?s=fixed-library>, The front page draws its results from the newest snapshot, which was this one until [`fixed-random`](../fixed-random/README.md) ("Outputs").
- **What it holds.** 69 files, 3.0 MB: everything of the snapshot `random-design`, with the same numbers, and this arm. New are Fig. 6 with its four contrasts at $B = 15$, the arm's pass rates, each cell's curve, and the error of its fitted constants. The contrasts at the other budgets are on this page alone.
- **Fig. 7 has this arm in one panel.** The fixed library is also a backend of Fig. 7, and its random-design twin has not run, so the arm is drawn among the CMA-ES designs and has no curve among the random ones. The cohort of Fig. 7 is the same 160 cells as before, and its ratio is unchanged.
- **Code.** The report was run at `ad0def7` with a clean tree.
