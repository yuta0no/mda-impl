# Fig. 2: the hybrid arm against the three baselines

The four arms of Fig. 2a on the full grid of 171 cells, and the storyboard of Fig. 2b. The runs behind it are in [experiments/hybrid-full](../hybrid-full/README.md) and [experiments/baselines](../baselines/README.md); this page is about what they show, next to the paper's numbers (spec §8).

## Report

```bash
uv run mda-impl report --format png,pdf --out reports/fig2
```

The defaults are the paper's: the arms `hybrid`, `scilab`, `icl-mda` and `icl-llm`, the budgets 5, 10, 15, 20 and 25, 95% intervals from 5,000 world-bootstrap replicates (seed 0), and paired ratios from the seeds' log-ratios (D19). Every arm has a log for each of the 171 cells, and no cell failed. Run on 2026-11-30 from `exp/chembench`.

## Pass rates

Over all 171 cells, with 95% intervals. A cell passes when the law it ends with has an RMSLE below 0.05.

| Arm | $B = 15$ | $B = 20$ | $B = 25$ | Paper, $B = 20$ and 25 |
| --- | --- | --- | --- | --- |
| Hybrid MDA | 72.5% (63.2 to 81.3) | 80.1% (71.3 to 87.7) | 85.4% (78.4 to 91.8) | 74.9% and 78.4% |
| LLM-AutoSciLab | 25.7% (17.5 to 34.5) | 31.6% (22.2 to 41.5) | 24.6% (16.4 to 32.7) | 15.8% and 15.8% |

| Cells passed | $B = 15$ | $B = 20$ | $B = 25$ |
| --- | --- | --- | --- |
| Hybrid MDA, canonical worlds | 27 of 27 | 27 of 27 | 27 of 27 |
| Hybrid MDA, out-of-library worlds | 97 of 144 | 110 of 144 | 119 of 144 |
| LLM-AutoSciLab, canonical worlds | 15 of 27 | 17 of 27 | 17 of 27 |
| LLM-AutoSciLab, out-of-library worlds | 29 of 144 | 37 of 144 | 25 of 144 |

- **Both arms pass more cells here than in the paper.** The hybrid arm is 5 and 7 points above it. LLM-AutoSciLab is 16 and 9 points above it, and the paper's 15.8% is below our interval at both budgets.
- **The gap between the two arms is close to the paper's at $B = 25$ and smaller at $B = 20$:** 61 points at 25 (the paper has 63) and 49 at 20 (59).
- LLM-AutoSciLab passes fewer cells at $B = 25$ than at $B = 20$. Its budgets are independent runs ([baselines](../baselines/README.md), "What the baselines submitted").
- The ICL arms have no pass rate: they submit forecasts, not a law.

## Predictive error (Fig. 2a)

nMSLE on each cell's 60 query conditions. Seeds are averaged within a world, and worlds combined by a geometric mean.

| Budget | Hybrid MDA | LLM-AutoSciLab | ICL (+MDA design) | ICL (+LLM design) |
| --- | --- | --- | --- | --- |
| $B = 5$ | 0.186 (0.0847 to 0.396) | 0.453 (0.260 to 0.794) | 0.284 (0.144 to 0.468) | 0.370 (0.170 to 0.708) |
| $B = 10$ | 0.00747 (0.00326 to 0.0173) | 0.291 (0.125 to 0.700) | 0.188 (0.0879 to 0.349) | 0.0681 (0.0329 to 0.133) |
| $B = 15$ | 0.00240 (0.00121 to 0.00480) | 0.174 (0.0760 to 0.404) | 0.221 (0.136 to 0.360) | 0.0348 (0.0161 to 0.0737) |
| $B = 20$ | 0.00113 (0.000617 to 0.00223) | 0.0904 (0.0372 to 0.221) | 0.304 (0.198 to 0.466) | 0.0309 (0.0144 to 0.0666) |
| $B = 25$ | 0.000763 (0.000445 to 0.00138) | 0.281 (0.122 to 0.653) | 0.232 (0.137 to 0.374) | 0.0173 (0.00847 to 0.0355) |

**Cohort.** 146 of the 171 cells, in 56 worlds: the cells where every arm has a finite nMSLE at each of the five budgets. This is the paper's rule; its own cohort is 115 cells in 54 worlds.

- 25 cells are left out: 23 by LLM-AutoSciLab, 2 by the hybrid arm and 2 by ICL (+LLM design), two of them by two arms at once.
- 39 worlds keep all three seeds, 12 keep two and 5 keep one. `c71_coop_inhibition` keeps none.

**What the curves show.**

- **The hybrid arm has the lowest error at every budget.** From $B = 10$ on, its interval is below every baseline's. At $B = 5$ the four intervals overlap.
- **Its error falls by a factor of about 240 from $B = 5$ to 25.** ICL (+LLM design) falls by a factor of 21, and ends 23 times above the hybrid arm.
- **ICL (+MDA design) does not improve with more observations:** 0.28 at $B = 5$ and 0.23 at $B = 25$, with intervals that overlap throughout. From $B = 15$ on its interval is above that of ICL on the LLM's own designs.
- **LLM-AutoSciLab is lowest at $B = 20$** and back to 0.28 at $B = 25$, about 370 times the hybrid arm's error.

## The hybrid arm against LLM-AutoSciLab

The paired nMSLE ratio, hybrid over LLM-AutoSciLab, on the cells where both are finite at that budget. These are the two contrasts the paper gives a number for (App. B.4).

| Budget | Ours | Cells | Paper |
| --- | --- | --- | --- |
| $B = 20$ | 0.0171 (0.00713 to 0.0405) | 164 | 0.00624 (0.00263 to 0.0158) |
| $B = 25$ | 0.00455 (0.00207 to 0.0101) | 169 | 0.00351 (0.00152 to 0.00830) |

- At $B = 25$ the two agree: the paper's ratio is inside our interval, and ours inside the paper's.
- At $B = 20$ ours is 2.7 times the paper's. Each estimate is just outside the other's interval, and the two intervals overlap. This is the budget at which our LLM-AutoSciLab does best.

## Against the paper

**What agrees.**

- The hybrid arm is far more sample-efficient than LLM-AutoSciLab and both ICL arms, the claim of Fig. 2a.
- Its error is between a few thousandths and two hundredths of LLM-AutoSciLab's at $B = 20$ and 25.
- ICL forecasts better from the LLM's own designs than from MDA's.
- The storyboard cell of Fig. 2b follows the paper's pattern (below).

**What differs.**

- The hybrid arm passes 5 to 7 points more cells.
- LLM-AutoSciLab is stronger here: it passes 32% and 25% of the cells against 15.8%, and can be evaluated at every budget in 148 cells against 115. So our cohort is larger, 146 cells against 115.
- The paper calls the gap between the two ICL arms slight. Here ICL (+LLM design) has 13 times less error at $B = 25$.

**What could explain the differences.** None of these has been tested.

- The LLM is Claude Haiku 5.5 here and GPT-5.6-Luna in the paper, in every arm.
- The paper's corrected LLM-AutoSciLab is not published. Ours is the public code with the common-validation selector rebuilt from the paper's description (blueprint §12).
- The ICL design prompt is ours, since the paper has none for ChemBench (spec D16). The LLM's designs change few inputs at a time, where MDA's move all seven at once ([baselines](../baselines/README.md), "What the baselines submitted"), which may be what an in-context forecaster reads best. The paper offers the same reading of its smaller gap: designs that tell executable models apart need not be the most useful examples for an in-context predictor (App. B.4).

## Posterior storyboard (Fig. 2b)

The cell is `c10_mm_competitive_arrhenius` seed 0 of the hybrid arm, unchanged since the [pilot](../pilot-hybrid/README.md): a pool of 21 laws until $B = 5$, expansions at $B = 6$ (3 new laws kept) and $B = 8$ (5 kept), after which one law holds all of the weight and the pool stays at 6.

## Milestone

This is the Fig. 2 part of M3 (blueprint, "Milestones"): the ICL arms and LLM-AutoSciLab are worse than MDA, as the paper has it. The baseline's pass rate is not the paper's 16% but 32% and 25%. The controls of Figs. 6 and 7 (the fixed-library, random-design, fixed-scale and SMC arms) are not in this report: `runs/` holds the four arms of Fig. 2a alone.

## Outputs

The report is in `reports/fig2/` (local, git-ignored), and it is published as the snapshot `fig2` of the results site, in `web/results/fig2/` (blueprint §13, "Publishing"):

```bash
uv run mda-impl report --format png,pdf --out reports/fig2 --site web/results/fig2 --title "Fig. 2: hybrid MDA and the three baselines"
```

- **On the site.** <https://yuta0no.github.io/mda-impl/snapshot.html?s=fig2>, The front page draws its results from the newest snapshot, which was this one until [`random-design`](../hybrid-random/README.md) ("Outputs").
- **What it holds.** 67 files, 1.9 MB: the report's numbers as JSON, the 57 worlds' curves and storyboards, and the six static figures. No raw log, transcript or reply is in it.
- **The same numbers.** The snapshot is the report above run again, at `6ac6235` with a clean tree, after `main` (with `feat/site`) was merged into this branch. Every number on this page is unchanged.
