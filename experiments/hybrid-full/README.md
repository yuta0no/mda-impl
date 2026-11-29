# Full run: hybrid arm

The 171-cell run of the primary arm, milestone M2 ([blueprint](../../docs/blueprint.md) §8 and "Milestones"). It resumed from the 6 cells of the [pilot](../pilot-hybrid/README.md), which were not run or paid for again.

## Run

- **Arm.** `configs/hybrid.json`, unchanged: `claude-haiku-5-5`, medium effort, structured output, up to 3 attempts per call.
- **Grid.** All 57 worlds × seeds 0, 1, 2. Out dir `runs/hybrid`, reply cache `cache/`, in the `mda-impl-chembench` worktree.
- **Code.** `exp/chembench` at `da35539` for the 165 cells of this run, with a clean tree; the pilot's 6 cells ran at `41f353b`. The arm's hash is `95e0b883fd88…` in both.
- **When.** 2026-11-29, 22:42 to 23:00 UTC, on the shared 48-core machine.

```bash
uv run mda-impl run --arm hybrid --jobs 24      # 165 cells run, 6 skipped
uv run mda-impl report --fig2a hybrid --out reports/hybrid-full
```

## Cost and time

| | This run (165 cells) | With the pilot (171 cells) |
| --- | --- | --- |
| Cells failed | 0 | 0 |
| LLM calls sent | 965 | 995 |
| Input tokens | 2,937,497 | 3,027,114 |
| Output tokens, thinking included | 3,151,718 | 3,243,867 |
| API cost | \$1.87 | **\$1.92** |
| Wall time, `--jobs 24` | 18 min 8 s | |

- **Unusable replies: none.** Every one of the 995 calls ended normally on its first attempt; no retry was made.
- **Calls per cell.** 5.8 on average, with a median of 3 and a maximum of 21 (the limit is 23). 51 cells made the initialisation call alone, and 5 made 20 calls or more.
- **Per call.** About 3,040 input and 3,260 output tokens, as in the pilot. The pilot's projection of about \$2 for the grid held.
- **Per cell.** 67 s at the median and 474 s at most, following the number of calls: the LLM's latency is most of it.

## Pass rates

Over all 171 cells, with 95% world-bootstrap intervals (spec §7):

| Budget | Passed | Pass rate | Canonical worlds | Out-of-library worlds | Paper |
| --- | --- | --- | --- | --- | --- |
| $B = 15$ | 124 | 72.5% (63.2 to 81.3) | 27 of 27 | 97 of 144 | not reported |
| $B = 20$ | 137 | 80.1% (71.3 to 87.7) | 27 of 27 | 110 of 144 | 74.9% |
| $B = 25$ | 146 | 85.4% (78.4 to 91.8) | 27 of 27 | 119 of 144 | 78.4% |

- Ours is above the paper's at both budgets, by 5 and 7 points. The paper's 74.9% is inside our interval at $B = 20$, and its 78.4% is at the lower end of ours at $B = 25$. The LLM differs (Claude Haiku 5.5 here, GPT-5.6-Luna there), so the digits were not expected to match (blueprint, "Milestones").
- Every canonical cell passes at each budget, as in the fixed-library arm (M1).
- The 25 cells that fail at $B = 25$ are in 16 of the 48 out-of-library worlds. Two worlds fail in all three seeds: `c39_hill_competitive_arrhenius` and `c61_sinh_product_arrhenius`.

## Predictive error

nMSLE on the cells where the hybrid arm is finite at every budget of Fig. 2a: 169 of 171 cells, in 57 worlds. This is **not the paper's cohort** (115 cells in 54 worlds), which is defined by where LLM-AutoSciLab can be evaluated; it will be once the SciLab arm has run.

| Budget | nMSLE | 95% interval |
| --- | --- | --- |
| $B = 5$ | 0.218 | 0.101 to 0.437 |
| $B = 10$ | 0.00818 | 0.00362 to 0.0179 |
| $B = 15$ | 0.00240 | 0.00122 to 0.00484 |
| $B = 20$ | 0.00113 | 0.000624 to 0.00218 |
| $B = 25$ | 0.000774 | 0.000448 to 0.00140 |

The two cells left out have a law that cannot be evaluated on the query set at one budget (spec §7): `c61_sinh_product_arrhenius` seed 1 at $B = 15$ and `c90_ordered_bi_bi_noncomp` seed 1 at $B = 5$.

## Pool behaviour

- **Expansions are rare where the fit is adequate.** 51 cells never expand after the initialisation, and half of the cells expand at 2 updates or fewer (4.8 on average).
- **The cap.** At $B = 25$ the pool's cap is 6 in 113 cells, the sign of an adequate fit, and still 24 in 58.
- **The cell of Fig. 2b**, `c10_mm_competitive_arrhenius` seed 0, is the pilot's: expansions at $B = 6$ (+3 laws kept) and $B = 8$ (+5), after which one law holds all of the weight and the pool stays at 6.

## Outputs

The report is in `reports/hybrid-full/` (local, git-ignored). It will be published as a snapshot of the results site once `feat/site` is merged (blueprint §13, "Publishing"):

```bash
uv run mda-impl report --fig2a hybrid --site web/results/hybrid-full --title "Hybrid arm, full grid"
```
