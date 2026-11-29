# Pilot: hybrid arm

The M2 pilot ([blueprint](../../docs/blueprint.md) §8, "Remaining", and §13). It runs the hybrid arm on 6 worlds × 1 seed with the real API, to measure tokens, cost and how often replies are unusable, and to update [api-cost-estimation.md](../../docs/api-cost-estimation.md) before the 171-cell run.

## Design

- **Arm.** `configs/hybrid.json`, unchanged: `claude-haiku-5-5`, medium effort, structured output, up to 3 attempts per call (D14, D15).
- **Cells.** Seed 0 of six worlds, chosen to cover the range of prompt sizes and outcomes:

  | World | Why |
  | --- | --- |
  | `c0_michaelis_menten` | canonical; Table 1 (RMSLE 0.002 at $B = 15$) |
  | `c8_hill_cooperativity` | canonical, with a nonlinear exponent |
  | `c10_mm_competitive_arrhenius` | compound; Table 1 (0.033) and the cell of Fig. 2b |
  | `c27_pingpong_competitive_arrhenius` | compound, many parameters: large pool forms and long prompts |
  | `c69_fractal_kinetics` | out of library; Table 1 (0.115, a fail), so it should expand often |
  | `c93_fractal_competitive` | out of library, compound |

- **A subset of the full run.** Same arm, out dir (`runs/hybrid`) and cache (`cache/`). The 171-cell run then resumes from these 6 cells and does not pay for them again. So run both from this worktree (`mda-impl-chembench`), whose `runs/` and `cache/` they share.
- **Expected cost.** At most 23 calls per cell, plus retries: under 140 calls. At the one measured call's \$0.0015, about \$0.20. At the estimate's assumed 10,000 output tokens per call, about \$0.70.

## Commands

From the worktree root. `.env` holds the API key (a link to the main checkout's).

```bash
# 1. Token counts of the real prompts (count_tokens: no generation billed)
uv run python tools/llm_check.py count

# 2. The pilot: 6 cells in parallel
uv run mda-impl run --arm hybrid --worlds c0,c8,c10,c27,c69,c93 --seeds 0 --jobs 6

# 3. Totals: calls sent and cached, tokens, cost, per cell and for the run
jq '.runs[-1].llm, (.runs[-1].cells | map_values(.llm))' runs/hybrid/manifest.json

# 4. The report, Fig. 2b's cell included (local only until feat/site is merged)
uv run mda-impl report --fig2a hybrid --worlds c0,c8,c10,c27,c69,c93 --seeds 0 --out reports/pilot-hybrid
```

Once `feat/site` is merged, step 4 gains `--site web/results/pilot-hybrid`, and the snapshot is published through its own PR (blueprint §13, "Publishing").

## To record

- Real prompt tokens from step 1, init and largest expansion, with and without the schema: they replace the stand-in counts in the cost estimate.
- From the manifest: calls per cell, input and output tokens per call (mean and max), cost per cell, and the cost projected to 171 cells.
- Unusable replies: attempts beyond the first, by stop reason or parse error (from the transcripts, `runs/hybrid/<world>/s0.transcript.jsonl`).
- Expansions per cell and pool sizes, against Fig. 2b's pattern (rare expansions, the cap at 6 once the fit is adequate).
- Pass at $B$ = 15, 20 and 25 per cell, for a first look against the paper's 74.9% and 78.4% (not comparable on 6 cells).
- Wall time per cell.

## Results

Run on 2026-11-29 from `exp/chembench` at `d17a289` (`main` after #18), on the shared 48-core machine.

**Prompt tokens** (step 1, `count_tokens`), replacing the stand-in counts:

| Prompt | Tokens | With the schema (D15) | Stand-in, with the schema |
| --- | --- | --- | --- |
| Initialisation, 3 observations | 502 | 927 | 929 |
| Largest expansion, 25 observations and 24 forms | 3,748 | 4,173 | 3,937 |

In the run itself the largest input was 4,526 tokens (`c93`, whose pool holds longer expressions than the tool's).

**Cost.** 6 cells, 0 failed, 30 calls, 89,617 input and 92,149 output tokens: **\$0.055**.

| Cell | Calls | Expansions | Cost | Wall time | Pass at 15 / 20 / 25 | RMSLE at 25 |
| --- | --- | --- | --- | --- | --- | --- |
| `c0_michaelis_menten` | 1 | 0 | \$0.0015 | 20 s | ✓ ✓ ✓ | 0.019 |
| `c8_hill_cooperativity` | 1 | 0 | \$0.0018 | 50 s | ✓ ✓ ✓ | 0.013 |
| `c10_mm_competitive_arrhenius` | 3 | 2 (B = 6, 8) | \$0.0048 | 59 s | ✓ ✓ ✓ | 0.015 |
| `c27_pingpong_competitive_arrhenius` | 6 | 5 | \$0.0114 | 110 s | ✓ ✓ ✓ | 0.015 |
| `c69_fractal_kinetics` | 1 | 0 | \$0.0014 | 25 s | ✓ ✓ ✓ | 0.041 |
| `c93_fractal_competitive` | 18 | 17 | \$0.0342 | 308 s | ✓ ✓ ✓ | 0.031 |

- Per call: 2,987 input tokens on average (max 4,526), 3,072 output tokens, thinking included (median 3,039, max 4,684), 12.9 s latency (max 18.1 s). That is under a third of the 10,000 output tokens the estimate assumed.
- **Unusable replies: none.** All 30 calls ended with `end_turn` on the first attempt; no retry was made.
- **Projection to 171 cells.** Weighting the pilot's two canonical cells (\$0.0016 each) and four compound ones (\$0.0130 on average) by the grid's 27 and 144 cells gives about **\$2**. If every cell made all 23 calls at `c93`'s cost per call (\$0.0019), the ceiling is about \$7.5. Either is well under the \$21 of the estimate.
- **Wall time.** The cells' times follow their number of calls: the LLM's latency dominates. At `--jobs 24` the grid should take well under an hour.

**Behaviour against Fig. 2b and M2.**

- Expansions are rare where the library or the first proposals fit: none after initialisation on `c0`, `c8` and `c69`, two on `c10`. The cap drops to 6 once the fit is adequate and stays there, as in the paper.
- The storyboard cell, `hybrid/c10/0`, looks like the paper's Fig. 2b: a 21-law pool until B = 5, an expansion at B = 6 (+3 retained) whose product-reversible law takes the weight, a second at B = 8 (+5) that brings `mixed_inhibition_arrhenius`, which then holds all of the weight; nMSLE falls from about 1 to 2 × 10⁻⁴ at B = 8 and the pool stays at 6.
- At B = 6 that cell's nMSLE is infinite: its MAP law has a `(C_A - C_P/Keq)` factor, which is negative at some query conditions, so its log rate is undefined. Spec §7 counts this as a failure and drops the cell from cohorts that include B = 6 (Fig. 7's 3..15: 5 of 6 cells). This is the rule working, not a bug.
- `c93_fractal_competitive` passes from B = 15 on (RMSLE 0.031 at 25), yet expands at every update from B = 14 and never drops to cap 6: its predictive-check error $e^*$ stays above $\tau_e = 0.05$ while the held-out RMSLE is below it. It made 18 of the pilot's 30 calls. Out-of-library worlds near the threshold will dominate the cost, but even then a cell costs about 4 cents.
- 6 of 6 cells pass at B = 15, 20 and 25. Six cells say nothing about the paper's 74.9% and 78.4%; the full run will.

The report (step 4) is in `reports/pilot-hybrid/` (local, git-ignored); it will be published as the `pilot-hybrid` snapshot once `feat/site` is merged.
