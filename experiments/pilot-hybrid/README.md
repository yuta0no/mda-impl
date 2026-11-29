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
uv run mda-impl report --fig2a hybrid --fig6 hybrid --out reports/pilot-hybrid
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

Not run yet.
