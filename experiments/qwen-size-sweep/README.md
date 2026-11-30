# Model-size sweep: the hybrid arm on Qwen3.5-4B, 9B and 27B

The hybrid arm with a local model in place of Claude, on three sizes of one model family, to see how MDA's results depend on the LLM's ability. This is beyond the paper ([blueprint](../../docs/blueprint.md) §15). Each arm ran on the full grid of 171 cells, and no cell failed.

**The pass rate rises with the model's size.** At $B = 25$ the three sizes pass 48.0%, 51.5% and 71.9% of the cells. The same arm on Claude Haiku 5.5 passes 85.4% ([experiments/hybrid-full](../hybrid-full/README.md)), and the fixed library, which makes no LLM call, 31.6% ([experiments/fixed](../fixed/README.md)).

## Setup

- **Arms.** `configs/hybrid-qwen3.5-4b.json`, `hybrid-qwen3.5-9b.json` and `hybrid-qwen3.5-27b.json`: the hybrid arm of [experiments/hybrid-full](../hybrid-full/README.md) with `llm_provider` `"vllm"`, the model, and `llm_max_tokens` 32,000. Their hashes are `5428d0beec5e…`, `30bfcadb2d2e…` and `8967e8ef714c…`.
- **Models.** `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B` and `Qwen/Qwen3.5-27B` from Hugging Face, at the snapshots `851bf6e8…`, `c2022362…` and `81a287ca…`: one generation of one family, each at full precision, so that the arms differ in size alone. Each is served by vLLM 0.34.0 on one H200 of the hx2 cluster, with `--reasoning-parser qwen3`.
- **Thinking.** On, the model's default. Qwen3.5 has no effort levels, so `llm_effort` keeps its default (blueprint §15).
- **Sampling.** Temperature 1.0, top-p 0.95 and top-k 20, the values Qwen3.8-27B ships. The client sends no sampling parameter, and the three repositories ship different defaults: the 27B a temperature of 0.6, the 4B and 9B none. So every server is started with the same `--override-generation-config`, which `job.sbatch` holds. The reply cache's key does not hold these values: after changing them, start from an empty cache.
- **Grid.** All 57 worlds × seeds 0, 1, 2, to $B = 25$ as the hybrid arm. Out dirs `runs/<arm>`, reply cache `cache/`.
- **The arms beside them.** The hybrid arm on Claude Haiku 5.5 (`configs/hybrid.json`, medium effort, at most 16,000 output tokens) and the fixed-library arm, each on the same 171 cells. Claude differs from the three in more than size: another family, another setting of the thinking, and half the room for a reply.

## Run

Each arm is one Slurm job with a GPU of its own, so the three run side by side. From the repository root:

```bash
experiments/qwen-size-sweep/submit.sh    # jobs 1854764 to 1854766: 171 cells each, none skipped
```

- **Code.** `exp/chembench` at `e6a52ba`, with a clean tree, for the three jobs.
- **When.** 2026-11-30, 17:44 to 21:14 UTC. The servers were ready 75 to 90 s after the jobs started. The 4B's cells ended at 20:00, the 9B's at 20:07 and the 27B's at 21:14.
- **No pilot through Slurm.** The grid was submitted once, in full. The [timing pilot](#timing-pilot) had run the six pilot worlds before, into an out dir and a cache of its own, so the jobs ran those cells again.
- **What a job does** (`job.sbatch`). It reads the model from the arm file, starts `vllm serve` for it on a free port of its node, waits until the server answers, runs `mda-impl run --arm <arm>` against it with the options given to `submit.sh`, and stops the server. Its exit status is that of `mda-impl run`. A server that dies, or is not ready after 20 minutes, fails the job before any cell runs.
- **Resources.** One GPU, 16 cores, 64 GB and at most 12 hours, on the `gpu` partition, with 32 cells in flight. A worker waits for the server nearly all the time, so there are more workers than cores. `MDA_JOBS` sets another number of cells, and sbatch's own variables another request, such as `SBATCH_TIMELIMIT`.
- **Resuming.** Cells already done are skipped and every reply is cached, so submitting again resumes each arm's grid. `ARMS=hybrid-qwen3.5-4b experiments/qwen-size-sweep/submit.sh` submits one arm, and the options of `mda-impl run` choose a part of the grid, such as `--worlds c0,c8,c10,c27,c69,c93 --seeds 0`.
- **Logs.** `runs/slurm/mda-<arm>-<job ID>.log` is the job's, with the commit, whether the tree was clean, the vLLM version, the sampling and the model's snapshot. Beside it, `.vllm.log` is the server's.
- **Before the first job.** vLLM is installed apart from the project, with `uv tool install vllm==0.34.0`, and the models are downloaded with `hf download <model>`. The servers run offline, so a model that is not in the Hugging Face cache fails its job.

## Cost and time

| | Qwen3.5-4B | Qwen3.5-9B | Qwen3.5-27B | Claude Haiku 5.5 |
| --- | --- | --- | --- | --- |
| Cells failed | 0 | 0 | 0 | 0 |
| LLM calls sent | 2,238 | 2,119 | 1,381 | 995 |
| Calls per cell: mean, median, most | 13.1, 19, 23 | 12.4, 16, 22 | 8.1, 6, 22 | 5.8, 3, 21 |
| Cells with the initialisation call alone | 44 | 44 | 48 | 51 |
| Cells with 20 calls or more | 81 | 61 | 22 | 5 |
| Input tokens | 5,284,919 | 5,225,024 | 3,442,810 | 3,027,114 |
| Output tokens, thinking included | 29,308,735 | 24,744,656 | 14,018,900 | 3,243,867 |
| Output tokens per call | 13,096 | 11,678 | 10,151 | 3,260 |
| Replies cut at the cap | 3 | 1 | 0 | 0 |
| Wall time | 2 h 15 min | 2 h 21 min | 3 h 28 min | 18 min for 165 cells |
| API cost | none | none | none | \$1.92 |

- **The smaller the model, the more calls and the more tokens per call.** The 4B made 1.6 times the calls of the 27B, and 2.2 times those of Claude. Each Qwen reply is three to four times as long as Claude's, thinking included.
- **Replies cut at 32,000 tokens: four.** Three expansion replies of the 4B and one initialisation reply of the 9B. Each was asked again once, and that reply ended normally. Every other reply ended normally on its first attempt, and held a list of laws.
- **The cap of 32,000 was needed.** 291 replies of the 4B (13%), 85 of the 9B (4%) and 5 of the 27B were longer than 16,000 tokens, the default cap. The 27B's longest was 18,583.
- **Per cell.** 1,937, 1,795 and 1,264 s at the median, and 2,586, 2,682 and 5,378 s at most. A worker's own work, fits and designs, took 32, 38 and 31 s per cell on average. The rest is the server's.
- **Per reply.** 101, 116 and 232 s at the median, at 127, 104 and 42 tokens/s. On average 27.7, 27.5 and 25.8 requests were in flight, and the servers generated 3,630, 2,928 and 1,122 tokens/s in all.
- **Servers.** Each answered every request: no error in a server's log.

## Replies

A law of a reply is invalid when it does not compile (`mda.hypothesis.parse_hypotheses`), and is dropped. A reply is used as long as it holds a list of laws, even when none of them is valid (spec D14).

| | Qwen3.5-4B | Qwen3.5-9B | Qwen3.5-27B | Claude Haiku 5.5 |
| --- | --- | --- | --- | --- |
| Laws in the replies | 14,559 | 13,659 | 9,312 | 6,920 |
| Invalid laws | 3,889 (26.7%) | 2,067 (15.1%) | 82 (0.9%) | 20 (0.3%) |
| Replies with an invalid law | 1,090 of 2,235 (48.8%) | 704 of 2,118 (33.2%) | 45 of 1,381 (3.3%) | 19 of 995 (1.9%) |
| Replies with more laws than asked for | 105 | 2 | 0 | 0 |
| Replies with fewer | 1 | 17 | 0 | 75 |
| Cells whose initialisation reply has no valid law | 19 | 2 | 0 | 0 |
| Laws added at the initialisation, of 12 | 9.6 | 11.3 | 11.8 | 11.6 |
| Laws added per expansion, of 6 | 4.31 | 4.92 | 5.94 | 5.96 |
| Expansions that add no law | 360 of 2,064 (17.4%) | 196 of 1,947 (10.1%) | 6 of 1,210 (0.5%) | 0 of 824 |

- **A quarter of the 4B's laws do not compile, and under 1% of the 27B's.** The two commonest faults are the same at every size. One is an input declared as a parameter, `Enz` in most cases (1,800, 831 and 20 laws). The other is a name that is not declared, such as `kcat`, or `CA` for `C_A` (1,320, 755 and 32).
- **In 19 cells the 4B starts from the seed library alone.** Its initialisation reply held 12 or 13 laws, none valid, so nothing was added and nothing was asked again.
- **The 27B's replies are as well formed as Claude's.** Under 1% of the laws of either are invalid, and an expansion adds 5.94 and 5.96 laws of the 6 asked for. Faults of form do not explain the 27B's lower pass rate.
- **Laws added** are the valid laws of a reply that are not in the pool already, at most the number asked for.

## Pass rates

Over all 171 cells, with 95% world-bootstrap intervals (spec §7): the cells passed, and their share.

| Budget | Qwen3.5-4B | Qwen3.5-9B | Qwen3.5-27B | Claude Haiku 5.5 | Fixed library |
| --- | --- | --- | --- | --- | --- |
| $B = 15$ | 67, 39.2% (28.1 to 50.9) | 75, 43.9% (31.6 to 56.1) | 96, 56.1% (45.6 to 66.7) | 124, 72.5% (63.2 to 81.3) | 53, 31.0% (19.3 to 43.3) |
| $B = 20$ | 75, 43.9% (32.2 to 56.1) | 83, 48.5% (36.8 to 60.2) | 112, 65.5% (55.0 to 75.4) | 137, 80.1% (71.3 to 87.7) | 54, 31.6% (19.3 to 43.9) |
| $B = 25$ | **82, 48.0% (35.7 to 60.2)** | **88, 51.5% (40.4 to 62.6)** | **123, 71.9% (62.6 to 80.1)** | 146, 85.4% (78.4 to 91.8) | 54, 31.6% (19.3 to 43.9) |

- **The canonical worlds do not depend on the model.** Each arm passes the 27 canonical cells at $B = 20$ and 25. At $B = 15$ the 27B fails one, `c8_hill_cooperativity` seed 2, with an RMSLE of 0.051 against the threshold of 0.05.
- **The whole difference is in the out-of-library worlds.** Of their 144 cells, at $B = 15$, 20 and 25: the 4B passes 40, 48 and 55, the 9B 48, 56 and 61, the 27B 70, 85 and 96, Claude 97, 110 and 119, and the fixed library 26, 27 and 27.

The paired differences between two arms on the same cells, in points:

| Budget | 9B − 4B | 27B − 9B | 27B − 4B |
| --- | --- | --- | --- |
| $B = 15$ | +4.7 (−1.2 to +11.1) | +12.3 (+1.8 to +22.2) | +17.0 (+7.6 to +26.3) |
| $B = 20$ | +4.7 (+0.0 to +9.9) | +17.0 (+7.0 to +27.5) | +21.6 (+12.3 to +31.6) |
| $B = 25$ | +3.5 (−2.3 to +9.4) | +20.5 (+11.1 to +29.8) | +24.0 (+14.0 to +33.9) |

| Budget | 4B − Claude | 9B − Claude | 27B − Claude |
| --- | --- | --- | --- |
| $B = 15$ | −33.3 (−43.9 to −22.8) | −28.7 (−39.2 to −18.1) | −16.4 (−26.3 to −7.0) |
| $B = 20$ | −36.3 (−48.0 to −24.0) | −31.6 (−43.3 to −19.9) | −14.6 (−24.6 to −5.3) |
| $B = 25$ | −37.4 (−49.7 to −25.7) | −33.9 (−45.0 to −22.8) | −13.5 (−22.2 to −4.7) |

| Budget | 4B − fixed | 9B − fixed | 27B − fixed | Claude − fixed |
| --- | --- | --- | --- | --- |
| $B = 15$ | +8.2 (+2.3 to +14.6) | +12.9 (+5.8 to +21.1) | +25.1 (+15.8 to +34.5) | +41.5 (+31.0 to +52.6) |
| $B = 20$ | +12.3 (+5.8 to +19.9) | +17.0 (+9.4 to +25.7) | +33.9 (+24.0 to +43.9) | +48.5 (+36.8 to +60.2) |
| $B = 25$ | +16.4 (+8.2 to +25.7) | +19.9 (+12.3 to +28.7) | +40.4 (+30.4 to +50.9) | +53.8 (+42.1 to +65.5) |

- **The step from the 9B to the 27B is the large one:** 12.3 to 20.5 points, with each interval above 0. From the 4B to the 9B it is 3.5 to 4.7 points, and each interval reaches 0.
- **The 27B stays below Claude,** by 13.5 to 16.4 points, with each interval below 0. The gap narrows as the budget grows, while that of the two smaller models widens.
- **Every size beats the fixed library.** Even the 4B passes 16 points more cells at $B = 25$. At that budget each Qwen arm passes every cell the fixed library passes, and 28, 34 and 69 more.
- **The arms are not nested.** At $B = 25$ the 27B passes 11 cells that Claude fails, and Claude 34 that the 27B fails; 14 cells pass under neither. The 4B passes 8 cells that the 27B fails, and the 9B 10.
- **Worlds that fail in all three seeds at $B = 25$:** 26 with the 4B, 19 with the 9B, 5 with the 27B and 2 with Claude, of the fixed library's 39. The 27B's five are `c39_hill_competitive_arrhenius`, `c71_coop_inhibition`, `c78_allosteric_act_arrhenius`, `c89_ordered_bi_bi_competitive` and `c93_fractal_competitive`. `c39` fails in every seed under each of the five arms.

## Predictive error

nMSLE on the 164 cells, in 57 worlds, where the three arms, Claude and the fixed library are finite at every budget of Fig. 2a. This is not the paper's cohort, which LLM-AutoSciLab defines (spec §7).

| Budget | Qwen3.5-4B | Qwen3.5-9B | Qwen3.5-27B | Claude Haiku 5.5 | Fixed library |
| --- | --- | --- | --- | --- | --- |
| $B = 5$ | 0.117 (0.0483 to 0.260) | 0.128 (0.0554 to 0.273) | 0.134 (0.0598 to 0.294) | 0.222 (0.103 to 0.445) | 0.0862 (0.0365 to 0.193) |
| $B = 10$ | 0.0175 (0.00715 to 0.0416) | 0.0170 (0.00690 to 0.0413) | 0.0156 (0.00644 to 0.0363) | 0.00822 (0.00364 to 0.0180) | 0.0231 (0.00883 to 0.0578) |
| $B = 15$ | 0.0108 (0.00460 to 0.0253) | 0.00753 (0.00330 to 0.0172) | 0.00454 (0.00211 to 0.00991) | 0.00229 (0.00117 to 0.00463) | 0.0216 (0.00856 to 0.0526) |
| $B = 20$ | 0.00844 (0.00357 to 0.0201) | 0.00504 (0.00227 to 0.0113) | 0.00190 (0.000953 to 0.00380) | 0.00108 (0.000604 to 0.00204) | 0.0199 (0.00766 to 0.0496) |
| $B = 25$ | 0.00627 (0.00263 to 0.0150) | 0.00360 (0.00165 to 0.00811) | 0.00140 (0.000703 to 0.00280) | 0.000736 (0.000434 to 0.00128) | 0.0197 (0.00746 to 0.0498) |

The paired nMSLE ratios, on the cells where both arms are finite at that budget, 169 to 171 of them:

| Budget | 4B / Claude | 9B / Claude | 27B / Claude | 27B / 9B | 9B / 4B |
| --- | --- | --- | --- | --- | --- |
| $B = 5$ | 0.708 (0.456 to 1.10) | 0.806 (0.479 to 1.36) | 0.799 (0.480 to 1.33) | 0.971 (0.636 to 1.46) | 1.15 (0.803 to 1.67) |
| $B = 10$ | 4.23 (2.40 to 7.45) | 3.50 (1.82 to 6.70) | 2.05 (1.20 to 3.56) | 0.595 (0.361 to 0.986) | 0.802 (0.538 to 1.18) |
| $B = 15$ | 7.64 (3.63 to 15.8) | 5.32 (2.57 to 10.6) | 1.75 (0.995 to 3.18) | 0.329 (0.181 to 0.595) | 0.704 (0.472 to 1.03) |
| $B = 20$ | 9.25 (4.12 to 20.4) | 5.30 (2.61 to 10.9) | 1.49 (0.859 to 2.67) | 0.281 (0.160 to 0.486) | 0.573 (0.390 to 0.823) |
| $B = 25$ | 8.60 (4.01 to 18.1) | 4.63 (2.42 to 9.02) | 1.27 (0.763 to 2.11) | 0.274 (0.159 to 0.490) | 0.516 (0.329 to 0.789) |

- **At $B = 5$ the models do not differ.** Only two conditions have been chosen by then, and each interval includes 1.
- **The two smaller models end with several times Claude's error:** 8.6 and 4.6 times at $B = 25$, with intervals above 1 from $B = 10$ on.
- **The 27B's error is close to Claude's late in the run.** It is twice Claude's at $B = 10$, and from $B = 15$ on the interval includes 1, with a ratio of 1.27 at $B = 25$. Its pass rate is still 13.5 points lower there.
- **The order of the sizes holds for the error too.** The 27B has about a quarter of the 9B's error from $B = 20$ on, and the 9B about half of the 4B's, with intervals below 1.
- **Against the fixed library** at $B = 15$ the ratios are 0.409 (0.251 to 0.632) for the 4B, 0.290 (0.157 to 0.500) for the 9B and 0.0955 (0.0506 to 0.176) for the 27B. Claude's is 0.0546 (0.0274 to 0.109).
- **Cells left out of the cohort,** each with a law that cannot be evaluated on the query set at one budget: three of the 4B, two of the 9B, one of the 27B and two of Claude, seven cells in all. The fixed library has none.
- **The constants of the true form** in the 27 canonical cells do not depend on the model either. At $B = 25$ the median error of a fitted constant is 1.46%, 1.54% and 1.47%, and 1.10% for Claude.

## Pool behaviour

| | Qwen3.5-4B | Qwen3.5-9B | Qwen3.5-27B | Claude Haiku 5.5 |
| --- | --- | --- | --- | --- |
| Expansions per cell, on average | 12.1 | 11.4 | 7.1 | 4.8 |
| Cells that never expand | 44 | 45 | 48 | 51 |
| Cells whose cap is 6 at $B = 25$ | 65 | 66 | 102 | 113 |
| Cells whose best law at $B = 25$ is the LLM's | 72 | 109 | 138 | 143 |
| Cells passed at $B = 25$ with a law of the LLM's | 35 of 82 | 51 of 88 | 92 of 123 | 120 of 146 |

- **A smaller model expands more often and settles less often.** The cap drops to 6 once the fit is adequate. It has done so by $B = 25$ in 65 cells with the 4B and in 102 with the 27B.
- **44 to 51 cells never expand, whatever the model.** Their pool fits from the initialisation on.
- **The best law** is the one with the largest weight. With the 4B it is a seed law in 99 of the 171 cells at $B = 25$. With the 27B it is a law the model proposed in 138, and with Claude in 143.
- **The cell of Fig. 2b,** `c10_mm_competitive_arrhenius` seed 0. The 27B expands once, at $B = 6$, keeps one new law, which holds from then on, and passes from $B = 15$ with an RMSLE of 0.012 at $B = 25$. The 4B and the 9B expand 20 times each, never pass, and end on the seed library's Arrhenius law with an RMSLE of 0.35 and 0.32. Claude expanded twice, at $B = 6$ and 8.

## What the sweep does not show

- **One run per arm.** A cell was run once, with replies sampled at temperature 1.0. The spread between the three seeds of a world therefore holds the model's sampling as well as the agent's own randomness, and the intervals are over worlds alone.
- **Format and chemistry are not told apart for the two smaller models.** They lose laws to faults of form, such as `Enz` declared as a parameter, before any is fitted. How much of their gap would remain with those faults repaired was not tested. The 27B has almost none ([Replies](#replies)).
- **Claude is not a fourth size.** It differs in family, in the setting of its thinking and in the room for a reply (Setup).

## Timing pilot

On 2026-11-30, 15:25 to 17:13 UTC, before the batch scripts existed: the six worlds of the hybrid pilot with seed 0, each arm in turn with its model alone on one H200 and 6 cells in flight. It ran from an uncommitted tree, into `runs/timing-pilot` with a reply cache of its own. It sized the runs and is not part of them: the jobs ran these cells again.

| | Qwen3.5-4B | Qwen3.5-9B | Qwen3.5-27B |
| --- | --- | --- | --- |
| Cells failed | 0 | 0 | 0 |
| LLM calls sent | 68 | 66 | 47 |
| Calls in `c0`, `c8`, `c10`, `c27`, `c69`, `c93` | 1, 1, 21, 21, 3, 21 | 1, 1, 21, 21, 1, 21 | 1, 1, 5, 18, 2, 20 |
| Input tokens | 158,243 | 156,823 | 120,293 |
| Output tokens, thinking included | 920,900 | 750,814 | 502,420 |
| Output tokens per call | 13,543 | 11,376 | 10,690 |
| Largest reply, in tokens | 18,537 | 15,263 | 16,503 |
| Tokens/s per request | 253 | 179 | 63 |
| Wall time | 19 min 49 s | 24 min 3 s | 57 min 16 s |

- **Unusable replies: none.** Each of the 181 calls ended normally on its first attempt. Replies of more than 16,000 tokens, the default cap, came from the 4B and the 27B, so the cap of 32,000 was needed.
- **Calls per cell.** The 4B and the 9B expanded at nearly every step in three of the four compound worlds, with 21 calls of a possible 23. Claude Haiku 5.5 made 5.8 calls per cell over the full grid ([hybrid-full](../hybrid-full/README.md)).
- **Per cell.** A worker's own work, fits and designs, took 23 to 36 s per cell on average. The rest of a cell's time is the server's.

After each arm's cells, its server was given 16, 32 and 48 requests at once, each the largest expansion prompt cut after 1,200 output tokens:

| Tokens/s per request (all requests together) | Qwen3.5-4B | Qwen3.5-9B | Qwen3.5-27B |
| --- | --- | --- | --- |
| 16 at once | 211 (3,376) | 154 (2,469) | 57 (910) |
| 32 at once | 173 (5,547) | 128 (4,112) | 51 (1,632) |
| 48 at once | 140 (6,706) | 106 (5,068) | 44 (2,093) |

**Projection to 171 cells.** As in the hybrid pilot, the two canonical cells and the four compound ones are weighted by the grid's 27 and 144 cells. The time is the projected output tokens at the speed measured for that many requests, shared among that many cells, plus the workers' own work. No run was made with more than 6 cells in flight, and four compound worlds are a small sample, so these are estimates.

| | Qwen3.5-4B | Qwen3.5-9B | Qwen3.5-27B |
| --- | --- | --- | --- |
| Calls | 2,403 | 2,331 | 1,647 |
| Output tokens | 32.6 M | 26.5 M | 17.6 M |
| Time with 16 cells in flight | 2.8 h | 3.1 h | 5.5 h |
| Time with 32 cells in flight | 1.7 h | 1.8 h | 3.1 h |
| Time with 48 cells in flight | 1.4 h | 1.5 h | 2.4 h |

**Against the runs,** with 32 cells in flight:

| | Qwen3.5-4B | Qwen3.5-9B | Qwen3.5-27B |
| --- | --- | --- | --- |
| Calls, projected and made | 2,403 and 2,238 | 2,331 and 2,119 | 1,647 and 1,381 |
| Output tokens | 32.6 M and 29.3 M | 26.5 M and 24.7 M | 17.6 M and 14.0 M |
| Time | 1.7 h and 2.2 h | 1.8 h and 2.3 h | 3.1 h and 3.5 h |
| Tokens/s, all requests together | 5,547 and 3,630 | 4,112 and 2,928 | 1,632 and 1,122 |

- **Fewer calls, and more time.** The runs made 7 to 16% fewer calls than projected and took 12 to 32% longer.
- **The servers were slower than the test of 32 requests.** They generated about two thirds of its tokens per second, with 26 to 28 requests in flight on average and not 32.
- **Why was not tested.** The test's requests were cut after 1,200 output tokens, and a real reply runs to 10,000 and more.

## Outputs

On the hx2 cluster, all local and git-ignored: the logs, transcripts and manifests in `runs/<arm>/`, the jobs' and servers' logs in `runs/slurm/`, and the report in `reports/qwen-size-sweep/`.

- **The other arms.** The out dirs of the Claude arm, the fixed library and the other arms were copied into `runs/` from the `mda-impl-chembench` worktree on the shared 48-core machine, where they ran.
- **The contrasts.** The paired differences and ratios between the sizes, to Claude and to the fixed library are from `mda.analysis.pass_difference` and `paired_ratio` on the out dirs, with the report's settings (5,000 world-bootstrap replicates, seed 0).
- **The replies.** Counted from the transcripts, `runs/<arm>/<world>/s<seed>.transcript.jsonl`, with `mda.hypothesis.parse_hypotheses`.

The sweep is published in the snapshot `qwen-size-sweep` of the results site, in `web/results/qwen-size-sweep/` (blueprint §13, "Publishing"):

```bash
uv run mda-impl report --llms hybrid,hybrid-qwen3.5-27b,hybrid-qwen3.5-9b,hybrid-qwen3.5-4b,fixed \
  --format png,pdf --out reports/qwen-size-sweep --site web/results/qwen-size-sweep \
  --title "Figs. 2, 6 and 7, and the hybrid arm on Qwen3.5-4B, 9B and 27B"
```

- **On the site.** <https://yuta0no.github.io/mda-impl/snapshot.html?s=qwen-size-sweep>, once the snapshot is in `main`. It is then the newest, so the front page draws its results from it.
- **A figure of its own.** The sweep is not drawn in the paper's figures. `--llms` adds the LLM figure, `llms.png`: the nMSLE on the 164 cells and the pass rate over the 171, against the budget, with one line per LLM: Claude Haiku 5.5, the three sizes, and the fixed library as the arm with no LLM. Its numbers are those of [Pass rates](#pass-rates) and [Predictive error](#predictive-error). A line is named after the model in its arm's manifest.
- **What else it holds.** 71 files, 4.2 MB: everything of the snapshot `fixed-random`, with the same numbers, and the three arms' pass rates, each cell's curve, and the constants of the true form. Figs. 2a, 2b, 6 and 7 are as they were, and the storyboards are still the Claude arm's.
- **What it does not hold.** The paired differences and ratios of the sweep, and the counts of the replies, are on this page alone.
- **Code.** The report was run at `66dc91a`, the commit of the LLM figure, with a clean tree. The three arms ran at `e6a52ba`.
