# Model-size sweep: the hybrid arm on Qwen3.5-4B, 9B and 27B

The hybrid arm with a local model in place of Claude, on three sizes of one model family, to see how MDA's results depend on the LLM's ability. This is beyond the paper ([blueprint](../../docs/blueprint.md) §15). The runs have not been made: this page holds the setup, the batch scripts that submit them, and the timing pilot that sized them.

## Setup

- **Arms.** `configs/hybrid-qwen3.5-4b.json`, `hybrid-qwen3.5-9b.json` and `hybrid-qwen3.5-27b.json`: the hybrid arm of [experiments/hybrid-full](../hybrid-full/README.md) with `llm_provider` `"vllm"`, the model, and `llm_max_tokens` 32,000. Their hashes are `5428d0beec5e…`, `30bfcadb2d2e…` and `8967e8ef714c…`.
- **Models.** `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B` and `Qwen/Qwen3.5-27B` from Hugging Face, at the snapshots `851bf6e8…`, `c2022362…` and `81a287ca…`: one generation of one family, each at full precision, so that the arms differ in size alone. Each is served by vLLM 0.34.0 on one H200 of the hx2 cluster, with `--reasoning-parser qwen3`.
- **Thinking.** On, the model's default. Qwen3.5 has no effort levels, so `llm_effort` keeps its default (blueprint §15).
- **Sampling.** Temperature 1.0, top-p 0.95 and top-k 20, the values Qwen3.8-27B ships. The client sends no sampling parameter, and the three repositories ship different defaults: the 27B a temperature of 0.6, the 4B and 9B none. So every server is started with the same `--override-generation-config`, which `job.sbatch` holds. The reply cache's key does not hold these values: after changing them, start from an empty cache.
- **Grid.** All 57 worlds × seeds 0, 1, 2, to $B = 25$ as the hybrid arm. Out dirs `runs/<arm>`, reply cache `cache/`.

## Run

Each arm is one Slurm job with a GPU of its own, so the three run side by side. From the repository root:

```bash
experiments/qwen-size-sweep/submit.sh --worlds c0,c8,c10,c27,c69,c93 --seeds 0   # the pilot: 6 cells per arm
experiments/qwen-size-sweep/submit.sh                                           # the full grid, resumed from the pilot
```

- **What a job does** (`job.sbatch`). It reads the model from the arm file, starts `vllm serve` for it on a free port of its node, waits until the server answers, runs `mda-impl run --arm <arm>` against it with the options given to `submit.sh`, and stops the server. Its exit status is that of `mda-impl run`. A server that dies, or is not ready after 20 minutes, fails the job before any cell runs.
- **Resources.** One GPU, 16 cores, 64 GB and at most 12 hours, on the `gpu` partition, with 32 cells in flight. A worker waits for the server nearly all the time, so there are more workers than cores. `MDA_JOBS` sets another number of cells, and sbatch's own variables another request, such as `SBATCH_TIMELIMIT`.
- **Resuming.** Cells already done are skipped and every reply is cached, so submitting again resumes each arm's grid. `ARMS=hybrid-qwen3.5-4b experiments/qwen-size-sweep/submit.sh` submits one arm.
- **Logs.** `runs/slurm/mda-<arm>-<job ID>.log` is the job's, with the commit, whether the tree was clean, the vLLM version, the sampling and the model's snapshot. Beside it, `.vllm.log` is the server's.
- **Before the first job.** vLLM is installed apart from the project, with `uv tool install vllm==0.34.0`, and the models are downloaded with `hf download <model>`. The servers run offline, so a model that is not in the Hugging Face cache fails its job.

## Timing pilot

On 2026-11-30, 15:25 to 17:13 GMT, before the batch scripts existed: the six worlds of the hybrid pilot with seed 0, each arm in turn with its model alone on one H200 and 6 cells in flight. It ran from an uncommitted tree, into `runs/timing-pilot` with a reply cache of its own. It sizes the runs and is not part of them: the pilot above runs these cells again.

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

With 32 cells in flight, the default of `job.sbatch`, and a GPU for each arm, the sweep should take about three hours once its jobs have started.

## Remaining

- The pilot and the full runs, then their results: a report with the three arms beside the hybrid arm on Claude, and its snapshot (blueprint §13).
