# MDA-impl

This repository implements [Model Discovery Agent (MDA)](https://arxiv.org/abs/2608.09696).

The results are published at <https://yuta0no.github.io/mda-impl/>, with interactive figures (see [The results site](#the-results-site)).

## Development

The project is managed with [uv](https://docs.astral.sh/uv/), which also installs the Python version in `.python-version` (3.12) if it is missing. CI tests on Python 3.12 and 3.13.

```sh
uv sync                      # create .venv with the package and the dev tools (pytest, ruff, ty, beartype)
uv tool install pre-commit   # once per machine
pre-commit install           # once per clone: run the hooks on every commit
cp .env.sample .env          # then set ANTHROPIC_API_KEY in .env
```

`.env` is ignored by git. The API key is only needed by code that calls the Claude API, such as `tools/llm_check.py`, which counts proposer-prompt tokens (`count`, free) or makes one real call (`call`). A model served on your own GPU needs no key (see [A local model](#a-local-model)).

### Checks

| Command | What it runs |
| --- | --- |
| `uv run pytest` | The tests. For the calls the tests make into `mda`, they also check jaxtyping shape and dtype annotations at runtime. |
| `uv run ty check` | The static type checker. It reads jaxtyping annotations as plain `np.ndarray`, so it does not check shapes or dtypes. |
| `pre-commit run --all-files` | Every hook: file checks, ruff lint and format, `uv.lock` sync, and ty. |

- Add dependencies with `uv add <package>`, or `uv add --dev <package>` for dev tools, so that `uv.lock` stays in sync. CI installs with `uv sync --locked`, which fails if the lock file is out of date.
- `src/mda/_vendor` is excluded from ruff and ty and kept identical to upstream but for the few changes its [README](./src/mda/_vendor/autoscilab/README.md) lists (see also [Upstream code defects](#upstream-code-defects)), so don't edit it.
- No test needs Julia: PySR, which the LLM-AutoSciLab baseline fits its laws with, is faked. `MDA_TEST_PYSR=1 uv run pytest tests/test_scilab.py -k real_pysr` runs the one test of the real PySR, and installs Julia if it is missing (see [The LLM-AutoSciLab baseline](#the-llm-autoscilab-baseline)).

## Running the experiment

`mda-impl run` runs one arm over a grid of worlds × seeds. Run it from the repository root: arms are read from `configs/<arm>.json`, logs are written to `runs/<arm>/`, and LLM replies are cached in `cache/`.

```sh
uv run mda-impl run --arm fixed --jobs 24                                # all 57 worlds × seeds 0,1,2
uv run mda-impl run --arm fixed --worlds canonical --seeds 0             # the 9 canonical worlds
uv run mda-impl run --arm fixed --worlds c0,c93 --out runs/try --jobs 2  # chosen worlds, another out dir
```

- **Worlds.** `--worlds` takes `all` (the default), `canonical` (9), `compound` (48), or a comma-separated list of world IDs. An ID can be shortened to its number, such as `c0` for `c0_michaelis_menten`.
- **Parallelism.** `--jobs N` runs whole cells on `N` worker processes; the default of 1 runs them in-process. In the M1 run, with 24 jobs on a shared 48-core machine, the 171 fixed-library cells took 8 to 25 s each and 2 minutes in all.
- **Output.** Each cell's log is `runs/<arm>/<world>/s<seed>.json` (`mda.run.RunLog`). `runs/<arm>/manifest.json` records the arm and its hash, and for each invocation the git commit, package versions, command line, worlds and seeds, and each cell's status. For an LLM arm it also records each cell's LLM calls, tokens and cost, and their totals over the invocation, which the command's last line prints too, such as `2 done, 0 skipped, 0 failed; LLM calls: 4 sent, 0 replayed from the cache, 23,200 input and 800 output tokens, $0.0131`. These are what that invocation sent and paid: a rerun that replays replies from the cache counts them as replayed, at no cost.
- **Resuming.** Rerunning a command skips the cells whose log exists, so an interrupted grid resumes where it stopped. A cell that raises, such as on a network error, is reported, leaves no log and makes the command exit with status 1; rerun it to retry the failed cells.
- **Changing an arm.** An out dir holds one arm. If the arm file has changed since the logs were written, the command refuses to run (status 2). Choose another `--out`, or move the old results away.
- **Arm files.** An arm file holds a proposer kind and the `MDAConfig` fields that differ from the defaults, such as `{"proposer": "null", "config": {"design": "random"}}`. `--arm` also takes the path of an arm file, such as `--arm path/to/arm.json`.

### The arms

`configs/` holds four arms: the two pools crossed with the two ways of choosing the next condition. Three more, `hybrid-qwen3.5-4b`, `hybrid-qwen3.5-9b` and `hybrid-qwen3.5-27b`, are the hybrid arm on a local model each, for a sweep over model size (see [A local model](#a-local-model)).

| Arm | Pool | Next condition | LLM calls |
| --- | --- | --- | --- |
| `fixed` | The 9 seed laws | CMA-ES maximising V(a), the paper's EIG design | None |
| `fixed-random` | The 9 seed laws | Drawn at random | None |
| `hybrid` | The 9 seed laws plus LLM proposals | CMA-ES maximising V(a) | Yes |
| `hybrid-random` | The 9 seed laws plus LLM proposals | Drawn at random | Yes |

A random-design arm is its CMA-ES arm with `"design": "random"`. In a cell, the two random-design arms observe the same 22 conditions: a random condition depends on the cell's seed and the step, not on the pool. `hybrid-random` makes its own LLM calls, under its own call IDs, so its initial pool is not that of `hybrid`. The paper has no `fixed-random` arm; its random-design control (Fig. 7) is `hybrid-random`.

### The hybrid arm

`configs/hybrid.json` is the primary arm: the 9 seed laws, plus laws proposed by Claude Haiku 5.5 at initialisation and when the fit is poor (proposer kind `"llm"`). It runs like the fixed arm:

```sh
uv run mda-impl run --arm hybrid --worlds c0,c93 --seeds 0 --jobs 2   # two cells
uv run mda-impl run --arm hybrid --jobs 24                              # all 171 cells
```

- **Cost.** It calls the Claude API, which costs money (see [API cost](#api-cost)), and needs `ANTHROPIC_API_KEY` in `.env`. Try a few cells before the full grid: the manifest and the summary line give their tokens and cost. Without a key, the command stops (status 2) before any cell runs.
- **Calls.** Each cell's calls are listed in its log and in `runs/hybrid/<world>/s<seed>.transcript.jsonl`. Every reply is cached under `cache/hybrid/<world>/s<seed>/`, so rerunning a cell of the same arm, even into another out dir, replays the replies instead of paying again.
- **Another model.** Copy `configs/hybrid.json` to, say, `configs/hybrid-sonnet.json` with `"config": {"llm_model": "<model ID>"}`, and add that model's prices to `PRICING` in `src/mda/llm.py`; without them, the command stops with `no pricing known` (status 2) before any cell runs. Only `claude-haiku-5-5` is priced today. Each arm file has its own out dir, call IDs and cached replies, so the two arms never mix. The provider is the config field `llm_provider`: `"anthropic"`, or `"vllm"` for a local model.

### A local model

With `"llm_provider": "vllm"`, an arm's calls go to a model that [vLLM](https://docs.vllm.ai) serves on your own GPU, at no cost per call. It is there to compare models of different ability. vLLM is not a dependency of this project: install it apart, for example with `uv tool install vllm`.

```sh
vllm serve Qwen/Qwen3.5-27B --reasoning-parser qwen3 --host 127.0.0.1 \
  --override-generation-config '{"temperature": 1.0, "top_p": 0.95, "top_k": 20}'   # listens on port 8000
uv run python tools/llm_check.py call --provider vllm --model Qwen/Qwen3.5-27B   # one real call
uv run mda-impl run --arm hybrid-qwen3.5-27b --worlds c0,c93 --seeds 0 --jobs 2  # two cells
```

Such an arm file is a copy of `configs/hybrid.json` that names the provider and the model. The three arms of the model-size sweep, `configs/hybrid-qwen3.5-4b.json`, `hybrid-qwen3.5-9b.json` and `hybrid-qwen3.5-27b.json`, have `"config": {"llm_provider": "vllm", "llm_model": "Qwen/Qwen3.5-27B", "llm_max_tokens": 32000}` with their own model. [experiments/qwen-size-sweep](./experiments/qwen-size-sweep/README.md) has their runs and results. A local model needs no entry in `PRICING`.

- **Server.** `llm_model` is the name the server serves the model under. `VLLM_BASE_URL` in `.env` names a server elsewhere than `http://localhost:8000/v1`, and `VLLM_API_KEY` its key if it was started with one. A model that thinks needs its `--reasoning-parser`, which keeps the thinking out of the reply. A server that is down, or serves another model, fails each call, and so each cell: nothing checks it before the run.
- **Effort.** `llm_effort` is sent as `reasoning_effort`, and the model decides which levels exist. Qwen3.8 takes `low`, `medium` and `xhigh`, and fails a call at any other level with the server's message. `none` turns thinking off. Qwen3.5 has no levels: every level but `none` leaves its thinking on.
- **Tokens.** Thinking counts against `llm_max_tokens` (16,000), and a reply cut there is unusable. Raise it in the arm file for a model or an effort that thinks at length: unlike Claude's, these requests have no 21,000-token limit. The sweep's arms have 32,000: in its runs, 381 of the 5,738 replies were longer than 16,000 tokens, and four were cut at 32,000.
- **Sampling.** The client sets no temperature. The server uses its defaults, which vLLM reads from the model's `generation_config.json`. Models differ there: of the sweep's three, only Qwen3.5-27B ships one, with temperature 0.6. To sample every model alike, start each server with the same `--override-generation-config`, as above.
- **Speed.** The server generates the replies of every worker at once, so `--jobs` sets how many it works on together.
- **Not available.** `tools/llm_check.py count` and `mda-impl icl --batch` need what only the Claude client has: a token count and a batch interface.

### The ICL baselines

`mda-impl icl` runs one of the two in-context-learning baselines: the LLM forecasts each cell's 60 query rates from the observations alone, with no model, at every budget B from 3 to 25, and is scored by nMSLE. Their arm files are in `configs/icl/`. Like the hybrid arm, they call the Claude API and need `ANTHROPIC_API_KEY` in `.env`.

```sh
uv run mda-impl icl --arm icl-mda --source runs/hybrid --batch --jobs 24   # ICL (+MDA design), at half price
uv run mda-impl icl --arm icl-llm --jobs 24                                # ICL (+LLM design)
uv run mda-impl icl --arm icl-llm --worlds c0,c93 --seeds 0 --budgets 5,10,15,20,25 --out runs/icl-llm-try
```

- **ICL (+MDA design)** (`icl-mda`) replays the logs of an MDA arm's out dir, `--source`: at budget B it sees the first B observations of the cell. The default is `runs/hybrid`: the paper reuses "MDA's data" without naming an arm, and the hybrid arm is its primary one. The source must hold a log of every cell requested, so run the hybrid arm first. Each ICL log records the hash of the log it replayed, and a cell whose source log has changed since is refused, as an out dir of another arm is.
- **ICL (+LLM design)** (`icl-llm`) starts from D0 and asks the LLM for each of the 22 further conditions. A reply that is not one condition inside the input bounds is asked again once, then replaced by a random condition.
- **Batch.** With `--batch`, ICL (+MDA design) first sends the first attempt of every forecast through the Message Batches API, at half price, and waits for it (usually within an hour, at most 24 hours; `--poll` sets the seconds between checks). The replies go into the reply cache, so the cells then replay them and send only retries. Each batch is recorded in `<out>/batches/` as soon as it is submitted, so if the command is interrupted while waiting, rerunning it collects that batch instead of paying for it again. The summary line adds the batch's replies, tokens and cost.
- **Budgets.** `--budgets 5,10,15,20,25` forecasts at the paper's plotted budgets only, about a fifth of the forecasts. It changes the arm, so give it its own `--out`; a later run at every budget, into another out dir, replays the forecasts already made from the cache.
- **Output.** As for `mda-impl run`: `runs/<arm>/<world>/s<seed>.json`, a manifest, transcripts, and cached replies under `cache/<arm>/`. An ICL log (`mda.icl.ICLLog`, `"schema": "icl/1"`) has, like a run log, `world`, `seed` and `steps`, each with `budget` and `eval.nmsle`, and also the observations used, the query conditions, each forecast's predictions, the conditions the LLM chose and how (`llm`, `retry` or `random`), and every LLM call with the error of each rejected reply. A failed forecast has no predictions and an nMSLE of `"inf"`.

### The LLM-AutoSciLab baseline

`mda-impl scilab` runs the paper's main baseline, LLM-AutoSciLab ("SciLab" in Fig. 2a): another agent, in which an LLM proposes hypotheses and search regions, a selector picks the conditions, and PySR and SciPy fit the laws. Its code is upstream's, vendored in `src/mda/_vendor/autoscilab/`; `src/mda/scilab.py` runs it as the paper did. Its arm file is `configs/scilab/scilab.json`.

```sh
uv run mda-impl scilab --arm scilab --worlds c0,c93 --seeds 0 --jobs 2   # two cells
uv run mda-impl scilab --arm scilab --jobs 16                            # all 171 cells
uv run mda-impl scilab --arm scilab --worlds c0 --seeds 0 --budgets 5,10 --out runs/scilab-try
```

- **A cell is five runs.** The pipeline is rerun from nothing at each budget B = 5, 10, 15, 20 and 25. A run collects exactly B observations of its own, five at a time, without the passive data D0, then fits its candidate laws and submits one. So a cell makes 75 observations, 15 LLM proposals and up to 5 LLM arbitrations.
- **Julia.** Each run ends with a PySR fit, which needs Julia. `pysr` downloads it the first time it is imported: about 3 minutes and 1.5 GB, of which 1.1 GB goes into `.venv/julia_env` and the rest into the Julia depot, `~/.julia` unless `JULIA_DEPOT_PATH` names another place. Set it for every command if the home directory is short of space, such as `JULIA_DEPOT_PATH=/path/on/a/large/disk/.julia uv run mda-impl scilab ...`. Do the first import once, alone, before a run with `--jobs`: `uv run python -c "import pysr"`.
- **Time and cost.** A fit takes about a minute and two cores, so a cell takes about 6 minutes and the grid about 30 CPU-hours: with `--jobs 16`, about an hour on a 48-core machine. The LLM calls cost about $15 for the grid (see [API cost](#api-cost)) and need `ANTHROPIC_API_KEY` in `.env`. Try a few cells first.
- **What differs from upstream.** The paper's changes (App. B.3): its goal names no mechanism, no symbolic fit runs before the final one, the loop cannot ask for the ground truth, and the final law is chosen by the common-validation selector, which scores every candidate on the same held-out rows. Ours: the prompts do not name the world, and the LLM is Claude Haiku 5.5 through the other arms' client, so replies are cached under `cache/scilab/` and replayed. `"scilab": {"selector": "original"}` in the arm file keeps upstream's selector, and `"show_world": true` its prompt. See spec D25–D29.
- **Reruns.** A finished cell is skipped, as for every arm. A cell that is run again replays its LLM replies from the cache, but PySR is not deterministic, so it can find other laws. A cell fails, writes no log and is retried by the next run when a request to the API fails, or when PySR cannot be imported or its fit raises.
- **Output.** As for `mda-impl run`: `runs/scilab/<world>/s<seed>.json`, a manifest, transcripts, and next to each log `s<seed>.trace.txt`, what upstream's loop printed. A SciLab log (`mda.scilab.ScilabLog`, `"schema": "scilab/1"`) has one step per budget: the run's observations, the hypotheses of each batch, the candidate laws with their validation scores, the law submitted, the LLM calls, and `eval` with `rmsle`, `nmsle` and `passed`, scored as an MDA step is. A run without a law, or whose law cannot be evaluated somewhere on a set (a non-finite or complex value, or a rate at or below -1), scores `"inf"` there and does not pass.
- **Untrusted expressions.** Upstream compiles the expressions the LLM and PySR write with `exec`, and so does `mda.scilab` to score them. Run the baseline where that is acceptable.

### The report

`mda-impl report` reads the arms' out dirs under `runs/` and writes the numbers and figures to `reports/` (git-ignored, like `runs/`). It makes no API call, and leaves out, with a line saying so, whatever needs an arm that has no logs yet. An arm run to fewer budgets than a figure shows is drawn at the budgets it has, and has no contrast at a budget it did not reach.

```sh
uv run mda-impl report                                                 # everything the arms in runs/ allow
uv run mda-impl report --fig6 fixed-random,fixed --out reports/try     # another pair for Fig. 6
uv run mda-impl report --storyboard hybrid/c10/0 --storyboard-budgets 3-15
uv run mda-impl report --llms hybrid,hybrid-qwen3.5-27b,fixed                # also the LLM figure
```

- **Output.** `summary.txt`, the lines it prints; `summary.json`, every number with its interval; and the figures `fig2a.png` (nMSLE against B, per arm), `fig2b.png` (the posterior storyboard of one cell), `fig6.png` (`hybrid` against `fixed`: nMSLE and pass rate) and `fig7.png` (CMA-ES against random design, per backend). `--format png,pdf` writes both formats.
- **The LLM figure.** `--llms ARM,ARM,...` adds `llms.png`, which is not one of the paper's figures: the hybrid arm on several LLMs, each an arm of its own, as nMSLE and pass rate against the budget (`--llm-budgets`, by default 5, 10, 15, 20 and 25). The nMSLE is on the cells where every arm drawn is finite, aggregated as in Fig. 2a. A line is named after the model in its arm's manifest, and an arm that makes no LLM call is `No LLM (fixed library)`. The paper's figures do not change with it. A snapshot of such a report shows the figure in a section of its own.
- **Numbers.** Pass rates at B = 15, 20 and 25 over all 171 cells, a missing log counting as a failure; the hybrid minus fixed pass rate at B = 15, over all worlds and over the 48 compound ones; paired nMSLE ratios at B = 15, hybrid/fixed and CMA-ES/random; and the paired hybrid/SciLab ratio at B = 20 and 25. The paper's values are printed next to ours where it gives them.
- **Aggregation.** nMSLE is averaged over the seeds of a world, then geometrically over worlds (Fig. 7: geometrically over cells), on the cells where every arm compared is finite at every budget shown. With the `scilab` arm among them, Fig. 2a's cohort follows the paper's rule, the cells where LLM-AutoSciLab can be evaluated at every budget (115 of its 171); without it, the report says the cohort is not the paper's. Intervals are 95% percentile intervals over 5,000 world-bootstrap replicates; `--n-boot`, `--level` and `--boot-seed` change them, and `--ratio curve-ratio` the paired-ratio estimator. See spec §7, D19 and D21–D24.
- **Arms.** An arm is the name of its out dir under `--runs`, or a path. The defaults are `--fig2a hybrid,scilab,icl-mda,icl-llm`, `--fig6 hybrid,fixed` and, for Fig. 7, the backends `BIC (fitted τ)=hybrid,hybrid-random`, `SMC=smc,smc-random` and `BIC, fixed library=fixed,fixed-random`; repeat `--fig7 LABEL=CMA,RANDOM` to choose others. Logs that are not `RunLog`s, such as the baselines', are read for their nMSLE: they need `world`, `seed` and, per step, `budget` and `eval.nmsle`. When every step also has `eval.passed`, as in the SciLab logs, the passes are read too.

### The results site

The site at <https://yuta0no.github.io/mda-impl/> is the directory `web/`: hand-written HTML, CSS and JS, served as it is by GitHub Pages, with no build step. `mda-impl report --site` writes a report into it as a **snapshot**: the data of one report, kept as it was, in a directory of its own.

```sh
uv run mda-impl report --site web/results/fig2 --title "Fig. 2, all four arms"   # a new snapshot, named fig2
python -m http.server -d web                                                      # preview at http://localhost:8000
```

- **What is written.** `web/results/<name>/data/`, the report's numbers as JSON tables (pass rates, curves, contrasts and cohorts; each cell's nMSLE and pass; the storyboard of every cell of the storyboard's arm; each world's true law, the law the agent holds with its fitted constants, and the error of those constants in the canonical worlds; the paper's numbers; and where it all comes from: code versions, arms, cells done and failed, LLM calls and cost). `web/results/<name>/figs/`, the report's static figures as PNG and PDF. And an entry in `web/results/index.json`, the list of snapshots, newest first. The report itself is written to `--out` as before.
- **What is not.** Run logs, transcripts, the reply cache, command lines and paths stay out: the site is public.
- **Notes.** `web/results/notes.json` is written by hand: for a snapshot's name, sections of prose (a title, paragraphs, a table of text and points) that `snapshot.html` shows after the figures. `--site` does not touch it, so the notes survive `--overwrite`.
- **Snapshots are not rewritten.** `--site` refuses a directory that exists, so that a link to a snapshot keeps showing the same numbers. A rerun of the report goes in a new snapshot; `--overwrite` replaces one that was not published yet.
- **Publishing.** Commit the snapshot and open a pull request. The site is deployed from `main` by `.github/workflows/pages.yml`, which on a pull request only checks the site (`tests/test_site.py`, and that each JS module parses).
- **The pages.** `index.html` is the write-up: its prose is in the HTML, and its numbers and figures come from the snapshot that `<body data-snapshot="...">` names, or from the newest when it names none. `snapshot.html?s=<name>` shows any snapshot in full: pass rates, the figures, each world's curves and storyboards, and its provenance. The pages fetch their data, so they need a server: opening the files directly does not work.
- **The figures** are drawn by `web/assets/js/` with Vega-Lite, loaded from jsDelivr at exact versions with their hashes. The JS draws and formats; it computes no statistic (spec §7, "Publication").


## API cost

A conservative estimate for the full ChemBench experiment is under $100 with Claude Haiku 5.5 at medium effort.
See [docs/api-cost-estimation.md](./docs/api-cost-estimation.md) for the breakdown.

## Implementation plan

[docs/blueprint.md](./docs/blueprint.md) lists the remaining work and the branch that implements each part. [docs/chembench-spec.md](./docs/chembench-spec.md) collects what the paper specifies for the ChemBench experiment, and the defaults we choose where it says nothing.

## Notes

### ChemBench

Findings about ChemBench (ActiveSciBench-Chem) from reading and running the vendored oracle in [./src/mda/_vendor/autoscilab](./src/mda/_vendor/autoscilab).

#### Benchmark behaviour

These are how the benchmark is designed to work, and an implementation has to account for them:

- **Observations are not the true law plus noise.** The oracle multiplies the true rate by a background temperature/pH factor before adding 1% noise, but scores against the true law alone. The factor ranges from -6.5% to +6.3% over the input box and is exactly 1 at the passive design's $T = 310$ K and pH 7. `World.truth` therefore calls the rate function directly.
- **Three worlds start with all-zero observations.** In `c67_allosteric_act`, `c78_allosteric_act_arrhenius` and `c92_allosteric_act_feedback`, $C_I$ is an activator, and the passive set $D_0$ fixes $C_I = 0$, so all three initial rates are exactly 0.
- **Noise is a deterministic function of the condition.** The noise draw is seeded by a hash of the world and the seven inputs, so repeating an experiment returns exactly the same value, and replicate runs of a world see identical observations at identical conditions. Only the method's own randomness differs between the three replicates.
- **The default law version is random.** With `law_version=None`, the constructor default, the oracle picks one of the world's constant sets with the unseeded `random.choice`, so the constants change from process to process. `mda.bench` pins `v0`, which is also what the ChemBench task manifest in the upstream repository (`configs/noise_studies/chembench_llm_autoscilab_noise27.json`) uses for all 27 of its tasks.

#### Upstream code defects

These look like mistakes in the upstream code. The vendored files are kept identical to upstream so that results stay comparable with the MDA paper, so none of them is fixed here:

- **Eight worlds ignore the inhibitor their name promises.** The compound rate function does not apply $C_I$ for ping-pong + competitive (`c25_pingpong_competitive`, `c27_pingpong_competitive_arrhenius`), Hill + uncompetitive (`c34_hill_uncompetitive`, `c46_hill_uncompetitive_arrhenius`) or substrate inhibition + uncompetitive (`c49_sinh_uncompetitive`, `c63_sinh_uncompetitive_arrhenius`), and does not apply $C_P$ for Hill + product (`c36_hill_product`, `c47_hill_product_arrhenius`). The simulated and scored law is the same mechanism without inhibition. Each therefore has the same functional form, with different constants, as another benchmark world: `c25` as `c5`, `c27` as `c23`, `c34` and `c36` as `c8`, `c46` and `c47` as `c37`, `c49` as `c7`, and `c63` as `c52`.
- **Two ground-truth law strings do not match the oracle.** For `c49` and `c63`, `get_ground_truth_law_str()` includes a $C_I$ term that the rate function lacks, so the string does not score as correct against the oracle's own reference (RMSLE 0.80 and 1.31). For the other six worlds above, the string also omits the inhibitor and is consistent with the oracle.
- **`c93_fractal_competitive` does not use competitive inhibition.** Its rate is divided by $1 + (C_I/K_i)^\beta$ independently of $C_A$, so the inhibition is the same at every substrate level instead of vanishing at high $C_A$. The ground-truth law string uses the same form.
- **`c82_metal_act_arrhenius` is excluded on a miscount.** Its only exclusion reason is having more than five free parameters, and the comment lists six, including `Ki`. Its rate never uses `Ki`, so it has five, as do 13 of the 57 benchmark worlds. The miscount comes from `_generate_novel_params`, which samples every parameter in a novel family's template whether or not the world uses it (`_NOVEL_REQUIRED_PARAMS` and `_NOVEL_OPTIONAL_PARAMS` are defined but never used), so the `law_params` of most novel worlds also list unused entries such as `Ea`, `pKa1` and `pKa2`.
- **Several comments disagree with the code.**
  - Two comments in `chembench.py` call `CHEM_BENCHMARK_DOMAINS` "the 54 fair benchmark domains", but the list has 57 entries, matching the 57 worlds in both the AutoSciLab and MDA papers. The same comment block counts 30 pH bell-curve exclusions; there are 39.
  - The `_secondary_effects` docstring says the background factor stays within ±5%; it spans -6.5% to +6.3%.
  - A comment in `make_compound_rate_fn` says ping-pong has no noncompetitive mode, but `c26_pingpong_noncompetitive` and `c29_pingpong_noncompetitive_arrhenius` are ping-pong + noncompetitive, and the multiplier is applied to them.

The following defects are in metadata only. They do not change observations or scores, and nothing in `mda` reads the affected fields:

- **The metadata outputs reveal the noise-free rate.** `run()` computes `C_A_t`, `C_P_t` and `conversion` from the rate before noise is added, so whenever substrate is left over (78% of runs on held-out conditions), $(C_A - C_{A,t})/t$ recovers the noise-free rate, background factor included, to within about $10^{-6}$. A method that reads `metadata["outputs"]` can bypass the 1% noise; `World.observe` returns only `measurement`.
- **Product inhibition is labelled as $C_I$ in the reaction schema.** For `c16_mm_product_arrhenius`, `c36_hill_product`, `c47_hill_product_arrhenius`, `c51_sinh_product` and `c61_sinh_product_arrhenius`, the schema says "inhibitor C_I (product)" although the inhibitor is $C_P$. The schema is only shown with `grammar_mode="domain_specific"`; `mda` uses `"none"`.
- **Metal-activation worlds are marked as consuming $C_B$.** `c73_metal_activation` and `c94_metal_act_competitive` use $C_B$ as a cofactor that is not consumed, but they are in the consume-B set, so the `C_B_t` value in the result metadata is reduced as if it were a substrate. The measured rate is unaffected.
- **`c72_monotonic_ph` omits pH from `relevant_vars`.** The rate depends on pH, but the registry entry does not list it.

### MDA

- TODO


### MDA vs ChemBench

- **The upstream scorer is more lenient.** `ChemBenchOracle.evaluate_law` drops non-finite predictions and points where the truth is 0, and scores absolute values, so a law with the wrong sign scores as perfect. Following the MDA paper, `mda.metrics` counts non-finite predictions as a failure and scores predictions as they are.
- **Four "out-of-library" worlds are in-library in practice.** Because their inhibitor is ignored, `c25` has exactly the canonical ping-pong form (`c5`), `c34` and `c36` the Hill form (`c8`), and `c49` the substrate-inhibition form (`c7`). The paper's fixed-library comparison counts all 48 compound worlds as out-of-library (Fig. 6), but a library of the nine canonical forms can represent these four exactly. By design, `c68_anticoop_hill` is also the Hill form, with $n \approx 0.37$, so whether it is in-library depends on the bounds chosen for $n$.
- **Held-out set.** `World.heldout(42, 1000)` reproduces the test set used by `evaluate_law`.
