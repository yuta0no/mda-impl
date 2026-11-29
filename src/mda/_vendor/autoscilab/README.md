# About this directory

Files below are copied from [scientific-discovery/LLM-AutoSciLab](https://github.com/scientific-discovery/LLM-AutoSciLab/tree/main) from the commit `467fa184ba537d26b2228ee3f3a8c052d9bfca58`, 19 Oct 2026.

The benchmark, used by every arm (`mda.bench`):

- `oracle/base.py`
- `oracle/chembench_excluded.py`
- `oracle/chembench.py`
- `oracle/compound_domains.py`

The LLM-AutoSciLab pipeline, used by the baseline only (`mda.scilab`):

- `loop/discovery.py`
- `equation_learner/learner.py`
- `al/selector.py`, `al/gp_model.py`
- `data/store.py`
- `llm/agent.py`, `llm/memory.py`, `llm/prompts.py`, `llm/client.py`

Upstream's other modules are not copied: its other benchmarks (`oracle/newtonbench.py`, `oracle/grnbench.py`, `oracle/external.py`, `grn*/`), and the ensemble, consultant and falsification code (`llm/ensemble_*.py`, `llm/consultant.py`, `llm/hypothesis_dist.py`, `al/falsification.py`), which `loop/discovery.py` imports only when those modes are on. `mda.scilab` leaves them off, as upstream's ChemBench budget runner does.

# Changes from the original repository

Each is marked `mda-impl:` in the code, but for the imports. `diff -ru` against upstream at that commit shows these and nothing else.

- **Imports.** The internal imports are relative: `from autoscilab.x.y import ...` is `from ..x.y import ...` (`from .y import ...` in `oracle/chembench.py`).
- **`llm/client.py`.** `from together import Together` moved from the top of the module into the branch of `LLMClient.__init__` that builds a Together client, so that the module imports without the `together` package.
- **`loop/discovery.py`.** `from ..oracle.newtonbench import get_oracle` moved from the top of the module into the branch of `DiscoveryLoop.__init__` that calls it, taken only when no oracle is passed in; `oracle/newtonbench.py` is not copied.
- **`loop/discovery.py`.** `DiscoveryLoop.__init__` takes one more argument, `llm_client`. A client passed in is used as it is; without one, upstream's client is built as before.

Nothing else differs. What `mda.scilab` changes in the pipeline's behaviour (the paper's common-validation selector, no ground-truth evaluation during a run, our LLM client) is in `src/mda/scilab.py`, as subclasses of these classes.
