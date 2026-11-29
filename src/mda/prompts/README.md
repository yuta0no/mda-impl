These prompts are taken from the [TeX Source (v5)](https://arxiv.org/abs/2608.09696v5) available on arXiv, except where this file says they are ours.

| File | Used by | Source |
| --- | --- | --- |
| `chem_propose.txt` | `mda.propose` (the MDA proposer) | The paper's, verbatim: App. G.1, `prompts/chem_proposer.txt` of the source |
| `icl_forecast.txt` | `mda.icl` (both ICL baselines' forecasts) | The paper's, verbatim: App. G.2, the generic ICL forecaster (`prompts/boxing_icl.txt` of the source) |
| `icl_design.txt` | `mda.icl` (ICL (+LLM design)'s choice of the next condition) | Ours. The paper has no ChemBench design prompt; this one is modelled on its design prompts for GlucoseBench and NeuronBench (`prompts/glucose_icl_design_current.txt`, `prompts/hh_icl_llm_design_current.txt`) |

What `mda.icl` adds to the paper's text, all of it ours (spec D16):

- **World description.** Both ICL prompts open with the world description of `chem_propose.txt` without its last sentence ("Discover an algebraic law r0 = f(...) from the data."), because the ICL baselines build no model. The two sentences kept are the paper's words.
- **Data lines.** The observations use the format of `chem_propose.txt` (`  C_A=.., ..., pH=.. -> r0=..`, 4 significant digits, spec §9), and the forecaster's query lines `  [i] C_A=.., ..., pH=..`, numbered from 0 as the template shows them.
- **Retries.** A retry appends one line after a blank line. For a forecast, `Previous output failed schema validation: <error>.`; for a design, `Invalid previous selection: <error>`. Both are the paper's words, from its glucose ICL prompts ("One schema-only retry appends: ..."); the paper's forecast line goes on with a second sentence, "Return complete corrected arrays.", which is not sent. The error is ours, such as `expected 60 predictions, got 59` or `C_A=500 is outside [0.01, 100]`.
- **`icl_design.txt`.** All of it: the system line follows the NeuronBench design prompt's ("choosing the next ... experiment for a model-free in-context learner ... Do not posit or fit an explicit mechanism. Return one JSON object only."), the request its "should most improve prediction across diverse future ... The held-out evaluation stimuli are not shown", and the reply format its "Reply exactly as {...}". The ChemBench design space is continuous, so the menu of actions becomes the input bounds and the reply a condition.
