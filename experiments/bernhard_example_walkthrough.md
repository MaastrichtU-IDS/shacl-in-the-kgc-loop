# Bernhard Example — End-to-End Walkthrough

A single-entry, self-contained run of the LLM-based Knowledge Graph construction
pipeline. It extracts a family/biography knowledge graph from the Wikipedia text
of **Prince Bernhard of Lippe-Biesterfeld** (Wikidata `Q57304`), validates it
against a SHACL shapes graph, and writes the resulting RDF plus a full trace of
what the agent did.

Use this example to understand the whole pipeline on one small input before
scaling to the full dataset.

> **This document reflects a real, verified run** on 2026-07 using
> `google/gemini-3.1-flash-lite` via OpenRouter, in a Python 3.12 venv. The exact
> environment fixes needed to reproduce it are in §3 and §10.

---

## 1. What the example is

| Piece | File | Role |
|-------|------|------|
| Input text | `custom_family_bench/royalty/denoised_texts_fuzzy_match/Q57304.txt` | The **only** source of truth the agent may extract from (~215 lines of biography). |
| Ontology (TBOX) | `custom_family_bench/family_TBOX.ttl` | Allowed classes (`Man`, `Woman`, `Person`, `Ancestor`, …) and properties (`isFatherOf`, `hasChild`, `isUncleOf`, `hasBirthYear`, …). Derived from the co-ode family-tree ontology. |
| SHACL shapes | `custom_family_bench/family_shacl_final.ttl` | Constraints the extracted graph must satisfy (e.g. cardinality, domain/range). |
| Seed data graph | *(none — starts empty)* | The agent extracts from scratch. See §10 for why a pre-populated seed breaks this example. |
| Loader | `loaders/bernhard_loader.py` | Wires the files above into a single `DataEntry`. |
| Config | `configs/run_config_bernhard.yaml` | Model, runtime toggles, output location; `dataset.source: example_run` selects this loader. |

### The loader

```python
# loaders/bernhard_loader.py
def get_loader():
    bench_dir = "custom_family_bench"
    entry = DataEntry(
        entry_id="335_335",
        text_filepaths=[f"{bench_dir}/royalty/denoised_texts_fuzzy_match/Q57304.txt"],
        ontology_filepath=f"{bench_dir}/family_TBOX.ttl",
        shacl_filepath=f"{bench_dir}/family_shacl_final.ttl",
        data_graph_path=None,   # start from an empty graph (extract from scratch)
    )
    return Loader([entry])
```

`Loader.load()` (in `loaders/loader.py`) turns this into a `TaskEntry`: it parses
the ontology into a `Schema` (entities + relations with domain/range transitive
closure), loads the SHACL graph, builds an empty ontology-namespaced data graph
(because `data_graph_path=None`), and reads the input text.

---

## 2. How the example is selected

`runner._build_loader` maps the config's `dataset.source` to a loader:

```python
# runner.py
def _build_loader(config):
    if config.dataset.source == "custom_family_bench":
        loader = look_up_family_get_loader()
    elif config.dataset.source == "example_run":
        loader = bernhard_loader()   # <-- the Bernhard example
    return loader
```

Both `configs/example_run_config.yaml` and `configs/run_config_bernhard.yaml` set
`dataset.source: example_run`, so they both use this loader. The difference is the
**model/provider** (see §3).

Relevant config knobs (`configs/run_config_bernhard.yaml`):

```yaml
model:
  name: openrouter:google/gemini-3.1-flash-lite
  temperature: 0.0            # deterministic; steadier tool-calling
runtime:
  max_iterations: 20          # hard cap on LLM turns
  min_iterations: 0           # earliest the agent may Finish
  shacl_validation: true      # expose the ValidateShacl tool
  enforce_shacl: true         # refuse to Finish until SHACL conforms
  violation_translation: true # a 2nd LLM rewrites SHACL violations into plain instructions
  prompt_caching_enabled: false  # Google prompt cache is Gemini-genai only; off for OpenRouter
  async: false                # use the sync runner
output:
  run_dir: results/bernhard_run_live   # fresh dir; does not clobber committed output
dataset:
  source: example_run
```

---

## 3. Prerequisites & setup (verified)

**Python version matters.** `requirements.txt` pins `spacy==3.8.14`, which has
**no build for Python 3.14** (spaCy 3.8.x requires `<3.14`). On a machine where
`python3` is 3.14, the README's `python3 -m venv .venv` produces a venv the
requirements can't install into. Build the venv with **Python 3.12** (or 3.11):

```bash
python3.12 -m venv .venv
source .venv/bin/activate            # or invoke .venv/bin/python directly
pip install -r requirements.txt
```

> `spacy` is only used by the dataset/characterization scripts, not by `main.py`.
> Its install pulls a broken transitive dep here (`click` is missing) — run
> `pip install click` if you need the spaCy CLI. The pipeline runs without it.

**Model integration.** `requirements.txt` ships *no* LLM provider package. Install
the one matching your credentials:

```bash
pip install langchain-openrouter      # to use the OpenRouter route (this walkthrough)
# or: pip install langchain-google-genai google-genai   # for the native Google route
```

**Credentials.** Put the key in a `.env` file at the repo root (loaded via
`load_dotenv()`):

```
OPENROUTER_API_KEY=...
```

The default `configs/example_run_config.yaml` uses `google_genai:...`, which needs
a `GOOGLE_API_KEY` **and** the `google-genai` package (and it enables the
Gemini-only prompt cache). If you only have an OpenRouter key, use
`configs/run_config_bernhard.yaml` instead — it routes the *same* model through
OpenRouter.

---

## 4. Running it

```bash
# OpenRouter route (verified in this walkthrough)
.venv/bin/python main.py --config configs/run_config_bernhard.yaml

# native Google route (needs GOOGLE_API_KEY + google-genai installed)
.venv/bin/python main.py --config configs/example_run_config.yaml
```

`main.py` reads the config, then dispatches to `run_async()` when
`runtime.async: true`, else `run()` (sync). Both drive the same agent.

---

## 5. What happens inside the pipeline

For the single task entry, the runner:

1. **Prepares directories & tracing** — creates the run dir and a `trace.jsonl`.
2. **Builds tools** — `ToolClass(schema, data_graph, shacl_validation)` generates
   pydantic tool schemas constrained to the ontology's classes and relations.
3. **Builds the agent** — `build_agent` compiles a LangGraph `StateGraph` with two
   nodes:
   - `llm`: calls the model; increments the iteration counter; stops at
     `max_iterations`.
   - `tools`: executes the tool calls in the latest AI message against the
     in-memory rdflib graph.

   The edges are `START → llm`, then a conditional edge: if the LLM emitted tool
   calls, go to `tools`; the tools node routes back to `llm`.
4. **Renders the prompt** — `prompts/main_system.md` (the "Knowledge Graph
   Engineer" persona with strict grounding rules) + `prompts/main_user.md`, which
   interpolates the input text, the serialized ontology, and the current data
   graph.
5. **Runs the loop** until the agent calls `Finish` (and passes the guardrails)
   or hits `max_iterations`.

### The agent's toolbox (`orchestration/tools.py`)

| Tool | Effect |
|------|--------|
| `AssignClass` / `UnassignClass` | add/remove an `rdf:type` on a node. Every node must be typed. |
| `AddTriple` / `RemoveTriple` | add/remove an object-property triple (relation restricted to the ontology). |
| `AddLiteral` / `RemoveLiteral` | add/remove a typed literal (e.g. `hasBirthYear 1911`), with value validation. |
| `ValidateShacl` | run `pyshacl` over the current graph; returns conformance + violations. |
| `Finish` | request completion — subject to guardrails below. |

### The `Finish` guardrails

`Finish` does not immediately end the run. In order, it checks:

1. **SHACL used & conforming** (`enforce_shacl`): if `ValidateShacl` was never run,
   or the last report had violations, the agent is told to validate/fix first.
2. **All entities typed** (`check_entities_typed`): any untyped node bounces the
   agent back with the `prompts/not_typed.md` message.
3. **Minimum iterations** (`min_iterations`): finishing too early prompts a
   double-check.

Only when all three return `END` does the run actually stop (`done_reason:
llm_finished`). Hitting the turn cap instead yields `done_reason:
max_iter_reached`.

### Violation translation

When `violation_translation: true`, raw SHACL violation reports are passed to a
second LLM call (`prompts/translation_system.md` / `translation_user.md`) that
rewrites each violation into a human-readable explanation + a concrete
instruction, which is what the main agent then sees. **Caution:** this call embeds
the *entire* formatted violation report; a large, heavily-violating starting graph
can blow past the model's context limit here (see §10).

---

## 6. Outputs

Everything lands under the configured `run_dir` (here
`results/bernhard_run_live/`), one folder per entry:

```
<run_dir>/
├── trace.jsonl                     # every event, appended live
├── run_manifest.json               # config snapshot + list of task manifests
└── <entry_id>/                      # 335_335
    ├── final_data_graph.ttl        # the extracted KG
    ├── delta_graph.ttl             # final graph minus the seed graph
    ├── task_manifest.json          # done_reason, iterations, artifact paths
    └── artifacts/
        ├── convos/final_convo.md   # full LLM conversation (+ per-iter translation convos)
        ├── graphs.json             # graph snapshots (pre-validation / post-edits / final)
        └── usage_metadata.json     # token usage per iteration
```

---

## 7. The verified run result

Command:

```bash
.venv/bin/python main.py --config configs/run_config_bernhard.yaml
```

Finished in **~11 seconds, 5 iterations**, `done_reason: llm_finished` — a clean
finish that passed the SHACL / typing / min-iteration guardrails (not a timeout).
`task_manifest.json`:

```json
{
    "entry_id": "335_335",
    "done_reason": "llm_finished",
    "iterations": 5
}
```

Extracted graph (`results/bernhard_run_live/335_335/final_data_graph.ttl`):

```turtle
@prefix : <http://example.com/family_TBOX.ttl#> .
@prefix data: <http://example.org/data/> .

data:Bernhard_Of_Lippe_Biesterfeld a :Ancestor, :Man, :Person ;
    :isFatherOf data:Beatrix_Of_The_Netherlands,
        data:Christina_Of_The_Netherlands,
        data:Irene_Of_The_Netherlands,
        data:Margriet_Of_The_Netherlands .

data:Juliana_Of_The_Netherlands a :Ancestor, :Person, :Woman ;
    :isMotherOf data:Beatrix_Of_The_Netherlands,
        data:Christina_Of_The_Netherlands,
        data:Irene_Of_The_Netherlands,
        data:Margriet_Of_The_Netherlands .

data:Beatrix_Of_The_Netherlands a :Person, :Woman .
data:Christina_Of_The_Netherlands a :Person, :Woman .
data:Irene_Of_The_Netherlands a :Person, :Woman .
data:Margriet_Of_The_Netherlands a :Person, :Woman .
```

Observations that illustrate the design intent:

- **Grounded in the text**: Bernhard, Juliana, and the four named daughters
  (Beatrix, Irene, Margriet, Christina) all come straight from `Q57304.txt`;
  nothing was pulled from the model's background knowledge.
- **Snake_Case identifiers, no relational suffixes** — per the naming rules in
  `main_system.md`.
- **Every node is typed** — required to pass the `Finish` typing guardrail; the
  agent used `Ancestor`/`Person` alongside `Man`/`Woman`.
- **Empty seed ⇒ `delta_graph.ttl` == `final_data_graph.ttl`** (the delta is the
  whole graph, since it started from nothing).

> Model non-determinism note: this is a `flash-lite` model at `temperature: 0.0`,
> but exact triples/identifiers can still vary run to run.

---

## 8. Evaluating the result

`scripts/evaluate_bernhard.py` scores the extracted graph against the family
ground truth at the triple level (precision / recall / F1):

```bash
.venv/bin/python scripts/evaluate_bernhard.py
```

It normalizes entity URIs, maps the specialised predicates
(`hasFather`/`hasMother`/`hasDaughter`/`hasSon`) down to a common `hasParent`
relation, then compares against parent/child rows in
`custom_family_bench/royalty/ground_truth.csv`. It prints the matched (TP),
spurious (FP), and missed (FN) triples plus the three metrics.

> The script's paths are hard-coded to
> `results/bernhard_run/Prince_Bernhard_of_Lippe-Biesterfeld/final_data_graph.ttl`.
> Our verified run writes to `results/bernhard_run_live/335_335/` instead, so point
> `EXTRACTED_TTL` there (and note the predicates above are `isFatherOf` /
> `isMotherOf`, which the script maps via its child/parent predicate sets).

---

## 9. Committed reference output

An older committed run lives at
`results/bernhard_run/Prince_Bernhard_of_Lippe-Biesterfeld/` (3 iterations,
`llm_finished`). It was produced by an earlier loader version whose `entry_id` was
`Prince_Bernhard_of_Lippe-Biesterfeld` rather than the current `335_335`, which is
why the eval script's paths point there. Treat it as a reference sample, not the
output of the current loader.

---

## 10. Gotchas & troubleshooting (learned the hard way)

1. **Python 3.14 can't install `requirements.txt`.** `spacy==3.8.14` has no 3.14
   build. Use Python 3.12/3.11 for the venv (§3).

2. **No model package in `requirements.txt`.** Install `langchain-openrouter` (or
   `langchain-google-genai` + `google-genai`) yourself, matching your key.

3. **`google/gemini-2.0-flash-001` is delisted on OpenRouter** ("No endpoints
   found"). Use a current slug — `google/gemini-3.1-flash-lite` works and matches
   the example config's intended model.

4. **A pre-populated seed graph can break the run.** Pointing the loader at a rich
   seed (e.g. `Q57304_enriched.ttl`, ~305 triples) makes the *first*
   `ValidateShacl` produce a huge violation report. With
   `violation_translation: true`, that entire report is stuffed into one LLM
   message — in testing this reached **2.6 MB**, which Gemini rejects with
   `400 INVALID_ARGUMENT` ("Request contains an invalid argument"). Extraction
   from an **empty** graph (`data_graph_path=None`) avoids this and is how the
   example is meant to run. If you *do* want a seed, either keep it tiny or set
   `violation_translation: false` (and expect a large raw report to the agent).

5. **Intermittent `400 Provider returned error` on follow-up calls.** The provider
   error text is buried; the real message comes from Google underneath. Lowering
   `temperature` to `0.0` and keeping message payloads small (gotcha #4) makes the
   tool-calling loop far more stable.

6. **`entry_id` vs. output folder.** The loader uses `entry_id="335_335"`, so a run
   writes to `<run_dir>/335_335/`. The eval script and the committed reference use
   `Prince_Bernhard_of_Lippe-Biesterfeld/`. Align one to the other before
   evaluating.

7. **Don't run the default config into committed output.** `example_run_config.yaml`
   writes to `results/example_run_with_shacl/` (git-tracked). A failed run still
   appends to its `trace.jsonl`. The `run_config_bernhard.yaml` here uses a fresh
   `results/bernhard_run_live/` to avoid clobbering committed artifacts.
```
