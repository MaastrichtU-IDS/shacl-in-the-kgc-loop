# Reproducing the Article-Grounded Ground-Truth Corpus

This document reproduces the **new ground-truth generation pipeline**: for each
article entity, it queries Wikidata for family relations, grounds each relation
against the entity's Wikipedia article (hyperlinks + prose), materializes the
inferred closure with a DL reasoner, and produces a denoised representative text
— with full grounding provenance recorded separately.

It is an alternative to the original CSV→TTL→Pellet pipeline (`ground_truth_csv2ttl.py`
+ `infer_kg.py`), producing a **denser, cleaner, article-anchored** corpus.

---

## 1. Pipeline overview

For each entity (a Wikidata QID that has an English Wikipedia article):

1. **Query Wikidata** for family relations — `P22` father, `P25` mother, `P40`
   child, `P3373` sibling, `P26` spouse, `P451` partner — plus each target's
   gender (`P21`) and English Wikipedia page.
2. **Download the article HTML** and resolve its hyperlinks → Wikidata QIDs.
3. **Ground each relation, tiered** (with provenance):
   - **`hyperlink`** (Fix A) — the target QID is hyperlinked in the article
     (redirect/alias-proof: hyperlinks are resolved to QIDs, not matched by title).
   - **`text-mention`** (Fix B) — the target's label/alias/name-token appears in
     the prose (recovers relatives with no Wikipedia page, e.g. illegitimate
     children named only in text).
   - **`wikidata-only`** — neither; recorded as informative, **not asserted**.
4. **Cache & confirm** — the entity's Wikidata family KG is cached
   (direction-normalized) and each relation's `in_wikidata` flag is computed by
   lookup against it. The cache doubles as a **confirmation oracle** for any
   externally-supplied triple (article-derived or LLM-extracted).
5. **Build the base ABox** — asserted relations (tiers 1–2) + `hasSex` +
   `owl:AllDifferent` + `wdtLink`.
6. **Reason** (Pellet) → the inferred closure.
7. **Denoise** — keep only article sentences that mention a ground-truth entity
   (+ the lead sentence) as the representative text.

---

## 2. Scripts

| Path | Role |
|------|------|
| `experiments/dataset_creation/build_grounded_corpus.py` | Main pipeline (steps 1–7). |
| `experiments/dataset_creation/reason_pellet.py` | Pellet reasoner (owlready2), run per entity in a subprocess. |
| `experiments/dataset_creation/wikidata_cache.py` | Per-article Wikidata KG cache + `confirm()` oracle. |
| `custom_family_bench/family_TBOX_groundtruth.ttl` | Family TBox (24 object properties, 5 SWRL rules incl. the sibling rule, 2 property chains; `Ancestor`/`DomainEntity` removed). |
| `experiments/dataset_creation/ground_truth.csv` | Source article list (Wikidata items + enwiki URLs). |

---

## 3. Setup (one-time)

```bash
cd <repo-root>
python3.12 -m venv .venv           # Python 3.12/3.11 (NOT 3.14 — spaCy pin, rdflib recursion)
source .venv/bin/activate
pip install rdflib owlready2       # + Java on PATH (owlready2 bundles Pellet/HermiT)
```

> **Set your email** in the User-Agent before any large run: edit
> `build_grounded_corpus.py` (~line 30) and replace
> `contact your-email@example.com` with a real address (Wikimedia etiquette;
> reduces throttling).

---

## 4. Running

### Smoke test (1 entity, ~20s)
```bash
python experiments/dataset_creation/build_grounded_corpus.py --qids Q57304 --out /tmp/corpus_test
```

### Small batch (first N articles)
```bash
python experiments/dataset_creation/build_grounded_corpus.py --limit 20
```

### Full corpus (all 503 articles in the CSV)
```bash
nohup python experiments/dataset_creation/build_grounded_corpus.py \
      --sleep 1.5 > corpus_build.log 2>&1 &
tail -f corpus_build.log
```

Defaults (override any):
`--csv experiments/dataset_creation/ground_truth.csv`,
`--out custom_family_bench/royalty/new_corpus`,
`--tbox custom_family_bench/family_TBOX_groundtruth.ttl`,
`--sleep 1.0`. Other flags: `--qids Q1,Q2` (explicit list), `--no-reason` (skip inference).

### Recommended two-pass strategy (full run)
The Pellet reasoner (JVM) is the slow, intermittently-flaky part — split it out so a
reasoner hiccup never forces re-fetching the Wikidata/Wikipedia data.

```bash
# Pass 1 — data only: KG + provenance + text + Wikidata cache (fast)
python experiments/dataset_creation/build_grounded_corpus.py --no-reason --sleep 1.5

# Pass 2 — reason each base into its closure (resumable; skips finished ones)
TBOX=custom_family_bench/family_TBOX_groundtruth.ttl
OUT=custom_family_bench/royalty/new_corpus
for f in "$OUT"/Q*.ttl; do
  case "$f" in *_inferred.ttl) continue;; esac         # skip *_inferred.ttl
  q=$(basename "$f" .ttl); out="$OUT/${q}_inferred.ttl"
  [ -f "$out" ] && continue                             # skip already-reasoned
  for i in 1 2 3 4 5; do
    python experiments/dataset_creation/reason_pellet.py "$f" "$TBOX" "$out" && break
  done
done
```

---

## 5. Outputs (in `--out`, default `custom_family_bench/royalty/new_corpus/`)

| File | Contents |
|------|----------|
| `Q<id>.ttl` | Clean base KG — grounded relations (tiers 1–2) + `rdf:type` + `hasSex` + `wdtLink` + `owl:AllDifferent`. No provenance clutter. |
| `Q<id>_inferred.ttl` | Pellet closure (omitted with `--no-reason`). |
| `Q<id>.txt` | Denoised representative text. |
| `provenance.csv` | One row per relation: `article, subject, predicate, object, object_qid, grounded_by, in_wikidata, evidence`. |
| `wd_cache/Q<id>.json` | Per-article Wikidata family KG (canonical) — cache + confirmation oracle. |

---

## 6. Key design points

- **TBox `isSiblingOf`.** The ground-truth TBox derives siblings via the SWRL rule
  `hasParent(?x,?p) ∧ isParentOf(?p,?y) ∧ differentFrom(?x,?y) → isSiblingOf(?x,?y)`,
  which is why the base ABox asserts `owl:AllDifferent` (so `differentFrom` is
  entailed and no self-siblings are produced). The existing SWRL rules then
  cascade `isSiblingOf → hasBrother/hasSister`, and the chains give `isAuntOf`/`isUncleOf`.

- **Grounding provenance is a separate CSV**, not inline in the TTL, so the KG
  files stay clean for reasoning/evaluation. Each triple carries two independent
  signals: `grounded_by` (article evidence: hyperlink / text-mention / wikidata-only)
  and `in_wikidata` (Wikidata confirmation).

- **The Wikidata cache is a confirmation oracle.** `wikidata_cache.confirm(cache,
  s_qid, rel, o_qid)` maps any relation variant (`hasFather`/`hasChild`/`isFatherOf`…)
  to a canonical, direction-normalized key and checks membership — so it confirms
  regardless of predicate direction and correctly rejects hallucinated triples.
  `load_union(cache_dir)` gives the whole corpus's Wikidata KG for cross-article
  confirmation (e.g. scoring LLM-extracted triples from `main.py`).

---

## 7. Notes & caveats

- **Python version:** use 3.12/3.11. On 3.14, `spacy==3.8.14` has no wheel and
  rdflib's Turtle serializer overflows the recursion limit on rich ontologies.
- **Scale:** the full run is 503 articles × (~3 SPARQL + 1 HTML + ~10 pageprops +
  1 Pellet run) ≈ thousands of endpoint requests + hundreds of JVM launches →
  **~1–2 hours**. Retries + `--sleep` handle transient throttling.
- **`reason_pellet.py` metaclass conflict:** owlready2's pure-Python parser has an
  intermittent, load-order-dependent metaclass conflict; the script emits sorted
  N-Triples to reduce it and the driver loops retry up to 5×.
- **Comparison to original ground truth:** the article-grounded corpus is denser
  in family facts (all direct relation types + text-recovered relatives, then the
  SWRL closure) and tighter/cleaner in entities (only article-anchored relatives,
  no annotation bloat) than the Wikidata-CSV pipeline.
