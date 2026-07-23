# Task 3 Vector-Matching Report — Q57304 Bernhard Walkthrough

## 1. Objective

Run the Q57304 walkthrough for Prince Bernhard of Lippe-Biesterfeld and:

1. run entity resolution;
2. apply ontology inference before SHACL validation;
3. report triple-level accuracy by comparing the extracted graph with the
   inferred Q57304 ground-truth graph on the entity-resolved, comparable
   triple slice.

## 2. Inputs

| Role | File |
|---|---|
| Source text | `custom_family_bench/royalty/denoised_texts_fuzzy_match/Q57304.txt` |
| Ontology / inference TBOX | `custom_family_bench/family_TBOX.ttl` |
| SHACL shapes | `custom_family_bench/family_shacl_trimmed_final.ttl` |
| Extracted graph | `experiments/bernhard_task3_vector_artifacts/extracted_graph.ttl` |
| Final vector entity-resolution map | `experiments/bernhard_task3_vector_artifacts/vector_entity_resolution.json` |
| Raw vector entity-resolution map | `experiments/bernhard_task3_vector_artifacts/vector_entity_resolution_threshold_055.json` |
| Inferred ground truth | `custom_family_bench/royalty/ground_truths/Q57304_inferred.ttl` |

The extracted graph started from an empty data graph. Therefore,
`extracted_graph.ttl` is the preserved copy of the walkthrough's
`delta_graph.ttl` and contains the triples produced during the walkthrough.
Its SHA-256 hash is identical to the extracted graph used in the fuzzy
experiment. The pre-SHACL and inferred pre-SHACL graphs are also byte-for-byte
identical. Entity resolution is therefore the only changed experimental
component.

## 3. Walkthrough result

The walkthrough used `google/gemini-3.1-flash-lite` through OpenRouter with
temperature `0.0`. It completed normally:

| Measure | Result |
|---|---:|
| Entry | `335_335` |
| Done reason | `llm_finished` |
| LLM iterations | 5 |
| Extracted triples | 22 |
| Final SHACL result in the agent loop | Conformant |

## 4. Task 3.1 — Entity resolution

Entity resolution maps extracted URIs to the corresponding URIs in the
Q57304 ground-truth graph before triples are compared. This variant represents
names and normalized one-hop family context with
`paraphrase-multilingual-MiniLM-L12-v2` embeddings. It combines name and
context cosine similarity and uses Hungarian assignment to obtain a globally
optimal one-to-one mapping.

Final vector configuration:

| Parameter | Value |
|---|---:|
| Name-similarity weight | 0.70 |
| Family-context weight | 0.30 |
| Acceptance threshold | 0.80 |
| Assignment | Hungarian, one-to-one |

| Extracted entity | Ground-truth entity | Score | Status |
|---|---|---:|---|
| `Beatrix_of_the_Netherlands` | Beatrix of the Netherlands | 0.9954 | Matched |
| `Juliana_of_the_Netherlands` | Juliana of the Netherlands | 0.9717 | Matched |
| `Bernhard_of_Lippe_Biesterfeld` | Prince Bernhard of Lippe-Biesterfeld | 0.9100 | Matched |
| `Christina_of_the_Netherlands` | — | — | Unmatched |
| `Irene_of_the_Netherlands` | — | — | Unmatched |
| `Margriet_of_the_Netherlands` | — | — | Unmatched |

Summary:

| Measure | Result |
|---|---:|
| Extracted entities | 6 |
| Matched entities | 3 |
| Unmatched entities | 3 |
| Entity-resolution coverage | 50% |

### Threshold calibration

At the initial default threshold of 0.55, the vector resolver accepted four
matches. Three were correct, but one was not:

```text
Christina_of_the_Netherlands
→ Wilhelmina of the Netherlands
score = 0.7531
```

The shared phrase “of the Netherlands” and similar family context raised the
semantic similarity even though these are different people. The three
verified identity matches scored 0.9100 or higher. The acceptance threshold
was therefore calibrated to 0.80 for this Q57304 walkthrough. This retained
all three verified matches and rejected the incorrect Christina–Wilhelmina
pair. Both the raw 0.55 output and final 0.80 output are preserved for audit.

At the final threshold, Christina, Irene, and Margriet remain unmatched.
Their triples are excluded from matched-triple accuracy rather than being
forced onto incorrect ground-truth entities.

## 5. What “inferred ground truth vs extracted on matched triples” means

The primary comparison is:

```text
entity-resolved extracted_graph.ttl
                         versus
                 Q57304_inferred.ttl
```

The extracted graph is **not inferred for this primary accuracy result**.
Inference on the extracted graph is used separately in Task 3.2 for the
inference-before-SHACL experiment.

The matched/comparable triple slice is constructed as follows:

1. Load the 22 triples from the preserved `extracted_graph.ttl`.
2. Replace extracted entity URIs with their ground-truth URIs using
   `vector_entity_resolution.json`.
3. Remove metadata predicates such as labels, source-position annotations,
   Wikidata links, aliases, and date/sex metadata.
4. Retain extracted triples whose resource endpoints resolve to matched
   ground-truth entities (ontology classes remain allowed as type objects).
5. Retain predicates represented in the ground-truth graph.
6. Restrict the inferred ground truth to the same matched entities, ontology
   classes, and comparable predicate set.
7. Calculate exact triple-set intersection and differences.

Formally:

```text
TP = extracted_matched ∩ inferred_ground_truth_matched
FP = extracted_matched − inferred_ground_truth_matched
FN = inferred_ground_truth_matched − extracted_matched
```

This is not an accuracy claim over all 22 extracted triples or all 765
inferred-ground-truth triples. It is accuracy over the entity-resolved,
predicate-comparable triple slice requested by the task.

## 6. Matched/comparable triple sets

### 6.1 Extracted matched triples

After entity resolution and comparable-slice filtering, 8 extracted triples
remain:

```text
Beatrix_of_the_Netherlands isChildOf Juliana_of_the_Netherlands
Beatrix_of_the_Netherlands isChildOf Prince_Bernhard_of_Lippe-Biesterfeld
Beatrix_of_the_Netherlands type Person
Beatrix_of_the_Netherlands type Woman
Juliana_of_the_Netherlands type Person
Juliana_of_the_Netherlands type Woman
Prince_Bernhard_of_Lippe-Biesterfeld type Man
Prince_Bernhard_of_Lippe-Biesterfeld type Person
```

### 6.2 Inferred-ground-truth matched triples

The equivalent inferred-ground-truth slice contains 10 triples:

```text
Beatrix_of_the_Netherlands isChildOf Juliana_of_the_Netherlands
Beatrix_of_the_Netherlands isChildOf Prince_Bernhard_of_Lippe-Biesterfeld
Beatrix_of_the_Netherlands type Person
Beatrix_of_the_Netherlands type Woman
Juliana_of_the_Netherlands type Ancestor
Juliana_of_the_Netherlands type Person
Juliana_of_the_Netherlands type Woman
Prince_Bernhard_of_Lippe-Biesterfeld type Ancestor
Prince_Bernhard_of_Lippe-Biesterfeld type Man
Prince_Bernhard_of_Lippe-Biesterfeld type Person
```

## 7. Triple-level results

Entity resolution and triple matching are separate operations:

```text
Entity resolution:
    Bernhard_of_Lippe_Biesterfeld
    = Prince_Bernhard_of_Lippe-Biesterfeld

Triple matching after entity resolution:
    Is the resolved fact
    Beatrix isChildOf Prince_Bernhard
    present in the inferred ground truth?
```

The first operation aligns node identities. The second operation evaluates
facts (subject–predicate–object triples) after those identities have been
aligned.

### True positives

All 8 comparable extracted triples occur in the inferred ground truth:

```text
Beatrix_of_the_Netherlands isChildOf Juliana_of_the_Netherlands
Beatrix_of_the_Netherlands isChildOf Prince_Bernhard_of_Lippe-Biesterfeld
Beatrix_of_the_Netherlands type Person
Beatrix_of_the_Netherlands type Woman
Juliana_of_the_Netherlands type Person
Juliana_of_the_Netherlands type Woman
Prince_Bernhard_of_Lippe-Biesterfeld type Man
Prince_Bernhard_of_Lippe-Biesterfeld type Person
```

Meaning in this experiment: a true positive is a fact produced by the
extracted graph that, after entity URI resolution, is also present in
`Q57304_inferred.ttl`.

### False positives

None.

Meaning in this experiment: a false positive would be a fact produced by the
extracted graph whose entities were successfully resolved but whose complete
subject–predicate–object triple was not present in `Q57304_inferred.ttl`.
There were no such facts in the comparable slice.

### False negatives

The inferred ground truth contains two matched triples that are not explicitly
present in the extracted graph:

```text
Juliana_of_the_Netherlands type Ancestor
Prince_Bernhard_of_Lippe-Biesterfeld type Ancestor
```

Meaning in this experiment: a false negative is a fact present in the matched
slice of `Q57304_inferred.ttl` but absent from the extracted graph. Both false
negatives are inferred class assertions rather than incorrect person-name
matches.

## 8. Accuracy metrics

| Measure | Calculation | Result |
|---|---|---:|
| **True positives (TP)**<br><small>Extracted facts also found in inferred GT</small> | — | 8 |
| **False positives (FP)**<br><small>Extracted facts not found in inferred GT</small> | — | 0 |
| **False negatives (FN)**<br><small>Inferred-GT facts missing from extraction</small> | — | 2 |
| **Matched extracted triples**<br><small>All extracted facts evaluated after entity resolution</small> | `TP + FP` | 8 |
| **Matched inferred-GT triples**<br><small>All expected facts in the comparable GT slice</small> | `TP + FN` | 10 |
| **Matched-triple precision / accuracy**<br><small>Share of evaluated extracted facts that are correct</small> | `TP / (TP + FP)` | **1.0000 (100%)** |
| **Recall against inferred GT**<br><small>Share of expected comparable GT facts that were extracted</small> | `TP / (TP + FN)` | **0.8000 (80%)** |
| **F1**<br><small>Balance between precision and recall</small> | `2PR / (P + R)` | **0.8889 (88.89%)** |

Interpretation: every extracted triple that was comparable after entity
resolution was present in the inferred ground truth. The extracted graph
missed two inferred `Ancestor` type assertions, so recall is lower than
precision.

## 9. Task 3.2 — Inference before SHACL

For this experiment, the first data-graph snapshot created after the LLM edits
but before its first SHACL call was extracted:

```text
experiments/bernhard_task3_vector_artifacts/pre_shacl_graph.ttl
```

Pellet inference with `family_TBOX.ttl` produced:

```text
experiments/bernhard_task3_vector_artifacts/pre_shacl_graph_inferred.ttl
```

| Measure | Before inference | After inference |
|---|---:|---:|
| Triples | 21 | 118 |
| Newly inferred triples | — | 97 |
| SHACL shapes | `family_shacl_trimmed_final.ttl` | `family_shacl_trimmed_final.ttl` |
| SHACL conforms | No | Yes |
| SHACL violations | 1 | 0 |

Before inference, SHACL reported:

```text
marriedTo relation is not symmetric — reciprocal fact missing.
```

The extracted pre-SHACL graph contained:

```text
Bernhard marriedTo Juliana
```

Ontology inference materialized the reciprocal fact:

```text
Juliana marriedTo Bernhard
```

The inferred graph then passed the trimmed SHACL shapes without violations.

## 10. Conclusion

Using the calibrated vector entity map, the Q57304 extracted graph achieved
**100% matched-triple precision/accuracy**, **80% recall**, and **88.89% F1**
against the inferred ground truth on the comparable slice. The raw threshold
experiment also showed why vector scores must be calibrated: 0.55 admitted
one incorrect identity match, while 0.80 retained the three verified matches.
Inference before SHACL materialized the missing reciprocal `marriedTo` fact
and changed the pre-validation graph from non-conformant (one violation) to
conformant (zero violations).
