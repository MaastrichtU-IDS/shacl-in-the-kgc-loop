# Q57304 Task 3 vector-matching evidence

This directory preserves the evidence for the vector entity-resolution
variant of the Q57304 walkthrough. The extraction and inference-before-SHACL
inputs are identical to the fuzzy-matching experiment; only the
entity-resolution method changes.

| File | Purpose |
|---|---|
| `extracted_graph.ttl` | Direct LLM extraction used in the accuracy comparison |
| `vector_entity_resolution_threshold_055.json` | Raw default-threshold result, including the incorrect Christina–Wilhelmina match |
| `vector_entity_resolution.json` | Final vector entity map at threshold 0.80 |
| `matched_triple_accuracy.json` | Vector-map TP, FP, FN, precision, recall, and F1 |
| `pre_shacl_graph.ttl` | Extraction snapshot immediately before the first SHACL call |
| `pre_shacl_graph_inferred.ttl` | The same snapshot after ontology inference |
| `shacl_before_inference.json` | Trimmed-SHACL result before inference |
| `shacl_after_inference.json` | Trimmed-SHACL result after inference |
| `task_manifest.json` | Run identifier and entity-resolution method |

Vector matching uses
`paraphrase-multilingual-MiniLM-L12-v2`, a 0.70 name weight, a 0.30
one-hop family-context weight, and globally optimal one-to-one Hungarian
assignment. The final acceptance threshold is 0.80. The uncalibrated 0.55
result is retained so the threshold decision remains auditable.

The inferred ground truth is
`custom_family_bench/royalty/ground_truths/Q57304_inferred.ttl`; the SHACL
shapes are `custom_family_bench/family_shacl_trimmed_final.ttl`.
