# Q57304 Task 3 evidence

This directory preserves the compact, reproducible evidence used by
`experiments/bernhard_task3_fuzzy_matching_report.md`. Entity resolution in
this evidence set was produced with `fuzzy_entity_match.py`. The complete live
run directory is
intentionally excluded from Git because it contains large model traces and
duplicate intermediate files.

| File | Purpose |
|---|---|
| `extracted_graph.ttl` | Direct model extraction used in the primary accuracy comparison |
| `entity_resolution.json` | Extracted-to-ground-truth entity URI matches |
| `matched_triple_accuracy.json` | TP, FP, FN, precision, recall, and F1 |
| `pre_shacl_graph.ttl` | Extraction snapshot immediately before the first SHACL call |
| `pre_shacl_graph_inferred.ttl` | The same snapshot after ontology inference |
| `shacl_before_inference.json` | SHACL result for the raw pre-SHACL graph |
| `shacl_after_inference.json` | SHACL result for the inferred pre-SHACL graph |
| `task_manifest.json` | Run identifier and completion metadata |

The inferred ground truth remains at
`custom_family_bench/royalty/ground_truths/Q57304_inferred.ttl`; the SHACL
shapes are `custom_family_bench/family_shacl_trimmed_final.ttl`.
