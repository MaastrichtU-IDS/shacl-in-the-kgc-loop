"""Reproduce Q57304 matched-triple accuracy from the preserved artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.metrics.precision_recall import (
    calculate_metrics,
    filter_extracted_triples,
    filter_ground_truth_triples,
    get_entity_mapping,
    load_and_normalize_graph,
)

ARTIFACTS = Path("experiments/bernhard_task3_artifacts")
EXTRACTED = ARTIFACTS / "extracted_graph.ttl"
ENTITY_MAP = ARTIFACTS / "entity_resolution.json"
INFERRED_GT = Path(
    "custom_family_bench/royalty/ground_truths/Q57304_inferred.ttl"
)


def main() -> None:
    entity_mapping = get_entity_mapping(str(ENTITY_MAP))
    extracted = load_and_normalize_graph(str(EXTRACTED), entity_mapping)
    inferred_gt = load_and_normalize_graph(str(INFERRED_GT))

    matched_extracted = filter_extracted_triples(
        extracted, inferred_gt, entity_mapping
    )
    matched_gt = filter_ground_truth_triples(
        inferred_gt, matched_extracted, entity_mapping
    )
    metrics = calculate_metrics(matched_extracted, matched_gt)
    metrics.update(
        {
            "true_positives": sorted(matched_extracted & matched_gt),
            "false_positives": sorted(matched_extracted - matched_gt),
            "false_negatives": sorted(matched_gt - matched_extracted),
        }
    )

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
