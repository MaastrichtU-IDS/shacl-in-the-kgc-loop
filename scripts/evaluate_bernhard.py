"""Reproduce Q57304 matched-triple accuracy from the preserved artifacts."""

from __future__ import annotations

import argparse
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

DEFAULT_ARTIFACTS = Path("experiments/bernhard_task3_fuzzy_artifacts")
INFERRED_GT = Path(
    "custom_family_bench/royalty/ground_truths/Q57304_inferred.ttl"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare the Q57304 extracted graph with inferred ground truth on "
            "the entity-resolved, predicate-comparable triple slice."
        )
    )
    parser.add_argument(
        "--extracted-graph",
        type=Path,
        default=DEFAULT_ARTIFACTS / "extracted_graph.ttl",
    )
    parser.add_argument(
        "--entity-map",
        type=Path,
        default=DEFAULT_ARTIFACTS / "entity_resolution.json",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    entity_mapping = get_entity_mapping(str(args.entity_map))
    extracted = load_and_normalize_graph(str(args.extracted_graph), entity_mapping)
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

    payload = {
        "comparison": {
            "extracted_graph": args.extracted_graph.as_posix(),
            "entity_map": args.entity_map.as_posix(),
            "inferred_ground_truth": INFERRED_GT.as_posix(),
        },
        "metrics": metrics,
    }
    rendered = json.dumps(payload, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote matched-triple metrics to {args.output}")
    print(rendered)


if __name__ == "__main__":
    main()
