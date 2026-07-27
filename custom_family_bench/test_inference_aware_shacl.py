#!/usr/bin/env python3
"""Check the MISSING-vs-WRONG behavior of the inference-aware SHACL schema."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from pyshacl import validate
from rdflib import Graph, Namespace, RDF


ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "custom_family_bench"
RAW_PATH = BENCH / "inference_test_extracted_graph.ttl"
INFERRED_PATH = BENCH / "inference_test_extracted_graph_inferred.ttl"
WRONG_PATH = BENCH / "inference_test_wrong_graph.ttl"
TBOX_PATH = BENCH / "family_TBOX.ttl"
OLD_SHAPES_PATH = BENCH / "family_shacl_trimmed_final.ttl"
NEW_SHAPES_PATH = BENCH / "family_shacl_trimmed_final_with_inference.ttl"
INFER_SCRIPT = ROOT / "experiments" / "infer_kg.py"

FAMILY = Namespace("http://example.com/family_TBOX.ttl#")
DATA = Namespace("http://example.com/data#")
SH = Namespace("http://www.w3.org/ns/shacl#")


def validation_messages(data: Graph, shapes: Graph) -> list[str]:
    _, report, _ = validate(
        data_graph=data,
        shacl_graph=shapes,
        advanced=True,
        abort_on_first=False,
    )
    return sorted(str(message) for message in report.objects(None, SH.resultMessage))


def require_triple(graph: Graph, triple: tuple, label: str, failures: list[str]) -> None:
    if triple not in graph:
        failures.append(f"Missing inferred triple: {label}")


def main() -> int:
    reasoner_env = os.environ.copy()
    reasoner_env["LC_ALL"] = "C"
    reasoner_env["LANG"] = "C"
    reasoner_env["JAVA_TOOL_OPTIONS"] = "-Duser.language=en -Duser.country=US"
    subprocess.run(
        [
            sys.executable,
            str(INFER_SCRIPT),
            str(RAW_PATH),
            "--tbox",
            str(TBOX_PATH),
            "--output",
            str(INFERRED_PATH),
        ],
        cwd=ROOT,
        env=reasoner_env,
        check=True,
    )

    raw = Graph().parse(RAW_PATH, format="turtle")
    inferred = Graph().parse(INFERRED_PATH, format="turtle")
    wrong = Graph().parse(WRONG_PATH, format="turtle")
    old_shapes = Graph().parse(OLD_SHAPES_PATH, format="turtle")
    new_shapes = Graph().parse(NEW_SHAPES_PATH, format="turtle")
    failures: list[str] = []

    expected_inferences = [
        ((DATA.beth, FAMILY.marriedTo, DATA.alex), "marriedTo symmetry"),
        ((DATA.child, FAMILY.hasFather, DATA.alex), "isFatherOf inverse"),
        ((DATA.alex, RDF.type, FAMILY.Man), "isFatherOf domain"),
        ((DATA.child, RDF.type, FAMILY.Person), "isFatherOf range"),
        ((DATA.sibling, FAMILY.isSiblingOf, DATA.child), "isSiblingOf symmetry"),
        (
            (DATA.grandchild, FAMILY.hasAncestor, DATA.grandparent),
            "ancestor closure",
        ),
        (
            (DATA.grandparent, FAMILY.isGrandparentOf, DATA.grandchild),
            "grandparent property chain",
        ),
        (
            (DATA.inverseChild, FAMILY.isChildOf, DATA.parentWithChild),
            "hasChild inverse isChildOf",
        ),
        (
            (DATA.inverseChild, FAMILY.hasParent, DATA.parentWithChild),
            "isChildOf equivalent hasParent",
        ),
        ((DATA.uncleActor, RDF.type, FAMILY.Man), "isUncleOf domain"),
        ((DATA.auntActor, RDF.type, FAMILY.Woman), "isAuntOf domain"),
        ((DATA.sonObject, RDF.type, FAMILY.Man), "hasSon range"),
        ((DATA.daughterObject, RDF.type, FAMILY.Woman), "hasDaughter range"),
        ((DATA.sonSubject, RDF.type, FAMILY.Man), "isSonOf domain"),
        (
            (DATA.daughterSubject, RDF.type, FAMILY.Woman),
            "isDaughterOf domain",
        ),
        ((DATA.fatherObject, RDF.type, FAMILY.Man), "hasFather range"),
        ((DATA.motherObject, RDF.type, FAMILY.Woman), "hasMother range"),
        ((DATA.fatherChild, RDF.type, FAMILY.Person), "hasFather domain"),
        ((DATA.motherChild, RDF.type, FAMILY.Person), "hasMother domain"),
    ]
    for triple, label in expected_inferences:
        require_triple(inferred, triple, label, failures)

    old_raw_messages = validation_messages(raw, old_shapes)
    new_inferred_missing_messages = validation_messages(inferred, new_shapes)
    wrong_messages = validation_messages(wrong, new_shapes)

    forbidden_missing_fragments = [
        "marriedTo relation is not symmetric",
        "isSiblingOf relation is not symmetric",
        "missing back-fill",
        "transitive closure incomplete",
        "must be typed",
        "domain/range violation",
    ]
    for fragment in forbidden_missing_fragments:
        if any(fragment in message for message in new_inferred_missing_messages):
            failures.append(
                f"New inference-aware schema still reported MISSING: {fragment}"
            )

    if new_inferred_missing_messages:
        failures.append(
            "Inference-aware schema reported a violation on the inferred "
            "MISSING-only graph"
        )

    expected_wrong_fragments = [
        "Irreflexive violation",
        "Asymmetric violation",
        "isUncleOf value set must not overlap",
        "isGrandparentOf direction looks reversed",
    ]
    for fragment in expected_wrong_fragments:
        if not any(fragment in message for message in wrong_messages):
            failures.append(f"Expected persistent WRONG was not reported: {fragment}")

    result = {
        "raw_triples": len(raw),
        "inferred_triples": len(inferred),
        "newly_inferred_triples": len(inferred) - len(raw),
        "old_schema_raw_violation_count": len(old_raw_messages),
        "old_schema_raw_messages": old_raw_messages,
        "new_schema_inferred_missing_violation_count": len(
            new_inferred_missing_messages
        ),
        "new_schema_inferred_missing_messages": new_inferred_missing_messages,
        "wrong_graph_triples": len(wrong),
        "new_schema_wrong_violation_count": len(wrong_messages),
        "new_schema_wrong_messages": wrong_messages,
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
    }
    print(json.dumps(result, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
