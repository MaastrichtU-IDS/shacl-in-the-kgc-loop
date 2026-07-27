#!/usr/bin/env python3
"""Exercise every retained WRONG shape with an isolated synthetic graph."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pyshacl import validate
from rdflib import Graph, Namespace, RDF, URIRef


ROOT = Path(__file__).resolve().parents[1]
SHAPES_PATH = (
    ROOT
    / "custom_family_bench"
    / "family_shacl_trimmed_final_with_inference.ttl"
)

FAMILY = Namespace("http://example.com/family_TBOX.ttl#")
DATA = Namespace("http://example.com/test-data#")
OWL = Namespace("http://www.w3.org/2002/07/owl#")
SH = Namespace("http://www.w3.org/ns/shacl#")


@dataclass(frozen=True)
class Case:
    name: str
    expected_shape: URIRef
    triples: tuple[tuple, ...]


def t(subject, predicate, obj):
    return (subject, predicate, obj)


CASES = (
    Case(
        "hasFather cardinality",
        FAMILY["Person-hasFather-Cardinality"],
        (
            t(DATA.child1, RDF.type, FAMILY.Person),
            t(DATA.child1, FAMILY.hasFather, DATA.father1),
            t(DATA.child1, FAMILY.hasFather, DATA.father2),
        ),
    ),
    Case(
        "hasMother cardinality",
        FAMILY["Person-hasMother-Cardinality"],
        (
            t(DATA.child2, RDF.type, FAMILY.Person),
            t(DATA.child2, FAMILY.hasMother, DATA.mother1),
            t(DATA.child2, FAMILY.hasMother, DATA.mother2),
        ),
    ),
    Case(
        "hasParent cardinality",
        FAMILY["Person-hasParent-Cardinality"],
        (
            t(DATA.child3, RDF.type, FAMILY.Person),
            t(DATA.child3, FAMILY.hasParent, DATA.parent1),
            t(DATA.child3, FAMILY.hasParent, DATA.parent2),
            t(DATA.child3, FAMILY.hasParent, DATA.parent3),
        ),
    ),
    Case(
        "brother versus parent relation",
        FAMILY["Man-isBrotherOf-Disjoint"],
        (
            t(DATA.brother, RDF.type, FAMILY.Man),
            t(DATA.brother, FAMILY.isBrotherOf, DATA.relative1),
            t(DATA.brother, FAMILY.isFatherOf, DATA.relative1),
        ),
    ),
    Case(
        "sister versus parent relation",
        FAMILY["Woman-isSisterOf-Disjoint"],
        (
            t(DATA.sister, RDF.type, FAMILY.Woman),
            t(DATA.sister, FAMILY.isSisterOf, DATA.relative2),
            t(DATA.sister, FAMILY.isMotherOf, DATA.relative2),
        ),
    ),
    Case(
        "hasParent irreflexivity",
        FAMILY["Person-hasParent-Irreflexive"],
        (
            t(DATA.selfParent, RDF.type, FAMILY.Person),
            t(DATA.selfParent, FAMILY.hasParent, DATA.selfParent),
        ),
    ),
    Case(
        "hasParent asymmetry",
        FAMILY["Person-hasParent-Asymmetric"],
        (
            t(DATA.personA, RDF.type, FAMILY.Person),
            t(DATA.personB, RDF.type, FAMILY.Person),
            t(DATA.personA, FAMILY.hasParent, DATA.personB),
            t(DATA.personB, FAMILY.hasParent, DATA.personA),
        ),
    ),
    Case(
        "Man also typed Woman",
        FAMILY.MaleFemaleDisjointShape,
        (
            t(DATA.dualSex1, RDF.type, FAMILY.Man),
            t(DATA.dualSex1, RDF.type, FAMILY.Woman),
        ),
    ),
    Case(
        "Woman also typed Man",
        FAMILY.FemaleMaleDisjointShape,
        (
            t(DATA.dualSex2, RDF.type, FAMILY.Woman),
            t(DATA.dualSex2, RDF.type, FAMILY.Man),
        ),
    ),
    Case(
        "biological mother cardinality",
        FAMILY["Person-hasBiologicalMother-Cardinality"],
        (
            t(DATA.child4, RDF.type, FAMILY.Person),
            t(DATA.child4, FAMILY.hasBiologicalMother, DATA.bioMother1),
            t(DATA.child4, FAMILY.hasBiologicalMother, DATA.bioMother2),
        ),
    ),
    Case(
        "Mother requires child",
        FAMILY.MotherRequiresChildShape,
        (t(DATA.motherWithoutChild, RDF.type, FAMILY.Mother),),
    ),
    Case(
        "sameAs and differentFrom contradiction",
        FAMILY.IdentityContradictionShape,
        (
            t(DATA.alias1, RDF.type, FAMILY.Person),
            t(DATA.alias1, OWL.sameAs, DATA.alias2),
            t(DATA.alias1, OWL.differentFrom, DATA.alias2),
        ),
    ),
    Case(
        "uncle versus parent relation",
        FAMILY["Man-isUncleOf-Disjoint"],
        (
            t(DATA.uncle, RDF.type, FAMILY.Man),
            t(DATA.uncle, FAMILY.isUncleOf, DATA.nibling1),
            t(DATA.uncle, FAMILY.isFatherOf, DATA.nibling1),
        ),
    ),
    Case(
        "aunt versus parent relation",
        FAMILY["Woman-isAuntOf-Disjoint"],
        (
            t(DATA.aunt, RDF.type, FAMILY.Woman),
            t(DATA.aunt, FAMILY.isAuntOf, DATA.nibling2),
            t(DATA.aunt, FAMILY.isMotherOf, DATA.nibling2),
        ),
    ),
    Case(
        "uncle direction",
        FAMILY.UncleDirectionShape,
        (
            t(DATA.reversedUncle, RDF.type, FAMILY.Person),
            t(DATA.reversedUncle, FAMILY.isUncleOf, DATA.actualParent1),
            t(DATA.actualParent1, FAMILY.isParentOf, DATA.reversedUncle),
        ),
    ),
    Case(
        "aunt direction",
        FAMILY.AuntDirectionShape,
        (
            t(DATA.reversedAunt, RDF.type, FAMILY.Person),
            t(DATA.reversedAunt, FAMILY.isAuntOf, DATA.actualParent2),
            t(DATA.actualParent2, FAMILY.isParentOf, DATA.reversedAunt),
        ),
    ),
    Case(
        "uncle irreflexivity",
        FAMILY["Person-isUncleOf-Irreflexive"],
        (
            t(DATA.selfUncle, RDF.type, FAMILY.Person),
            t(DATA.selfUncle, FAMILY.isUncleOf, DATA.selfUncle),
        ),
    ),
    Case(
        "aunt irreflexivity",
        FAMILY["Person-isAuntOf-Irreflexive"],
        (
            t(DATA.selfAunt, RDF.type, FAMILY.Person),
            t(DATA.selfAunt, FAMILY.isAuntOf, DATA.selfAunt),
        ),
    ),
    Case(
        "inverse isFatherOf cardinality",
        FAMILY["Person-isFatherOf-Inverse-Cardinality"],
        (
            t(DATA.child5, RDF.type, FAMILY.Person),
            t(DATA.father3, FAMILY.isFatherOf, DATA.child5),
            t(DATA.father4, FAMILY.isFatherOf, DATA.child5),
        ),
    ),
    Case(
        "inverse isMotherOf cardinality",
        FAMILY["Person-isMotherOf-Inverse-Cardinality"],
        (
            t(DATA.child6, RDF.type, FAMILY.Person),
            t(DATA.mother3, FAMILY.isMotherOf, DATA.child6),
            t(DATA.mother4, FAMILY.isMotherOf, DATA.child6),
        ),
    ),
    Case(
        "grandparent direction",
        FAMILY.GrandparentDirectionShape,
        (
            t(DATA.reversedGrandchild, RDF.type, FAMILY.Person),
            t(
                DATA.reversedGrandchild,
                FAMILY.isGrandparentOf,
                DATA.actualGrandparent,
            ),
            t(DATA.reversedGrandchild, FAMILY.hasParent, DATA.middleParent),
            t(DATA.middleParent, FAMILY.hasParent, DATA.actualGrandparent),
        ),
    ),
    Case(
        "grandparent irreflexivity",
        FAMILY["Person-isGrandparentOf-Irreflexive"],
        (
            t(DATA.selfGrandparent, RDF.type, FAMILY.Person),
            t(
                DATA.selfGrandparent,
                FAMILY.isGrandparentOf,
                DATA.selfGrandparent,
            ),
        ),
    ),
)


def source_shapes(data: Graph, shapes: Graph) -> set[URIRef]:
    _, report, _ = validate(
        data_graph=data,
        shacl_graph=shapes,
        advanced=True,
        abort_on_first=False,
    )
    reported = {shape for shape in report.objects(None, SH.sourceShape)}
    normalized = set(reported)
    for source_shape in reported:
        normalized.update(shapes.subjects(SH.property, source_shape))
    return normalized


def graph_from(triples: tuple[tuple, ...]) -> Graph:
    graph = Graph()
    graph.bind("", FAMILY)
    graph.bind("data", DATA)
    graph.bind("owl", OWL)
    for triple in triples:
        graph.add(triple)
    return graph


def main() -> int:
    shapes = Graph().parse(SHAPES_PATH, format="turtle")
    results = []
    failures = []

    for case in CASES:
        reported_shapes = source_shapes(graph_from(case.triples), shapes)
        passed = case.expected_shape in reported_shapes
        results.append(
            {
                "case": case.name,
                "expected_shape": str(case.expected_shape),
                "reported_shape_count": len(reported_shapes),
                "status": "PASS" if passed else "FAIL",
            }
        )
        if not passed:
            failures.append(
                f"{case.name}: expected source shape {case.expected_shape}"
            )

    clean = Graph()
    clean.bind("", FAMILY)
    clean.add((DATA.cleanPerson, RDF.type, FAMILY.Person))
    clean.add((DATA.cleanPerson, FAMILY.hasFather, DATA.cleanFather))
    clean.add((DATA.cleanFather, RDF.type, FAMILY.Man))
    clean_shapes = source_shapes(clean, shapes)
    if clean_shapes:
        failures.append(
            "Clean negative-control graph unexpectedly produced: "
            + ", ".join(sorted(map(str, clean_shapes)))
        )

    declared_validation_shapes = {
        shape
        for shape in shapes.subjects(RDF.type, SH.NodeShape)
    } | {
        shape
        for shape in shapes.subjects(RDF.type, SH.PropertyShape)
    }
    infrastructure_shapes: set[URIRef] = set()
    expected_shapes = {case.expected_shape for case in CASES}
    untested = declared_validation_shapes - expected_shapes - infrastructure_shapes
    if untested:
        failures.append(
            "Declared validation shapes without an explicit test case: "
            + ", ".join(sorted(map(str, untested)))
        )

    output = {
        "retained_shape_cases": len(CASES),
        "passed_shape_cases": sum(r["status"] == "PASS" for r in results),
        "clean_negative_control": "PASS" if not clean_shapes else "FAIL",
        "declared_validation_shapes": len(declared_validation_shapes),
        "untested_declared_shapes": sorted(map(str, untested)),
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "results": results,
    }
    print(json.dumps(output, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
