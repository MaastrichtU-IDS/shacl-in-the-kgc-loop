"""Strip non-evaluative triples from the royalty ground-truth Turtle files.

Predicate blacklist below was derived by enumerating every unique predicate
actually present across custom_family_bench/royalty/ground_truths/*.ttl
(see git history / PR description for the full count-by-predicate dump).
Dropped predicates carry no relational or type fact used by eval:

  data:posIndicesFull, data:posIndicesPart  -- source-text char offsets
  data:wdtLink                              -- wikidata id link
  :alsoKnownAs                              -- alias strings
  rdfs:label                                -- display label
  owl:imports                               -- ontology boilerplate

rdf:type triples are kept except when the object is owl:Ontology or
owl:AnnotationProperty (pure vocabulary/ontology declarations, e.g.
`data: a owl:Ontology`, `data:wdtLink a owl:AnnotationProperty`).

Everything else -- rdf:type Person/Man/Woman/Ancestor, :hasSex (gender),
:hasParent, and every inferred relation predicate (:hasChild, :isAuntOf,
:hasRelation, ...) in the _inferred.ttl files -- is kept as-is.

Usage: uv run --with rdflib python helpers/clean_ground_truth.py
"""

from __future__ import annotations

from pathlib import Path

from rdflib import Graph, RDF, URIRef, OWL

SOURCE_DIR = Path("custom_family_bench/royalty/ground_truths")
TARGET_DIR = Path("custom_family_bench/royalty/ground_truths_clean")

BLACKLIST_PREDICATES = {
    URIRef("http://example.com/data#posIndicesFull"),
    URIRef("http://example.com/data#posIndicesPart"),
    URIRef("http://example.com/data#wdtLink"),
    URIRef("http://example.com/family_TBOX.ttl#alsoKnownAs"),
    URIRef("http://www.w3.org/2000/01/rdf-schema#label"),
    URIRef("http://www.w3.org/2002/07/owl#imports"),
}

BLACKLIST_TYPE_OBJECTS = {
    OWL.Ontology,
    OWL.AnnotationProperty,
}


def is_noise_triple(s: URIRef, p: URIRef, o) -> bool:
    if p in BLACKLIST_PREDICATES:
        return True
    if p == RDF.type and o in BLACKLIST_TYPE_OBJECTS:
        return True
    return False


def clean_file(src_path: Path, dst_path: Path) -> tuple[int, int]:
    graph = Graph()
    graph.parse(src_path)

    cleaned = Graph()
    for prefix, namespace in graph.namespace_manager.namespaces():
        cleaned.bind(prefix, namespace, override=True)

    total = 0
    kept = 0
    for s, p, o in graph:
        total += 1
        if is_noise_triple(s, p, o):
            continue
        cleaned.add((s, p, o))
        kept += 1

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.serialize(destination=dst_path, format="turtle")
    return total, kept


def main() -> None:
    ttl_files = sorted(SOURCE_DIR.glob("*.ttl"))
    if not ttl_files:
        raise SystemExit(f"No .ttl files found under {SOURCE_DIR}")

    total_before = 0
    total_after = 0
    for src_path in ttl_files:
        dst_path = TARGET_DIR / src_path.name
        before, after = clean_file(src_path, dst_path)
        total_before += before
        total_after += after

    print(f"Cleaned {len(ttl_files)} files -> {TARGET_DIR}")
    print(f"Triples: {total_before} -> {total_after} ({total_before - total_after} removed)")


if __name__ == "__main__":
    main()
