#!/usr/bin/env python3
"""Materialize the Pellet (owlready2) closure of an ABox + TBox and write the
family-relation closure as Turtle.

Run standalone (owlready2's metaclasses conflict with pyshacl/owlrl in-process):

    python experiments/dataset_creation/reason_pellet.py ABOX.ttl TBOX.ttl OUT.ttl

The N-Triples are emitted in sorted order to avoid owlready2's intermittent,
order-dependent metaclass-conflict on load; wrap this call in a small retry loop.
"""
import sys, tempfile, argparse
sys.setrecursionlimit(20000)
import rdflib

FAM = "http://example.com/family_TBOX.ttl#"
ENT = "http://example.com/data#"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
FAM_CLASSES = {"Man", "Woman", "Person", "Male", "Female", "Sex", "Ancestor"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("abox"); ap.add_argument("tbox"); ap.add_argument("out")
    ap.add_argument("--reasoner", choices=["pellet", "hermit"], default="pellet")
    a = ap.parse_args()

    merged = rdflib.Graph(); merged.parse(a.tbox); merged.parse(a.abox)
    nt = tempfile.NamedTemporaryFile("w", suffix=".nt", delete=False)
    for line in sorted(merged.serialize(format="nt", encoding="utf-8").decode().splitlines()):
        if line.strip():
            nt.write(line + "\n")
    nt.close()

    import owlready2, owlready2.driver
    owlready2.driver.owlready2_optimized = None          # force pure-Python parser
    import owlready2 as owl2
    owl2.set_log_level(0)
    world = owl2.World()
    onto = world.get_ontology("file://" + nt.name).load()
    with onto:
        if a.reasoner == "pellet":
            owl2.sync_reasoner_pellet(world, infer_property_values=True,
                                      infer_data_property_values=True, debug=0)
        else:
            owl2.sync_reasoner(world, infer_property_values=True,
                               ignore_unsupported_datatypes=True, debug=0)

    g = world.as_rdflib_graph()
    from rdflib import URIRef
    is_ent = lambda u: isinstance(u, URIRef) and str(u).startswith(ENT)
    ln = lambda u: str(u).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
    out = rdflib.Graph(); out.bind("", FAM); out.bind("data", ENT)
    for s, p, o in g:
        sp = str(p)
        if sp == RDF_TYPE and is_ent(s) and isinstance(o, URIRef) and str(o).startswith(FAM) and ln(o) in FAM_CLASSES:
            out.add((s, p, o))
        elif sp.startswith(FAM) and is_ent(s) and is_ent(o) and s != o:
            out.add((s, p, o))
    out.serialize(a.out, format="turtle")
    print(f"  reasoned: {len(out)} family triples -> {a.out}")


if __name__ == "__main__":
    main()
