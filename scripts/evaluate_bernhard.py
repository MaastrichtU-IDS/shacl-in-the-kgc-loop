"""
Evaluate the extracted graph for Prince_Bernhard_of_Lippe-Biesterfeld against
ground_truth.csv, computing precision / recall / F1 at the triple level.

Ground truth triples are derived from two sources:
  1. Rows where article == Bernhard's Wikipedia URL  →  Bernhard hasParent <parent>
  2. Rows where parent == Bernhard's Q-ID           →  <child> hasParent Bernhard
     (these relations are visible in the same article text)

The extracted graph uses specialised predicates (:hasFather, :hasMother,
:hasDaughter, :hasSon) which are mapped to :hasParent before comparison.

Entity name normalisation:
  - URL-decode the local name
  - Replace underscores with spaces
  - Lower-case for matching

Run from the project root:
    python scripts/evaluate_bernhard.py
"""

from __future__ import annotations

import csv
import urllib.parse
from pathlib import Path

from rdflib import Graph, Namespace, URIRef

ARTICLE_URL = "https://en.wikipedia.org/wiki/Prince_Bernhard_of_Lippe-Biesterfeld"
BERNHARD_QID = "http://www.wikidata.org/entity/Q57304"
GROUND_TRUTH_CSV = Path("custom_family_bench/royalty/ground_truth.csv")
EXTRACTED_TTL = Path("results/bernhard_run/Prince_Bernhard_of_Lippe-Biesterfeld/final_data_graph.ttl")

ONT = Namespace("http://example.com/family_TBOX.ttl#")

PARENT_PREDICATES = {
    str(ONT.hasFather),
    str(ONT.hasMother),
    str(ONT.hasParent),
}
CHILD_PREDICATES = {
    str(ONT.hasDaughter),
    str(ONT.hasSon),
    str(ONT.hasChild),
}

_STOP_WORDS = {
    "of", "the", "von", "van", "de", "du", "di", "vom", "den",
    "der", "und", "and", "for", "with", "from", "prince", "princess",
    "count", "baroness", "duke", "duchess",
}


def sig_words(name: str) -> set[str]:
    return {w for w in name.lower().split() if len(w) > 2 and w not in _STOP_WORDS}


def names_match(a: str, b: str) -> bool:
    """Two entity names match if one contains the other or they share ≥1 significant word."""
    if a == b:
        return True
    if a in b or b in a:
        return True
    return bool(sig_words(a) & sig_words(b))


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def normalise(uri: str) -> str:
    """Decode URI local name to a canonical lowercase string for comparison."""
    local = uri.rsplit("/", 1)[-1].rsplit("#", 1)[-1]
    decoded = urllib.parse.unquote(local)
    return decoded.replace("_", " ").lower().strip()


# ---------------------------------------------------------------------------
# Ground truth triples
# ---------------------------------------------------------------------------

def load_ground_truth() -> list[tuple[str, str, str]]:
    """Return list of (subject_label, 'hasParent', object_label) triples."""
    triples = []
    with open(GROUND_TRUTH_CSV, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            item_url = row["article"]
            item_label = row["itemLabel"].strip()
            parent_label = row["parentLabel"].strip()
            parent_qid = row["parent"].strip()

            # Triples from Bernhard's article: Bernhard hasParent <parent>
            if item_url == ARTICLE_URL:
                triples.append((item_label.lower(), "hasParent", parent_label.lower()))

            # Inverse: children whose parent is Bernhard
            # These relations appear in the *child's* article, but the same
            # information is present in Bernhard's article text.
            if parent_qid == BERNHARD_QID:
                triples.append((item_label.lower(), "hasParent", "prince bernhard of lippe-biesterfeld"))

    return triples


# ---------------------------------------------------------------------------
# Extracted triples
# ---------------------------------------------------------------------------

def load_extracted() -> list[tuple[str, str, str]]:
    """Return normalised (subject, 'hasParent', object) triples from extracted TTL."""
    g = Graph()
    g.parse(str(EXTRACTED_TTL))
    triples = []
    for s, p, o in g:
        if not isinstance(s, URIRef) or not isinstance(o, URIRef):
            continue
        ps = str(p)
        sn = normalise(str(s))
        on = normalise(str(o))
        if ps in PARENT_PREDICATES:
            triples.append((sn, "hasParent", on))
        elif ps in CHILD_PREDICATES:
            # flip: subject is the child, object is the parent
            triples.append((on, "hasParent", sn))
    return triples


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(gt: list[tuple], pred: list[tuple]) -> dict:
    gt_set = set(gt)
    pred_set = set(pred)
    tp = gt_set & pred_set
    fp = pred_set - gt_set
    fn = gt_set - pred_set
    precision = len(tp) / len(pred_set) if pred_set else 0.0
    recall = len(tp) / len(gt_set) if gt_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    gt = load_ground_truth()
    pred = load_extracted()

    print("=== Ground truth triples ===")
    for t in sorted(gt):
        print(f"  {t[0]}  --{t[1]}-->  {t[2]}")

    print("\n=== Extracted triples (normalised) ===")
    for t in sorted(pred):
        print(f"  {t[0]}  --{t[1]}-->  {t[2]}")

    result = evaluate(gt, pred)

    print("\n=== Match report ===")
    print(f"  True positives  ({len(result['tp'])}):")
    for t in sorted(result["tp"]):
        print(f"    ✓  {t[0]}  --{t[1]}-->  {t[2]}")

    print(f"\n  False positives ({len(result['fp'])}) — extracted but not in GT:")
    for t in sorted(result["fp"]):
        print(f"    ✗  {t[0]}  --{t[1]}-->  {t[2]}")

    print(f"\n  False negatives ({len(result['fn'])}) — in GT but not extracted:")
    for t in sorted(result["fn"]):
        print(f"    ✗  {t[0]}  --{t[1]}-->  {t[2]}")

    print(f"\n  Precision : {result['precision']:.3f}")
    print(f"  Recall    : {result['recall']:.3f}")
    print(f"  F1        : {result['f1']:.3f}")


if __name__ == "__main__":
    main()
