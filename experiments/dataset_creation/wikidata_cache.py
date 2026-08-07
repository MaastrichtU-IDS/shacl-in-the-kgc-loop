#!/usr/bin/env python3
"""Per-article Wikidata family-KG cache + a confirmation oracle.

The corpus builder fetches each entity's Wikidata family relations anyway; this
module canonicalizes them into a small direction-normalized KG, persists it to
disk (so it is reusable and re-runs don't re-query), and exposes `confirm()` to
check whether an arbitrary (subject, family-relation, object) triple — from the
article, an LLM extraction, or the inferred closure — is attested in Wikidata.

Canonical forms (QIDs):
    ("hasParent", child_qid, parent_qid)      # from P22/P25 (up) and P40 (down, flipped)
    ("sibling",   frozenset({a_qid, b_qid}))  # P3373 (symmetric)
    ("spouse",    frozenset({a_qid, b_qid}))  # P26
    ("partner",   frozenset({a_qid, b_qid}))  # P451
"""
import json, os

# family-ontology relation -> canonical bucket / direction
_PARENT_DIR = {"hasFather", "hasMother", "hasParent", "isChildOf", "isSonOf", "isDaughterOf"}   # subject = child
_CHILD_DIR  = {"hasChild", "hasSon", "hasDaughter", "isParentOf", "isFatherOf", "isMotherOf"}   # subject = parent
_SIBLING    = {"isSiblingOf", "hasBrother", "hasSister", "isBrotherOf", "isSisterOf"}
_SPOUSE     = {"hasSpouse", "isSpouseOf", "hasWife", "hasHusband", "isWifeOf", "isHusbandOf"}
_PARTNER    = {"hasPartner", "isPartnerOf"}


def canonical(rel, s_qid, o_qid):
    """Map a family-ontology relation triple to its canonical, direction-normalized key."""
    if rel in _PARENT_DIR:  return ("hasParent", s_qid, o_qid)
    if rel in _CHILD_DIR:   return ("hasParent", o_qid, s_qid)
    if rel in _SIBLING:     return ("sibling", frozenset((s_qid, o_qid)))
    if rel in _SPOUSE:      return ("spouse", frozenset((s_qid, o_qid)))
    if rel in _PARTNER:     return ("partner", frozenset((s_qid, o_qid)))
    return None


def canonicalize_relations(subject_qid, rels):
    """Build the canonical cache set from the builder's already-fetched relation list.

    `rels` items are dicts with keys 'rel' (family-ontology relation) and 'qid' (target QID),
    i.e. subject is `subject_qid`.
    """
    cache = set()
    for r in rels:
        key = canonical(r["rel"], subject_qid, r["qid"])
        if key is not None:
            cache.add(key)
    return cache


def _ser(t):
    return [t[0], sorted(t[1])] if isinstance(t[1], frozenset) else list(t)


def _de(t):
    return (t[0], frozenset(t[1])) if t[0] in ("sibling", "spouse", "partner") else tuple(t)


def save_cache(qid, cache, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    json.dump([_ser(t) for t in cache], open(os.path.join(cache_dir, f"{qid}.json"), "w"))


def load_cache(qid, cache_dir):
    p = os.path.join(cache_dir, f"{qid}.json")
    if not os.path.exists(p):
        return None
    return {_de(t) for t in json.load(open(p))}


def load_union(cache_dir):
    """Union of every cached entity — the full Wikidata oracle across the corpus."""
    u = set()
    if os.path.isdir(cache_dir):
        for fn in os.listdir(cache_dir):
            if fn.endswith(".json"):
                for t in json.load(open(os.path.join(cache_dir, fn))):
                    u.add(_de(t))
    return u


def confirm(cache, s_qid, rel, o_qid):
    """True/False if the (s_qid, rel, o_qid) triple is attested in the cache; None if `rel`
    is not a recognized family relation."""
    key = canonical(rel, s_qid, o_qid)
    if key is None:
        return None
    return key in cache
