#!/usr/bin/env python3
"""Build an article-grounded family ground-truth corpus.

For each article entity (read from ground_truth.csv, or given via --qids):
  1. Query Wikidata for family relations  (P22 father, P25 mother, P40 child,
     P3373 sibling, P26 spouse, P451 partner) + each target's gender + enwiki page.
  2. Download the Wikipedia article HTML and resolve its hyperlinks -> Wikidata QIDs.
  3. GROUND each relation, tiered:
        hyperlink     (Fix A) target QID is hyperlinked in the article
        text-mention  (Fix B) target label/alias/name-token appears in the prose
        wikidata-only          neither (informative; NOT asserted)
  4. Emit:
        <QID>.ttl           clean base ABox  (T1+T2 relations + hasSex + AllDifferent + wdtLink)
        <QID>.txt           denoised representative text (sentences mentioning a GT entity)
        provenance.csv      one row per relation with grounded_by / in_wikidata / evidence
  5. (optional) run the reasoner -> <QID>_inferred.ttl

Usage
-----
    # smoke test on one entity
    python experiments/dataset_creation/build_grounded_corpus.py --qids Q57304 --out /tmp/corpus_test

    # first N articles from the CSV
    python experiments/dataset_creation/build_grounded_corpus.py --limit 20

    # FULL corpus (every distinct article in the CSV) -- slow, hits Wikidata/Wikipedia a lot
    python experiments/dataset_creation/build_grounded_corpus.py

Requires: rdflib, owlready2 (for --reason, via reason_pellet.py), Java (Pellet).
Be polite to the public endpoints: the script sleeps between entities.
"""
import argparse, csv, json, os, re, subprocess, sys, time, urllib.parse, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wikidata_cache as wdc

UA = {"User-Agent": "KG-GT-corpus/1.0 (research; contact remzi.celebi@maastrichtuniversity.nl)"}
FAM = "http://example.com/family_TBOX.ttl#"
DATA = "http://example.com/data#"
WD = "http://www.wikidata.org/entity/"
PROP2REL = {"P22": "hasFather", "P25": "hasMother", "P40": "hasChild",
            "P3373": "isSiblingOf", "P26": "hasSpouse", "P451": "hasPartner"}
STOP = {"prince", "princess", "of", "the", "van", "von", "der", "de", "i", "ii", "iii",
        "koningin", "nederlanden", "netherlands", "lippe", "orange", "nassau", "oranje",
        "house", "baroness", "baron", "countess", "count", "consort", "emma", "marie",
        "wilhelmina", "louise", "queen", "king", "and", "maria", "francisca"}


# ---------- HTTP helpers (with retry) ----------
def _get(url, headers=UA):
    for _ in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)
        except Exception:
            time.sleep(3)
    raise RuntimeError(f"GET failed: {url[:80]}")


def sparql(q):
    u = "https://query.wikidata.org/sparql?" + urllib.parse.urlencode({"query": q, "format": "json"})
    return json.load(_get(u, {**UA, "Accept": "application/sparql-results+json"}))["results"]["bindings"]


def apijson(url):
    return json.load(_get(url))


# ---------- Wikidata / Wikipedia ----------
def self_info(qid):
    r = sparql(f'SELECT ?l ?sex ?art WHERE {{ wd:{qid} rdfs:label ?l. FILTER(LANG(?l)="en") '
               f'OPTIONAL{{wd:{qid} wdt:P21 [rdfs:label ?sex]. FILTER(LANG(?sex)="en")}} '
               f'OPTIONAL{{?art schema:about wd:{qid}; schema:isPartOf <https://en.wikipedia.org/>}} }} LIMIT 1')
    if not r:
        return None
    r = r[0]; art = r.get("art", {}).get("value", "")
    return {"label": r["l"]["value"], "sex": r.get("sex", {}).get("value", "").lower(),
            "title": urllib.parse.unquote(art.rsplit("/wiki/", 1)[-1]) if art else None}


def relations(qid):
    q = f"""SELECT ?p ?val ?vl ?sex ?art WHERE {{ VALUES ?p {{ wdt:P22 wdt:P25 wdt:P40 wdt:P3373 wdt:P26 wdt:P451 }}
      wd:{qid} ?p ?val . ?val rdfs:label ?vl. FILTER(LANG(?vl)="en")
      OPTIONAL {{ ?val wdt:P21 [rdfs:label ?sex]. FILTER(LANG(?sex)="en") }}
      OPTIONAL {{ ?art schema:about ?val; schema:isPartOf <https://en.wikipedia.org/> }} }}"""
    out = []
    for b in sparql(q):
        art = b.get("art", {}).get("value", "")
        out.append({"rel": PROP2REL[b["p"]["value"].rsplit("/", 1)[-1]], "qid": b["val"]["value"].rsplit("/", 1)[-1],
                    "label": b["vl"]["value"], "sex": b.get("sex", {}).get("value", "").lower(),
                    "title": urllib.parse.unquote(art.rsplit("/wiki/", 1)[-1]) if art else None})
    return out


def aliases(qids):
    d = {}
    for i in range(0, len(qids), 200):
        vals = " ".join(f"wd:{x}" for x in qids[i:i + 200])
        for b in sparql(f'SELECT ?i ?a WHERE {{ VALUES ?i {{ {vals} }} ?i skos:altLabel ?a. FILTER(LANG(?a)="en") }}'):
            d.setdefault(b["i"]["value"].rsplit("/", 1)[-1], set()).add(b["a"]["value"])
    return d


def html_links(title):
    html = _get("https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))).read().decode()
    NON = re.compile(r'^(File|Category|Wikipedia|Help|Template|Portal|Special|Talk|User|Draft|Module|MediaWiki|Book|TimedText)(_talk)?:', re.I)
    return sorted({urllib.parse.unquote(h).replace("_", " ")
                   for h in re.findall(r'href="(?:https://en\.wikipedia\.org)?/wiki/([^"#?]+)', html)
                   if not NON.match(urllib.parse.unquote(h))})


def links_to_qids(titles):
    """Fix A: resolve article hyperlink titles -> set of Wikidata QIDs (redirects auto-followed)."""
    qids = set()
    for i in range(0, len(titles), 50):
        url = ("https://en.wikipedia.org/w/api.php?action=query&format=json&prop=pageprops"
               "&ppprop=wikibase_item&redirects=1&titles=" + urllib.parse.quote("|".join(titles[i:i + 50])))
        for p in apijson(url).get("query", {}).get("pages", {}).values():
            q = p.get("pageprops", {}).get("wikibase_item")
            if q:
                qids.add(q)
    return qids


def fulltext(title):
    api = ("https://en.wikipedia.org/w/api.php?action=query&format=json&prop=extracts&explaintext=1"
           "&redirects=1&titles=" + urllib.parse.quote(title))
    return next(iter(apijson(api)["query"]["pages"].values())).get("extract", "")


# ---------- matching / denoising ----------
def wb(t, low):
    return re.search(r"(?<![a-z])" + re.escape(t) + r"(?![a-z])", low) is not None


def name_tokens(label, al):
    s = set()
    for t in [label] + list(al):
        for w in re.split(r"[\s\-]+", t.lower()):
            if len(w) >= 4 and w.isalpha() and w not in STOP:
                s.add(w)
    return s


def text_evidence(low, label, al):
    """Fix B: is the entity named in the prose? Returns evidence string or None."""
    for t in [label] + sorted(al, key=len, reverse=True):
        if wb(t.lower(), low):
            return f"label/alias '{t}'"
    for w in sorted(name_tokens(label, al)):
        if wb(w, low):
            return f"name-token '{w}'"
    return None


def sentences(text):
    """Split article text into sentences (section-header lines dropped)."""
    out = []
    for para in re.split(r"\n+", text):
        para = para.strip()
        if not para:
            continue
        if re.match(r"^[A-Z][A-Za-z ,'\-]{0,40}$", para) and not para.endswith("."):
            continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"])", para):
            if s.strip():
                out.append(s.strip())
    return out


# lexical cues that a sentence expresses the given family relation
RELATION_CUES = {
    "hasFather": ("father", "son of", "daughter of", "born", "parents", "child of"),
    "hasMother": ("mother", "son of", "daughter of", "born", "parents", "child of"),
    "hasParent": ("father", "mother", "parent", "parents", "son of", "daughter of", "child of", "born"),
    "hasChild": ("daughter", "daughters", "son", "sons", "child", "children", "fathered", "gave birth"),
    "hasSon": ("son", "sons", "child", "children"),
    "hasDaughter": ("daughter", "daughters", "child", "children"),
    "isSiblingOf": ("brother", "sister", "sibling", "siblings"),
    "hasBrother": ("brother", "sibling"), "isBrotherOf": ("brother", "sibling"),
    "hasSister": ("sister", "sibling"), "isSisterOf": ("sister", "sibling"),
    "hasSpouse": ("married", "wife", "husband", "spouse", "wed", "marriage", "consort"),
    "isSpouseOf": ("married", "wife", "husband", "spouse", "wed", "marriage", "consort"),
    "hasWife": ("wife", "married", "marriage", "wed"), "hasHusband": ("husband", "married", "marriage", "wed"),
    "hasPartner": ("partner", "affair", "mistress", "lover", "relationship", "unmarried"),
}
PRONOUNS = {"he", "she", "his", "her", "him", "they", "their", "them", "who"}


def _cue_present(sl, cues):
    for c in cues:
        if (" " in c and c in sl) or (" " not in c and wb(c, sl)):
            return True
    return False


def supporting_sentence(sents, subj_label, subj_al, obj_label, obj_al, rel):
    """Best article sentence that evidences the *fact*: mentions the object,
    a relation cue word, and the subject (explicitly or via a pronoun — the
    article is about the subject). '' if no sentence carries all three."""
    cues = RELATION_CUES.get(rel, ())
    s_terms = [subj_label] + list(subj_al); s_tok = name_tokens(subj_label, subj_al)
    o_terms = [obj_label] + sorted(obj_al, key=len, reverse=True); o_tok = name_tokens(obj_label, obj_al)
    best, best_score = "", -1
    for s in sents:
        sl = s.lower()
        if not (any(wb(t.lower(), sl) for t in o_terms) or any(wb(t, sl) for t in o_tok)):
            continue
        if not _cue_present(sl, cues):
            continue
        subj_expl = any(wb(t.lower(), sl) for t in s_terms) or any(wb(t, sl) for t in s_tok)
        pron = bool(set(re.findall(r"[a-z]+", sl)) & PRONOUNS)
        if not (subj_expl or pron):
            continue
        score = (2 if subj_expl else 0) + (1 if pron else 0)
        if score > best_score:
            best, best_score = s, score
    return best


def denoise(text, ents):
    sents = []
    for para in re.split(r"\n+", text):
        para = para.strip()
        if not para:
            continue
        if re.match(r"^[A-Z][A-Za-z ,'\-]{0,40}$", para) and not para.endswith("."):
            sents.append(para); continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"])", para):
            if s.strip():
                sents.append(s.strip())
    kept, seen = [], set()
    for i, s in enumerate(sents):
        low = s.lower(); hit = False
        for e in ents:
            if any(wb(t, low) for t in e["full"]):
                seen.add(e["id"]); hit = True
        if not hit:
            for e in ents:
                if e["id"] in seen and any(wb(t, low) for t in e["tok"]):
                    hit = True; break
        if i == 0 or hit:
            kept.append(s)
    return "\n".join(kept) + "\n"


def proper(label):
    return re.sub(r"[^\w()\-]", "_", label).strip("_")


def term(i):
    return f"<{DATA}{urllib.parse.quote(i.replace(' ', '_'))}>"


# ---------- corpus ----------
def qids_from_csv(path):
    out, seen = [], set()
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            item = (row.get("item") or "").rsplit("/", 1)[-1]
            if item and item not in seen and (row.get("article") or "").strip():
                seen.add(item); out.append(item)
    return out


def build_entity(qid, out_dir, cache_dir):
    si = self_info(qid)
    if not si or not si["title"]:
        return None
    rels = relations(qid)
    # cache this entity's Wikidata family KG (canonical, direction-normalized) + persist
    wd_cache = wdc.canonicalize_relations(qid, rels)
    wdc.save_cache(qid, wd_cache, cache_dir)
    links = html_links(si["title"])
    linked = links_to_qids(links)                                   # Fix A
    full = fulltext(si["title"]); low = full.lower(); sents = sentences(full)
    al_qids = list({qid} | {r["qid"] for r in rels})
    al = aliases(al_qids)
    # classify tiers
    for r in rels:
        if r["qid"] in linked:
            r["tier"], r["ev"] = "hyperlink", r["title"]
        else:
            ev = text_evidence(low, r["label"], al.get(r["qid"], set()))
            r["tier"], r["ev"] = ("text-mention", ev) if ev else ("wikidata-only", None)
        r["ident"] = r["title"] if r["title"] else proper(r["label"])
    asserted = [r for r in rels if r["tier"] in ("hyperlink", "text-mention")]
    sx = lambda s: "male" if s == "male" else ("female" if s == "female" else None)
    # clean base ABox
    L = [f"@prefix : <{FAM}> .", f"@prefix data: <{DATA}> .",
         "@prefix owl: <http://www.w3.org/2002/07/owl#> .",
         "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .", "",
         "data:wdtLink a owl:AnnotationProperty .", "data:male a :Male .", "data:female a :Female .", ""]
    st = term(si["title"]); L.append(f"{st} a :Person ; data:wdtLink <{WD}{qid}> .")
    if sx(si["sex"]):
        L.append(f"{st} :hasSex data:{sx(si['sex'])} .")
    people = [si["title"]]
    for r in asserted:
        t = term(r["ident"]); L.append(f"{st} :{r['rel']} {t} .")
        L.append(f"{t} a :Person ; data:wdtLink <{WD}{r['qid']}> .")
        if sx(r["sex"]):
            L.append(f"{t} :hasSex data:{sx(r['sex'])} .")
        people.append(r["ident"])
    if len(people) > 1:
        L.append("[] a owl:AllDifferent ; owl:distinctMembers ( "
                 + " ".join(term(p) for p in dict.fromkeys(people)) + " ) .")
    with open(f"{out_dir}/{qid}.ttl", "w") as f:
        f.write("\n".join(L) + "\n")
    # denoised text over asserted entities
    ents = [{"id": q, "full": sorted({lab.lower()} | {a.lower() for a in al.get(q, set())}, key=len, reverse=True),
             "tok": name_tokens(lab, al.get(q, set()))}
            for q, lab in [(qid, si["label"])] + [(r["qid"], r["label"]) for r in asserted]]
    with open(f"{out_dir}/{qid}.txt", "w") as f:
        f.write(denoise(full, ents))
    # provenance rows (every relation, incl. wikidata-only)
    prov = [{"article": qid, "subject": si["title"].replace(" ", "_"), "predicate": r["rel"],
             "object": r["ident"].replace(" ", "_"), "object_qid": r["qid"],
             "grounded_by": r["tier"],
             "in_wikidata": str(bool(wdc.confirm(wd_cache, qid, r["rel"], r["qid"]))).lower(),
             "evidence": r["ev"] or "",
             "supporting_sentence": supporting_sentence(sents, si["label"], al.get(qid, set()),
                                                        r["label"], al.get(r["qid"], set()), r["rel"])} for r in rels]
    tiers = {t: sum(1 for r in rels if r["tier"] == t) for t in ("hyperlink", "text-mention", "wikidata-only")}
    return {"label": si["label"], "asserted": len(asserted), "tiers": tiers, "prov": prov}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="experiments/dataset_creation/ground_truth.csv")
    ap.add_argument("--out", default="custom_family_bench/royalty/new_corpus")
    ap.add_argument("--tbox", default="custom_family_bench/family_TBOX_groundtruth.ttl")
    ap.add_argument("--qids", help="comma-separated QIDs (overrides --csv)")
    ap.add_argument("--limit", type=int, help="only the first N articles from the CSV")
    ap.add_argument("--no-reason", action="store_true", help="skip inference (no <QID>_inferred.ttl)")
    ap.add_argument("--sleep", type=float, default=1.0, help="seconds between entities (endpoint politeness)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    qids = a.qids.split(",") if a.qids else qids_from_csv(a.csv)
    if a.limit:
        qids = qids[:a.limit]
    print(f"building corpus for {len(qids)} article(s) -> {a.out}")

    reason_script = os.path.join(os.path.dirname(__file__), "reason_pellet.py")
    cache_dir = os.path.join(a.out, "wd_cache")
    all_prov = []
    for n, qid in enumerate(qids, 1):
        try:
            r = build_entity(qid, a.out, cache_dir)
        except Exception as e:
            print(f"[{n}/{len(qids)}] {qid}: FAILED ({e})"); continue
        if not r:
            print(f"[{n}/{len(qids)}] {qid}: no enwiki article, skipped"); continue
        all_prov.extend(r["prov"])
        t = r["tiers"]
        print(f"[{n}/{len(qids)}] {qid} {r['label']}: assert={r['asserted']} "
              f"(T1={t['hyperlink']} T2={t['text-mention']} T3={t['wikidata-only']})", end="")
        if not a.no_reason:
            ok = False
            for _ in range(5):                                     # Pellet load is intermittently flaky
                if subprocess.run([sys.executable, reason_script, f"{a.out}/{qid}.ttl", a.tbox,
                                   f"{a.out}/{qid}_inferred.ttl"],
                                  capture_output=True).returncode == 0:
                    ok = True; break
            print("  -> inferred" if ok else "  -> INFERENCE FAILED")
        else:
            print()
        time.sleep(a.sleep)

    cols = ["article", "subject", "predicate", "object", "object_qid", "grounded_by", "in_wikidata", "evidence", "supporting_sentence"]
    with open(f"{a.out}/provenance.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for row in sorted(all_prov, key=lambda x: (x["article"], x["predicate"], x["object"])):
            w.writerow(row)
    print(f"\nwrote {len(all_prov)} provenance rows -> {a.out}/provenance.csv")


if __name__ == "__main__":
    main()
