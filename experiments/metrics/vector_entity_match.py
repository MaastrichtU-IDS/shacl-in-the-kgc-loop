"""Match extracted delta-graph entities to ground-truth royalty entities using
sentence embeddings + optimal bipartite assignment (Hungarian algorithm).

This replaces the previous fuzzy-string / URI-local-name matching approach
(``fuzzy_entity_match.py``) which relied on character-level edit-distance
(SequenceMatcher, spaCy FUZZY matcher) and a stack of hand-written heuristics
for splitting titles/"of"/"von"/"de". That approach could not capture semantic
equivalence between differently-worded names (e.g. "Charles III" vs "Charles
the Third") and used a greedy, order-dependent assignment that was not
globally optimal.

This script keeps the same CLI, run-directory discovery, CSV/ground-truth
loading, and JSON output schema as the original, so downstream tooling that
consumes ``fuzzy_entity_match_map.json`` / the global debug JSON does not
break. Only the core matching engine changed.

Core idea:
1. For every extracted entity and every ground-truth candidate, build two
   texts: a bare "name" text and a "context" text (name + normalized 1-hop
   family relations, e.g. "Charles III. Father: Philip. Spouse: Camilla.").
   The relation normalization uses ``family_TBOX.ttl`` predicate semantics
   (owl:inverseOf / rdfs:subPropertyOf) so it does not matter whether a
   graph expresses a link as ``hasParent`` or as ``isFatherOf`` from the
   other side -- both normalize to the same relation label.
2. Embed all name texts and all context texts with a sentence-embedding
   model, compute cosine similarity matrices, and combine them with a
   name-dominant weighted sum.
3. Run gender-compatibility as a hard infeasibility constraint, then solve
   the assignment with ``scipy.optimize.linear_sum_assignment`` (Hungarian
   algorithm) instead of greedy first-match-wins. Each extracted entity gets
   its own dedicated "no-match" dummy column so the solver can leave an
   entity unmatched when nothing clears the threshold, without being forced
   into a bad match just to fill the matrix.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import numpy as np
from rdflib import Graph, Namespace, RDF, RDFS, URIRef
from scipy.optimize import linear_sum_assignment


DEFAULT_RESULTS_ROOT = Path("results")
DEFAULT_TEXT_DIR = Path("custom_family_bench/royalty/denoised_texts_fuzzy_match")
DEFAULT_CSV = Path("experiments/dataset_creation/ground_truth.csv")
DEFAULT_GROUND_TRUTH_DIR = Path("custom_family_bench/royalty/ground_truths")

# NOTE: this threshold is on *cosine similarity*, not edit-distance ratio, so
# it is not directly comparable to the old fuzzy-match DEFAULT_THRESHOLD
# (0.74). Cosine similarity from paraphrase-multilingual-MiniLM-L12-v2 for
# genuinely-the-same royal name pairs typically lands in 0.6-0.9; unrelated
# names typically land under 0.3. Treat 0.55 as a starting point and
# recalibrate empirically against a small labeled slice of your own data
# (see the `--dump-similarity-matrix` flag below to help with that).
DEFAULT_THRESHOLD = 0.55
DEFAULT_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_NAME_WEIGHT = 0.7
DEFAULT_CONTEXT_WEIGHT = 0.3
DEFAULT_FOLDER_OUTPUT = "vector_entity_match_map.json"
DEFAULT_GLOBAL_OUTPUT = Path("experiments/metrics/royalty_vector_entity_match_debug.json")

# Cost used for infeasible pairings (gender mismatch) in the Hungarian solve.
# Must be much larger than any real cost (which is bounded in [0, 2]).
INFEASIBLE_COST = 1e6

DATA = Namespace("http://example.com/data#")
ONTOLOGY = Namespace("http://example.com/family_TBOX.ttl#")
METADATA_PREDICATES = {RDF.type, DATA.wdtLink, RDFS.label, ONTOLOGY.hasSex, ONTOLOGY.alsoKnownAs, DATA.posIndicesFull, DATA.posIndicesPart}

# predicate local-name -> (forward_label, backward_label)
# forward: label to use when the entity in question is the *subject* of the triple
# backward: label to use when the entity in question is the *object* of the triple
# Derived from family_TBOX.ttl's owl:inverseOf / rdfs:subPropertyOf declarations,
# so hasFather/isFatherOf/hasParent (etc.) all normalize to the same relation
# regardless of which side of the relation a given graph happened to assert.
RELATION_LABELS: dict[str, tuple[str, str]] = {
    "hasFather": ("Father", "Child"),
    "hasMother": ("Mother", "Child"),
    "hasParent": ("Parent", "Child"),
    "hasChild": ("Child", "Parent"),
    "hasSon": ("Son", "Parent"),
    "hasDaughter": ("Daughter", "Parent"),
    "isFatherOf": ("Child", "Father"),
    "isMotherOf": ("Child", "Mother"),
    "isParentOf": ("Child", "Parent"),
    "isChildOf": ("Parent", "Child"),
    "isSonOf": ("Parent", "Son"),
    "isDaughterOf": ("Parent", "Daughter"),
    "marriedTo": ("Spouse", "Spouse"),
    "hasBrother": ("Brother", "Sibling"),
    "hasSister": ("Sister", "Sibling"),
    "isBrotherOf": ("Sibling", "Brother"),
    "isSisterOf": ("Sibling", "Sister"),
    "isSiblingOf": ("Sibling", "Sibling"),
    "isAuntOf": ("Nephew/Niece", "Aunt"),
    "isUncleOf": ("Nephew/Niece", "Uncle"),
    "isGrandparentOf": ("Grandchild", "Grandparent"),
    "isGrandchildOf": ("Grandparent", "Grandchild"),
    # hasAncestor / isAncestorOf / isBloodrelationOf / hasRelation intentionally
    # excluded: too generic, would add noise to the context string.
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Match extracted delta graph entities to ground-truth royalty entities using sentence embeddings + Hungarian assignment."
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--run-directory", dest="run_directories", action="append", type=Path)
    parser.add_argument("--text-dir", type=Path, default=DEFAULT_TEXT_DIR)
    parser.add_argument("--text-file", type=Path)
    parser.add_argument(
        "--extracted-graph",
        type=Path,
        help=(
            "Run standalone entity resolution on one preserved extracted graph "
            "instead of discovering delta_graph.ttl files in a run directory."
        ),
    )
    parser.add_argument(
        "--qid",
        help="Ground-truth QID used with --extracted-graph, for example Q57304.",
    )
    parser.add_argument(
        "--standalone-output",
        type=Path,
        help="JSON entity-map path used with --extracted-graph.",
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--ground-truth-dir", type=Path, default=DEFAULT_GROUND_TRUTH_DIR)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                         help="Cosine-similarity threshold for accepting a match.")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL,
                         help="sentence-transformers model name.")
    parser.add_argument("--name-weight", type=float, default=DEFAULT_NAME_WEIGHT)
    parser.add_argument("--context-weight", type=float, default=DEFAULT_CONTEXT_WEIGHT)
    parser.add_argument("--folder-output-name", default=DEFAULT_FOLDER_OUTPUT)
    parser.add_argument("--global-output", type=Path, default=DEFAULT_GLOBAL_OUTPUT)
    parser.add_argument("--dump-similarity-matrix", action="store_true",
                         help="Include the raw name/context similarity matrices in the per-folder JSON, for threshold calibration.")
    return parser.parse_args()


def sort_key(path: Path) -> tuple[int, str]:
    prefix = path.name.split("_", 1)[0]
    try:
        return (int(prefix), path.name)
    except ValueError:
        return (sys.maxsize, path.name)


def local_name(value: str) -> str:
    if "#" in value:
        return value.rsplit("#", 1)[-1]
    if "/" in value:
        return value.rsplit("/", 1)[-1]
    return value


def desanitize_uri_local_name(value: str) -> str:
    text = unquote(value)
    text = text.replace("_", " ")
    text = re.sub(r"\s*\([^)]*\)", "", text)
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def semantic_form(value: str) -> str:
    return desanitize_uri_local_name(value)


def article_key(article_url: str) -> str:
    return semantic_form(urlsplit(article_url).path.rsplit("/", 1)[-1])


def filename_key(file_path: Path) -> str:
    return semantic_form(file_path.stem)


def qid_from_uri(uri: URIRef | None) -> str | None:
    if uri is None:
        return None
    value = str(uri)
    if "/" in value:
        return value.rsplit("/", 1)[-1]
    if "#" in value:
        return value.rsplit("#", 1)[-1]
    return value or None


def load_csv_index(csv_path: Path) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    article_to_row: dict[str, dict[str, str]] = {}
    qid_to_row: dict[str, dict[str, str]] = {}

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"item", "itemLabel", "article"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")

        for row in reader:
            article = (row.get("article") or "").strip()
            item_value = (row.get("item") or "").strip()
            item_qid = qid_from_uri(URIRef(item_value)) if item_value else None

            if article:
                article_to_row.setdefault(article_key(article), row)
            if item_qid:
                qid_to_row.setdefault(item_qid, row)

    return article_to_row, qid_to_row


def discover_run_directories(results_root: Path) -> list[Path]:
    if not results_root.exists():
        raise FileNotFoundError(f"Results root not found: {results_root}")

    run_directories: list[Path] = []
    for child in sorted(results_root.iterdir()):
        if not child.is_dir():
            continue
        has_delta_graph = any(
            grandchild.is_dir() and (grandchild / "delta_graph.ttl").exists()
            for grandchild in child.iterdir()
        )
        if has_delta_graph:
            run_directories.append(child)
    return run_directories


def resolve_text_row(text_file: Path, article_to_row: dict[str, dict[str, str]]) -> dict[str, str] | None:
    stem = filename_key(text_file)
    if re.fullmatch(r"Q\d+", text_file.stem):
        return {"item": f"http://www.wikidata.org/entity/{text_file.stem}", "article": "", "itemLabel": text_file.stem}
    return article_to_row.get(stem)


def load_ground_truth_graph(ground_truth_dir: Path, qid: str) -> Graph | None:
    graph_path = ground_truth_dir / f"{qid}.ttl"
    if not graph_path.exists():
        return None
    graph = Graph()
    graph.parse(graph_path.as_posix(), format="turtle")
    return graph


def load_entity_index(graph: Graph) -> tuple[dict[str, URIRef], dict[str, str]]:
    entity_by_qid: dict[str, URIRef] = {}
    label_by_qid: dict[str, str] = {}

    for subject in graph.subjects(DATA.wdtLink, None):
        if not isinstance(subject, URIRef):
            continue
        qid = qid_from_uri(graph.value(subject, DATA.wdtLink))
        if not qid:
            continue
        entity_by_qid[qid] = subject
        label = graph.value(subject, RDFS.label)
        if label is not None:
            label_text = str(label).strip()
            if label_text:
                label_by_qid[qid] = label_text

    return entity_by_qid, label_by_qid


def is_person_entity(entity_uri: URIRef | str, graph: Graph) -> bool:
    entity_ref = URIRef(entity_uri) if isinstance(entity_uri, str) else entity_uri
    person_types = {ONTOLOGY.Person, ONTOLOGY.Man, ONTOLOGY.Woman, ONTOLOGY.Ancestor}
    for entity_type in graph.objects(entity_ref, RDF.type):
        if entity_type in person_types:
            return True
    return False


def entity_gender(entity_uri: URIRef | str, graph: Graph) -> str | None:
    entity_ref = URIRef(entity_uri) if isinstance(entity_uri, str) else entity_uri
    types = set(graph.objects(entity_ref, RDF.type))
    if ONTOLOGY.Man in types:
        return "male"
    if ONTOLOGY.Woman in types:
        return "female"
    return None


def gender_compatible(extracted_gender: str | None, candidate_gender: str | None) -> bool:
    if extracted_gender is None or candidate_gender is None:
        return True
    return extracted_gender == candidate_gender


def collect_extracted_entities(graph: Graph) -> list[URIRef]:
    entities: set[URIRef] = set()
    for subject, predicate, obj in graph:
        if predicate not in METADATA_PREDICATES and isinstance(subject, URIRef):
            entities.add(subject)
        if predicate not in METADATA_PREDICATES and isinstance(obj, URIRef):
            entities.add(obj)
    return sorted(entities, key=str)


def collect_candidate_entities(graph: Graph, start_entity: URIRef, max_depth: int = 3) -> dict[str, int]:
    candidates: dict[str, int] = {str(start_entity): 0}
    frontier: set[URIRef] = {start_entity}
    visited: set[URIRef] = {start_entity}

    for depth in range(1, max_depth + 1):
        next_frontier: set[URIRef] = set()
        for node in frontier:
            for _, predicate, obj in graph.triples((node, None, None)):
                if predicate in METADATA_PREDICATES or not isinstance(obj, URIRef):
                    continue
                if obj in visited:
                    continue
                visited.add(obj)
                next_frontier.add(obj)
                candidates[str(obj)] = depth

            for subj, predicate, _ in graph.triples((None, None, node)):
                if predicate in METADATA_PREDICATES or not isinstance(subj, URIRef):
                    continue
                if subj in visited:
                    continue
                visited.add(subj)
                next_frontier.add(subj)
                candidates[str(subj)] = depth
        frontier = next_frontier

    return candidates


def build_context_string(entity: URIRef, graph: Graph, main_name: str) -> str:
    """Build a "name + normalized 1-hop family relations" text for embedding.

    Works identically on the golden graph and the extracted delta graph
    because both use the same family_TBOX.ttl predicates -- this function
    does not care which side of a relation (e.g. hasParent vs isFatherOf)
    a given graph happened to assert.
    """

    parts = [main_name + "."]
    seen: set[str] = set()

    for _, predicate, obj in graph.triples((entity, None, None)):
        pred_local = local_name(str(predicate))
        if pred_local not in RELATION_LABELS or not isinstance(obj, URIRef):
            continue
        label, _ = RELATION_LABELS[pred_local]
        neighbor_name = semantic_form(local_name(str(obj)))
        if not neighbor_name:
            continue
        key = f"{label}:{neighbor_name}"
        if key in seen:
            continue
        seen.add(key)
        parts.append(f"{label}: {neighbor_name}.")

    for subj, predicate, _ in graph.triples((None, None, entity)):
        pred_local = local_name(str(predicate))
        if pred_local not in RELATION_LABELS or not isinstance(subj, URIRef):
            continue
        _, back_label = RELATION_LABELS[pred_local]
        neighbor_name = semantic_form(local_name(str(subj)))
        if not neighbor_name:
            continue
        key = f"{back_label}:{neighbor_name}"
        if key in seen:
            continue
        seen.add(key)
        parts.append(f"{back_label}: {neighbor_name}.")

    return " ".join(parts)


class EmbeddingBackend:
    """Thin interface so the embedding provider is swappable (local model,
    OpenAI/Voyage API, etc.) without touching the matching logic."""

    def encode(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class SentenceTransformerBackend(EmbeddingBackend):
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer  # local import: optional heavy dep

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._model.get_sentence_embedding_dimension()), dtype=np.float32)
        return self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Embeddings are already L2-normalized (normalize_embeddings=True), so the
    # dot product IS the cosine similarity -- a single matrix multiply gives
    # the full pairwise similarity matrix in one shot.
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    return a @ b.T


def hungarian_match(
    similarity_matrix: np.ndarray,
    extracted_genders: list[str | None],
    candidate_genders: list[str | None],
    threshold: float,
) -> dict[int, int | None]:
    """Solve extracted-entity -> candidate assignment as a min-cost bipartite
    matching (Hungarian algorithm), globally optimal instead of greedy/order-
    dependent. Each extracted entity gets a private "no-match" dummy column
    (cost = 1 - threshold) so it's always feasible to leave it unmatched
    rather than forcing a bad assignment just to fill the matrix.

    Returns: {extracted_index: candidate_index_or_None}
    """

    n_extracted, n_candidates = similarity_matrix.shape
    if n_extracted == 0:
        return {}

    cost = np.full((n_extracted, n_candidates + n_extracted), INFEASIBLE_COST, dtype=np.float64)

    for i in range(n_extracted):
        for j in range(n_candidates):
            if not gender_compatible(extracted_genders[i], candidate_genders[j]):
                continue  # leave as INFEASIBLE_COST
            cost[i, j] = 1.0 - float(similarity_matrix[i, j])
        # this entity's own private "no-match" dummy column
        cost[i, n_candidates + i] = 1.0 - threshold

    row_ind, col_ind = linear_sum_assignment(cost)

    assignment: dict[int, int | None] = {}
    for i, j in zip(row_ind, col_ind):
        if j >= n_candidates:
            assignment[i] = None
            continue
        similarity = float(similarity_matrix[i, j])
        assignment[i] = j if similarity >= threshold else None
    return assignment


def build_folder_payload(
    run_directory: Path,
    task_directory: Path,
    text_file: Path,
    csv_row: dict[str, str],
    ground_truth_graph: Graph,
    entity_by_qid: dict[str, URIRef],
    label_by_qid: dict[str, str],
    embedder: EmbeddingBackend,
    threshold: float,
    name_weight: float,
    context_weight: float,
    dump_similarity_matrix: bool,
    extracted_graph_path: Path | None = None,
) -> tuple[dict[str, Any], int]:
    delta_graph_path = extracted_graph_path or task_directory / "delta_graph.ttl"
    if not delta_graph_path.exists():
        raise FileNotFoundError(f"Missing delta_graph.ttl: {delta_graph_path}")

    delta_graph = Graph()
    delta_graph.parse(delta_graph_path.as_posix(), format="turtle")

    article = (csv_row.get("article") or "").strip()
    article_label = (csv_row.get("itemLabel") or "").strip()
    item_value = (csv_row.get("item") or "").strip()
    item_qid = qid_from_uri(URIRef(item_value)) if item_value else None
    if not item_qid or item_qid not in entity_by_qid:
        raise KeyError(f"Could not find ground-truth entity for {text_file.name} ({item_qid or 'missing QID'})")

    main_entity = entity_by_qid[item_qid]
    main_label = label_by_qid.get(item_qid) or article_label or local_name(str(main_entity))

    candidate_entities_raw = collect_candidate_entities(ground_truth_graph, main_entity, max_depth=3)
    candidate_entities = {
        uri: depth
        for uri, depth in candidate_entities_raw.items()
        if (qid := qid_from_uri(ground_truth_graph.value(URIRef(uri), DATA.wdtLink)))
        and qid in label_by_qid
        and is_person_entity(uri, ground_truth_graph)
    }

    extracted_entities = collect_extracted_entities(delta_graph)
    extracted_entities = [entity for entity in extracted_entities if is_person_entity(entity, delta_graph)]

    # --- build candidate rows (name + context text) ---
    candidate_rows: list[dict[str, Any]] = []
    for candidate_uri, depth in sorted(candidate_entities.items(), key=lambda item: (item[1], item[0])):
        candidate_ref = URIRef(candidate_uri)
        qid = qid_from_uri(ground_truth_graph.value(candidate_ref, DATA.wdtLink))
        if not qid:
            continue
        label = label_by_qid.get(qid) or local_name(candidate_uri)
        name_text = label
        context_text = build_context_string(candidate_ref, ground_truth_graph, label)
        candidate_rows.append(
            {
                "uri": candidate_uri,
                "qid": qid,
                "label": label,
                "distance": depth,
                "gender": entity_gender(candidate_ref, ground_truth_graph),
                "name_text": name_text,
                "context_text": context_text,
            }
        )

    # --- build extracted rows (name + context text) ---
    extracted_rows_meta: list[dict[str, Any]] = []
    for entity in extracted_entities:
        extracted_uri = str(entity)
        extracted_local = local_name(extracted_uri)
        name_text = semantic_form(extracted_local)
        context_text = build_context_string(entity, delta_graph, name_text)
        extracted_rows_meta.append(
            {
                "uri": extracted_uri,
                "local_name": extracted_local,
                "gender": entity_gender(entity, delta_graph),
                "name_text": name_text,
                "context_text": context_text,
            }
        )

    # --- embed + similarity + assignment ---
    if extracted_rows_meta and candidate_rows:
        name_embeddings = embedder.encode(
            [r["name_text"] for r in extracted_rows_meta] + [r["name_text"] for r in candidate_rows]
        )
        context_embeddings = embedder.encode(
            [r["context_text"] for r in extracted_rows_meta] + [r["context_text"] for r in candidate_rows]
        )

        n_ext = len(extracted_rows_meta)
        ext_name_emb, cand_name_emb = name_embeddings[:n_ext], name_embeddings[n_ext:]
        ext_ctx_emb, cand_ctx_emb = context_embeddings[:n_ext], context_embeddings[n_ext:]

        name_sim = cosine_similarity_matrix(ext_name_emb, cand_name_emb)
        context_sim = cosine_similarity_matrix(ext_ctx_emb, cand_ctx_emb)
        combined_sim = name_weight * name_sim + context_weight * context_sim

        # Same "never match marriage/event nodes" rule as before, but now
        # implemented as a hard similarity floor instead of a post-hoc override,
        # so it also correctly prevents the Hungarian solver from "spending" a
        # good candidate on a marriage node.
        for i, row in enumerate(extracted_rows_meta):
            if "marriage" in row["name_text"].lower():
                combined_sim[i, :] = -1.0

        assignment = hungarian_match(
            similarity_matrix=combined_sim,
            extracted_genders=[r["gender"] for r in extracted_rows_meta],
            candidate_genders=[r["gender"] for r in candidate_rows],
            threshold=threshold,
        )
    else:
        combined_sim = np.zeros((len(extracted_rows_meta), len(candidate_rows)), dtype=np.float32)
        assignment = {i: None for i in range(len(extracted_rows_meta))}

    # --- assemble output rows (same schema as fuzzy_entity_match.py) ---
    matched_count = 0
    extracted_output_rows: list[dict[str, Any]] = []
    for i, row in enumerate(extracted_rows_meta):
        candidate_idx = assignment.get(i)
        matched = candidate_idx is not None
        best_row = candidate_rows[candidate_idx] if matched else None
        score = float(combined_sim[i, candidate_idx]) if matched else None

        if matched:
            matched_count += 1

        extracted_output_rows.append(
            {
                "extracted_uri": row["uri"],
                "extracted_local_name": row["local_name"],
                "embedding_text": row["context_text"],
                "extracted_gender": row["gender"],
                "matched": matched,
                "score": score,
                "ground_truth_uri": best_row["uri"] if matched else None,
                "ground_truth_qid": best_row["qid"] if matched else None,
                "ground_truth_label": best_row["label"] if matched else None,
                "ground_truth_distance": best_row["distance"] if matched else None,
                "ground_truth_gender": best_row["gender"] if matched else None,
                "best_candidate_match_text": best_row["name_text"] if best_row else None,
                "best_candidate_label": best_row["label"] if best_row else None,
                "best_candidate_qid": best_row["qid"] if best_row else None,
                "best_candidate_gender": best_row["gender"] if best_row else None,
                "best_candidate_score": score,
            }
        )

    extracted_output_rows.sort(
        key=lambda r: (0 if r["matched"] else 1, -(r["score"] or 0.0), r["extracted_local_name"])
    )

    candidate_payload = [
        {
            "uri": row["uri"],
            "qid": row["qid"],
            "label": row["label"],
            "distance": row["distance"],
            "gender": row["gender"],
        }
        for row in candidate_rows
    ]

    payload = {
        "run_directory": run_directory.as_posix(),
        "task_directory": task_directory.as_posix(),
        "text_file": text_file.name,
        "text_key": filename_key(text_file),
        "article": article,
        "article_key": article_key(article) if article else None,
        "main_entity": {"uri": str(main_entity), "qid": item_qid, "label": main_label},
        "matching_config": {
            "method": "sentence_embeddings_hungarian_assignment",
            "embedding_model": getattr(embedder, "model_name", type(embedder).__name__),
            "threshold": threshold,
            "name_weight": name_weight,
            "context_weight": context_weight,
        },
        "candidate_entities": candidate_payload,
        "entities": extracted_output_rows,
        "summary": {
            "entities_total": len(extracted_entities),
            "entities_matched": matched_count,
            "entities_unmatched": len(extracted_entities) - matched_count,
        },
    }

    if dump_similarity_matrix:
        payload["debug_similarity_matrix"] = {
            "extracted": [r["local_name"] for r in extracted_rows_meta],
            "candidates": [r["label"] for r in candidate_rows],
            "combined": combined_sim.tolist(),
        }

    return payload, matched_count


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()

    text_files = [args.text_file] if args.text_file else sorted(args.text_dir.glob("*.txt"))
    if not text_files:
        raise FileNotFoundError(f"Text input not found: {args.text_file if args.text_file else args.text_dir}")
    if any(not text_file.is_file() for text_file in text_files):
        raise FileNotFoundError(f"Text file not found: {text_files[0]}")

    article_to_row, qid_to_row = load_csv_index(args.csv)

    if args.extracted_graph:
        if not args.extracted_graph.is_file():
            raise FileNotFoundError(f"Extracted graph not found: {args.extracted_graph}")
        if not args.text_file:
            raise ValueError("--text-file is required with --extracted-graph")
        if not args.qid:
            raise ValueError("--qid is required with --extracted-graph")
        if not args.standalone_output:
            raise ValueError("--standalone-output is required with --extracted-graph")

        csv_row = qid_to_row.get(args.qid)
        if csv_row is None:
            raise KeyError(f"No CSV row found for {args.qid}")
        ground_truth_graph = load_ground_truth_graph(args.ground_truth_dir, args.qid)
        if ground_truth_graph is None:
            raise FileNotFoundError(
                f"Ground-truth graph not found for {args.qid} in {args.ground_truth_dir}"
            )

        entity_by_qid, label_by_qid = load_entity_index(ground_truth_graph)
        embedder = SentenceTransformerBackend(args.embedding_model)
        payload, matched_count = build_folder_payload(
            run_directory=args.extracted_graph.parent,
            task_directory=args.extracted_graph.parent,
            text_file=args.text_file,
            csv_row=csv_row,
            ground_truth_graph=ground_truth_graph,
            entity_by_qid=entity_by_qid,
            label_by_qid=label_by_qid,
            embedder=embedder,
            threshold=args.threshold,
            name_weight=args.name_weight,
            context_weight=args.context_weight,
            dump_similarity_matrix=args.dump_similarity_matrix,
            extracted_graph_path=args.extracted_graph,
        )
        write_json(args.standalone_output, payload)
        print(f"Wrote entity map to {args.standalone_output}")
        print(f"Successfully mapped entities: {matched_count}")
        print(f"Total entities processed: {payload['summary']['entities_total']}")
        return

    run_directories = args.run_directories or discover_run_directories(args.results_root)
    if not run_directories:
        raise FileNotFoundError(
            f"No run directories found under {args.results_root}. Use --run-directory to target one explicitly."
        )

    embedder = SentenceTransformerBackend(args.embedding_model)

    all_rows: list[dict[str, Any]] = []
    total_matched = 0
    total_entities = 0

    for run_directory in sorted(run_directories):
        task_directories = sorted(
            [task_dir for task_dir in run_directory.iterdir() if task_dir.is_dir() and (task_dir / "delta_graph.ttl").exists()],
            key=sort_key,
        )

        if len(task_directories) != len(text_files):
            print(
                f"Warning: {run_directory} has {len(task_directories)} task folders but {len(text_files)} text files.",
                file=sys.stderr,
            )

        for index, task_directory in enumerate(task_directories):
            if index >= len(text_files):
                print(f"Warning: skipping {task_directory} because there is no matching text file index {index}.", file=sys.stderr)
                continue

            text_file = text_files[index]
            csv_row = resolve_text_row(text_file, article_to_row)
            if csv_row is None:
                print(f"Warning: no CSV row found for {text_file.name}", file=sys.stderr)
                continue

            item_qid = qid_from_uri(URIRef((csv_row.get("item") or "").strip()))
            if not item_qid:
                print(f"Warning: no QID found for {text_file.name}", file=sys.stderr)
                continue

            if item_qid in qid_to_row:
                csv_row = qid_to_row[item_qid]

            ground_truth_graph = load_ground_truth_graph(args.ground_truth_dir, item_qid)
            if not ground_truth_graph:
                continue
            entity_by_qid, label_by_qid = load_entity_index(ground_truth_graph)

            payload, matched_count = build_folder_payload(
                run_directory=run_directory,
                task_directory=task_directory,
                text_file=text_file,
                csv_row=csv_row,
                ground_truth_graph=ground_truth_graph,
                entity_by_qid=entity_by_qid,
                label_by_qid=label_by_qid,
                embedder=embedder,
                threshold=args.threshold,
                name_weight=args.name_weight,
                context_weight=args.context_weight,
                dump_similarity_matrix=args.dump_similarity_matrix,
            )

            total_matched += matched_count
            total_entities += payload["summary"]["entities_total"]
            write_json(task_directory / args.folder_output_name, payload)
            all_rows.extend(payload["entities"])

    all_rows.sort(key=lambda row: (0 if row.get("matched") else 1, -(row.get("best_candidate_score") or 0.0), row.get("extracted_local_name") or ""))

    global_payload = {
        "results_root": args.results_root.as_posix(),
        "text_dir": args.text_dir.as_posix(),
        "csv": args.csv.as_posix(),
        "ground_truth_dir": args.ground_truth_dir.as_posix(),
        "threshold": args.threshold,
        "embedding_model": args.embedding_model,
        "name_weight": args.name_weight,
        "context_weight": args.context_weight,
        "total_entities": total_entities,
        "total_matched": total_matched,
        "total_unmatched": total_entities - total_matched,
        "entities": all_rows,
    }
    write_json(args.global_output, global_payload)

    print(f"Wrote global entity map to {args.global_output}")
    print(f"Successfully mapped entities: {total_matched}")
    print(f"Total entities processed: {total_entities}")


if __name__ == "__main__":
    main()
