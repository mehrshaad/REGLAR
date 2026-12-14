"""Phase 2.5 driver (PLAN_SONNET.md) — dev-set hyperparameter selection.

Evaluates a small, hand-picked candidate grid on the 100-question DEV set
(seed 41, ALL THREE datasets — never the eval sets) using labeled_rag
(depth=0) and recursive_labeled_rag --depth 2 as probe modes, mean F1
(averaged across datasets and both probe modes) as the selection
criterion. Prints a full candidate table; the winner is frozen into
config.py / LabelRAG.ENTITY_CAP by hand afterward, with the full table
recorded in DECISIONS.md.

Candidates isolate one knob at a time from the current default, so each
knob's marginal effect is interpretable (not a blind grid search):
  C0 baseline          chunk=150 overlap=10  MiniLM   k_max=15 cap=15  [current default index]
  C1 bigger_chunks      chunk=256 overlap=25  MiniLM   k_max=15 cap=15  [reindex]
  C2 stronger_embed     chunk=150 overlap=10  mpnet    k_max=15 cap=15  [reindex]
  C3 kmax20             chunk=150 overlap=10  MiniLM   k_max=20 cap=15  [no reindex]
  C4 cap20              chunk=150 overlap=10  MiniLM   k_max=15 cap=20  [no reindex]

Candidates requiring a different chunk size / overlap / embedder need a
separate ChromaDB index — built at an ALTERNATE path
(Data/<DS>/ChromaDB-hpsearch-<tag>) via temporarily monkey-patching
config.CHROMADB_MAP for the duration of the build only, then restoring it.
The default index (Data/<DS>/ChromaDB-huggingface, built in Phase 1.4) is
never touched by this script.

Entity extraction is cached (check_existing=True) and SHARED across all
candidates for a given dataset — round-0 extraction only depends on the
question text, so this avoids redundant LLM calls across candidates that
don't change chunking/embedding.
"""

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Evaluation"))

import config
from config import CHROMADB_MAP, DATA_MAP
from LabelRAG import LabelRAG
from LabelRAG.chroma_utils import create_chromadb_labeled
from EntityExtraction import EntityExtractionAgent
from evaluation_utils import compute_metrics

DATASETS = ["2WikiMultihopQA", "HotpotQA", "MuSiQue"]
DEV_SEED = 41
DEV_SIZE = 100
RECURSIVE_PROBE_DEPTH = 2

CANDIDATES = [
    {"tag": "C0_baseline", "max_tokens": 150, "overlap_words": 10,
     "embedding_model": "all-MiniLM-L6-v2", "k_max": 15, "entity_cap": 15,
     "reindex": False},
    {"tag": "C1_bigger_chunks", "max_tokens": 256, "overlap_words": 25,
     "embedding_model": "all-MiniLM-L6-v2", "k_max": 15, "entity_cap": 15,
     "reindex": True},
    {"tag": "C2_stronger_embed", "max_tokens": 150, "overlap_words": 10,
     "embedding_model": "all-mpnet-base-v2", "k_max": 15, "entity_cap": 15,
     "reindex": True},
    {"tag": "C3_kmax20", "max_tokens": 150, "overlap_words": 10,
     "embedding_model": "all-MiniLM-L6-v2", "k_max": 20, "entity_cap": 15,
     "reindex": False},
    {"tag": "C4_cap20", "max_tokens": 150, "overlap_words": 10,
     "embedding_model": "all-MiniLM-L6-v2", "k_max": 15, "entity_cap": 20,
     "reindex": False},
]


def _alt_chromadb_path(dataset, tag):
    return f"./Data/{dataset}/ChromaDB-hpsearch-{tag}"


def _build_alt_index(dataset, candidate):
    """Temporarily monkey-patch config.CHROMADB_MAP, build the alternate
    index, then restore. Only called for reindex=True candidates."""
    tag = candidate["tag"]
    original = {
        "max_tokens": CHROMADB_MAP["max_tokens"],
        "overlap_words": CHROMADB_MAP["overlap_words"],
        "embedding_model": CHROMADB_MAP["embedding_model"],
        "chromadb_path": CHROMADB_MAP["chromadb_path"],
    }
    try:
        CHROMADB_MAP["max_tokens"] = candidate["max_tokens"]
        CHROMADB_MAP["overlap_words"] = candidate["overlap_words"]
        CHROMADB_MAP["embedding_model"] = candidate["embedding_model"]
        CHROMADB_MAP["chromadb_path"] = lambda ds, _tag=tag: _alt_chromadb_path(ds, _tag)
        print(f"  Building alt index for {dataset}/{tag} "
              f"(chunk={candidate['max_tokens']}, overlap={candidate['overlap_words']}, "
              f"embedder={candidate['embedding_model']})...")
        create_chromadb_labeled(dataset=dataset)
    finally:
        CHROMADB_MAP["max_tokens"] = original["max_tokens"]
        CHROMADB_MAP["overlap_words"] = original["overlap_words"]
        CHROMADB_MAP["embedding_model"] = original["embedding_model"]
        CHROMADB_MAP["chromadb_path"] = original["chromadb_path"]


def _load_dev_questions(dataset):
    path = DATA_MAP[dataset]["questions"]["fname"](DEV_SIZE, DEV_SEED)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _make_agent(dataset, candidate):
    agent = LabelRAG(dataset=dataset, llm_provider="openrouter", hard_strict=False)
    if candidate["reindex"]:
        agent.persist_directory = _alt_chromadb_path(dataset, candidate["tag"])
        # LabelRAG.start() reads CHROMADB_MAP['embedding_model'] for the
        # query-time embedding function -- must match what this candidate's
        # index was built with, or similarity scores are silently wrong.
        original_embedder = CHROMADB_MAP["embedding_model"]
        CHROMADB_MAP["embedding_model"] = candidate["embedding_model"]
        try:
            agent.start()
        finally:
            CHROMADB_MAP["embedding_model"] = original_embedder
    else:
        agent.start()
    agent.k_max = candidate["k_max"]
    agent.ENTITY_CAP = candidate["entity_cap"]  # instance-level override
    return agent


def _eval_candidate(dataset, candidate, questions, eea):
    agent = _make_agent(dataset, candidate)

    labeled_items = []
    recursive_items = []

    for row in questions:
        eea.reset_session_accounting()
        entities = eea.extract_entities(question=row["question"])

        for depth, bucket in ((0, labeled_items), (RECURSIVE_PROBE_DEPTH, recursive_items)):
            result = agent.run(
                question=row["question"],
                entities=list(entities),
                partial_match=False,
                entity_extraction_agent=eea,
                depth=depth,
            )
            predicted = result["answer"] if result else "Unknown"
            item = {
                "predicted_answer": predicted,
                "gold_answer": row["answer"],
                "gold_answer_aliases": row.get("answer_aliases") or [],
                "retrieved_contexts": [],
                "supporting_facts": row.get("supporting_facts", {}),
                "latency": 0,
                "token_usage": {},
                "cost": {},
            }
            bucket.append(item)

    labeled_metrics = compute_metrics(labeled_items)
    recursive_metrics = compute_metrics(recursive_items)
    return labeled_metrics, recursive_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, default=None,
                        help="Run a single dataset (for incremental/debug runs).")
    args = parser.parse_args()
    targets = [args.dataset] if args.dataset else DATASETS

    all_results = defaultdict(dict)  # candidate_tag -> dataset -> (labeled_f1, recursive_f1)

    for dataset in targets:
        print("=" * 70)
        print(f"Dataset: {dataset}")
        print("=" * 70)
        questions = _load_dev_questions(dataset)
        eea = EntityExtractionAgent(dataset=dataset, check_existing=True)

        for candidate in CANDIDATES:
            tag = candidate["tag"]
            if candidate["reindex"]:
                _build_alt_index(dataset, candidate)

            print(f"  Evaluating {tag}...")
            labeled_m, recursive_m = _eval_candidate(dataset, candidate, questions, eea)
            all_results[tag][dataset] = (labeled_m["f1"], recursive_m["f1"])
            print(f"    labeled_rag F1={labeled_m['f1']:.4f}  "
                  f"recursive(d={RECURSIVE_PROBE_DEPTH}) F1={recursive_m['f1']:.4f}")

        eea.save_entities()
        print()

    print("=" * 70)
    print("SUMMARY (mean F1 across datasets and both probe modes)")
    print("=" * 70)
    for candidate in CANDIDATES:
        tag = candidate["tag"]
        per_ds = all_results[tag]
        if not per_ds:
            continue
        all_f1 = [v for pair in per_ds.values() for v in pair]
        mean_f1 = sum(all_f1) / len(all_f1)
        print(f"{tag}: mean_f1={mean_f1:.4f}  per_dataset={dict(per_ds)}")


if __name__ == "__main__":
    main()
