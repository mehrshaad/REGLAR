"""Phase 2.5 (remaining item) — dev-set k selection for the flat baselines.

Selects the best retrieval k (per dataset) on the 100-question dev set
(seed 41) for: vanilla RAG (REGLAR's own k_list path), BM25, BM25+Rerank,
Dense, and Hybrid — replacing best-k-on-test, which reviewers correctly
read as an unfair budget (Hard Rule 2). The full k sweep is saved to CSV
for the paper's appendix; only the single best (dataset, method) -> k
combination gets used as the "headline" config for Phase 5's eval-set
runs.

Only k is swept, per the plan's literal wording ("select per-method
retrieval k for the flat baselines ... full k sweep saved to CSV").
BM25+Rerank's bm25_top_n and Hybrid's alpha are held at each class's own
default (20 and 0.5) rather than cross-swept — a full (k x secondary
param) grid across 3 datasets would run ~13k LLM calls instead of ~7.5k
for no ask in the plan; not the right cost/time tradeoff for a dev-set
selection step.

Embedder choice for Dense/Hybrid is deliberately NOT changed to match
REGLAR's frozen mpnet pick -- see DECISIONS.md's Phase 2.5 entry for why
(no chunking concept exists for these retrievers; embedder is their own
separate, already-multi-valued hyperparameter in the original paper).
"""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Evaluation"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Benchmarks"))

from config import CHROMADB_MAP, DATA_MAP
from LabelRAG import LabelRAG
from EntityExtraction import EntityExtractionAgent
from evaluation_utils import compute_metrics

from func import build_corpus_from_mapping, load_questions_file, DATASET_KEY_MAP
from BM25 import BM25RAG
from BM25_Rerank import BM25RerankRAG
from DenseRAG import DenseRAG
from HybridRAG import HybridRAG

DATASETS = ["2WikiMultihopQA", "HotpotQA", "MuSiQue"]
DATASET_TO_KEY = {v: k for k, v in DATASET_KEY_MAP.items()}
DEV_SEED = 41
DEV_SIZE = 100
K_SWEEP = CHROMADB_MAP["k"]  # [3, 5, 7, 10, 15]
BM25_RERANK_TOP_N = 20  # BM25RerankRAG's own class default, held fixed
HYBRID_ALPHA = 0.5  # HybridRAG's own class default, held fixed


def _item(predicted, gold, aliases=None, supporting_facts=None):
    return {
        "predicted_answer": predicted,
        "gold_answer": gold,
        "gold_answer_aliases": aliases or [],
        "retrieved_contexts": [],
        "supporting_facts": supporting_facts or {},
        "latency": 0,
        "token_usage": {},
        "cost": {},
    }


def _dev_questions_reglar(dataset):
    path = DATA_MAP[dataset]["questions"]["fname"](DEV_SIZE, DEV_SEED)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sweep_vanilla(dataset, eea, questions):
    agent = LabelRAG(dataset=dataset, llm_provider="openrouter", hard_strict=False)
    agent.start()
    items_by_k = {k: [] for k in K_SWEEP}

    for row in questions:
        results = agent.run(
            question=row["question"],
            entities=[],
            k_list=K_SWEEP,
            partial_match=False,
            entity_extraction_agent=eea,
            depth=0,
        )
        for r in results:
            items_by_k[r["k"]].append(
                _item(r["answer"], row["answer"], row.get("answer_aliases"),
                      row.get("supporting_facts")))

    return {k: compute_metrics(items)["f1"] for k, items in items_by_k.items()}


def sweep_bm25(dataset_key, questions):
    titles, texts = build_corpus_from_mapping(dataset_key)
    rag = BM25RAG(titles, texts)
    scores = {}
    for k in K_SWEEP:
        items = []
        for row in questions:
            docs = rag.retriever.retrieve(row["question"], top_k=k)
            gen = rag.generator.generate(row["question"], docs)
            items.append(_item(gen["response"], row["answer"],
                               row.get("answer_aliases"), row.get("supporting_facts")))
        scores[k] = compute_metrics(items)["f1"]
    return scores


def sweep_bm25_rerank(dataset_key, questions):
    titles, texts = build_corpus_from_mapping(dataset_key)
    rag = BM25RerankRAG(titles, texts, bm25_top_n=BM25_RERANK_TOP_N)
    scores = {}
    for k in K_SWEEP:
        items = []
        for row in questions:
            docs = rag.retriever.retrieve(row["question"], top_k=k)
            gen = rag.generator.generate(row["question"], docs)
            items.append(_item(gen["response"], row["answer"],
                               row.get("answer_aliases"), row.get("supporting_facts")))
        scores[k] = compute_metrics(items)["f1"]
    return scores


def sweep_dense(dataset_key, questions):
    titles, texts = build_corpus_from_mapping(dataset_key)
    rag = DenseRAG(titles, texts, model_name="all-MiniLM-L6-v2")
    scores = {}
    for k in K_SWEEP:
        items = []
        for row in questions:
            docs = rag.retriever.retrieve(row["question"], top_k=k)
            gen = rag.generator.generate(row["question"], docs)
            items.append(_item(gen["response"], row["answer"],
                               row.get("answer_aliases"), row.get("supporting_facts")))
        scores[k] = compute_metrics(items)["f1"]
    return scores


def sweep_hybrid(dataset_key, questions):
    titles, texts = build_corpus_from_mapping(dataset_key)
    rag = HybridRAG(titles, texts, alpha=HYBRID_ALPHA)
    scores = {}
    for k in K_SWEEP:
        items = []
        for row in questions:
            docs = rag.retriever.retrieve(row["question"], top_k=k)
            gen = rag.generator.generate(row["question"], docs)
            items.append(_item(gen["response"], row["answer"],
                               row.get("answer_aliases"), row.get("supporting_facts")))
        scores[k] = compute_metrics(items)["f1"]
    return scores


def main():
    all_scores = {}
    for dataset in DATASETS:
        print("=" * 70)
        print(f"Dataset: {dataset}")
        print("=" * 70)
        dataset_key = DATASET_TO_KEY[dataset]
        questions_reglar = _dev_questions_reglar(dataset)
        questions_bench = load_questions_file(dataset_key, count=DEV_SIZE, seed=DEV_SEED)
        eea = EntityExtractionAgent(dataset=dataset, check_existing=True)

        print("  Vanilla RAG k-sweep...")
        vanilla_scores = sweep_vanilla(dataset, eea, questions_reglar)
        print(f"    {vanilla_scores}")

        print("  BM25 k-sweep...")
        bm25_scores = sweep_bm25(dataset_key, questions_bench)
        print(f"    {bm25_scores}")

        print(f"  BM25+Rerank k-sweep (bm25_top_n={BM25_RERANK_TOP_N} fixed)...")
        rerank_scores = sweep_bm25_rerank(dataset_key, questions_bench)
        print(f"    {rerank_scores}")

        print("  Dense k-sweep...")
        dense_scores = sweep_dense(dataset_key, questions_bench)
        print(f"    {dense_scores}")

        print(f"  Hybrid k-sweep (alpha={HYBRID_ALPHA} fixed)...")
        hybrid_scores = sweep_hybrid(dataset_key, questions_bench)
        print(f"    {hybrid_scores}")

        eea.save_entities()
        all_scores[dataset] = {
            "vanilla": vanilla_scores,
            "bm25": bm25_scores,
            "bm25_rerank": rerank_scores,
            "dense": dense_scores,
            "hybrid": hybrid_scores,
        }
        print()

    print("=" * 70)
    print("BEST k PER (dataset, method)")
    print("=" * 70)
    for dataset, methods in all_scores.items():
        print(f"\n{dataset}:")
        best_k = max(methods["vanilla"], key=methods["vanilla"].get)
        print(f"  vanilla: best_k={best_k} f1={methods['vanilla'][best_k]:.4f}")
        best_k = max(methods["bm25"], key=methods["bm25"].get)
        print(f"  bm25: best_k={best_k} f1={methods['bm25'][best_k]:.4f}")
        best_k = max(methods["bm25_rerank"], key=methods["bm25_rerank"].get)
        print(f"  bm25_rerank: best_k={best_k} f1={methods['bm25_rerank'][best_k]:.4f}")
        best_k = max(methods["dense"], key=methods["dense"].get)
        print(f"  dense: best_k={best_k} f1={methods['dense'][best_k]:.4f}")
        best_k = max(methods["hybrid"], key=methods["hybrid"].get)
        print(f"  hybrid: best_k={best_k} f1={methods['hybrid'][best_k]:.4f}")

    out_path = os.path.join(os.path.dirname(__file__), "..", "Evaluation",
                            "phase2_5_baseline_k_search_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {ds: {m: {str(k): v for k, v in scores.items()} for m, scores in methods.items()}
             for ds, methods in all_scores.items()},
            f, indent=2)
    print(f"\nFull sweep saved to {out_path}")


if __name__ == "__main__":
    main()
