"""Mandatory-STOP report input (after Gate 4) — flat-baseline scores on the
same 10-question HotpotQA smoke set used for every other gate, at each
method's Phase 2.5 dev-selected k for HotpotQA (bm25=10, bm25_rerank=10,
dense=15, hybrid=15 — see DECISIONS.md). Not a permanent script —
throwaway, like the other gateN_*_smoke.py scripts."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Evaluation"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Benchmarks"))

from func import build_corpus_from_mapping, load_questions_file
from evaluation_utils import compute_metrics
from BM25 import BM25RAG
from BM25_Rerank import BM25RerankRAG
from DenseRAG import DenseRAG
from HybridRAG import HybridRAG

DATASET_KEY = "hotpot"
N = 10
K = {"BM25": 10, "BM25+Rerank": 10, "Dense": 15, "Hybrid": 15}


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


def _score(name, rag, questions):
    top_k = K[name]
    items = []
    for row in questions:
        docs = rag.retriever.retrieve(row["question"], top_k=top_k)
        gen = rag.generator.generate(row["question"], docs)
        items.append(_item(gen["response"], row["answer"],
                           row.get("answer_aliases"), row.get("supporting_facts")))
    m = compute_metrics(items)
    print(f"{name} (k={top_k}): EM={m['em']:.4f}  F1={m['f1']:.4f}")
    return m


def main():
    titles, texts = build_corpus_from_mapping(DATASET_KEY)
    questions = load_questions_file(DATASET_KEY, count=500, seed=42)[:N]

    _score("BM25", BM25RAG(titles, texts), questions)
    _score("BM25+Rerank", BM25RerankRAG(titles, texts), questions)
    _score("Dense", DenseRAG(titles, texts), questions)
    _score("Hybrid", HybridRAG(titles, texts), questions)


if __name__ == "__main__":
    main()
