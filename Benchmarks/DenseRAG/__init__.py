import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import faiss
import numpy as np
from func import *

# =========================
# Dense Retrieval Utilities
# =========================


# Ali's decision (2026-08-14, see DECISIONS.md): embedders are UNIFIED
# across every embedding-based method for fairness — Dense/Hybrid use the
# same model as REGLAR's frozen Phase 2.5 pick (all-mpnet-base-v2).
UNIFIED_EMBEDDER = "all-mpnet-base-v2"


class DenseIndexer:

    def __init__(self, model_name=UNIFIED_EMBEDDER):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.titles = []
        self.corpus = []
        self.gpu_res = None

    def build(self, titles, texts):
        self.titles = titles
        self.corpus = texts
        embeddings = self.model.encode(texts,
                                       show_progress_bar=True,
                                       convert_to_numpy=True)

        # Exact brute-force search done with numpy rather than
        # faiss.IndexFlatL2. Mathematically identical (both are exhaustive L2)
        # but avoids a faiss+OpenMP segfault on macOS: faiss and torch each
        # load their own libomp and the process dies with SIGSEGV mid-run.
        self.embeddings = embeddings.astype("float32")
        self.index = None

    def search(self, query, top_k=5):
        query_vec = self.model.encode([query], convert_to_numpy=True).astype(
            "float32")[0]
        # squared L2 == argsort on (||d||^2 - 2 d.q); constant ||q||^2 dropped
        d2 = (self.embeddings ** 2).sum(axis=1) - 2.0 * (self.embeddings @ query_vec)
        return [int(i) for i in np.argsort(d2)[:top_k]]


class DenseRetriever:

    def __init__(self, titles, texts, model_name=UNIFIED_EMBEDDER):
        self.indexer = DenseIndexer(model_name)
        self.indexer.build(titles, texts)

    def retrieve(self, query, top_k=5):
        indices = self.indexer.search(query, top_k=top_k)

        # dedup safety (same logic as BM25) — FAISS shouldn't return the
        # same index twice, but titles are the dedup key now regardless.
        seen = set()
        final = []

        for i in indices:
            title = self.indexer.titles[i]
            if title not in seen:
                seen.add(title)
                final.append({"title": title, "content": self.indexer.corpus[i]})

        return final


class DenseRAG:

    def __init__(self, titles, texts, model_name=UNIFIED_EMBEDDER):

        self.retriever = DenseRetriever(titles, texts, model_name=model_name)

        # reuse your generator logic (same as BM25)
        self.generator = Generator()


if __name__ == "__main__":

    DATASET_LIST = ["hotpot", "2wiki", "musique"]
    SAMPLE_SIZE = 500
    SEED = 42
    # k sweep comes from config so every method shares one setting;
    # hardcoding it here silently ignored config changes.
    from config import CHROMADB_MAP
    TOP_K_LIST = CHROMADB_MAP['k']
    EMBEDDING_MODELS = [UNIFIED_EMBEDDER]

    for DATASET in DATASET_LIST:
        # 1. Corpus + questions — shared with every REGLAR mode (Phase 1)
        titles, texts = build_corpus_from_mapping(DATASET)
        questions = load_questions_file(DATASET, count=SAMPLE_SIZE, seed=SEED)

        for MODEL_NAME in EMBEDDING_MODELS:
            # 2. Dense RAG
            rag = DenseRAG(titles, texts, model_name=MODEL_NAME)

            # 3. Evaluate
            for TOP_K in TOP_K_LIST:
                cprint(f"Evaluating Dense RAG with top_k={TOP_K}...", "yellow")
                results = run_evaluation(
                    questions,
                    rag,
                    mode="dense_rag",
                    top_k=TOP_K,
                    output_dir=f"DenseRAG/{MODEL_NAME}/{DATASET}/",
                    output_file=f"dense_rag_{SAMPLE_SIZE}_k{TOP_K}.json")
