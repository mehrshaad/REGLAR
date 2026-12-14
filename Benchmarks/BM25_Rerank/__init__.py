import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from func import *

# =========================
# BM25 + Cross-Encoder Reranker
# =========================

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder


class BM25RerankerRetriever:

    def __init__(self,
                 titles,
                 texts,
                 bm25_top_n=50,
                 rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2"):

        self.titles = titles
        self.corpus = texts
        self.bm25_top_n = bm25_top_n

        # BM25
        self.tokenized_corpus = tokenize_corpus(texts)
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        # Cross-encoder reranker
        self.reranker = CrossEncoder(rerank_model)

    def retrieve(self, query, top_k=5):
        # -------- Step 1: BM25 retrieval --------
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = sorted(range(len(scores)),
                                key=lambda i: scores[i],
                                reverse=True)[:self.bm25_top_n]

        candidate_indices = ranked_indices
        candidates = [self.corpus[i] for i in candidate_indices]

        # -------- Step 2: Reranking --------
        pairs = [[query, doc] for doc in candidates]
        rerank_scores = self.reranker.predict(pairs)

        reranked = sorted(zip(candidate_indices, candidates, rerank_scores),
                          key=lambda x: x[2],
                          reverse=True)

        # -------- Dedup + top_k --------
        results = []
        seen = set()

        for i, doc, _ in reranked:
            title = self.titles[i]

            if title not in seen:
                seen.add(title)
                results.append({"title": title, "content": doc})

            if len(results) == top_k:
                break

        return results


class BM25RerankRAG:

    def __init__(self, titles, texts, bm25_top_n=50):
        self.retriever = BM25RerankerRetriever(titles, texts, bm25_top_n=bm25_top_n)
        self.generator = Generator()


if __name__ == "__main__":

    DATASET_LIST = ["hotpot", "2wiki", "musique"]
    SAMPLE_SIZE = 500
    SEED = 42
    # k sweep comes from config so every method shares one setting;
    # hardcoding it here silently ignored config changes.
    from config import CHROMADB_MAP
    TOP_K_LIST = CHROMADB_MAP['k']
    BM25_TOP_N_LIST = [10, 20, 30]

    for DATASET in DATASET_LIST:
        # 1. Corpus + questions — shared with every REGLAR mode (Phase 1)
        titles, texts = build_corpus_from_mapping(DATASET)
        questions = load_questions_file(DATASET, count=SAMPLE_SIZE, seed=SEED)

        for BM25_TOP_N in BM25_TOP_N_LIST:
            # 2. RAG
            rag = BM25RerankRAG(titles, texts, bm25_top_n=BM25_TOP_N)

            # 3. Eval
            for TOP_K in TOP_K_LIST:
                if TOP_K > BM25_TOP_N:
                    continue  # Skip invalid configs
                cprint(
                    f"Evaluating BM25 Rerank RAG with top_k={TOP_K}, bm25_top_n={BM25_TOP_N}...",
                    'green')
                results = run_evaluation(
                    questions,
                    rag,
                    mode="bm25_rerank",
                    top_k=TOP_K,
                    output_dir=f"BM25_Rerank/ntop{BM25_TOP_N}/{DATASET}/",
                    output_file=f"bm25_rerank_rag_{SAMPLE_SIZE}_k{TOP_K}.json")
