import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from func import *

# =========================
# Hybrid Retriever (BM25 + Dense)
# =========================


class HybridRetriever:

    def __init__(self, titles, texts, alpha=0.5, dense_model="all-mpnet-base-v2"):
        # dense_model default matches REGLAR's frozen embedder (unified across
        # methods per Ali's 2026-08-14 decision — see DECISIONS.md).
        self.titles = titles
        self.corpus = texts
        self.alpha = alpha

        # BM25
        self.tokenized_corpus = tokenize_corpus(texts)
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        # Dense
        from sentence_transformers import SentenceTransformer
        import faiss

        self.model = SentenceTransformer(dense_model)
        self.embeddings = self.model.encode(texts, convert_to_numpy=True)

        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(self.embeddings)

    def retrieve(self, query, top_k=5):
        # -------- BM25 --------
        tokenized_query = query.lower().split()
        bm25_scores = np.array(self.bm25.get_scores(tokenized_query))

        # -------- Dense --------
        query_vec = self.model.encode([query], convert_to_numpy=True)
        D, I = self.index.search(query_vec, len(self.corpus))

        dense_scores = np.zeros(len(self.corpus))
        # convert L2 distance → similarity
        dense_scores[I[0]] = -D[0]

        # -------- Normalize (CRITICAL) --------
        def normalize(x):
            if np.max(x) - np.min(x) == 0:
                return x
            return (x - np.min(x)) / (np.max(x) - np.min(x))

        bm25_norm = normalize(bm25_scores)
        dense_norm = normalize(dense_scores)

        # -------- Combine --------
        final_scores = self.alpha * bm25_norm + (1 - self.alpha) * dense_norm

        ranked_indices = np.argsort(final_scores)[::-1]

        # -------- Dedup --------
        results = []
        seen = set()

        for i in ranked_indices:
            title = self.titles[i]

            if title not in seen:
                seen.add(title)
                results.append({"title": title, "content": self.corpus[i]})

            if len(results) == top_k:
                break

        return results


class HybridRAG:

    def __init__(self, titles, texts, alpha=0.5):
        self.retriever = HybridRetriever(titles, texts, alpha=alpha)
        self.generator = Generator()


if __name__ == "__main__":

    DATASET_LIST = ["hotpot", "2wiki", "musique"]
    SAMPLE_SIZE = 500
    SEED = 42
    ALPHA_LIST = [0.3, 0.5, 0.7]  # balance BM25 vs Dense
    # k sweep comes from config so every method shares one setting;
    # hardcoding it here silently ignored config changes.
    from config import CHROMADB_MAP
    TOP_K_LIST = CHROMADB_MAP['k']

    for DATASET in DATASET_LIST:
        # 1. Corpus + questions — shared with every REGLAR mode (Phase 1)
        titles, texts = build_corpus_from_mapping(DATASET)
        questions = load_questions_file(DATASET, count=SAMPLE_SIZE, seed=SEED)

        # 2. Hybrid RAG
        for ALPHA in ALPHA_LIST:
            rag = HybridRAG(titles, texts, alpha=ALPHA)

            # 3. Evaluate
            for TOP_K in TOP_K_LIST:
                cprint(
                    f"Evaluating Hybrid RAG with top_k={TOP_K} and alpha={ALPHA}...",
                    "cyan")
                results = run_evaluation(
                    questions,
                    rag,
                    mode="hybrid_rag",
                    top_k=TOP_K,
                    output_dir=f"HybridRAG/alpha{ALPHA}/{DATASET}/",
                    output_file=f"hybrid_rag_{SAMPLE_SIZE}_k{TOP_K}.json")
