import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from func import *
from rank_bm25 import BM25Okapi


class BM25Retriever:

    def __init__(self, titles, texts):
        self.titles = titles
        self.raw_corpus = texts
        self.tokenized_corpus = tokenize_corpus(texts)
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def retrieve(self, query, top_k=5):
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = sorted(range(len(scores)),
                                key=lambda i: scores[i],
                                reverse=True)

        results = []
        seen = set()

        for i in ranked_indices:
            title = self.titles[i]

            if title not in seen:
                results.append({"title": title, "content": self.raw_corpus[i]})
                seen.add(title)

            if len(results) == top_k:
                break

        return results


class BM25RAG:

    def __init__(self, titles, texts):
        self.retriever = BM25Retriever(titles, texts)
        self.generator = Generator()

    def answer(self, question, top_k=5):
        retrieved_docs = self.retriever.retrieve(question, top_k=top_k)
        answer = self.generator.generate(question, retrieved_docs)
        return answer, retrieved_docs


if __name__ == "__main__":

    DATASET_LIST = ["hotpot", "2wiki", "musique"]
    SAMPLE_SIZE = 500
    SEED = 42
    # k sweep comes from config so every method shares one setting;
    # hardcoding it here silently ignored config changes.
    from config import CHROMADB_MAP
    TOP_K_LIST = CHROMADB_MAP['k']

    for DATASET in DATASET_LIST:
        # 1. Corpus + questions — shared with every REGLAR mode (Phase 1)
        titles, texts = build_corpus_from_mapping(DATASET)
        questions = load_questions_file(DATASET, count=SAMPLE_SIZE, seed=SEED)

        # 2. RAG
        rag = BM25RAG(titles, texts)

        # 3. Evaluate
        for TOP_K in TOP_K_LIST:
            cprint(f"Evaluating BM25 RAG with top_k={TOP_K}...", "cyan")
            results = run_evaluation(
                questions,
                rag,
                mode="bm25_rag",
                top_k=TOP_K,
                output_dir=f"BM25/{DATASET}/",
                output_file=f"bm25_rag_{SAMPLE_SIZE}_k{TOP_K}.json")
