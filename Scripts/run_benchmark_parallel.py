"""Run a benchmark with its retriever built ONCE and the LLM calls threaded.

The benchmark __main__ blocks are single-process loops: 500 questions x every k
value, serially, which made them ~57 min each and the whole queue's bottleneck.

Threads rather than processes here, deliberately. Process sharding would force
each worker to rebuild the retriever, and DenseRAG/Hybrid embed the entire
corpus (~60k docs) to do that — 8 workers would pay it 8 times. The retriever
is read-only once built (BM25 scoring, FAISS search) and the OpenAI client is
thread-safe, while ~all the wall clock is API latency, so a thread pool gets
the speedup without duplicating the expensive part.

    python Scripts/run_benchmark_parallel.py --benchmark BM25 \
        --dataset hotpot --count 500 --seed 42 --k 5,10,20,30 --workers 8
"""

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "Benchmarks"))

from tqdm import tqdm


def build_rag(benchmark, titles, texts):
    if benchmark == "BM25":
        from BM25 import BM25RAG
        return BM25RAG(titles, texts)
    if benchmark == "BM25_Rerank":
        from BM25_Rerank import BM25RerankRAG
        return BM25RerankRAG(titles, texts)
    if benchmark == "DenseRAG":
        from DenseRAG import DenseRAG
        return DenseRAG(titles, texts)
    if benchmark == "HybridRAG":
        from HybridRAG import HybridRAG
        return HybridRAG(titles, texts)
    raise ValueError(f"unknown benchmark {benchmark}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--dataset", required=True, help="hotpot|2wiki|musique")
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", default="")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    from func import build_corpus_from_mapping, load_questions_file, run_evaluation
    from config import CHROMADB_MAP

    k_list = ([int(x) for x in args.k.split(",") if x.strip()]
              if args.k else CHROMADB_MAP["k"])

    titles, texts = build_corpus_from_mapping(args.dataset)
    questions = load_questions_file(args.dataset, count=args.count,
                                    seed=args.seed)

    t0 = time.time()
    rag = build_rag(args.benchmark, titles, texts)
    print(f"retriever built in {time.time()-t0:.0f}s", flush=True)

    llm = rag.generator.model_name.split("/")[-1].split(":")[0].strip().lower()
    out_dir = os.path.join(REPO, "Benchmarks", args.benchmark, args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    # Retrieval touches shared model state in the dense/hybrid retrievers;
    # generation is pure network. Guard only the former.
    retrieve_lock = threading.Lock()
    needs_lock = args.benchmark in ("DenseRAG", "HybridRAG", "BM25_Rerank")

    for k in k_list:
        out_path = os.path.join(
            out_dir,
            f"{rag.generator.provider}_{llm}_{args.benchmark.lower()}_"
            f"{args.count}_seed{args.seed}_k{k}.json")
        if os.path.exists(out_path):
            print(f"k={k}: exists, skipping")
            continue

        results = [None] * len(questions)
        bar = tqdm(total=len(questions), desc=f"{args.dataset}/{args.benchmark} k={k}",
                   ncols=100, file=sys.stdout, mininterval=1.0)

        def work(i_item):
            i, item = i_item
            try:
                if needs_lock:
                    with retrieve_lock:
                        docs = rag.retriever.retrieve(item["question"], top_k=k)
                else:
                    docs = rag.retriever.retrieve(item["question"], top_k=k)
                gen = rag.generator.generate(item["question"], docs)
                results[i] = {
                    "num": i + 1,
                    "id": item["id"],
                    "type": item.get("type", "unknown"),
                    "question": item["question"],
                    "answer": item.get("answer", ""),
                    "answer_aliases": item.get("answer_aliases", []),
                    "result": gen["response"],
                    "latency": gen["latency"],
                    "mode": f"{args.benchmark.lower()}_rag",
                    "llm_model": rag.generator.model_name,
                    "supporting_facts": item.get("supporting_facts", []),
                    "retrieval_context": {
                        "answer": gen["response"],
                        "retrieved_contexts": docs,
                        "total_chunks_retrieved": len(docs),
                        "k": k,
                        "token_usage": gen["token_usage"],
                        "cost": gen["cost"],
                    },
                }
            except Exception as e:
                results[i] = {
                    "num": i + 1, "id": item["id"],
                    "type": item.get("type", "unknown"),
                    "question": item["question"],
                    "answer": item.get("answer", ""),
                    "answer_aliases": item.get("answer_aliases", []),
                    "result": f"Error: {str(e)[:120]}",
                    "latency": 0, "mode": f"{args.benchmark.lower()}_rag",
                    "llm_model": rag.generator.model_name,
                    "supporting_facts": item.get("supporting_facts", []),
                    "retrieval_context": {"retrieved_contexts": [], "k": k,
                                          "total_chunks_retrieved": 0,
                                          "token_usage": {}, "cost": {}},
                }
            finally:
                bar.update(1)

        started = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(work, enumerate(questions)))
        bar.close()

        assert all(r is not None for r in results), "a question produced no row"
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        print(f"k={k}: {len(results)} rows -> {os.path.relpath(out_path, REPO)} "
              f"({(time.time()-started)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
