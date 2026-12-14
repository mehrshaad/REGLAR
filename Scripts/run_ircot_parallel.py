"""IRCoT with its BM25 index built once and questions answered by a thread pool.

Same reasoning as run_benchmark_parallel.py: the index is read-only after
construction and every question is an independent multi-call loop dominated by
API latency. IRCoT has no k sweep — its budget is fixed by the paper's
hyperparameters — so this is a single pass per dataset.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "Benchmarks"))

from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="hotpot|2wiki|musique")
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    from func import build_corpus_from_mapping, load_questions_file
    from IRCoT import IRCoTRAG

    titles, texts = build_corpus_from_mapping(args.dataset)
    questions = load_questions_file(args.dataset, count=args.count, seed=args.seed)

    t0 = time.time()
    rag = IRCoTRAG(titles, texts)
    print(f"BM25 index built in {time.time()-t0:.0f}s", flush=True)

    llm = rag.generator.model_name.split("/")[-1].split(":")[0].strip().lower()
    out_dir = os.path.join(REPO, "Benchmarks", "IRCoT", args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(
        out_dir,
        f"{rag.generator.provider}_{llm}_ircot_{args.count}_seed{args.seed}.json")
    if os.path.exists(out_path):
        print(f"exists, skipping: {out_path}")
        return

    results = [None] * len(questions)
    bar = tqdm(total=len(questions), desc=f"{args.dataset}/IRCoT", ncols=100,
               file=sys.stdout, mininterval=1.0)

    def work(i_item):
        i, item = i_item
        try:
            started = time.time()
            out = rag.answer(item["question"])
            results[i] = {
                "num": i + 1,
                "id": item["id"],
                "type": item.get("type", "unknown"),
                "question": item["question"],
                "answer": item.get("answer", ""),
                "answer_aliases": item.get("answer_aliases", []),
                "result": out["answer"],
                "latency": time.time() - started,
                "mode": "ircot",
                "llm_model": rag.generator.model_name,
                "llm_calls": out["llm_calls"],
                "stop_reason": out["stop_reason"],
                "supporting_facts": item.get("supporting_facts", []),
                "retrieval_context": {
                    "answer": out["answer"],
                    "retrieved_contexts": out["paragraphs"],
                    "total_chunks_retrieved": len(out["paragraphs"]),
                    "cot_sentences": out["cot_sentences"],
                    "token_usage": out["token_usage"],
                    "cost": out["cost"],
                },
            }
        except Exception as e:
            results[i] = {
                "num": i + 1, "id": item["id"],
                "type": item.get("type", "unknown"),
                "question": item["question"],
                "answer": item.get("answer", ""),
                "answer_aliases": item.get("answer_aliases", []),
                "result": f"Error: {str(e)[:120]}", "latency": 0,
                "mode": "ircot", "llm_model": rag.generator.model_name,
                "llm_calls": 0, "stop_reason": "error",
                "supporting_facts": item.get("supporting_facts", []),
                "retrieval_context": {"retrieved_contexts": [],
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
    print(f"{len(results)} rows -> {os.path.relpath(out_path, REPO)} "
          f"({(time.time()-started)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
