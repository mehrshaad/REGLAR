"""Pick each baseline's k on the DEV set, so the test set is run at one k.

This is the Phase 2.5 protocol ("test-set results are reported at the
dev-selected k, with the full k sweep saved for the appendix"), and it removes
the best-k-on-test unfairness the CIKM reviewers flagged. It is also a 4x cost
cut on the test runs, since each k is a full pass over the questions.

Runs on the seed-41 dev questions, disjoint from every eval set. Writes
Evaluation/dev_selected_k.json, which the overnight queue reads.
"""

import argparse
import json
import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "Evaluation"))

DS_KEY = {"HotpotQA": "hotpot", "2WikiMultihopQA": "2wiki", "MuSiQue": "musique"}
DEV_COUNT, DEV_SEED = 100, 41


def score(path):
    from evaluation_utils import exact_match, f1_score
    rows = json.load(open(path))
    f1 = 0.0
    for r in rows:
        golds = [r.get("answer", "")] + list(r.get("answer_aliases") or [])
        golds = [g for g in golds if g]
        pred = r.get("result", "") or ""
        f1 += max((f1_score(pred, g) for g in golds), default=0.0)
    return f1 / max(len(rows), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="2WikiMultihopQA,HotpotQA,MuSiQue")
    ap.add_argument("--benchmarks", default="BM25,BM25_Rerank,DenseRAG")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    from config import CHROMADB_MAP
    k_list = CHROMADB_MAP["k"]

    out_path = os.path.join(REPO, "Evaluation", "dev_selected_k.json")
    selected = {}
    if os.path.exists(out_path):
        selected = json.load(open(out_path))

    for ds in args.datasets.split(","):
        selected.setdefault(ds, {})
        for bench in args.benchmarks.split(","):
            if selected[ds].get(bench):
                print(f"{ds}/{bench}: already selected k={selected[ds][bench]}")
                continue
            print(f"\n=== dev sweep {ds}/{bench} k={k_list} ===", flush=True)
            subprocess.run(
                [sys.executable, "Scripts/run_benchmark_parallel.py",
                 "--benchmark", bench, "--dataset", DS_KEY[ds],
                 "--count", str(DEV_COUNT), "--seed", str(DEV_SEED),
                 "--k", ",".join(str(k) for k in k_list),
                 "--workers", str(args.workers)],
                cwd=REPO, check=False)

            best, best_f1 = None, -1.0
            for k in k_list:
                d = os.path.join(REPO, "Benchmarks", bench, DS_KEY[ds])
                hits = [f for f in os.listdir(d)
                        if f.endswith(f"_{DEV_COUNT}_seed{DEV_SEED}_k{k}.json")] \
                    if os.path.isdir(d) else []
                if not hits:
                    continue
                f1 = score(os.path.join(d, hits[0]))
                print(f"  k={k:<3} dev F1={f1:.4f}")
                if f1 > best_f1:
                    best, best_f1 = k, f1
            if best is not None:
                selected[ds][bench] = best
                print(f"  -> selected k={best} (dev F1={best_f1:.4f})")
                with open(out_path, "w") as fh:
                    json.dump(selected, fh, indent=2)

    print(f"\ndev-selected k -> {out_path}")
    print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
