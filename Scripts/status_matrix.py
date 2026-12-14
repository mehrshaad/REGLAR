"""Completion matrix: every seed x dataset x method x reader.

A run counts as DONE only if the file exists, holds 500 questions (2000 for the
`rag` k-sweep), and has <=2% rows whose answer is an error string. That last
check exists because the queue reports success on exit code: during the
2026-08-15 OpenRouter credit outage it logged "36/36 ok, 0 failed" while
writing the literal string "Error" into whole files.
"""

import glob
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "Evaluation"))
sys.path.insert(0, os.path.join(REPO, "Scripts"))

from final_table import load

SEEDS = [42, 43, 44]
DS = [("2WikiMultihopQA", "2wiki"), ("HotpotQA", "hotpot"),
      ("MuSiQue", "musique")]
MODES = ["rag", "labeled_rag", "recursive_labeled_rag_d1",
         "recursive_labeled_rag_d2", "recursive_labeled_rag_d3",
         "recursive_labeled_rag_d4", "recursive_labeled_rag_d5",
         "recursive_labeled_rag_dconv"]
BENCH = ["BM25", "BM25_Rerank", "DenseRAG", "IRCoT", "WebRAG"]
# (reader, is_secondary). Every reader now has exactly one result file per
# cell, openrouter_<reader>.jsonl; the flag only selects how the benchmark
# outputs are globbed, since those carry the reader in their filename.
READERS = [("gpt-4.1-mini", False), ("qwen3-8b", True)]


def state(path):
    """DONE / PARTIAL / BAD / -"""
    if not path or not os.path.exists(path):
        return "-"
    rows = load(path)
    if not rows or not isinstance(rows, list):
        return "BAD"
    bad = sum(1 for r in rows if isinstance(r, dict)
              and str(r.get("result", "")).startswith("Error"))
    if bad / len(rows) > 0.02:
        return "BAD"
    if len(rows) < 500:
        return "PARTIAL"
    return "DONE"


def reglar_path(ds, seed, mode, reader):
    base = f"{REPO}/Data/{ds}/Results_500_seed{seed}/{mode}"
    return f"{base}/openrouter_{reader}.jsonl"


def bench_paths(bench, key, seed, reader, secondary):
    d = f"{REPO}/Benchmarks/{bench}/{key}"
    if secondary:
        hits = glob.glob(f"{d}/*{reader}*500_seed{seed}*.json")
    else:
        hits = [p for p in glob.glob(f"{d}/*500_seed{seed}*.json")
                if "_replay" not in p and "qwen" not in os.path.basename(p)]
    return sorted(hits)


def main():
    for reader, secondary in READERS:
        print("\n" + "=" * 78)
        print(f"READER: {reader}")
        print("=" * 78)
        print(f"  {'method':<28}" + "".join(
            f"{s:>5}·{k:<8}" for s in SEEDS for _, k in DS))
        for mode in MODES:
            cells = []
            for seed in SEEDS:
                for ds, _ in DS:
                    cells.append(state(reglar_path(ds, seed, mode, reader)))
            label = mode.replace("recursive_labeled_rag_", "recursive ")
            print(f"  {label:<28}" + "".join(f"{c:<14}" for c in cells))
        for bench in BENCH:
            cells = []
            for seed in SEEDS:
                for _, key in DS:
                    hits = bench_paths(bench, key, seed, reader, secondary)
                    if not hits:
                        cells.append("-")
                    else:
                        st = [state(h) for h in hits]
                        cells.append("DONE" if any(x == "DONE" for x in st)
                                     else st[0])
            print(f"  {bench:<28}" + "".join(f"{c:<14}" for c in cells))

    tot = done = 0
    for reader, secondary in READERS:
        for seed in SEEDS:
            for ds, key in DS:
                for mode in MODES:
                    tot += 1
                    done += state(reglar_path(ds, seed, mode, reader)) == "DONE"
                for bench in BENCH:
                    tot += 1
                    hits = bench_paths(bench, key, seed, reader, secondary)
                    done += any(state(h) == "DONE" for h in hits)
    print(f"\nOVERALL: {done}/{tot} runs complete ({100*done/tot:.0f}%)")
    print("DONE = 500 rows (2000 for rag k-sweep), <=2% error rows")
    print("BAD  = exists but failed the error-rate check (credit outage)")


if __name__ == "__main__":
    main()
