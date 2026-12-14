"""Full results table: every method, every dataset, every metric.

Metrics reported per run:
  EM / F1          answer quality
  cov              mean fraction of a question's gold titles retrieved
  full             fraction of questions where EVERY gold title was retrieved
  docs             mean documents placed in the reader's context
  calls            mean LLM calls per question (cost side of the comparison)

Plus a paired bootstrap of each baseline against Recursive CONV on EM.
"""

import glob
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "Evaluation"))
sys.path.insert(0, os.path.join(REPO, "Scripts"))

from final_table import load, score, boot

DS = [("2WikiMultihopQA", "2wiki"), ("HotpotQA", "hotpot"),
      ("MuSiQue", "musique")]
MODES = [
    ("rag", "RAG (dense)"),
    ("labeled_rag", "Labeled RAG (d0)"),
    ("recursive_labeled_rag_d1", "Recursive d1"),
    ("recursive_labeled_rag_d2", "Recursive d2"),
    ("recursive_labeled_rag_d3", "Recursive d3"),
    ("recursive_labeled_rag_d4", "Recursive d4"),
    ("recursive_labeled_rag_d5", "Recursive d5"),
    ("recursive_labeled_rag_dconv", "Recursive CONV *"),
]
BENCH = [("BM25", "*", "BM25"), ("BM25_Rerank", "*", "BM25+Rerank"),
         ("DenseRAG", "*", "Dense"), ("IRCoT", "*", "IRCoT"),
         ("WebRAG", "*_linksonly_*", "WebRAG (links only)"),
         ("WebRAG", "*_hybrid_*", "WebRAG (links+dense)")]


def docs_mean(rows):
    n = 0
    for r in rows:
        rc = r.get("retrieval_context") or {}
        d = rc.get("source_documents") or rc.get("retrieved_contexts") or []
        n += len(d)
    return n / max(len(rows), 1)


def main():
    for ds, key in DS:
        print("\n" + "=" * 88)
        print(f"{ds}   500 questions, seed 42, reader gpt-4.1-mini")
        print("=" * 88)
        print(f"  {'method':<24}{'EM':>7}{'F1':>7}{'cov':>7}{'full':>7}"
              f"{'docs':>7}{'calls':>7}")

        res = {}
        for mode, label in MODES:
            rows = load(f"{REPO}/Data/{ds}/Results_500_seed42/{mode}/"
                        f"openrouter_gpt-4.1-mini.jsonl")
            if not rows:
                print(f"  {label:<24}{'— not run —':>36}")
                continue
            if mode == "rag":
                by_k = {}
                for r in rows:
                    by_k.setdefault(
                        (r.get("retrieval_context") or {}).get("k"), []
                    ).append(r)
                k, rows = max(by_k.items(), key=lambda kv: score(kv[1])["em"])
                label = f"{label} k={k}"
            s = score(rows)
            res[mode] = s
            print(f"  {label:<24}{s['em']:>7.3f}{s['f1']:>7.3f}{s['cov']:>7.3f}"
                  f"{s['full']:>7.3f}{docs_mean(rows):>7.1f}{s['calls']:>7.2f}")

        for bench, pat, label in BENCH:
            hits = sorted(glob.glob(
                f"{REPO}/Benchmarks/{bench}/{key}/{pat}500_seed42*.json"
                if pat == "*" else
                f"{REPO}/Benchmarks/{bench}/{key}/{pat}.json"))
            best, blabel = None, label
            for h in hits:
                rows = load(h)
                if not rows:
                    continue
                s = score(rows)
                s["_rows"] = rows
                if best is None or s["em"] > best["em"]:
                    best, blabel = s, label
                    base = os.path.basename(h)
                    if "_k" in base and bench != "WebRAG":
                        blabel = f"{label} k={base.split('_k')[-1][:-5]}"
            if not best:
                print(f"  {label:<24}{'— not run —':>36}")
                continue
            res[f"{bench}{pat}"] = best
            print(f"  {blabel:<24}{best['em']:>7.3f}{best['f1']:>7.3f}"
                  f"{best['cov']:>7.3f}{best['full']:>7.3f}"
                  f"{docs_mean(best['_rows']):>7.1f}{best['calls']:>7.2f}")

        conv = res.get("recursive_labeled_rag_dconv")
        if not conv:
            continue
        print(f"\n  paired bootstrap vs Recursive CONV (EM, 10k resamples):")
        for key2, lbl in [("labeled_rag", "Labeled RAG"), ("rag", "RAG"),
                          ("BM25*", "BM25"), ("BM25_Rerank*", "BM25+Rerank"),
                          ("DenseRAG*", "Dense"), ("IRCoT*", "IRCoT"),
                          ("WebRAG*_linksonly_*", "WebRAG (links)"),
                          ("WebRAG*_hybrid_*", "WebRAG (hybrid)")]:
            if key2 not in res:
                continue
            r = boot(res[key2]["per_q"], conv["per_q"])
            if not r:
                continue
            o, lo, hi, p = r
            sig = ("***" if p < 0.001 else "**" if p < 0.01
                   else "*" if p < 0.05 else "ns")
            verdict = ("CONV wins" if o > 0 and p < 0.05 else
                       "CONV loses" if o < 0 and p < 0.05 else "tie")
            print(f"    vs {lbl:<20}{o:>+8.3f}  [{lo:>+6.3f},{hi:>+6.3f}]  "
                  f"p={p:.4f} {sig:<4}{verdict}")

    print("\n* CONV = recurse to the entity-closure fixed point.")
    print("All runs: unified embedder, same reader, same prompt, untruncated "
          "context. WebRAG on real Wikipedia links (no gold leakage).")


if __name__ == "__main__":
    main()
