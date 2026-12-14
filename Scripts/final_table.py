"""Assemble the main comparison table across every method and dataset.

Reads REGLAR results from Data/<ds>/Results_500_seed42/<mode>/ and benchmark
results from Benchmarks/<X>/<ds_key>/, scores them identically (EM/F1 as max
over gold + aliases, title-level gold coverage), and prints one table per
dataset plus the paired-bootstrap tests that carry the paper's claims.

Missing runs are reported as such rather than silently skipped.
"""

import glob
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "Evaluation"))

from evaluation_utils import exact_match, f1_score, normalize_text

DATASETS = ["2WikiMultihopQA", "HotpotQA", "MuSiQue"]
DS_KEY = {"2WikiMultihopQA": "2wiki", "HotpotQA": "hotpot", "MuSiQue": "musique"}
REGLAR_MODES = [
    ("rag", "RAG (dense)"),
    ("labeled_rag", "Labeled RAG (d0)"),
    ("recursive_labeled_rag_d1", "Recursive d1"),
    ("recursive_labeled_rag_d2", "Recursive d2"),
    ("recursive_labeled_rag_d3", "Recursive d3"),
    ("recursive_labeled_rag_d4", "Recursive d4"),
    ("recursive_labeled_rag_d5", "Recursive d5"),
    ("recursive_labeled_rag_dconv", "Recursive CONV *"),
]
BENCHES = [("BM25", "BM25"), ("BM25_Rerank", "BM25+Rerank"),
           ("DenseRAG", "Dense"), ("IRCoT", "IRCoT")]
# WebRAG gets one row per seed-matching variant rather than best-of, because
# the two measure different things (see PAPER_NOTES §19.3) and collapsing them
# to whichever scored higher would hide that choice.
WEBRAG_VARIANTS = [("loose", "WebRAG"), ("strict", "WebRAG (strict seed)")]


def gold_titles(row):
    sf = row.get("supporting_facts")
    out = set()
    if isinstance(sf, dict):
        for t in sf.get("title", []):
            out.add(normalize_text(str(t)))
    elif isinstance(sf, list):
        for it in sf:
            if isinstance(it, (list, tuple)) and it:
                out.add(normalize_text(str(it[0])))
    return {t for t in out if t}


def score(rows):
    n = len(rows)
    em = f1 = full = 0.0
    covs, calls = [], []
    per_q = {}
    for r in rows:
        golds = [r.get("answer", "")] + list(r.get("answer_aliases") or [])
        golds = [g for g in golds if g]
        pred = r.get("result", "") or ""
        e = max((exact_match(pred, g) for g in golds), default=0)
        em += e
        f1 += max((f1_score(pred, g) for g in golds), default=0.0)
        per_q[r.get("qid", r.get("id"))] = e
        rc = r.get("retrieval_context") or {}
        docs = rc.get("source_documents") or rc.get("retrieved_contexts") or []
        rt = {normalize_text(str(d.get("title", "")))
              for d in docs if isinstance(d, dict) and d.get("title")}
        gt = gold_titles(r)
        if gt:
            covs.append(len(gt & rt) / len(gt))
            if gt <= rt:
                full += 1
        if r.get("llm_calls"):
            calls.append(r["llm_calls"])
    return dict(n=n, em=em / n, f1=f1 / n,
                cov=(sum(covs) / len(covs)) if covs else 0.0,
                full=full / n,
                calls=(sum(calls) / len(calls)) if calls else float("nan"),
                per_q=per_q)


def load(path):
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return None


def boot(a, b, n=10000, seed=42):
    q = sorted(set(a) & set(b))
    if not q:
        return None
    d = np.array([b[k] - a[k] for k in q], float)
    obs = d.mean()
    rng = np.random.default_rng(seed)
    bm = d[rng.integers(0, len(q), size=(n, len(q)))].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    tail = (bm <= 0).sum() if obs >= 0 else (bm >= 0).sum()
    return obs, lo, hi, min(1.0, 2.0 * (tail + 1) / (n + 1))


def main():
    for ds in DATASETS:
        print("\n" + "=" * 76)
        print(f"{ds}   (500 questions, seed 42, gpt-4.1-mini)")
        print("=" * 76)
        print(f"  {'method':<22}{'EM':>7}{'F1':>7}{'cov':>7}{'full':>7}{'calls':>7}")

        results = {}
        for mode, label in REGLAR_MODES:
            rows = load(f"{REPO}/Data/{ds}/Results_500_seed42/{mode}/"
                        f"openrouter_gpt-4.1-mini.jsonl")
            if rows is None:
                print(f"  {label:<22}{'— not run —':>36}")
                continue
            # the k-sweep mode stores one row per (question, k)
            if mode == "rag":
                by_k = {}
                for r in rows:
                    by_k.setdefault((r.get("retrieval_context") or {}).get("k"),
                                    []).append(r)
                best = max(by_k.items(), key=lambda kv: score(kv[1])["em"])
                s = score(best[1])
                label = f"{label} k={best[0]}"
            else:
                s = score(rows)
            results[mode] = s
            print(f"  {label:<22}{s['em']:>7.3f}{s['f1']:>7.3f}{s['cov']:>7.3f}"
                  f"{s['full']:>7.3f}{s['calls']:>7.2f}")

        for bench, label in BENCHES:
            d = f"{REPO}/Benchmarks/{bench}/{DS_KEY[ds]}"
            hits = sorted(glob.glob(f"{d}/*_500_seed42*.json"))
            if not hits:
                print(f"  {label:<22}{'— not run —':>36}")
                continue
            best_s, best_lbl = None, label
            for h in hits:
                rows = load(h)
                if not rows:
                    continue
                s = score(rows)
                if best_s is None or s["em"] > best_s["em"]:
                    best_s = s
                    k = os.path.basename(h).split("_k")[-1].replace(".json", "")
                    best_lbl = f"{label} k={k}" if "_k" in os.path.basename(h) else label
            if best_s:
                results[bench] = best_s
                print(f"  {best_lbl:<22}{best_s['em']:>7.3f}{best_s['f1']:>7.3f}"
                      f"{best_s['cov']:>7.3f}{best_s['full']:>7.3f}"
                      f"{best_s['calls']:>7.2f}")

        for variant, label in WEBRAG_VARIANTS:
            hits = sorted(glob.glob(f"{REPO}/Benchmarks/WebRAG/{DS_KEY[ds]}/"
                                    f"*_500_seed42_{variant}_*.json"))
            rows = load(hits[0]) if hits else None
            if not rows:
                # only HotpotQA has a link-annotated corpus — §19.1
                print(f"  {label:<22}{'— no link corpus —':>36}")
                continue
            s = score(rows)
            results[f"WebRAG_{variant}"] = s
            print(f"  {label:<22}{s['em']:>7.3f}{s['f1']:>7.3f}{s['cov']:>7.3f}"
                  f"{s['full']:>7.3f}{s['calls']:>7.2f}")

        conv = results.get("recursive_labeled_rag_dconv")
        if not conv:
            continue
        print(f"\n  paired bootstrap vs Recursive CONV (EM):")
        for key, lbl in [("labeled_rag", "Labeled RAG"), ("rag", "RAG"),
                         ("IRCoT", "IRCoT"), ("BM25", "BM25"),
                         ("BM25_Rerank", "BM25+Rerank"), ("DenseRAG", "Dense"),
                         ("WebRAG_loose", "WebRAG"),
                         ("WebRAG_strict", "WebRAG (strict)")]:
            if key not in results:
                continue
            r = boot(results[key]["per_q"], conv["per_q"])
            if not r:
                print(f"    vs {lbl:<16} (no overlapping ids)")
                continue
            o, lo, hi, p = r
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            print(f"    vs {lbl:<16}{o:>+8.3f}  [{lo:>+6.3f},{hi:>+6.3f}]  "
                  f"p={p:.4f} {sig}")

    print("\n* CONV = adaptive: recurse to the entity-closure fixed point.")


if __name__ == "__main__":
    main()
