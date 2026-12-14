"""Is the fixed point reached BEFORE the hop chain is complete?

MuSiQue labels each question with its hop count (2hop/3hop/4hop). If the
entity closure were doing its job, a 3-hop question should need ~2 rounds
of expansion. This cross-tabs required hops against depth_reached, stop
reason, and gold-title coverage to test that.
"""

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Evaluation"))

from evaluation_utils import normalize_text, exact_match

MODE = "recursive_labeled_rag_dconv"


def gold_titles(row):
    sf = row.get("supporting_facts")
    titles = set()
    if isinstance(sf, dict):
        for t in sf.get("title", []):
            titles.add(normalize_text(str(t)))
    elif isinstance(sf, list):
        for item in sf:
            if isinstance(item, (list, tuple)) and item:
                titles.add(normalize_text(str(item[0])))
            elif isinstance(item, str):
                titles.add(normalize_text(item))
    return {t for t in titles if t}


def retrieved_titles(row):
    rc = row.get("retrieval_context") or {}
    return {normalize_text(str(d.get("title", "")))
            for d in (rc.get("source_documents") or []) if d.get("title")}


def main():
    for dataset in ["MuSiQue", "HotpotQA", "2WikiMultihopQA"]:
        path = f"Data/{dataset}/Results_500_seed42/{MODE}/openrouter_gpt-4.1-mini.jsonl"
        rows = json.load(open(path))

        by_type = defaultdict(lambda: {"n": 0, "depth": [], "cov": [],
                                       "em": 0, "converged": 0, "full_cov": 0})
        for row in rows:
            t = row.get("type", "unknown")
            b = by_type[t]
            b["n"] += 1
            d = row.get("depth_reached")
            if d is not None:
                b["depth"].append(d)
            if row.get("stop_reason") == "converged":
                b["converged"] += 1
            gt, rt = gold_titles(row), retrieved_titles(row)
            if gt:
                cov = len(gt & rt) / len(gt)
                b["cov"].append(cov)
                if cov == 1.0:
                    b["full_cov"] += 1
            golds = [row.get("answer", "")] + list(row.get("answer_aliases") or [])
            if max((exact_match(row.get("result", ""), g) for g in golds if g),
                   default=0):
                b["em"] += 1

        print(f"\n{'='*78}\n{dataset} — hops required vs rounds actually run\n{'='*78}")
        print(f"{'type':<20} {'n':>4} {'avg_depth':>10} {'converged%':>11} "
              f"{'avg_cov':>8} {'full_cov%':>10} {'EM%':>6}")
        for t, b in sorted(by_type.items(), key=lambda kv: -kv[1]["n"]):
            avg_depth = sum(b["depth"]) / len(b["depth"]) if b["depth"] else 0
            avg_cov = sum(b["cov"]) / len(b["cov"]) if b["cov"] else 0
            print(f"{t:<20} {b['n']:>4} {avg_depth:>10.2f} "
                  f"{100*b['converged']/b['n']:>10.1f}% {avg_cov:>8.2f} "
                  f"{100*b['full_cov']/b['n']:>9.1f}% {100*b['em']/b['n']:>5.1f}%")


if __name__ == "__main__":
    main()
