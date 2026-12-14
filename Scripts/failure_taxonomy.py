"""Failure taxonomy for the Phase 5a conv runs (Ali's research ask).

For every wrong answer, decide WHERE the pipeline lost the question, using
the gold supporting titles as ground truth:

  R1 dead      - no retrieval at all (the zero-retrieval bug)
  R2 retrieval - gold supporting titles never retrieved -> reader had no chance
  R3 partial   - some but not all gold titles retrieved (multi-hop half-miss)
  R4 reader    - ALL gold titles were retrieved, reader still answered wrong
  R5 scoring   - answer looks right but string-match scored it wrong

Also reports the ceiling: what EM/F1 would be if the reader were perfect
given what was retrieved, which separates retrieval quality from reader
quality.
"""

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Evaluation"))

from evaluation_utils import f1_score, exact_match, normalize_text

DATASETS = ["HotpotQA", "2WikiMultihopQA", "MuSiQue"]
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
    docs = rc.get("source_documents") or []
    return {normalize_text(str(d.get("title", ""))) for d in docs if d.get("title")}


def analyze(dataset):
    path = f"Data/{dataset}/Results_500_seed42/{MODE}/openrouter_gpt-4.1-mini.jsonl"
    rows = json.load(open(path))

    cats = Counter()
    samples = {}
    perfect_reader_em = 0

    for row in rows:
        pred = row.get("result", "")
        golds = [row.get("answer", "")] + list(row.get("answer_aliases") or [])
        golds = [g for g in golds if g]
        em = max((exact_match(pred, g) for g in golds), default=0)
        f1 = max((f1_score(pred, g) for g in golds), default=0)

        gt = gold_titles(row)
        rt = retrieved_titles(row)
        n_chunks = (row.get("retrieval_context") or {}).get("total_chunks_retrieved", 0)
        covered = gt & rt

        # Reader ceiling: could a perfect reader have answered from what
        # was retrieved? Approximated by full gold-title coverage.
        if gt and covered == gt:
            perfect_reader_em += 1

        if em:
            cats["correct"] += 1
            continue

        if f1 >= 0.6:
            cat = "R5_scoring_near_miss"
        elif n_chunks == 0:
            cat = "R1_dead_no_retrieval"
        elif not gt:
            cat = "R0_no_gold_titles"
        elif not covered:
            cat = "R2_retrieval_total_miss"
        elif covered != gt:
            cat = "R3_retrieval_partial"
        else:
            cat = "R4_reader_error"

        cats[cat] += 1
        samples.setdefault(cat, []).append(
            (row.get("question", "")[:80], pred[:40], row.get("answer", "")[:40],
             len(covered), len(gt)))

    n = len(rows)
    print(f"\n{'='*72}\n{dataset} ({MODE}, n={n})\n{'='*72}")
    print(f"  correct (EM)                : {cats['correct']:3d}  "
          f"({100*cats['correct']/n:.1f}%)")
    for cat in ["R5_scoring_near_miss", "R1_dead_no_retrieval",
                "R2_retrieval_total_miss", "R3_retrieval_partial",
                "R4_reader_error", "R0_no_gold_titles"]:
        if cats[cat]:
            print(f"  {cat:28}: {cats[cat]:3d}  ({100*cats[cat]/n:.1f}%)")
    print(f"  --- full gold-title coverage: {perfect_reader_em:3d}  "
          f"({100*perfect_reader_em/n:.1f}%)  <- reader ceiling")

    for cat in ["R4_reader_error", "R3_retrieval_partial", "R5_scoring_near_miss"]:
        if cat in samples:
            print(f"\n  --- {cat} examples ---")
            for s in samples[cat][:3]:
                print(f"    Q: {s[0]}")
                print(f"       pred={s[1]!r} gold={s[2]!r} coverage={s[3]}/{s[4]}")
    return cats


if __name__ == "__main__":
    for ds in DATASETS:
        analyze(ds)
