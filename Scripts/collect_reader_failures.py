"""Collect CONV rows where retrieval succeeded but the reader still failed.

These are the cases where nothing more can be blamed on retrieval: every gold
document was in the context, and the answer still came back wrong. They are the
ceiling on what better retrieval can buy, so they are worth reading by hand.

Two independent notions of "the content was there", both recorded:

  gold_docs_present    every gold supporting title was among the retrieved
                       documents
  answer_in_context    the gold answer string (or an alias) appears verbatim in
                       the context the reader was given

The second is the stronger claim — the literal answer text was on the page and
the reader still missed it. A row can satisfy the first without the second when
the gold paragraph was retrieved but the answer needs composing across two of
them.

Sorted with the most clear-cut failures first: answer literally present, F1 0.

    python Scripts/collect_reader_failures.py
    python Scripts/collect_reader_failures.py --reader qwen3-8b
"""

import argparse
import json
import os
import re
import sys
import unicodedata

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "Evaluation"))
sys.path.insert(0, os.path.join(REPO, "Scripts"))

from evaluation_utils import exact_match, f1_score, normalize_text
from final_table import load, gold_titles

DATASETS = ["2WikiMultihopQA", "HotpotQA", "MuSiQue"]


def norm(s):
    s = normalize_text(str(s or ""))
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default="gpt-4.1-mini")
    ap.add_argument("--mode", default="recursive_labeled_rag_dconv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    out_rows = []
    summary = {}
    for ds in DATASETS:
        d = f"{REPO}/Data/{ds}/Results_500_seed{args.seed}/{args.mode}"
        rows = load(f"{d}/openrouter_{args.reader}.jsonl")
        if not rows:
            print(f"{ds}: no {args.reader} run")
            continue

        n_correct = n_missing = n_reader = 0
        for r in rows:
            pred = r.get("result") or ""
            if str(pred).startswith("Error"):
                continue
            golds = [r.get("answer", "")] + list(r.get("answer_aliases") or [])
            golds = [g for g in golds if g]
            em = max((exact_match(pred, g) for g in golds), default=0)
            if em:
                n_correct += 1
                continue

            rc = r.get("retrieval_context") or {}
            docs = rc.get("source_documents") or []
            rt = {normalize_text(str(x.get("title", "")))
                  for x in docs if x.get("title")}
            gt = gold_titles(r)
            ctx = rc.get("context_used") or " ".join(
                str(x.get("content", "")) for x in docs)
            nctx = norm(ctx)

            gold_present = bool(gt) and gt <= rt
            answer_present = any(norm(g) and norm(g) in nctx for g in golds)
            if not (gold_present or answer_present):
                n_missing += 1
                continue
            n_reader += 1

            out_rows.append({
                "dataset": ds,
                "qid": r.get("qid", r.get("id")),
                "type": r.get("type"),
                "question": r.get("question"),
                "gold_answer": r.get("answer"),
                "answer_aliases": r.get("answer_aliases") or [],
                "prediction": pred,
                "f1": round(max((f1_score(pred, g) for g in golds),
                                default=0.0), 3),
                "gold_docs_present": gold_present,
                "answer_in_context": answer_present,
                "gold_titles": sorted(gt),
                "retrieved_titles": sorted(rt),
                "n_docs": len(docs),
                "depth_reached": r.get("depth_reached"),
                "stop_reason": r.get("stop_reason"),
                "entities_per_round": r.get("entities_per_round"),
                "context_used": ctx,
            })

        summary[ds] = {"n": len(rows), "correct": n_correct,
                       "wrong_retrieval": n_missing,
                       "wrong_reader": n_reader}
        print(f"{ds}: {n_reader} reader failures "
              f"({n_reader/len(rows)*100:.1f}% of {len(rows)}), "
              f"{n_missing} retrieval failures, {n_correct} correct")

    # clearest cases first: answer literally in context, and answer totally wrong
    out_rows.sort(key=lambda r: (not r["answer_in_context"], r["f1"]))

    out = args.out or (f"{REPO}/Evaluation/reader_failures_"
                       f"{args.reader}_seed{args.seed}.json")
    json.dump({"reader": args.reader, "mode": args.mode, "seed": args.seed,
               "summary": summary,
               "n_rows": len(out_rows), "rows": out_rows},
              open(out, "w"), indent=2, ensure_ascii=False)
    lit = sum(1 for r in out_rows if r["answer_in_context"])
    zero = sum(1 for r in out_rows if r["f1"] == 0.0)
    print(f"\n{len(out_rows)} rows saved -> {out}")
    print(f"  answer literally present in context: {lit}")
    print(f"  F1 exactly 0 (not a near miss):      {zero}")


if __name__ == "__main__":
    main()
