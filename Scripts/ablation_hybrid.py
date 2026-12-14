"""Does recursion still earn its place once retrieval is hybrid?

Four arms, 2x2 over {recursion off/on} x {hybrid off/on}:

  labeled_rag                      entity labels only, no recursion
  recursive_labeled_rag_dconv      entity labels + recursion  (current flagship)
  labeled_rag+hybrid               entity labels U dense-on-question, no recursion
  recursive_labeled_rag_dconv+hybrid   both

The decisive comparison is the LAST vs the THIRD. If recursion adds nothing on
top of hybrid retrieval, recursion is redundant and should be dropped — that is
the explicit purpose of this experiment, and a null result here is a real
answer, not a failed run.

Reports EM/F1, gold-title coverage, and paired per-question flips, per dataset
and per question type, plus a recursion-contribution summary computed twice:
without hybrid and with it.

Run with --llm-provider claude_cli to keep it free; conclusions are relative,
and claude_cli is calibrated to within noise of gpt-4.1-mini (DECISIONS.md).
"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Evaluation"))

from config import DATA_MAP
from evaluation_utils import exact_match, f1_score, normalize_text
from LabelRAG import LabelRAG
from EntityExtraction import EntityExtractionAgent

BASE = "labeled_rag"
REC = "recursive_labeled_rag_dconv"
BASE_H = "labeled_rag+hybrid"
REC_H = "recursive_labeled_rag_dconv+hybrid"

# arm -> (depth, hybrid)
ARMS = {
    BASE: (0, False),
    REC: ("conv", False),
    BASE_H: (0, True),
    REC_H: ("conv", True),
}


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
            elif isinstance(it, str):
                out.add(normalize_text(it))
    return {t for t in out if t}


def run_arm(questions, agent, eea, depth, hybrid, desc="arm"):
    LabelRAG.HYBRID_EXPANSION = hybrid
    out = []
    bar = tqdm(questions, desc=desc, ncols=100, file=sys.stdout,
               mininterval=1.0)
    for row in bar:
        eea.reset_session_accounting()
        entities = eea.extract_entities(question=row["question"])
        res = agent.run(question=row["question"], entities=entities,
                        partial_match=False, entity_extraction_agent=eea,
                        depth=depth)
        if not res:
            res = {"answer": "Unknown", "source_documents": [],
                   "total_chunks_retrieved": 0, "depth_reached": 0}
        golds = [row.get("answer", "")] + list(row.get("answer_aliases") or [])
        golds = [g for g in golds if g]
        pred = res.get("answer", "") or ""
        gt = gold_titles(row)
        rt = {normalize_text(str(d.get("title", "")))
              for d in res.get("source_documents", []) if d.get("title")}
        out.append({
            "qid": row["id"],
            "type": row.get("type", "?"),
            "em": max((exact_match(pred, g) for g in golds), default=0),
            "f1": max((f1_score(pred, g) for g in golds), default=0.0),
            "full": bool(gt and gt <= rt),
            "cov": (len(gt & rt) / len(gt)) if gt else None,
            "depth": res.get("depth_reached", 0),
            "calls": eea.session_llm_calls + 1,
        })
    return out


def agg(rows):
    n = len(rows)
    covs = [r["cov"] for r in rows if r["cov"] is not None]
    return dict(em=sum(r["em"] for r in rows) / n,
                f1=sum(r["f1"] for r in rows) / n,
                cov=(sum(covs) / len(covs)) if covs else 0.0,
                full=sum(1 for r in rows if r["full"]) / n,
                calls=sum(r["calls"] for r in rows) / n)


def flips(a, b):
    da = {r["qid"]: r for r in a}
    fixed = sum(1 for r in b if r["em"] and not da.get(r["qid"], {}).get("em"))
    broke = sum(1 for r in b if da.get(r["qid"], {}).get("em") and not r["em"])
    return fixed, broke


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="2WikiMultihopQA,HotpotQA,MuSiQue")
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--llm-provider", default="claude_cli")
    ap.add_argument("--llm-model", default="default")
    ap.add_argument("--out", default="Evaluation/ablation_hybrid_results.json")
    args = ap.parse_args()

    all_out = {}
    for ds in args.datasets.split(","):
        qpath = DATA_MAP[ds]["questions"]["fname"](args.count, args.seed)
        if not os.path.exists(qpath):
            print(f"{ds}: missing {qpath}")
            continue
        questions = json.load(open(qpath))

        agent = LabelRAG(dataset=ds, llm_provider=args.llm_provider,
                         llm_model=args.llm_model, hard_strict=False)
        agent.start()
        eea = EntityExtractionAgent(dataset=ds, check_existing=True)

        arms = {}
        for i, (name, (depth, hybrid)) in enumerate(ARMS.items(), 1):
            arms[name] = run_arm(questions, agent, eea, depth, hybrid,
                                 desc=f"{ds} [{i}/{len(ARMS)}] {name[:34]}")
        eea.save_entities()
        LabelRAG.HYBRID_EXPANSION = False
        all_out[ds] = arms

        st = {k: agg(v) for k, v in arms.items()}
        print("\n" + "=" * 84)
        print(f"{ds}  (n={len(questions)}, {args.llm_provider})")
        print("=" * 84)
        print(f"  {'arm':<38}{'EM':>7}{'F1':>7}{'cov':>7}{'full':>7}{'calls':>7}")
        for k in (BASE, REC, BASE_H, REC_H):
            a = st[k]
            print(f"  {k:<38}{a['em']:>7.3f}{a['f1']:>7.3f}{a['cov']:>7.3f}"
                  f"{a['full']:>7.3f}{a['calls']:>7.2f}")

        print(f"\n  RECURSION CONTRIBUTION")
        for lo, hi, label in ((BASE, REC, "without hybrid"),
                              (BASE_H, REC_H, "with hybrid   ")):
            d_em = st[hi]["em"] - st[lo]["em"]
            d_f1 = st[hi]["f1"] - st[lo]["f1"]
            d_full = st[hi]["full"] - st[lo]["full"]
            fx, bk = flips(arms[lo], arms[hi])
            print(f"    {label}  dEM={d_em:+.3f}  dF1={d_f1:+.3f}  "
                  f"dfull={d_full:+.3f}  fixed={fx} broke={bk}")

        print(f"\n  HYBRID CONTRIBUTION")
        for lo, hi, label in ((BASE, BASE_H, "without recursion"),
                              (REC, REC_H, "with recursion   ")):
            d_em = st[hi]["em"] - st[lo]["em"]
            d_full = st[hi]["full"] - st[lo]["full"]
            fx, bk = flips(arms[lo], arms[hi])
            print(f"    {label}  dEM={d_em:+.3f}  dfull={d_full:+.3f}  "
                  f"fixed={fx} broke={bk}")

        types = sorted({r["type"] for r in arms[BASE]})
        print(f"\n  {'type':<18}{'n':>4}" + "".join(
            f"{h:>9}" for h in ["base", "rec", "base+h", "rec+h"]))
        for t in types:
            sel = {k: [r for r in v if r["type"] == t] for k, v in arms.items()}
            n = len(sel[BASE])
            print(f"  {t:<18}{n:>4}" + "".join(
                f"{100*sum(r['em'] for r in sel[k])/n:>8.1f}%"
                for k in (BASE, REC, BASE_H, REC_H)))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(all_out, open(args.out, "w"), indent=2)
    print(f"\nraw -> {args.out}")


if __name__ == "__main__":
    main()
