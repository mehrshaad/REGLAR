"""Ablation of two independent ideas for reducing genuine failures.

  recursive_labeled_rag_dconv            default prompt, 1 bridge per hop
  recursive_labeled_rag_dconv+frontier   keep up to 3 candidate bridges per
      hop, so a wrong single choice is not unrecoverable. Targets E1b
      (retrieval miss caused by committing to the wrong bridge).
  recursive_labeled_rag_dconv+relation   prompt states the full relation chain
      and how much of it is resolved, so a first-link entity is continued
      rather than returned. Targets E2a (adjacent-node confusion).

The two variants are run SEPARATELY and never combined, so each delta is
attributable to one change. All arms run the same questions through the same
code; only the recursive prompt and BRIDGE_CANDIDATES differ.

Each arm gets its own extraction cache — the cache is keyed by prompt text, so
sharing it would compare a prompt against itself.

Usage:
    python Scripts/ablation_recursive_variants.py [--seed 42]
"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Evaluation"))

from config import DATA_MAP
from evaluation_utils import exact_match, f1_score, normalize_text
from LabelRAG import LabelRAG
from EntityExtraction import EntityExtractionAgent

# Each arm is (recursive prompt variant, BRIDGE_CANDIDATES). Tested
# SEPARATELY — D1 and D3 are never combined, so each delta is attributable.
BASELINE = "recursive_labeled_rag_dconv"
FRONTIER = "recursive_labeled_rag_dconv+frontier"
RELATION = "recursive_labeled_rag_dconv+relation"

# mode name -> (recursive prompt variant, BRIDGE_CANDIDATES)
MODES = {
    BASELINE: ("", 1),
    FRONTIER: ("frontier", 3),
    RELATION: ("relation", 1),
}
REQUIRED_HOPS = {
    "comparison": 0, "bridge_comparison": 0,
    "bridge": 1, "compositional": 1, "inference": 1,
    "2hop": 1, "3hop": 2, "4hop": 3,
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


def run_arm(dataset, questions, candidates, agent, eea):
    LabelRAG.BRIDGE_CANDIDATES = candidates
    agent.entity_extraction_agent = eea
    out = []
    for row in questions:
        eea.reset_session_accounting()
        entities = eea.extract_entities(question=row["question"])
        result = agent.run(question=row["question"], entities=entities,
                           partial_match=False, entity_extraction_agent=eea,
                           depth="conv")
        if not result:
            result = {"answer": "Unknown", "source_documents": [],
                      "total_chunks_retrieved": 0, "depth_reached": 0,
                      "stop_reason": "no_retrieval"}
        golds = [row.get("answer", "")] + list(row.get("answer_aliases") or [])
        golds = [g for g in golds if g]
        pred = result.get("answer", "")
        rt = {normalize_text(str(d.get("title", "")))
              for d in result.get("source_documents", []) if d.get("title")}
        gt = gold_titles(row)
        out.append({
            "qid": row["id"],
            "type": row.get("type", "unknown"),
            "em": max((exact_match(pred, g) for g in golds), default=0),
            "f1": max((f1_score(pred, g) for g in golds), default=0.0),
            "cov": len(gt & rt) / len(gt) if gt else None,
            "full": bool(gt and gt <= rt),
            "depth": result.get("depth_reached", 0),
            "stop": result.get("stop_reason"),
            "chunks": result.get("total_chunks_retrieved", 0),
            "calls": eea.session_llm_calls + 1,
            "tokens": result.get("token_usage", {}).get("total_tokens", 0),
            "pred": pred,
            "gold": row.get("answer", ""),
        })
    return out


def summarize(name, rows):
    n = len(rows)
    em = sum(r["em"] for r in rows) / n
    f1 = sum(r["f1"] for r in rows) / n
    covs = [r["cov"] for r in rows if r["cov"] is not None]
    cov = sum(covs) / len(covs) if covs else 0
    full = sum(1 for r in rows if r["full"]) / n
    depth = sum(r["depth"] for r in rows) / n
    calls = sum(r["calls"] for r in rows) / n
    print(f"  {name:38} EM={em:.3f} F1={f1:.3f} cov={cov:.3f} "
          f"full={full:.3f} depth={depth:.2f} calls/q={calls:.2f}")
    return {"em": em, "f1": f1, "cov": cov, "full": full, "depth": depth,
            "calls": calls}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--datasets", default="HotpotQA,2WikiMultihopQA,MuSiQue")
    ap.add_argument("--modes", default="",
                    help="Comma-separated subset of mode names to run "
                         "(default: all three). Used by the parallel driver "
                         "so each process handles one unit.")
    ap.add_argument("--out", default="Evaluation/ablation_recursive_variants_results.json")
    args = ap.parse_args()

    selected = ([m.strip() for m in args.modes.split(",") if m.strip()]
                if args.modes else list(MODES))

    all_out = {}
    for dataset in args.datasets.split(","):
        qpath = DATA_MAP[dataset]["questions"]["fname"](args.count, args.seed)
        if not os.path.exists(qpath):
            print(f"{dataset}: missing {qpath}")
            continue
        questions = json.load(open(qpath))

        print(f"\n{'='*78}\n{dataset} (n={len(questions)}, seed {args.seed})\n{'='*78}")
        agent = LabelRAG(dataset=dataset, llm_provider="openrouter",
                         hard_strict=False)
        agent.start()
        eea = EntityExtractionAgent(dataset=dataset, check_existing=True)

        arms = {}
        for name, (variant, k) in MODES.items():
            if name not in selected:
                continue
            # Variant selection happens at agent construction (prompt file
            # AND cache path), so each arm gets its own extraction agent.
            os.environ["RECURSIVE_PROMPT_VARIANT"] = variant
            arm_eea = EntityExtractionAgent(dataset=dataset, check_existing=True)
            arms[name] = run_arm(dataset, questions, k, agent, arm_eea)
            arm_eea.save_entities()
        os.environ.pop("RECURSIVE_PROMPT_VARIANT", None)

        stats = {name: summarize(name, rows) for name, rows in arms.items()}
        all_out[dataset] = arms
        if BASELINE not in stats or len(stats) < len(MODES):
            continue
        base = stats[BASELINE]
        by_qid_a = {r["qid"]: r for r in arms[BASELINE]}
        for name in (FRONTIER, RELATION):
            s = stats[name]
            print(f"  {'DELTA ' + name.split('+')[-1]:14} EM={s['em']-base['em']:+.3f} "
                  f"F1={s['f1']-base['f1']:+.3f} cov={s['cov']-base['cov']:+.3f} "
                  f"full={s['full']-base['full']:+.3f} "
                  f"depth={s['depth']-base['depth']:+.2f} "
                  f"calls={s['calls']-base['calls']:+.2f}")
            flips = Counter()
            for r in arms[name]:
                o = by_qid_a.get(r["qid"])
                if not o:
                    continue
                if r["em"] and not o["em"]:
                    flips["fixed"] += 1
                elif o["em"] and not r["em"]:
                    flips["broke"] += 1
            print(f"    flips vs baseline: fixed={flips['fixed']} "
                  f"broke={flips['broke']}")

        print(f"\n  {'type':<18} {'need':>4} {'base':>6} {'front':>6} {'rel':>6} "
              f"{'b_dep':>6} {'f_dep':>6} {'r_dep':>6} "
              f"{'b_full':>7} {'f_full':>7} {'r_full':>7}")
        types = sorted({r["type"] for r in arms[BASELINE]})
        for t in types:
            sel = {k: [r for r in v if r["type"] == t] for k, v in arms.items()}
            row = f"  {t:<18} {REQUIRED_HOPS.get(t,'?'):>4} "
            for k in (BASELINE, FRONTIER, RELATION):
                rr = sel[k]
                row += f"{100*sum(r['em'] for r in rr)/len(rr):>5.1f}% "
            for k in (BASELINE, FRONTIER, RELATION):
                rr = sel[k]
                row += f"{sum(r['depth'] for r in rr)/len(rr):>6.2f} "
            for k in (BASELINE, FRONTIER, RELATION):
                rr = sel[k]
                row += f"{100*sum(1 for r in rr if r['full'])/len(rr):>6.1f}% "
            print(row)

    out_path = args.out
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2)
    print(f"\nRaw per-question results -> {out_path}")


if __name__ == "__main__":
    main()
