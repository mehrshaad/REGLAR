"""Probe (100q, conv, all fixes) vs pilot (500q, conv, pre-fix), joined per
question on qid so the comparison is paired rather than distributional.

Answers three questions:
  1. Did the fixes recover the dead questions and change accuracy?
  2. Does recursion depth now track the hop count a question actually needs?
     (the premature-convergence test)
  3. Where does the pipeline still lose questions?
"""

import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Evaluation"))

from evaluation_utils import f1_score, exact_match, normalize_text

DATASETS = ["HotpotQA", "2WikiMultihopQA", "MuSiQue"]
MODE = "recursive_labeled_rag_dconv"
# Hops a question type actually requires (rounds of expansion beyond the
# question's own entities). Comparison types name every entity up front.
REQUIRED_HOPS = {
    "comparison": 0, "bridge_comparison": 0,
    "bridge": 1, "compositional": 1, "inference": 1,
    "2hop": 1, "3hop": 2, "4hop": 3,
}


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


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


def retrieved_titles(row):
    rc = row.get("retrieval_context") or {}
    return {normalize_text(str(d.get("title", "")))
            for d in (rc.get("source_documents") or []) if d.get("title")}


def score(row):
    golds = [row.get("answer", "")] + list(row.get("answer_aliases") or [])
    golds = [g for g in golds if g]
    pred = row.get("result", "")
    return (max((exact_match(pred, g) for g in golds), default=0),
            max((f1_score(pred, g) for g in golds), default=0.0))


def main():
    for ds in DATASETS:
        probe_path = f"Data/{ds}/Results_100_seed42/{MODE}/openrouter_gpt-4.1-mini.jsonl"
        pilot_path = f"Data/{ds}/Results_500_seed42/{MODE}/openrouter_gpt-4.1-mini.jsonl"
        if not os.path.exists(probe_path):
            print(f"{ds}: probe not ready")
            continue

        probe = load(probe_path)
        pilot = {r["qid"]: r for r in load(pilot_path)} if os.path.exists(pilot_path) else {}

        print("\n" + "=" * 78)
        print(f"{ds} — probe n={len(probe)} (paired with pilot where available)")
        print("=" * 78)

        p_em = p_f1 = 0.0
        b_em = b_f1 = 0.0
        paired = 0
        flips = Counter()
        dead_now = dead_before = 0
        by_type = defaultdict(lambda: {"n": 0, "em": 0, "depth": [], "cov": [],
                                       "full": 0, "stop": Counter()})

        for row in probe:
            em, f1 = score(row)
            p_em += em
            p_f1 += f1
            t = row.get("type", "unknown")
            b = by_type[t]
            b["n"] += 1
            b["em"] += em
            d = row.get("answered_at_depth", row.get("depth_reached"))
            if d is not None:
                b["depth"].append(d)
            b["stop"][row.get("stop_reason")] += 1

            gt, rt = gold_titles(row), retrieved_titles(row)
            if gt:
                cov = len(gt & rt) / len(gt)
                b["cov"].append(cov)
                if cov == 1.0:
                    b["full"] += 1

            n_chunks = (row.get("retrieval_context") or {}).get("total_chunks_retrieved", 0)
            if n_chunks == 0:
                dead_now += 1

            old = pilot.get(row["qid"])
            if old:
                paired += 1
                oem, of1 = score(old)
                b_em += oem
                b_f1 += of1
                if (old.get("retrieval_context") or {}).get("total_chunks_retrieved", 0) == 0:
                    dead_before += 1
                if em and not oem:
                    flips["fixed"] += 1
                elif oem and not em:
                    flips["broke"] += 1

        n = len(probe)
        print(f"  EM {p_em/n:.3f}   F1 {p_f1/n:.3f}   (probe, all fixes)")
        if paired:
            print(f"  EM {b_em/paired:.3f}   F1 {b_f1/paired:.3f}   "
                  f"(same {paired} questions, pilot)")
            print(f"  delta EM {p_em/n - b_em/paired:+.3f}   "
                  f"F1 {p_f1/n - b_f1/paired:+.3f}")
            print(f"  per-question flips: fixed={flips['fixed']} broke={flips['broke']}")
        print(f"  zero-retrieval: {dead_now} now vs {dead_before} before")

        print(f"\n  {'type':<20} {'n':>3} {'EM':>6} {'need':>5} {'depth':>6} "
              f"{'cov':>5} {'full%':>6}  stop reasons")
        for t, b in sorted(by_type.items(), key=lambda kv: -kv[1]["n"]):
            avg_d = sum(b["depth"]) / len(b["depth"]) if b["depth"] else 0
            avg_c = sum(b["cov"]) / len(b["cov"]) if b["cov"] else 0
            need = REQUIRED_HOPS.get(t, "?")
            stops = " ".join(f"{k}:{v}" for k, v in b["stop"].most_common())
            print(f"  {t:<20} {b['n']:>3} {100*b['em']/b['n']:>5.1f}% {need:>5} "
                  f"{avg_d:>6.2f} {avg_c:>5.2f} {100*b['full']/b['n']:>5.1f}%  {stops}")

        print("\n  premature-convergence test (depth reached vs hops required):")
        for t, b in sorted(by_type.items()):
            need = REQUIRED_HOPS.get(t)
            if not need or not b["depth"]:
                continue
            avg_d = sum(b["depth"]) / len(b["depth"])
            verdict = "OK" if avg_d >= need * 0.8 else "STILL SHALLOW"
            print(f"    {t:<20} needs ~{need}, reached {avg_d:.2f}  -> {verdict}")


if __name__ == "__main__":
    main()
