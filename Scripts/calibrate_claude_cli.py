"""Calibrate the claude_cli reader against openrouter/gpt-4.1-mini.

claude_cli exists so exploration is cheap; its value depends entirely on
whether conclusions drawn with it transfer to the API runs used for the paper.
So the target is not "highest score" — it is **highest agreement with
gpt-4.1-mini on the same questions**.

Each candidate config is run end-to-end on the same question subset and scored
against the reference run on:

  em_gap        |EM(candidate) - EM(reference)|   (aggregate fidelity)
  agree         fraction of questions where both are right or both wrong
  verbosity     mean answer length in words (reference is terse; runaway
                length is the failure mode that destroys EM)

Usage:
    python Scripts/calibrate_claude_cli.py --n 40
"""

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Evaluation"))

from evaluation_utils import exact_match, f1_score

REFERENCE = "/tmp/cmp/MuSiQue_probe.jsonl"   # gpt-4.1-mini, 100q seed42
DATASET = "MuSiQue"

# (label, model, MAX_THINKING_TOKENS)
CANDIDATES = [
    ("haiku_think0", "haiku", "0"),
    ("haiku_think2000", "haiku", "2000"),
    ("sonnet_think2000", "sonnet", "2000"),
]


def score(rows):
    em = f1 = 0.0
    words = 0
    for r in rows:
        golds = [r.get("answer", "")] + list(r.get("answer_aliases") or [])
        golds = [g for g in golds if g]
        pred = r.get("result", "") or ""
        em += max((exact_match(pred, g) for g in golds), default=0)
        f1 += max((f1_score(pred, g) for g in golds), default=0.0)
        words += len(pred.split())
    n = len(rows)
    return em / n, f1 / n, words / n


def em_map(rows):
    out = {}
    for r in rows:
        golds = [r.get("answer", "")] + list(r.get("answer_aliases") or [])
        golds = [g for g in golds if g]
        out[r.get("qid", r.get("id"))] = max(
            (exact_match(r.get("result", "") or "", g) for g in golds), default=0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    ref_all = json.load(open(REFERENCE))[: args.n]
    qids = {r["qid"] for r in ref_all}

    # Build the matching question subset file.
    src = json.load(open(f"Data/{DATASET}/Questions/questions_100_seed42.json"))
    subset = [q for q in src if q["id"] in qids]
    qpath = f"Data/{DATASET}/Questions/questions_{len(subset)}_seed42.json"
    json.dump(subset, open(qpath, "w"), indent=1)

    ref_em, ref_f1, ref_words = score(ref_all)
    ref_map = em_map(ref_all)
    print(f"reference gpt-4.1-mini (n={len(ref_all)}): "
          f"EM={ref_em:.3f} F1={ref_f1:.3f} words/answer={ref_words:.1f}\n")

    results = []
    for label, model, think in CANDIDATES:
        out_dir = (f"Data/{DATASET}/Results_{len(subset)}_seed42/"
                   f"recursive_labeled_rag_dconv")
        out_file = f"{out_dir}/claude_cli_{model}.jsonl"
        if os.path.exists(out_file):
            os.remove(out_file)

        env = dict(os.environ)
        env["CLAUDE_CLI_THINKING"] = think
        cmd = [sys.executable, "Scripts/run_parallel.py",
               "--dataset", DATASET, "--mode", "recursive_labeled_rag",
               "--depth", "conv", "--question-count", str(len(subset)),
               "--workers", str(args.workers),
               "--llm-provider", "claude_cli", "--llm-model", model]
        print(f"running {label} ...", flush=True)
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if not os.path.exists(out_file):
            print(f"  FAILED\n{p.stdout[-800:]}\n{p.stderr[-400:]}")
            continue

        rows = json.load(open(out_file))
        em, f1, words = score(rows)
        cand_map = em_map(rows)
        common = set(ref_map) & set(cand_map)
        agree = sum(1 for q in common
                    if ref_map[q] == cand_map[q]) / len(common) if common else 0
        results.append((label, em, f1, words, abs(em - ref_em), agree))
        os.rename(out_file, out_file.replace(".jsonl", f".{label}.jsonl"))

    print(f"\n{'config':<20}{'EM':>7}{'F1':>7}{'words':>7}{'|EM gap|':>10}{'agree':>8}")
    print(f"{'gpt-4.1-mini (ref)':<20}{ref_em:>7.3f}{ref_f1:>7.3f}{ref_words:>7.1f}"
          f"{'-':>10}{'-':>8}")
    for label, em, f1, words, gap, agree in sorted(results, key=lambda r: r[4]):
        print(f"{label:<20}{em:>7.3f}{f1:>7.3f}{words:>7.1f}{gap:>10.3f}{agree:>8.2f}")

    if results:
        best = min(results, key=lambda r: r[4])
        print(f"\nclosest to reference: {best[0]} "
              f"(EM gap {best[4]:.3f}, agreement {best[5]:.2f})")


if __name__ == "__main__":
    main()
