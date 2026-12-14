"""Paired bootstrap significance test between two result files (Phase 5.4).

Per PLAN_SONNET.md: 10,000 resamples over questions, joined on qid, on
per-question F1 (max over gold answer + aliases, same scoring as
compute_metrics). Pure numpy, seeded — deterministic.

Usage:
    python Evaluation/significance.py --file-a <results_A> --file-b <results_B>
        [--resamples 10000] [--seed 42] [--k K]

`--k` filters multi-k result files (e.g. vanilla RAG's k sweep) to one k
per side; result files without a k field ignore it. Prints mean F1 per
side, mean paired difference (A - B), 95% CI of the difference, and the
two-sided bootstrap p-value. Exits nonzero on join failures (< 90% of
rows matched) rather than silently testing a partial join.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0,
                os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluation_utils import f1_score


def _load_per_question_f1(path, k_filter=None):
    """Map qid -> per-question F1 (max over gold + aliases) for one
    results file. Uses `qid` when present (REGLAR rows), else `id`
    (benchmark rows — their `id` IS the original dataset id)."""
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)

    scores = {}
    for row in rows:
        rc = row.get("retrieval_context") or {}
        if k_filter is not None:
            row_k = rc.get("k")
            if row_k is not None and row_k != k_filter:
                continue

        qid = row.get("qid", row.get("id"))
        prediction = row.get("result", "")
        golds = [row.get("answer", "")] + list(row.get("answer_aliases") or [])
        best = max(f1_score(prediction, g) for g in golds if g is not None)

        if qid in scores:
            raise ValueError(
                f"{path}: duplicate qid {qid!r} after k-filtering — pass --k "
                f"to select one k, or check the file for duplicated rows.")
        scores[qid] = best

    return scores


def paired_bootstrap(f1_a, f1_b, resamples=10000, seed=42):
    """Two-sided paired bootstrap on the F1 difference (A - B).
    Returns (mean_diff, ci_low, ci_high, p_value, n)."""
    common = sorted(set(f1_a) & set(f1_b))
    n = len(common)
    a = np.array([f1_a[q] for q in common])
    b = np.array([f1_b[q] for q in common])
    diffs = a - b
    observed = diffs.mean()

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))
    boot_means = diffs[idx].mean(axis=1)

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided p: fraction of bootstrap means on the other side of 0,
    # doubled (with the +1 correction so p is never exactly 0).
    if observed >= 0:
        tail = np.sum(boot_means <= 0)
    else:
        tail = np.sum(boot_means >= 0)
    p_value = min(1.0, 2.0 * (tail + 1) / (resamples + 1))

    return observed, ci_low, ci_high, p_value, n, a.mean(), b.mean()


def main():
    parser = argparse.ArgumentParser(
        description="Paired bootstrap on per-question F1 between two result files.")
    parser.add_argument("--file-a", required=True)
    parser.add_argument("--file-b", required=True)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=None,
                        help="Filter multi-k result files to this k (both sides).")
    args = parser.parse_args()

    f1_a = _load_per_question_f1(args.file_a, k_filter=args.k)
    f1_b = _load_per_question_f1(args.file_b, k_filter=args.k)

    matched = len(set(f1_a) & set(f1_b))
    smaller = min(len(f1_a), len(f1_b))
    if smaller == 0 or matched / smaller < 0.9:
        print(f"JOIN FAILURE: {len(f1_a)} rows in A, {len(f1_b)} in B, "
              f"only {matched} shared qids. Refusing to test a partial join.")
        sys.exit(1)

    diff, lo, hi, p, n, mean_a, mean_b = paired_bootstrap(
        f1_a, f1_b, resamples=args.resamples, seed=args.seed)

    print(f"A: {args.file_a}")
    print(f"B: {args.file_b}")
    print(f"n (joined questions): {n}")
    print(f"mean F1  A={mean_a:.4f}  B={mean_b:.4f}")
    print(f"mean diff (A-B): {diff:+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]")
    print(f"two-sided bootstrap p-value: {p:.4f}   "
          f"({args.resamples} resamples, seed {args.seed})")


if __name__ == "__main__":
    main()
