"""Phase 2.5 — Gate 2.5 required check: zero id overlap between the dev
set (seed 41) and all three eval sets (seeds 42/43/44), for every dataset.
Read-only, cheap, safe to rerun anytime."""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import DATA_MAP

DEV_SEED = 41
DEV_SIZE = 100
EVAL_SEEDS = [42, 43, 44]
EVAL_SIZE = 500


def _load_ids(dataset, count, seed):
    path = DATA_MAP[dataset]['questions']['fname'](count, seed)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {str(q["id"]) for q in data}, len(data)


def main():
    all_ok = True
    for dataset in ("2WikiMultihopQA", "HotpotQA", "MuSiQue"):
        print("=" * 70)
        print(dataset)
        print("=" * 70)
        dev_ids, dev_n = _load_ids(dataset, DEV_SIZE, DEV_SEED)
        assert dev_n == DEV_SIZE, f"{dataset} dev set has {dev_n}, expected {DEV_SIZE}"

        eval_id_sets = {}
        for seed in EVAL_SEEDS:
            ids, n = _load_ids(dataset, EVAL_SIZE, seed)
            assert n == EVAL_SIZE, f"{dataset} seed{seed} has {n}, expected {EVAL_SIZE}"
            eval_id_sets[seed] = ids

        # dev vs each eval set
        for seed, ids in eval_id_sets.items():
            overlap = dev_ids & ids
            status = "OK" if not overlap else "FAIL"
            if overlap:
                all_ok = False
            print(f"  dev(seed{DEV_SEED}) vs eval(seed{seed}): "
                  f"{len(overlap)} overlapping ids -- {status}")

        # eval sets vs each other (should also be disjoint, per Phase 1.2's design)
        seeds = list(eval_id_sets.keys())
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                overlap = eval_id_sets[seeds[i]] & eval_id_sets[seeds[j]]
                status = "OK" if not overlap else "FAIL"
                if overlap:
                    all_ok = False
                print(f"  eval(seed{seeds[i]}) vs eval(seed{seeds[j]}): "
                      f"{len(overlap)} overlapping ids -- {status}")
        print()

    print("=" * 70)
    print("GATE 2.5 DISJOINTNESS CHECK:", "PASSED" if all_ok else "FAILED")
    print("=" * 70)
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
