"""Build the 100-question probe set per dataset (Ali's request).

Stratified subset of the existing 500-question seed-42 eval set, so it stays
disjoint from the seed-41 dev set and every question is one we already have
pilot results for (direct before/after comparison).

Allocation: proportional to each dataset's type distribution via largest
remainder, but with a floor of MIN_PER_TYPE so rare-but-interesting types
stay analyzable. MuSiQue 4hop is 6% of the set — proportionally 6 questions,
too few to read anything into, and 4hop is exactly where the premature-
convergence problem shows up. The floor costs a little proportional fidelity
in exchange for a usable cell; aggregate numbers on this probe are therefore
NOT directly comparable to a proportional 500-question run, and per-type
numbers should always be read with their n.

Within a type, questions are taken in the order they appear in the seed-42
file (already shuffled at Phase 1 sampling time), so selection is
deterministic and carries no extra bias.
"""

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import DATA_MAP

TARGET = 100
MIN_PER_TYPE = 10
import os

# Seed 42 = the probe used for the bug-fix before/after comparison.
# Seed 43 = a fresh, never-inspected set, used for the D1 A/B so the change
# is not evaluated on questions whose failures were already read by hand.
SOURCE_SEED = int(os.environ.get("PROBE_SEED", "42"))
SOURCE_COUNT = 500
PROBE_SEED = SOURCE_SEED


def allocate(counts, target, floor):
    """Largest-remainder allocation with a per-type floor, capped at what
    each type actually has."""
    types = list(counts)
    alloc = {t: min(floor, counts[t]) for t in types}
    remaining = target - sum(alloc.values())
    if remaining <= 0:
        return alloc

    pool = {t: counts[t] - alloc[t] for t in types}
    total_pool = sum(pool.values())
    if total_pool == 0:
        return alloc

    exact = {t: remaining * pool[t] / total_pool for t in types}
    for t in types:
        alloc[t] += int(exact[t])

    leftover = target - sum(alloc.values())
    order = sorted(types, key=lambda t: exact[t] - int(exact[t]), reverse=True)
    i = 0
    while leftover > 0 and i < len(order) * 4:
        t = order[i % len(order)]
        if alloc[t] < counts[t]:
            alloc[t] += 1
            leftover -= 1
        i += 1
    return alloc


def build(dataset):
    src = DATA_MAP[dataset]["questions"]["fname"](SOURCE_COUNT, SOURCE_SEED)
    with open(src, "r", encoding="utf-8") as f:
        questions = json.load(f)

    by_type = defaultdict(list)
    for q in questions:
        by_type[q.get("type", "unknown")].append(q)

    counts = {t: len(v) for t, v in by_type.items()}
    alloc = allocate(counts, TARGET, MIN_PER_TYPE)

    picked = []
    for t in sorted(by_type):
        picked.extend(by_type[t][:alloc[t]])

    out = DATA_MAP[dataset]["questions"]["fname"](TARGET, PROBE_SEED)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(picked, f, indent=2)

    print(f"\n{dataset} -> {out}")
    print(f"  {'type':<22} {'in 500':>7} {'picked':>7} {'500 %':>7} {'probe %':>8}")
    for t in sorted(counts):
        print(f"  {t:<22} {counts[t]:>7} {alloc[t]:>7} "
              f"{100*counts[t]/len(questions):>6.1f}% {100*alloc[t]/len(picked):>7.1f}%")
    print(f"  total: {len(picked)}")

    ids = {q["id"] for q in picked}
    assert len(ids) == len(picked), "duplicate ids in probe set"
    return picked


if __name__ == "__main__":
    for ds in ["HotpotQA", "2WikiMultihopQA", "MuSiQue"]:
        build(ds)
