"""Phase 1.2 + 1.3 driver (PLAN_SONNET.md) — clean data rebuild.

For each dataset (2WikiMultihopQA, HotpotQA, MuSiQue), from the validation
split of the corresponding HF dataset:

  1. Builds the leak-free retrieval corpus (ALL context paragraphs, zero
     gold filtering) via `LabelRAG.data_preprocess.build_clean_corpus`,
     writing it to the exact path the ChromaDB indexer already expects.
  2. Draws FOUR disjoint, type-stratified question samples from the same
     split: a 100-question dev set (seed 41, hyperparameter selection
     only — never reported) and three 500-question eval sets (seeds 42,
     43, 44). Each draw is stratified by `config.DATA_MAP[ds]['questions']
     ['distribution']` using the largest-remainder method, so proportions
     land as close as integer counts allow. Draws happen in a fixed order
     (dev, seed42, seed43, seed44), each consuming from and shrinking the
     shared per-type pools, which is what guarantees disjointness.
  3. For 2WikiMultihopQA, blacklisted questions (`config.DATA_MAP
     ['2WikiMultihopQA']['questions']['black_list']`) are removed from the
     pool BEFORE sampling, so no runtime skip is needed downstream.

Run once per dataset (or with --all). Idempotent: rerunning overwrites the
corpus + all 4 question files for that dataset from scratch.
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import DATA_MAP
from LabelRAG.data_preprocess import build_clean_corpus, extract_musique_hop_type

SPLIT = "validation"
DEV_SEED = 41
DEV_SIZE = 100
EVAL_SEEDS = [42, 43, 44]
EVAL_SIZE = 500

DATASETS = ["2WikiMultihopQA", "HotpotQA", "MuSiQue"]


def _item_to_question_row(dataset, item):
    """Extract the shared question-file schema from one raw HF item."""
    if dataset in ("2WikiMultihopQA", "HotpotQA"):
        sf = item.get("supporting_facts") or {}
        return {
            "id": item.get("id"),
            "type": item.get("type", "unknown"),
            "question": item.get("question", ""),
            "answer": item.get("answer", ""),
            "supporting_facts": {
                "title": list(sf.get("title", [])),
                "sent_id": list(sf.get("sent_id", [])),
            },
        }
    elif dataset == "MuSiQue":
        support_titles = [
            str(p.get("title", "") or "").strip()
            for p in (item.get("paragraphs") or [])
            if p.get("is_supporting")
        ]
        return {
            "id": item.get("id"),
            "type": extract_musique_hop_type(item.get("id")),
            "question": item.get("question", ""),
            "answer": item.get("answer", ""),
            "answer_aliases": list(item.get("answer_aliases") or []),
            "supporting_facts": {
                "title": support_titles,
                "sent_id": [],
            },
        }
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")


def _largest_remainder_alloc(distribution, size):
    """{type: fraction} + target size -> {type: int_count} summing to
    exactly `size`, via the largest-remainder method (deterministic
    tie-break: alphabetical type name)."""
    exact = {t: f * size for t, f in distribution.items()}
    floors = {t: int(v) for t, v in exact.items()}
    remainder = size - sum(floors.values())
    order = sorted(distribution.keys(), key=lambda t: (-(exact[t] - floors[t]), t))
    for t in order[:remainder]:
        floors[t] += 1
    return floors


def _draw_one(pools, distribution, size, seed, label):
    """Draw `size` items (stratified by `distribution`) from `pools`
    (dict: type -> list[item], MUTATED in place — drawn items are removed
    so subsequent draws can't reuse them). Returns the drawn items,
    shuffled together (not grouped by type)."""
    rng = random.Random(seed)
    wanted = _largest_remainder_alloc(distribution, size)

    drawn = []
    shortfall = 0
    for t in sorted(distribution.keys()):
        pool = pools.get(t, [])
        rng.shuffle(pool)
        need = wanted[t]
        take = pool[:need]
        del pool[:need]
        drawn.extend(take)
        if len(take) < need:
            shortfall += need - len(take)

    if shortfall > 0:
        # Defensive top-up from any type with leftover supply — shouldn't
        # trigger given the Gate 1 satisfiability check, but report loudly
        # if it ever does (Hard Rule 6).
        print(f"  WARNING [{label}]: stratified draw short by {shortfall} "
              f"items after per-type allocation; topping up from any "
              f"remaining supply (breaks exact-proportion stratification "
              f"for this draw).")
        leftover_types = sorted(t for t, p in pools.items() if p)
        for t in leftover_types:
            if shortfall <= 0:
                break
            pool = pools[t]
            take_n = min(shortfall, len(pool))
            drawn.extend(pool[:take_n])
            del pool[:take_n]
            shortfall -= take_n
        if shortfall > 0:
            raise RuntimeError(
                f"[{label}] could not draw {size} questions — pool "
                f"exhausted, short by {shortfall}. Supply satisfiability "
                f"assumption from Gate 1 is violated.")

    rng.shuffle(drawn)
    assert len(drawn) == size, f"[{label}] expected {size}, got {len(drawn)}"
    return drawn


def _write_questions(dataset, size, seed, rows):
    path = DATA_MAP[dataset]['questions']['fname'](size, seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"  Wrote {len(rows)} questions -> {path}")
    return path


def prepare_dataset(dataset):
    print("=" * 70)
    print(f"Preparing {dataset}")
    print("=" * 70)

    cfg = DATA_MAP[dataset]
    distribution = cfg['questions']['distribution']
    black_list = set(cfg['questions'].get('black_list', []))

    # --- 1. Corpus (also returns the raw split for reuse below) ---
    raw = build_clean_corpus(dataset=dataset, split=SPLIT)

    # --- 2. Convert every item to the common question schema, tag type ---
    rows = [_item_to_question_row(dataset, item) for item in raw]

    if black_list:
        before = len(rows)
        rows = [r for r in rows if r["question"] not in black_list]
        print(f"  Removed {before - len(rows)} blacklisted questions "
              f"(expected {len(black_list)}).")

    # --- 3. Verify configured distribution is satisfiable ---
    total_needed = DEV_SIZE + len(EVAL_SEEDS) * EVAL_SIZE
    counts_by_type = {}
    for r in rows:
        counts_by_type[r["type"]] = counts_by_type.get(r["type"], 0) + 1
    unsatisfiable = []
    for t, frac in distribution.items():
        needed = frac * total_needed
        have = counts_by_type.get(t, 0)
        if have < needed:
            unsatisfiable.append((t, needed, have))
    if unsatisfiable:
        raise RuntimeError(
            f"{dataset}: configured distribution is NOT satisfiable across "
            f"the combined dev+eval draws ({total_needed} questions total): "
            f"{unsatisfiable}. Per Phase 1.2, rescale config.DATA_MAP "
            f"['{dataset}']['questions']['distribution'] to actual "
            f"proportions and rerun — do not sample anyway.")
    print(f"  Distribution satisfiability OK for {total_needed} combined "
          f"questions. Per-type supply: {counts_by_type}")

    # --- 4. Disjoint stratified draws: dev, then eval x3, fixed order ---
    pools = {}
    for r in rows:
        pools.setdefault(r["type"], []).append(r)

    all_drawn_ids = set()

    dev_rows = _draw_one(pools, distribution, DEV_SIZE, DEV_SEED, "dev")
    _write_questions(dataset, DEV_SIZE, DEV_SEED, dev_rows)
    all_drawn_ids.update(r["id"] for r in dev_rows)

    for seed in EVAL_SEEDS:
        eval_rows = _draw_one(pools, distribution, EVAL_SIZE, seed, f"eval seed{seed}")
        overlap = all_drawn_ids & {r["id"] for r in eval_rows}
        assert not overlap, f"{dataset} seed{seed}: {len(overlap)} id(s) overlap with a prior draw!"
        _write_questions(dataset, EVAL_SIZE, seed, eval_rows)
        all_drawn_ids.update(r["id"] for r in eval_rows)

    print(f"  Total questions drawn across all 4 disjoint sets: "
          f"{len(all_drawn_ids)} (dev {DEV_SIZE} + eval {len(EVAL_SEEDS)}x{EVAL_SIZE} "
          f"= {DEV_SIZE + len(EVAL_SEEDS) * EVAL_SIZE}, all unique ids confirmed)")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, default=None,
                        help="Prepare a single dataset. Omit for --all.")
    parser.add_argument("--all", action="store_true",
                        help="Prepare all three datasets.")
    args = parser.parse_args()

    if not args.all and not args.dataset:
        parser.error("Specify --dataset <name> or --all.")

    targets = DATASETS if args.all else [args.dataset]
    for ds in targets:
        prepare_dataset(ds)


if __name__ == "__main__":
    main()
