"""Phase 1 — Gate 1 verification (PLAN_SONNET.md).

For each dataset, using the already-built clean corpus mapping file and the
seed-42 500-question eval set:

  1. Corpus size sanity — doc count vs question count (leak-signature ratio
     check: corpus should be nowhere near ~2x the question count).
  2. Distractor presence — sample 20 random questions; for each, confirm at
     least one NON-supporting context title from that question's own raw
     HF item is present in the corpus. Must be 20/20.
  3. Gold coverage — over all 500 eval questions, what fraction of
     supporting-fact titles exist in the corpus (exact normalized-title
     match)? Reported as a headline statistic, not a pass/fail gate.

Run after Scripts/prepare_clean_data.py. Read-only; safe to rerun anytime.
"""

import json
import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import CHROMADB_MAP, DATA_MAP
from LabelRAG.data_preprocess import (
    load_2wiki_original,
    load_hotpot_original,
    load_musique_original,
)

SPLIT = "validation"
EVAL_SEED = 42
EVAL_SIZE = 500
SAMPLE_N = 20

_LOADERS = {
    '2WikiMultihopQA': load_2wiki_original,
    'HotpotQA': load_hotpot_original,
    'MuSiQue': load_musique_original,
}


def _norm(title):
    return str(title).strip().lower()


def _load_corpus_titles(dataset):
    path = CHROMADB_MAP['data_file'](dataset)
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    titles = set()
    for rec in data:
        for title in rec.keys():
            titles.add(_norm(title))
    return titles, len(data)


def _load_eval_questions(dataset):
    path = DATA_MAP[dataset]['questions']['fname'](EVAL_SIZE, EVAL_SEED)
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def check_dataset(dataset):
    print("=" * 70)
    print(f"Gate 1 checks: {dataset}")
    print("=" * 70)

    corpus_titles, corpus_size = _load_corpus_titles(dataset)
    questions = _load_eval_questions(dataset)
    n_questions = len(questions)

    ratio = corpus_size / n_questions if n_questions else float('inf')
    leak_flag = " <-- SUSPICIOUSLY LOW, POSSIBLE LEAK" if ratio < 5 else ""
    print(f"  Corpus size: {corpus_size:,} unique titles. Eval questions: "
          f"{n_questions}. Ratio: {ratio:.1f}x{leak_flag}")

    # --- Gold coverage (over eval question supporting_facts) ---
    total_sf = 0
    found_sf = 0
    for q in questions:
        sf_titles = q.get("supporting_facts", {}).get("title", [])
        for t in sf_titles:
            total_sf += 1
            if _norm(t) in corpus_titles:
                found_sf += 1
    coverage = found_sf / total_sf if total_sf else float('nan')
    print(f"  Gold coverage: {found_sf}/{total_sf} supporting-fact titles "
          f"found in corpus ({coverage*100:.2f}%)")

    # --- Distractor presence (needs raw HF item per sampled question) ---
    rng = random.Random(12345)
    sample_qs = rng.sample(questions, min(SAMPLE_N, len(questions)))
    sample_ids = {str(q["id"]) for q in sample_qs}

    raw = _LOADERS[dataset](split=SPLIT)
    raw_by_id = {str(item.get("id")): item for item in raw}

    hits = 0
    misses = []
    for q in sample_qs:
        qid = str(q["id"])
        item = raw_by_id.get(qid)
        if item is None:
            misses.append((qid, "raw item not found"))
            continue

        support_titles = {_norm(t) for t in q.get("supporting_facts", {}).get("title", [])}

        if dataset == "MuSiQue":
            all_titles = {_norm(p.get("title", "")) for p in (item.get("paragraphs") or [])}
        else:
            all_titles = {_norm(t) for t in (item.get("context") or {}).get("title", [])}

        distractor_titles = all_titles - support_titles
        found_distractor = any(t in corpus_titles for t in distractor_titles)
        if found_distractor:
            hits += 1
        else:
            misses.append((qid, "no distractor title found in corpus"))

    print(f"  Distractor presence: {hits}/{len(sample_qs)} sampled questions "
          f"have >=1 non-supporting context title present in the corpus.")
    if misses:
        print(f"    Misses: {misses}")
    print()

    return {
        "corpus_size": corpus_size,
        "n_questions": n_questions,
        "ratio": ratio,
        "gold_coverage": coverage,
        "distractor_hits": hits,
        "distractor_sampled": len(sample_qs),
    }


def main():
    results = {}
    for ds in ("2WikiMultihopQA", "HotpotQA", "MuSiQue"):
        results[ds] = check_dataset(ds)

    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for ds, r in results.items():
        print(f"{ds}: corpus={r['corpus_size']:,} ratio={r['ratio']:.1f}x "
              f"gold_coverage={r['gold_coverage']*100:.2f}% "
              f"distractor={r['distractor_hits']}/{r['distractor_sampled']}")


if __name__ == "__main__":
    main()
