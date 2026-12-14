"""Root-cause diagnostic for zero-retrieval rows (Ali's issue #3/#4).

Takes the questions that produced total_chunks_retrieved == 0 in the
Phase 5a conv run and traces each one through the retrieval path,
categorizing WHY it failed:
  A. entity extraction returned nothing usable
  B. entities extracted but zero label matches (exact AND partial)
  C. label matches existed but the >45 guard rejected them
  D. similarity backfill returned nothing
Read-only; no API calls (uses the entity cache).
"""

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import DATA_MAP
from LabelRAG import LabelRAG
from EntityExtraction import EntityExtractionAgent

DATASETS = ["HotpotQA", "2WikiMultihopQA", "MuSiQue"]


def diagnose(dataset, limit=None):
    results_path = (f"Data/{dataset}/Results_500_seed42/"
                    f"recursive_labeled_rag_dconv/openrouter_gpt-4.1-mini.jsonl")
    rows = json.load(open(results_path))
    failed = [r for r in rows
              if r.get("retrieval_context", {}).get("total_chunks_retrieved", -1) == 0]
    if limit:
        failed = failed[:limit]

    print(f"\n{'='*70}\n{dataset}: {len(failed)} zero-retrieval rows "
          f"out of {len(rows)}\n{'='*70}")
    if not failed:
        return Counter()

    agent = LabelRAG(dataset=dataset, llm_provider="openrouter", hard_strict=False)
    agent.start()
    eea = EntityExtractionAgent(dataset=dataset, check_existing=True)

    cats = Counter()
    samples = {}

    for r in failed:
        q = r["question"]
        agent.current_question = q
        entities = r.get("entities") or []

        # Category A: no usable entities
        usable = [e for e in entities if str(e).strip()]
        if not usable:
            cats["A_no_entities"] += 1
            samples.setdefault("A_no_entities", []).append((q, entities))
            continue

        # Replicate exact-then-partial label matching (no backfill, no guards)
        exact_hits, partial_hits = 0, 0
        matched_labels = set()
        for e in usable:
            el = e.lower()
            norm = el.replace("_", " ")
            if el in agent.label_to_chunks:
                exact_hits += len(agent.label_to_chunks[el])
                matched_labels.add(el)
            elif norm in agent.label_to_chunks:
                exact_hits += len(agent.label_to_chunks[norm])
                matched_labels.add(norm)
            for label, chunks in agent.label_to_chunks.items():
                if el in label or norm in label:
                    partial_hits += len(chunks)
                    matched_labels.add(label)

        total_label_chunks = max(exact_hits, partial_hits)

        if total_label_chunks == 0:
            cats["B_no_label_match"] += 1
            samples.setdefault("B_no_label_match", []).append((q, usable))
        elif total_label_chunks > 45:
            cats["C_over_45_guard"] += 1
            samples.setdefault("C_over_45_guard", []).append(
                (q, usable, total_label_chunks, len(matched_labels)))
        else:
            cats["D_other"] += 1
            samples.setdefault("D_other", []).append((q, usable, total_label_chunks))

    print(f"\nCategories: {dict(cats)}")
    for cat, items in samples.items():
        print(f"\n--- {cat} (showing up to 4) ---")
        for it in items[:4]:
            print(f"  Q: {it[0][:95]}")
            print(f"     entities={it[1]}")
            if len(it) > 2:
                print(f"     label_chunks={it[2]}"
                      + (f" matched_labels={it[3]}" if len(it) > 3 else ""))
    return cats


if __name__ == "__main__":
    total = Counter()
    for ds in DATASETS:
        total.update(diagnose(ds))
    print(f"\n{'='*70}\nTOTAL ACROSS DATASETS: {dict(total)}\n{'='*70}")
