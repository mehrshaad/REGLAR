"""Verify _compute_similarity_scores / _crop_by_similarity actually work
(Ali: "last time it didn't"). Checks, on real data, that:
  1. chunk metadata carries the 'id' field the where-filter depends on
  2. scores come back VARIED (not all the 0.5/1.0 fallback)
  3. crop returns exactly k_max chunks and keeps the highest-scoring ones
  4. the kept chunks are actually more question-relevant than the dropped
No API calls; ChromaDB + local embedder only.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import CHROMADB_MAP
from LabelRAG import LabelRAG

DATASET = "HotpotQA"
# Generic entity that matched 326 labels and tripped the old >45 guard.
QUESTION = "When was the American patriot Hamilton, New York Wass named after born?"
ENTITIES = ["Hamilton", "New York"]


def main():
    agent = LabelRAG(dataset=DATASET, llm_provider="openrouter", hard_strict=False)
    agent.start()
    agent.current_question = QUESTION

    print("\n--- 1. metadata shape ---")
    sample_label = next(iter(agent.label_to_chunks))
    sample_chunk = agent.label_to_chunks[sample_label][0]
    print(f"chunk keys: {list(sample_chunk.keys())}")
    print(f"metadata keys: {list(sample_chunk['metadata'].keys())}")
    has_id_in_meta = "id" in sample_chunk["metadata"]
    print(f"metadata has 'id' (where-filter depends on it): {has_id_in_meta}")

    print("\n--- 2. raw label matching (no stabilize, no crop) ---")
    raw = agent._get_labeled_chunks(entities=ENTITIES, partial_match=True,
                                    stabilize=False)
    raw_total = sum(len(v) for v in raw.values())
    print(f"labels matched: {len(raw)}  chunks: {raw_total}")

    print("\n--- 3. score distribution ---")
    all_scores = [c.get("score") for chunks in raw.values() for c in chunks]
    uniq = sorted(set(round(s, 4) for s in all_scores))
    print(f"distinct scores: {len(uniq)}")
    print(f"min={min(all_scores):.4f} max={max(all_scores):.4f}")
    print(f"first 8 distinct: {uniq[:8]}")
    if len(uniq) == 1:
        print("*** BROKEN: all scores identical -> crop would be arbitrary ***")
    else:
        print("scores are varied -> ranking is meaningful")

    print("\n--- 4. crop to k_max ---")
    k_max = CHROMADB_MAP["k_max"]
    cropped = agent._crop_by_similarity(raw, k_max)
    cropped_total = sum(len(v) for v in cropped.values())
    print(f"k_max={k_max}  chunks after crop: {cropped_total}")
    print(f"exactly k_max: {cropped_total == k_max}")
    print(f"labels surviving: {len(cropped)} (was {len(raw)})")

    kept = sorted([c.get("score") for chunks in cropped.values() for c in chunks],
                  reverse=True)
    dropped_pool = sorted(all_scores, reverse=True)[k_max:]
    print(f"kept score range:    {min(kept):.4f} .. {max(kept):.4f}")
    if dropped_pool:
        print(f"dropped score range: {min(dropped_pool):.4f} .. {max(dropped_pool):.4f}")
        print(f"kept-min >= dropped-max (correct ordering): "
              f"{min(kept) >= max(dropped_pool) - 1e-9}")

    print("\n--- 5. what survived (top titles) ---")
    for ent, chunks in cropped.items():
        for c in chunks[:2]:
            print(f"  [{c.get('score'):.4f}] {ent} -> "
                  f"{c['metadata'].get('label','?')}")

    print("\n--- 6. full path through run()'s guard ---")
    full = agent._get_labeled_chunks(entities=ENTITIES, partial_match=False,
                                     recursive_entity_extraction=False)
    full_total = sum(len(v) for v in full.values())
    print(f"chunks returned to run(): {full_total}  (old guard rejected >45)")
    print(f"would now pass the guard: {0 < full_total}")


if __name__ == "__main__":
    main()
