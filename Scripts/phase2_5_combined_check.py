"""Phase 2.5 follow-up: does combining C1 (bigger chunks) + C2 (stronger
embedder) beat either individually? Reuses phase2_5_hp_search.py's helpers.
Run only after the main 5-candidate sweep; adds exactly one more candidate
(C5_combined) to keep the total at 6, within the plan's "max ~8" budget."""

import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from phase2_5_hp_search import (
    DATASETS, DEV_SEED, DEV_SIZE, _load_dev_questions, _eval_candidate,
    _build_alt_index,
)
from EntityExtraction import EntityExtractionAgent

C5 = {"tag": "C5_combined", "max_tokens": 256, "overlap_words": 25,
      "embedding_model": "all-mpnet-base-v2", "k_max": 15, "entity_cap": 15,
      "reindex": True}


def main():
    results = {}
    for dataset in DATASETS:
        print("=" * 70)
        print(f"Dataset: {dataset}")
        print("=" * 70)
        questions = _load_dev_questions(dataset)
        eea = EntityExtractionAgent(dataset=dataset, check_existing=True)

        print(f"  Evaluating {C5['tag']}...")
        _build_alt_index(dataset, C5)
        labeled_m, recursive_m = _eval_candidate(dataset, C5, questions, eea)
        results[dataset] = (labeled_m["f1"], recursive_m["f1"])
        print(f"    labeled_rag F1={labeled_m['f1']:.4f}  "
              f"recursive(d=2) F1={recursive_m['f1']:.4f}")
        eea.save_entities()

    all_f1 = [v for pair in results.values() for v in pair]
    mean_f1 = sum(all_f1) / len(all_f1)
    print()
    print(f"C5_combined: mean_f1={mean_f1:.4f}  per_dataset={results}")


if __name__ == "__main__":
    main()
