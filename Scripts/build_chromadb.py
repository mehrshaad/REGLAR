"""Phase 1.4 driver (PLAN_SONNET.md) — build ChromaDB indexes only.

Deliberately does NOT go through main.py: main.py's mode-loop makes real
LLM calls unconditionally after building the index, which must not happen
before Phase 2/3's bug fixes land and before Ali's post-Gate-4 go-ahead
(the plan's mandatory pre-Phase-5 STOP). This script only ever touches
LabelRAG.create_chromadb() (embeddings only, no LLM calls, no reader).

Requires Scripts/prepare_clean_data.py to have already written the clean
corpus mapping file for each dataset.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from LabelRAG import LabelRAG

DATASETS = ["2WikiMultihopQA", "HotpotQA", "MuSiQue"]


def build(dataset):
    print("=" * 70)
    print(f"Building ChromaDB for {dataset}")
    print("=" * 70)
    agent = LabelRAG(dataset=dataset, llm_provider="openrouter")
    agent.create_chromadb()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, default=None)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    if not args.all and not args.dataset:
        parser.error("Specify --dataset <name> or --all.")

    for ds in (DATASETS if args.all else [args.dataset]):
        build(ds)


if __name__ == "__main__":
    main()
