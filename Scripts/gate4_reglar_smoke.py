"""Mandatory-STOP report input (after Gate 4) — REGLAR's own modes (rag,
labeled_rag, recursive_labeled_rag @ conv) on the same 10-question HotpotQA
smoke set used for every other gate, with the FINAL frozen Phase 2.5 config
(chunk=256/overlap=25/mpnet). Read-only: loads the real 500-question file
and slices the first 10 in memory — never writes to any real Data/ path, so
it cannot collide with or corrupt Phase 5's eventual real runs. Throwaway,
like the other gateN_*_smoke.py scripts."""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Evaluation"))

from config import CHROMADB_MAP, DATA_MAP
from LabelRAG import LabelRAG
from EntityExtraction import EntityExtractionAgent
from evaluation_utils import compute_metrics

DATASET = "HotpotQA"
N = 10
VANILLA_K = 15  # dev-selected best_k for vanilla RAG on HotpotQA (Phase 2.5)


def _item(predicted, gold, aliases=None, supporting_facts=None):
    return {
        "predicted_answer": predicted,
        "gold_answer": gold,
        "gold_answer_aliases": aliases or [],
        "retrieved_contexts": [],
        "supporting_facts": supporting_facts or {},
        "latency": 0,
        "token_usage": {},
        "cost": {},
    }


def _questions():
    path = DATA_MAP[DATASET]["questions"]["fname"](500, 42)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)[:N]


def run_mode(agent, eea, questions, mode, depth):
    items = []
    calls = []

    for row in questions:
        eea.reset_session_accounting()

        if mode == "rag":
            results = agent.run(question=row["question"], entities=[],
                               k_list=CHROMADB_MAP["k"], partial_match=False,
                               entity_extraction_agent=eea, depth=0)
            r = next(x for x in results if x["k"] == VANILLA_K)
            answer = r["answer"]
        else:
            entities = eea.extract_entities(question=row["question"])
            result = agent.run(question=row["question"], entities=entities,
                              partial_match=False, entity_extraction_agent=eea,
                              depth=depth)
            answer = result["answer"] if result else "Unknown"

        calls.append(eea.session_llm_calls + 1)
        items.append(_item(answer, row["answer"], row.get("answer_aliases"),
                          row.get("supporting_facts")))

    m = compute_metrics(items)
    avg_calls = sum(calls) / len(calls)
    label = f"{mode}" + (f" (depth={depth})" if mode == "recursive_labeled_rag" else "")
    print(f"{label}: EM={m['em']:.4f}  F1={m['f1']:.4f}  avg_llm_calls={avg_calls:.2f}")
    return m


def main():
    questions = _questions()
    agent = LabelRAG(dataset=DATASET, llm_provider="openrouter", hard_strict=False)
    agent.start()
    eea = EntityExtractionAgent(dataset=DATASET, check_existing=True)

    run_mode(agent, eea, questions, "rag", 0)
    run_mode(agent, eea, questions, "labeled_rag", 0)
    run_mode(agent, eea, questions, "recursive_labeled_rag", "conv")

    eea.save_entities()


if __name__ == "__main__":
    main()
