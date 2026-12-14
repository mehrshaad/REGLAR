"""Gate 4 smoke test — IRCoT on the same 10-question HotpotQA smoke set used
for Phase 2/3's gates (first 10 items of questions_500_seed42.json). Prints
full transcripts (CoT sentences, retrieval queries, paragraph count, answer)
for manual reading, plus the avg llm_calls/question check. Does not write to
any real result path; saves to a clearly-smoke-labeled file for inspection,
to be deleted after Gate 4 is recorded in DECISIONS.md."""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Benchmarks"))

from func import build_corpus_from_mapping, load_questions_file
from IRCoT import IRCoTRAG

DATASET_KEY = "hotpot"
N = 10


def main():
    titles, texts = build_corpus_from_mapping(DATASET_KEY)
    questions = load_questions_file(DATASET_KEY, count=500, seed=42)[:N]

    rag = IRCoTRAG(titles, texts)

    rows = []
    for i, item in enumerate(questions):
        outcome = rag.answer(item["question"])
        rows.append({
            "id": item["id"],
            "question": item["question"],
            "gold": item["answer"],
            "predicted": outcome["answer"],
            "cot_sentences": outcome["cot_sentences"],
            "num_paragraphs": len(outcome["paragraphs"]),
            "paragraph_titles": [p["title"] for p in outcome["paragraphs"]],
            "llm_calls": outcome["llm_calls"],
            "stop_reason": outcome["stop_reason"],
        })
        print("=" * 70)
        print(f"[{i+1}/{N}] id={item['id']}")
        print(f"Q: {item['question']}")
        print(f"Gold: {item['answer']!r}")
        print(f"Pred: {outcome['answer']!r}")
        print(f"Stop reason: {outcome['stop_reason']}  |  llm_calls: {outcome['llm_calls']}")
        print(f"Paragraphs retrieved ({len(outcome['paragraphs'])}): "
              f"{[p['title'] for p in outcome['paragraphs']]}")
        print("CoT:")
        for j, s in enumerate(outcome["cot_sentences"]):
            print(f"  [{j+1}] {s}")
        print()

    avg_calls = sum(r["llm_calls"] for r in rows) / len(rows)
    print("=" * 70)
    print(f"Avg llm_calls/question: {avg_calls:.2f}")
    print(f"Min: {min(r['llm_calls'] for r in rows)}  Max: {max(r['llm_calls'] for r in rows)}")
    print(f"Max paragraphs seen: {max(r['num_paragraphs'] for r in rows)} (cap=15)")

    out_path = os.path.join(os.path.dirname(__file__), "..", "gate4_ircot_smoke_SCRATCH.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"\nFull transcripts saved to {out_path} (delete after pasting into DECISIONS.md)")


if __name__ == "__main__":
    main()
