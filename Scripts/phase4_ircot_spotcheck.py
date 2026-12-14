"""Pre-Phase-5 spot-check (Ali's request) — IRCoT on 3 questions each of
MuSiQue and 2WikiMultihopQA. Gate 4's smoke ran on HotpotQA only; MuSiQue is
first-class per the plan, and its question/supporting-facts shapes differ, so
verify the loop end-to-end on both remaining datasets before the paid run.
Read-only slice of the real seed-42 files; throwaway script."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Benchmarks"))

from func import build_corpus_from_mapping, load_questions_file
from IRCoT import IRCoTRAG

N = 3


def main():
    for dataset_key in ["musique", "2wiki"]:
        print("#" * 70)
        print(f"# {dataset_key}")
        print("#" * 70)

        titles, texts = build_corpus_from_mapping(dataset_key)
        questions = load_questions_file(dataset_key, count=500, seed=42)[:N]
        rag = IRCoTRAG(titles, texts)

        calls = []
        for i, item in enumerate(questions):
            outcome = rag.answer(item["question"])
            calls.append(outcome["llm_calls"])
            print("=" * 70)
            print(f"[{i+1}/{N}] id={item['id']}  type={item.get('type')}")
            print(f"Q: {item['question']}")
            print(f"Gold: {item['answer']!r}  Aliases: {item.get('answer_aliases')}")
            print(f"Pred: {outcome['answer']!r}")
            print(f"Stop: {outcome['stop_reason']}  |  llm_calls: {outcome['llm_calls']}"
                  f"  |  paragraphs: {len(outcome['paragraphs'])}")
            print(f"Titles: {[p['title'] for p in outcome['paragraphs']]}")
            print("CoT:")
            for j, s in enumerate(outcome["cot_sentences"]):
                print(f"  [{j+1}] {s}")
            print()

        print(f"{dataset_key}: avg llm_calls = {sum(calls)/len(calls):.2f} "
              f"(min {min(calls)}, max {max(calls)})\n")


if __name__ == "__main__":
    main()
