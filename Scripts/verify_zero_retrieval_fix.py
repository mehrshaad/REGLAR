"""End-to-end check that the zero-retrieval fixes hold, on the exact
questions that previously failed. Runs the real pipeline (re-extracts with
the fixed prompts, so this costs a small number of API calls) over a sample
of previously zero-retrieval questions per dataset and reports how many now
retrieve context and get a reader answer.
"""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from LabelRAG import LabelRAG
from EntityExtraction import EntityExtractionAgent

SAMPLE = 12


def check(dataset):
    path = (f"Data/{dataset}/Results_500_seed42/"
            f"recursive_labeled_rag_dconv/openrouter_gpt-4.1-mini.jsonl")
    rows = json.load(open(path))
    failed = [r for r in rows
              if r.get("retrieval_context", {}).get("total_chunks_retrieved", -1) == 0]

    print(f"\n{'='*70}\n{dataset}: {len(failed)} previously zero-retrieval; "
          f"testing {min(SAMPLE, len(failed))}\n{'='*70}")
    if not failed:
        return 0, 0

    agent = LabelRAG(dataset=dataset, llm_provider="openrouter", hard_strict=False)
    agent.start()
    eea = EntityExtractionAgent(dataset=dataset, check_existing=True)

    recovered = 0
    tested = failed[:SAMPLE]
    for r in tested:
        q = r["question"]
        entities = eea.extract_entities(question=q)
        result = agent.run(question=q, entities=entities, partial_match=False,
                           entity_extraction_agent=eea, depth="conv")
        if result:
            chunks = result.get("total_chunks_retrieved", 0)
            ok = chunks > 0
            recovered += 1 if ok else 0
            print(f"  [{'OK ' if ok else 'FAIL'}] chunks={chunks:3d} "
                  f"ents={entities[:3]} ans={repr(result.get('answer'))[:45]}")
            print(f"         gold={r['answer']!r}  Q={q[:70]}")
        else:
            print(f"  [FAIL] run() returned False  Q={q[:70]}")

    eea.save_entities()
    return recovered, len(tested)


if __name__ == "__main__":
    tot_ok, tot_n = 0, 0
    for ds in ["HotpotQA", "MuSiQue", "2WikiMultihopQA"]:
        ok, n = check(ds)
        tot_ok += ok
        tot_n += n
    print(f"\n{'='*70}")
    print(f"RECOVERED {tot_ok}/{tot_n} previously-dead questions")
    print(f"{'='*70}")
