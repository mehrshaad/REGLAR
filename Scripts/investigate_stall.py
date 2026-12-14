"""Why does the entity closure stall before the hop chain completes?

Takes MuSiQue 3hop/4hop questions that converged early with incomplete gold
coverage, and replays the closure round by round, printing at each round:
  - the entity set going in
  - which gold supporting titles are matched so far (and which are missing)
  - the titles whose chunks form the extraction context
  - what extraction returned, and which of those were novel

The question under test: when the loop declares "converged", is the missing
bridge entity (a) absent from the extraction context entirely, (b) present in
the context but not returned by the extractor, or (c) returned but discarded
as a duplicate / dropped by label matching?

That three-way split determines the fix:
  (a) -> retrieval feeding extraction is too narrow (chunk budget / ranking)
  (b) -> extraction prompt is the bottleneck (asks for named entities only)
  (c) -> matching/dedupe is the bottleneck
"""

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Evaluation"))

from evaluation_utils import normalize_text
from LabelRAG import LabelRAG
from EntityExtraction import EntityExtractionAgent

DATASET = os.environ.get("STALL_DATASET", "MuSiQue")
SAMPLE = int(os.environ.get("STALL_SAMPLE", "8"))
TYPES = {"3hop", "4hop", "compositional", "bridge"}


def gold_titles(row):
    sf = row.get("supporting_facts")
    out = set()
    if isinstance(sf, dict):
        for t in sf.get("title", []):
            out.add(normalize_text(str(t)))
    elif isinstance(sf, list):
        for it in sf:
            if isinstance(it, (list, tuple)) and it:
                out.add(normalize_text(str(it[0])))
            elif isinstance(it, str):
                out.add(normalize_text(it))
    return {t for t in out if t}


def matched_titles(agent, entities):
    """Titles the current entity set resolves to (mirrors matching)."""
    titles = set()
    for e in entities:
        el = str(e).lower().strip()
        if not el:
            continue
        norm = el.replace("_", " ")
        for label in agent.label_to_chunks:
            if el in label or norm in label:
                titles.add(label)
    return titles


def main():
    path = (f"Data/{DATASET}/Results_500_seed42/"
            f"recursive_labeled_rag_dconv/openrouter_gpt-4.1-mini.jsonl")
    rows = json.load(open(path))

    # Stalled = converged, but gold coverage incomplete.
    stalled = []
    for r in rows:
        if r.get("stop_reason") != "converged":
            continue
        if r.get("type") not in TYPES:
            continue
        gt = gold_titles(r)
        rt = {normalize_text(str(d.get("title", "")))
              for d in (r.get("retrieval_context") or {}).get("source_documents", [])}
        if gt and not gt.issubset(rt):
            stalled.append((r, gt, gt - rt))

    print(f"{DATASET}: {len(stalled)} converged-but-incomplete "
          f"({', '.join(sorted(TYPES))}); replaying {min(SAMPLE, len(stalled))}")

    agent = LabelRAG(dataset=DATASET, llm_provider="openrouter", hard_strict=False)
    agent.start()
    eea = EntityExtractionAgent(dataset=DATASET, check_existing=True)
    agent.entity_extraction_agent = eea

    verdicts = Counter()

    for row, gt, missing in stalled[:SAMPLE]:
        q = row["question"]
        agent.current_question = q
        print("\n" + "=" * 78)
        print(f"Q ({row.get('type')}): {q}")
        print(f"gold titles : {sorted(gt)}")
        print(f"MISSING     : {sorted(missing)}")
        print(f"pilot answer: {row.get('result')!r}  gold: {row.get('answer')!r}")

        E_all = [e for e in (row.get("entities") or []) if str(e).strip()]
        if not E_all:
            E_all = [e for e in eea.extract_entities(question=q) if str(e).strip()]
        print(f"round 0 entities: {E_all}")

        for rnd in range(1, 4):
            ctx_results = agent._get_labeled_chunks(entities=E_all,
                                                    partial_match=False,
                                                    stabilize=False)
            ctx_titles = sorted({c["metadata"].get("label", "?")
                                 for chunks in ctx_results.values()
                                 for c in chunks[:3]})
            context = agent._format_contexts_for_extraction(entities=E_all,
                                                            results=ctx_results)
            missing_in_ctx = {m for m in missing
                              if m in normalize_text(context)}

            new_raw = [str(e).replace('"', '').strip()
                       for e in eea.extract_entities(content=context)
                       if str(e).strip()]
            existing = {x.lower() for x in E_all}
            novel = [e for e in new_raw if e.lower() not in existing]

            print(f"\n  round {rnd}:")
            print(f"    context from titles ({len(ctx_titles)}): {ctx_titles[:6]}")
            print(f"    missing-gold text present in context: "
                  f"{sorted(missing_in_ctx) if missing_in_ctx else 'NO'}")
            print(f"    extraction returned : {new_raw[:10]}")
            print(f"    novel               : {novel[:10]}")

            if not novel:
                if missing_in_ctx:
                    verdicts["B_context_had_it_extractor_missed_it"] += 1
                    print("    VERDICT: (b) bridge was IN context, extractor did "
                          "not return it")
                else:
                    verdicts["A_context_never_contained_bridge"] += 1
                    print("    VERDICT: (a) bridge never reached the context")
                break

            E_all = E_all + novel
            resolved = matched_titles(agent, E_all)
            still_missing = {m for m in missing if m not in resolved}
            if not still_missing:
                verdicts["C_would_have_found_with_more_rounds"] += 1
                print("    VERDICT: (c) bridge FOUND this round — the pilot "
                      "stopped too early")
                break
        else:
            verdicts["D_ran_out_of_replay_rounds"] += 1

    print("\n" + "=" * 78)
    print(f"VERDICTS: {dict(verdicts)}")
    eea.save_entities()


if __name__ == "__main__":
    main()
