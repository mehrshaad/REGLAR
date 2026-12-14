import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from time import time

import pandas as pd
from termcolor import cprint
from tqdm.auto import tqdm

from config import CHROMADB_MAP, DATA_MAP, LLM_MAP, MODES_MAP, PRINT_UPDATES
from EntityExtraction import EntityExtractionAgent
from LabelRAG import LabelRAG
from setup import *
from utils import *

if dataset not in DATA_MAP.keys():
    raise ValueError(
        f"Invalid dataset '{dataset}'. Eligible datasets are: {', '.join(DATA_MAP.keys())}"
    )
if llm_provider not in [k for k, v in LLM_MAP.items() if isinstance(v, dict)]:
    raise ValueError(
        f"Invalid llm_provider '{llm_provider}'. Eligible llm_providers are: {', '.join(LLM_MAP.keys())}"
    )


def _empty_result(answer):
    """A placeholder retrieval_context entry — used for the Unknown /
    Error fallbacks so every question always produces a recorded row
    (Hard Rule 3: no silent dropping)."""
    return {
        "answer": answer,
        "entities_found": [],
        "total_chunks_retrieved": 0,
        "source_documents": [],
        "context_used": "",
        "token_usage": {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0
        },
        "cost": {
            "input_cost": 0.0,
            "output_cost": 0.0,
            "total_cost": 0.0
        },
    }

# QUESTION -> ENTITY EXTRACTION -> LabelRAG
entity_extraction_agent = EntityExtractionAgent(dataset=dataset,
                                                check_existing=True)

labelled_rag_agent = LabelRAG(dataset=dataset,
                              llm_provider=llm_provider,
                              llm_model=llm_model,
                              hard_strict=hard_strict)
if create_chromadb:
    labelled_rag_agent.create_chromadb(
    )  # You must create the VectorDB if you haven't before
labelled_rag_agent.start()

mode_tokens = [m.strip() for m in mode.split(',') if m.strip()]
MODES_LIST = MODES_MAP[
    'eligible_modes'] if 'all' in mode_tokens else mode_tokens
for mode in MODES_LIST:

    ## Start time
    start_time = time()
    entity_extraction_time = 0.0
    retrieval_time = 0.0

    mode = mode.strip()
    if mode not in MODES_MAP['eligible_modes']:
        cprint(
            f"Invalid mode '{mode}'. Eligible modes are: {', '.join(MODES_MAP['eligible_modes'])}",
            "red")
        continue

    # Recursion depth only applies to recursive_labeled_rag; rag/labeled_rag
    # are always depth 0 (no recursive entity propagation). The results
    # path carries a depth suffix so different --depth runs never collide
    # or silently skip each other.
    effective_depth = depth if mode == 'recursive_labeled_rag' else 0
    result_mode_name = (f"{mode}_d{effective_depth}"
                       if mode == 'recursive_labeled_rag' else mode)

    questions, total_questions = load_questions(dataset=dataset)

    # Sharded execution (Scripts/run_parallel.py sets these). Each shard is a
    # separate PROCESS with its own agents: the pipeline keeps per-question
    # state on shared objects (LabelRAG.current_question, the extractor's
    # session counters and cache dict), so threads would race on it.
    shard_id = int(os.environ.get('REGLAR_SHARD_ID', -1))
    shard_count = int(os.environ.get('REGLAR_SHARD_COUNT', 0))
    shard_path = None
    if shard_count > 0:
        bounds = [round(i * len(questions) / shard_count)
                  for i in range(shard_count + 1)]
        questions = questions.iloc[bounds[shard_id]:bounds[shard_id + 1]]
        questions = questions.reset_index(drop=True)
        total_questions = len(questions)
        _m = (LLM_MAP[llm_provider]["default"]
              if llm_model in (None, '', 'default') else llm_model)
        llm_name = _m.split('/')[-1].split(":")[0].strip().lower()
        shard_path = (
            f'./Data/{dataset}/Results_{DATA_MAP[dataset]["questions"]["count"]}'
            f'_seed{DATA_MAP[dataset]["questions"]["random_state"]}/'
            f'{result_mode_name}/shards/{llm_provider}_{llm_name}'
            f'.shard{shard_id}.jsonl')
        cprint(f"Shard {shard_id + 1}/{shard_count}: "
               f"{total_questions} questions", 'cyan')

    if shard_path:
        results, total_results, should_skip = pd.DataFrame(), 0, False
    else:
        results, total_results, should_skip = load_results(
            dataset=dataset, mode=result_mode_name, llm_provider=llm_provider,
            llm_model=llm_model)
    if should_skip:
        cprint(
            f"Skipping evaluation of {result_mode_name} since results already exist!",
            'magenta')
        continue

    cprint(f"Running {result_mode_name}", "green")

    for index, row in tqdm(questions.iterrows(),
                           desc=f'Getting results of {mode} on {dataset}',
                           total=len(questions),
                           dynamic_ncols=True):

        temp_time = {
            'entity_extraction_time': 0.0,
            'retrieval_time': 0.0,
            'total_time': 0.0,
        }
        entities = []
        # Every question produces at least one recorded row — no silent
        # dropping (Hard Rule 3). This fallback is what gets used if an
        # unexpected exception hits before a real retrieval_context exists.
        # rag mode always produces len(k_list) rows per question even on
        # failure, so the fallback must match that shape too, or the
        # end-of-loop row-count assertion would fail.
        _fallback_n = len(CHROMADB_MAP['k']) if mode == 'rag' else 1
        retrieval_context = [_empty_result("Error") for _ in range(_fallback_n)]

        try:
            entity_extraction_agent.reset_session_accounting()

            if 'rag' != mode:
                t0 = time()
                entities = entity_extraction_agent.extract_entities(
                    question=row['question'])
                temp_time['entity_extraction_time'] = time() - t0
                entity_extraction_time += time() - t0

            t0 = time()
            retrieval_context = labelled_rag_agent.run(
                question=row['question'],
                entities=entities,
                partial_match=partial_match,
                k_list=CHROMADB_MAP['k'] if 'rag' == mode else 0,
                entity_extraction_agent=entity_extraction_agent,
                depth=effective_depth)
            temp_time['retrieval_time'] = time() - t0
            retrieval_time += time() - t0
            temp_time['total_time'] = (temp_time['entity_extraction_time'] +
                                       temp_time['retrieval_time'])

            if not retrieval_context:
                # Insufficient context (hard_strict early-return, or a
                # genuinely empty retrieval) — recorded as Unknown, never
                # dropped.
                if PRINT_UPDATES:
                    cprint(
                        f"Insufficient context for question id={row['id']}: {row['question']}",
                        'yellow')
                # Only non-rag modes can reach here (rag's k_list branch
                # always returns len(k_list) truthy dicts), so a single-
                # item list is always the right shape.
                retrieval_context = [_empty_result("Unknown")]

        except Exception as e:
            cprint(f"Error on question id={row['id']}: {e}", 'red')

        # Handle both single result and list of results
        if not isinstance(retrieval_context, list):
            retrieval_context = [retrieval_context]

        extraction_calls = entity_extraction_agent.session_llm_calls
        extraction_tokens = entity_extraction_agent.session_token_usage
        extraction_cost = entity_extraction_agent.session_cost

        for result in retrieval_context:
            res = result['answer']
            if isinstance(res, str) and res.strip().lower().startswith("error"):
                if res != "Error":
                    cprint(f"LLM error on question id={row['id']}: {res}",
                          'red')
                res = "Error"

            reader_tokens = result.get(
                'token_usage', {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0
                })
            reader_cost = result.get('cost', {
                "input_cost": 0.0,
                "output_cost": 0.0,
                "total_cost": 0.0
            })

            # SUMS across every LLM call this question made: entity
            # extraction (initial + any recursive rounds) + this reader
            # call. See Phase 2.4 in DECISIONS.md.
            combined_tokens = {
                k: reader_tokens.get(k, 0) + extraction_tokens[k]
                for k in ("input_tokens", "output_tokens", "total_tokens")
            }
            combined_cost = {
                k: reader_cost.get(k, 0.0) + extraction_cost[k]
                for k in ("input_cost", "output_cost", "total_cost")
            }
            result['token_usage'] = combined_tokens
            result['cost'] = combined_cost
            # Only count a reader call when one actually happened — the
            # zero-retrieval fallback records a row without calling it.
            reader_called = bool(result.get('context_used'))
            llm_calls = extraction_calls + (1 if reader_called else 0)

            row_fields = {
                'id': [index + total_results + 1],
                'qid': [row['id']],
                'type': [row.get('type', 'unknown')],
                'question': [row['question']],
                'answer': [row['answer']],
                'result': [res],
                'supporting_facts': [row['supporting_facts']],
                'mode': [mode],
                'llm_model': [labelled_rag_agent.llm_model],
                'entities': [entities],
                'llm_calls': [llm_calls],
                'reader_called': [reader_called],
                'retrieval_context': [result],
                'partial_match': [partial_match],
                'hard_strict': [hard_strict],
                'latency': [temp_time],
                'answer_aliases': [row.get('answer_aliases', [])],
            }

            # Recursion metadata on EVERY row, so all modes share one
            # schema. Non-recursive modes report depth 0 / no_recursion
            # rather than missing keys; the zero-retrieval fallback leaves
            # run()'s values unset, hence the explicit defaults.
            entities_per_round = result.get('entities_per_round')
            if entities_per_round is None:
                entities_per_round = [list(entities)] if entities else []

            if mode == 'recursive_labeled_rag':
                depth_requested = result.get('depth_requested', effective_depth)
                stop_reason = result.get('stop_reason') or 'no_retrieval'
            else:
                depth_requested = 0
                stop_reason = 'no_recursion'

            row_fields['depth_requested'] = [depth_requested]
            # Round at which the entity set stopped growing == the hop
            # depth the answer was produced at.
            row_fields['answered_at_depth'] = [result.get('depth_reached', 0)]
            row_fields['depth_reached'] = [result.get('depth_reached', 0)]
            row_fields['stop_reason'] = [stop_reason]
            row_fields['entities_per_round'] = [entities_per_round]
            row_fields['entities_final_count'] = [
                sum(len(r) for r in entities_per_round) if entities_per_round else 0
            ]

            new_row = pd.DataFrame(row_fields)

            results = pd.concat([results, new_row], ignore_index=True)
            total_results += 1 if mode == 'rag' else 0

    expected_rows = len(questions) * (len(CHROMADB_MAP['k'])
                                      if mode == 'rag' else 1)
    assert len(results) == expected_rows, (
        f"Row-count mismatch for {dataset}/{result_mode_name}: expected "
        f"{expected_rows} rows, got {len(results)}. No question should ever be silently "
        f"dropped (Hard Rule 3).")

    entity_extraction_agent.save_entities()
    # show_results(results=results)
    save_results(dataset=dataset,
                 mode=result_mode_name,
                 llm_provider=llm_provider,
                 results=results,
                 path=shard_path,
                 llm_model=llm_model)

    end_time = time()
    log_data = {
        "dataset":
        dataset,
        "mode":
        result_mode_name,
        "llm_provider":
        llm_provider,
        "llm_model":
        labelled_rag_agent.llm_model,
        "question_count":
        total_questions,
        "execution_time":
        end_time - start_time,
        "entity_extraction_time":
        entity_extraction_time,
        "retrieval_time":
        retrieval_time,
        "avg_time_per_question":
        (end_time - start_time) / total_questions if total_questions else 0.0,
        "evaluation_metrics": {},
    }

    save_experiments(log_data=log_data)
