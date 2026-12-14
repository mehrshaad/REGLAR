import argparse
import json
import os
from datetime import datetime

import pandas as pd
from termcolor import colored, cprint

from config import DATA_MAP, LLM_MAP, PRINT_UPDATES

__all__ = [
    'load_questions', 'load_results', 'save_results', 'show_results',
    'save_experiments'
]


def parse_arguments():
    parser = argparse.ArgumentParser(description=colored(
        'Recursive Labelled RAG + Graph Configuration', 'blue', attrs=['bold'
                                                                       ]))
    parser.add_argument('--dataset',
                        default=list(DATA_MAP.keys())[0],
                        choices=list(DATA_MAP.keys()),
                        help=colored('Dataset to use', 'yellow'))

    def parse_modes(value):
        allowed_modes = ['all', 'rag', 'labeled_rag', 'recursive_labeled_rag']
        modes = [v.strip() for v in value.split(',') if v.strip()]
        if not modes:
            raise argparse.ArgumentTypeError(
                'At least one mode must be provided.')
        invalid_modes = [m for m in modes if m not in allowed_modes]
        if invalid_modes:
            raise argparse.ArgumentTypeError(
                f'Invalid mode(s): {", ".join(invalid_modes)}. '
                f'Allowed modes: {", ".join(allowed_modes)}.')
        # Always return a comma-joined string so downstream callers can
        # treat single-mode and multi-mode inputs uniformly.
        return ','.join(modes)

    parser.add_argument(
        '--mode',
        default='recursive_labeled_rag',
        type=parse_modes,
        help=colored(
            'Operation mode. For multiple modes, provide comma-separated values.',
            'yellow'))
    providers = [k for k, v in LLM_MAP.items() if isinstance(v, dict)]
    parser.add_argument('--llm-provider',
                        default='openrouter',
                        choices=providers,
                        help=colored('LLM provider', 'yellow'))
    parser.add_argument('--llm-model',
                        default='default',
                        help=colored('LLM model name', 'yellow'))
    parser.add_argument(
        '--depth',
        default='conv',
        choices=['1', '2', '3', '4', '5', '6', 'conv'],
        help=colored(
            'Recursion depth for recursive_labeled_rag: 1-6 fixed '
            'extraction rounds, or "conv" for adaptive fixed-point '
            'stopping (default, the flagship setting). Ignored for '
            'rag/labeled_rag (always depth 0).', 'yellow'))
    parser.add_argument(
        '--question-count',
        type=int,
        default=0,
        help=colored(
            'Override the dataset question count for this run (e.g. 100 for '
            'the probe set). Selects Questions/questions_<count>_seed<seed>.json '
            'and writes to Results_<count>_seed<seed>/. 0 = use config.',
            'yellow'))
    parser.add_argument('--create-chromadb',
                        action='store_true',
                        default=False,
                        help=colored('Create ChromaDB from scratch', 'yellow'))
    parser.add_argument('--partial-match',
                        action='store_true',
                        default=False,
                        help=colored(
                            'Use partial label matching for labeled RAG',
                            'yellow'))
    parser.add_argument(
        '--hard-strict',
        action='store_true',
        default=False,
        help=colored(
            'Use hard strict mode for question answering, i.e., skipping questions without enough context',
            'yellow'))
    parser.add_argument('--print-updates',
                        action='store_true',
                        default=False,
                        help=colored('Print updates during processing',
                                     'yellow'))

    return parser.parse_args()


def load_questions(dataset: str):
    cprint('Loading questions...', 'cyan')
    path = DATA_MAP[dataset]["questions"]["fname"](
        DATA_MAP[dataset]["questions"]["count"],
        DATA_MAP[dataset]["questions"]["random_state"])
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        cprint(
            f"Error: Questions file not found at {path}. Please check that the path is configured correctly in config.py",
            'red')
        exit(1)
    cprint(f"Loaded {len(data):,} questions from {path}", 'light_green')
    questions = pd.DataFrame(data)

    return questions, len(questions)


def load_questions_sample(dataset: str,
                          question_count: int = 0,
                          crop: bool = False):
    cprint('Loading questions...', 'cyan')
    path = DATA_MAP[dataset]["questions"]["fname"]
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        cprint(
            f"Error: Questions file not found at {path}. Please check that the path is configured correctly in config.py",
            'red')
        exit(1)
    cprint(f"Loaded {len(data):,} questions from {path}", 'light_green')
    questions = pd.DataFrame(data)

    if crop:
        questions = questions.head(question_count)
        cprint(f"Cropped questions to the first {question_count} entries",
               'cyan')
        return questions, len(questions)

    question_count = question_count if question_count > 1 else DATA_MAP[
        dataset]['questions']['count']

    if question_count:
        sample_sizes = {
            k: int(v * question_count)
            for k, v in DATA_MAP[dataset]['questions']['distribution'].items()
        }

        # Sample from each category
        sampled_questions = pd.concat([
            questions[questions['type'] == category].sample(
                n=size,
                random_state=DATA_MAP[dataset]['questions']['random_state'])
            for category, size in sample_sizes.items()
        ])

        # Shuffle the sampled questions
        sampled_questions = sampled_questions.sample(
            frac=1,
            random_state=DATA_MAP[dataset]['questions']
            ['random_state']).reset_index(drop=True)
        cprint(
            f"Sampled questions: {len(sampled_questions):,} questions from {len(sample_sizes):,} categories",
            'cyan')
        return sampled_questions, len(sampled_questions)

    return questions, len(questions)


def load_results(dataset: str,
                 mode: str,
                 llm_provider: str,
                 skip: bool = True,
                 llm_model: str = 'default'):
    """Load any prior results for ``(dataset, mode, llm_provider)``.

    Returns ``(df, last_id, should_skip)`` where ``should_skip`` is True when
    `skip` is enabled and a non-empty results file already exists — the caller
    is expected to ``continue`` past this mode in that case.
    """
    try:
        _m = (LLM_MAP[llm_provider]["default"]
              if llm_model in (None, '', 'default') else llm_model)
        llm = _m.split('/')[-1].split(":")[0].lower()
        path = f'./Data/{dataset}/Results_{DATA_MAP[dataset]["questions"]["count"]}_seed{DATA_MAP[dataset]["questions"]["random_state"]}/{mode}/{llm_provider}_{llm}.jsonl'

        with open(path, 'r', encoding='utf-8') as results_file:
            data = json.load(results_file)
        df = pd.DataFrame(data)

        if len(df) > 0:
            last_id = df.iloc[-1]['id']
        else:
            last_id = 0

        cprint(f"Loaded {len(df):,} previous results from {path}",
               'light_green')
        should_skip = skip and len(df) > 0
        return df, last_id, should_skip

    except FileNotFoundError:
        cprint(f"No results file found in {path}", 'yellow')
        return pd.DataFrame(), 0, False

    except Exception as e:
        cprint(f"An error occurred: {e}", 'red')
        return pd.DataFrame(), 0, False


def save_results(dataset: str,
                 mode: str,
                 llm_provider: str,
                 results: pd.DataFrame,
                 path: str = None,
                 llm_model: str = 'default'):
    _m = (LLM_MAP[llm_provider]["default"]
          if llm_model in (None, '', 'default') else llm_model)
    llm = _m.split('/')[-1].split(":")[0].strip().lower()
    if path is None:
        path = f'./Data/{dataset}/Results_{DATA_MAP[dataset]["questions"]["count"]}_seed{DATA_MAP[dataset]["questions"]["random_state"]}/{mode}/{llm_provider}_{llm}.jsonl'
        flag = True
    else:
        flag = False
    directory = os.path.dirname(path)

    try:
        os.makedirs(directory, exist_ok=True)
        results.to_json(path, orient='records', force_ascii=False, indent=1)
        cprint(f"Saved {len(results):,} results to {path}", 'light_green')

    except Exception as e:
        cprint(f"An error occurred while saving results: {e}", 'red')
        if flag:
            cprint(f"\nTrying again...", 'yellow')
            save_results(
                dataset,
                mode,
                llm_provider,
                results,
                path=
                f'./Data/{dataset}/Results_{DATA_MAP[dataset]["questions"]["count"]}_seed{DATA_MAP[dataset]["questions"]["random_state"]}__{mode}__{llm_provider}_{llm}.jsonl'
            )


def show_results(results: pd.DataFrame):
    if not results.empty:
        cprint('\n' + '=' * 80, 'cyan')
        cprint('Results Summary', 'cyan', attrs=['bold'])
        cprint('=' * 80 + '\n', 'cyan')

        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 160)
        pd.set_option('display.max_colwidth', 50)

        # Drop noisy columns for display only
        display_df = results.drop(columns=["retrieval_context"],
                                  errors="ignore")

        # Prettify list-like columns (e.g., entities)
        for col in display_df.columns:
            if display_df[col].apply(lambda x: isinstance(x, list)).any():
                display_df[col] = display_df[col].apply(
                    lambda x: ", ".join(x) if isinstance(x, list) else x)

        print(display_df.to_string(index=False))

        cprint(f'\nTotal Results: {len(results)}', 'cyan', attrs=['bold'])
    else:
        cprint("No results to display.", 'yellow')


def save_experiments(log_data: dict):
    try:
        log_data["timestamp"] = datetime.now().isoformat()
        log_dir = os.path.join("Data", log_data['dataset'], "Experiments",
                               log_data['mode'])

        os.makedirs(log_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # `llm_model` looks like "openai/gpt-4.1-mini" or
        # "openai/gpt-oss-120b:groq" — strip the provider prefix and any
        # ":suffix" so the filename stays clean and filesystem-safe.
        llm_name = log_data['llm_model'].split("/")[-1].split(":")[0]
        save_path = os.path.join(log_dir, f"{llm_name}_{timestamp}.json")

        with open(save_path, "w") as f:
            json.dump(log_data, f, indent=2)

        if PRINT_UPDATES:
            metrics = [
                ["Mode", log_data['mode']],
                ["LLM", f"{log_data['llm_provider']}/{log_data['llm_model']}"],
                ["Questions", log_data['question_count']],
                [
                    "Total execution time (s)",
                    f"{log_data['execution_time']:.2f}"
                ],
                [
                    "Entity extraction time (s)",
                    f"{log_data['entity_extraction_time']:.2f}"
                ],
                [
                    "Graph analysis time (s)",
                    f"{log_data['graph_analysis_time']:.2f}"
                ],
                [
                    "Retrieval/RAG time (s)",
                    f"{log_data['retrieval_time']:.2f}"
                ],
            ]
            display_df = pd.DataFrame(metrics, columns=["Metric", "Value"])
            cprint("\nExperiment summary:", 'cyan', attrs=['bold'])
            cprint(display_df.to_string(index=False), 'cyan')
            cprint(f"\nExperiment log saved to: {save_path}", "cyan")

    except Exception as e:
        cprint(f"An error occurred while saving experiment log: {e}", 'red')
