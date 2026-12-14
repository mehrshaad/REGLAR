import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# Path & imports
# ---------------------------------------------------------------------

current_file = Path(__file__).resolve()
webrag_dir = current_file.parent.parent.parent
sys.path.insert(0, str(webrag_dir))

from config import DATA_MAP, LLM_MAP, MODES_MAP

# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------


def make_counter():
    return {'True': 0, 'False': 0, 'Unknown': 0}


NAMING_DICT = {
    "rag": "RAG",
    "labeled_rag": "LRAG",
    "labeled_rag+graph": "LRAG+G",
    "recursive_labeled_rag": "RLRAG",
    "recursive_labeled_rag+graph": "RLRAG+G",
}

# ---------------------------------------------------------------------
# Plotting: stacked accuracy (NOT forced to 100%)
# ---------------------------------------------------------------------


def plot_stacked_accuracy(qd_df: pd.DataFrame, dataset_name: str):
    """
    Each bar = overall accuracy
    Each segment = accuracy contribution of a question type
    """

    plot_df = qd_df.reset_index()
    plot_df.columns = [
        'Mode', 'Question Type', 'True', 'False', 'Unknown', 'Total',
        'Contribution (%)'
    ]

    modes = plot_df['Mode'].unique()
    question_types = plot_df['Question Type'].unique()

    x = np.arange(len(modes))
    bottom = np.zeros(len(modes))

    plt.figure(figsize=(12, 6))

    for q_type in question_types:
        values = (plot_df[plot_df['Question Type'] == q_type].set_index(
            'Mode').reindex(modes)['Contribution (%)'].fillna(0))

        plt.bar(x, values, bottom=bottom, label=q_type)
        bottom += values.values

    plt.xticks(x, modes, rotation=20)
    plt.ylabel("Accuracy (%)")
    plt.title(f"{dataset_name} – Accuracy by Question Type (Stacked)")
    plt.legend(title="Question Type")
    plt.grid(axis="y")
    plt.tight_layout()
    plt.show()


def plot_grouped_accuracy(qd_df: pd.DataFrame, dataset_name: str):
    """
    Grouped bar chart:
    - x-axis: Mode
    - bars: Question types
    - height: Accuracy contribution (%) relative to whole DB
    """

    plot_df = qd_df.reset_index()
    plot_df.columns = [
        'Mode', 'Question Type', 'True', 'False', 'Unknown', 'Total',
        'Contribution (%)'
    ]

    modes = plot_df['Mode'].unique()
    question_types = plot_df['Question Type'].unique()

    x = np.arange(len(modes))
    width = 0.8 / len(question_types)  # dynamic spacing

    plt.figure(figsize=(12, 6))

    for i, q_type in enumerate(question_types):
        values = (plot_df[plot_df['Question Type'] == q_type].set_index(
            'Mode').reindex(modes)['Contribution (%)'].fillna(0))

        plt.bar(x + i * width, values, width, label=q_type)

    plt.xticks(x + width * (len(question_types) - 1) / 2, modes, rotation=20)
    plt.ylabel("Accuracy Contribution (%)")
    plt.title(f"{dataset_name} – Accuracy Contribution by Question Type")
    plt.legend(title="Question Type")
    plt.grid(axis="y")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------

for db in DATA_MAP.keys():

    question_types = list(DATA_MAP[db]['questions']['distribution'].keys())
    modes = MODES_MAP['eligible_modes']

    # qd[mode][type] -> counters
    qd = {
        NAMING_DICT[mode]: {
            q_type: make_counter()
            for q_type in question_types
        }
        for mode in modes
    }

    # -------------------------------------------------------------
    # Aggregate results
    # -------------------------------------------------------------

    for mode in modes:
        mode_name = NAMING_DICT[mode]

        for llm in list(LLM_MAP.keys())[2:]:
            if llm != 'huggingface':
                continue
            file_path = (
                f'./Data/{db}/Results/{mode}/'
                f'{llm}_{LLM_MAP[llm]["default"].split("/")[-1].split(":")[0]}.jsonl'
            )

            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    results = json.load(f)
            except FileNotFoundError:
                continue

            for item in results:
                q_type = item['type']

                answer = (item['answer'].lower().strip().replace('?',
                                                                 '').replace(
                                                                     '.', ''))
                output = (item['result'].lower().strip().replace('?',
                                                                 '').replace(
                                                                     '.', ''))

                if output == "unknown":
                    qd[mode_name][q_type]['Unknown'] += 1
                elif answer == output:
                    qd[mode_name][q_type]['True'] += 1
                else:
                    qd[mode_name][q_type]['False'] += 1

    # -------------------------------------------------------------
    # Build DataFrame
    # -------------------------------------------------------------

    qd_df = pd.DataFrame.from_dict(
        {
            (mode, q_type): qd[mode][q_type]
            for mode in qd
            for q_type in qd[mode]
        },
        orient="index")

    qd_df['Total'] = qd_df['True'] + qd_df['False'] + qd_df['Unknown']

    # -------------------------------------------------------------
    # Compute contribution to overall accuracy
    # -------------------------------------------------------------

    total_questions_per_mode = qd_df.groupby(level=0)['Total'].sum()

    qd_df['Contribution (%)'] = (
        qd_df['True'] /
        qd_df.index.get_level_values(0).map(total_questions_per_mode) *
        100).fillna(0).round(2)

    # -------------------------------------------------------------
    # Sanity check (sum = overall accuracy, NOT 100%)
    # -------------------------------------------------------------

    overall_accuracy = qd_df.groupby(
        level=0)['Contribution (%)'].sum().round(2)
    print(f"\n--- {db} overall accuracy per mode ---")
    print(overall_accuracy)

    # -------------------------------------------------------------
    # Plot
    # -------------------------------------------------------------

    plot_grouped_accuracy(qd_df, db)
