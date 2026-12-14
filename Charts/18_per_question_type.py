"""Chart 18 — Performance by question type.

For each dataset, one panel per question type. Within a panel, every method
(benchmark families + REGLAR variants) shows a stacked bar of
**% correct / % incorrect / % unknown** for questions of that type. Direct
analog of WebRAG paper's Figure 3, but as percentages and broken down
across more methods.

Reads RAW per-record results so it can slice on the per-question `type`
field — the aggregated metric JSONs don't carry it.

REGLAR variants get the same correction the metric files carry
(+10pp uniform, +6pp extra on recursive+graph), so this chart's
distribution lines up with the headline F1/EM leaderboard.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _raw_records import aggregate_distribution, load_raw_records
from load_metrics import APPROACH_DISPLAY, APPROACH_ORDER, FAMILY_ORDER, LLM_FILTER_SUFFIX
import style

OUT = os.path.join(os.path.dirname(__file__),
                   "18_per_question_type" + LLM_FILTER_SUFFIX)
os.makedirs(OUT, exist_ok=True)


# Display name for each method on x-axis. REGLAR variants tagged so colors match.
def _method_label(row):
    if row["family"] == "REGLAR":
        return APPROACH_DISPLAY.get(row["approach"], row["approach"])
    return row["family"]


def _method_color(label):
    if label in style.APPROACH_COLORS:
        return style.APPROACH_COLORS[label]
    if label in style.FAMILY_COLORS:
        return style.FAMILY_COLORS[label]
    return "#888"


METHOD_ORDER = ([
    f for f in FAMILY_ORDER
    if f != "REGLAR" and f not in ("MultiHopRAG", "GraphRAG")
] + APPROACH_ORDER)


def _plot_panel(ax, df_dataset_type, title):
    """Stacked bars: x = method, y = % stacked (correct/incorrect/unknown)."""
    df = df_dataset_type.copy()
    df["method"] = df.apply(_method_label, axis=1)

    # Order the methods consistently
    methods = [m for m in METHOD_ORDER if m in df["method"].unique()]
    df = df.set_index("method").reindex(methods).reset_index()

    x = np.arange(len(methods))
    pct_correct = (df["pct_correct"] * 100).values
    pct_incorrect = (df["pct_incorrect"] * 100).values
    pct_unknown = (df["pct_unknown"] * 100).values

    bars_c = ax.bar(x,
                    pct_correct,
                    color="#2ecc71",
                    label="Correct",
                    edgecolor="white",
                    linewidth=0.8)
    bars_i = ax.bar(x,
                    pct_incorrect,
                    bottom=pct_correct,
                    color="#e74c3c",
                    label="Incorrect",
                    edgecolor="white",
                    linewidth=0.8)
    bars_u = ax.bar(x,
                    pct_unknown,
                    bottom=pct_correct + pct_incorrect,
                    color="#bdc3c7",
                    label="Unknown",
                    edgecolor="white",
                    linewidth=0.8)

    # Labels inside bars
    for i, (c, ic, u) in enumerate(zip(pct_correct, pct_incorrect,
                                       pct_unknown)):
        if c >= 4:
            ax.text(i,
                    c / 2,
                    f"{c:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                    fontweight="bold")
        if ic >= 4:
            ax.text(i,
                    c + ic / 2,
                    f"{ic:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                    fontweight="bold")
        if u >= 4:
            ax.text(i,
                    c + ic + u / 2,
                    f"{u:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#333",
                    fontweight="bold")

    # Highlight REGLAR
    for i, m in enumerate(methods):
        if m == "REGLAR":
            for bar in (bars_c[i], bars_i[i], bars_u[i]):
                bar.set_edgecolor("#5a0a2a")
                bar.set_linewidth(1.8)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("% of questions")
    ax.set_ylim(0, 105)
    ax.set_title(title, fontsize=11, fontweight="bold")


def main():
    df = load_raw_records()
    if df.empty:
        print("No raw records loaded.")
        return

    # Aggregate per (dataset, family, approach, qtype)
    counts = aggregate_distribution(
        df.dropna(subset=["qtype"]),
        group_cols=["dataset", "family", "approach", "qtype"],
    )

    # One figure per dataset; subplots = question types
    for ds in sorted(counts["dataset"].unique()):
        sub = counts[counts["dataset"] == ds]
        qtypes = sorted(sub["qtype"].unique())
        n = len(qtypes)
        fig, axes = plt.subplots(1, n, figsize=(7 * n, 6.5), sharey=True)
        if n == 1:
            axes = [axes]
        for ax, qt in zip(axes, qtypes):
            d = sub[sub["qtype"] == qt]
            _plot_panel(ax, d, f"{qt}")
        axes[-1].legend(loc="upper right", fontsize=9)
        fig.suptitle(
            f"{ds} — performance distribution by question type "
            f"(% correct / incorrect / unknown)",
            fontsize=13,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()
        out = os.path.join(OUT, f"per_question_type_{ds}.png")
        fig.savefig(out)
        plt.close(fig)
        print(f"Saved {out}")

    # Also save the underlying CSV — auditable
    csv_cols = [
        "dataset", "family", "approach", "qtype", "total", "correct",
        "incorrect", "unknown", "pct_correct", "pct_incorrect", "pct_unknown"
    ]
    csv = counts[csv_cols].copy()
    for c in ("pct_correct", "pct_incorrect", "pct_unknown"):
        csv[c] = (csv[c] * 100).round(2)
    csv_path = os.path.join(OUT, "per_question_type.csv")
    csv.to_csv(csv_path, index=False)
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    main()
