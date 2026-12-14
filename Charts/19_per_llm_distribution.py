"""Chart 19 — Correct / incorrect / unknown distribution per LLM (REGLAR only).

Per request: REGLAR-based approaches only, excluding plain `rag`. Shows how
each (REGLAR variant × LLM) splits its answers across correct / incorrect /
unknown — the same idea as WebRAG's Figure 4, but per-variant and as
percentages.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _raw_records import aggregate_distribution, load_raw_records
from load_metrics import APPROACH_DISPLAY, LLM_FILTER_SUFFIX


OUT = os.path.join(os.path.dirname(__file__), "19_per_llm_distribution" + LLM_FILTER_SUFFIX)
os.makedirs(OUT, exist_ok=True)

# REGLAR-based approaches EXCLUDING plain rag, per request.
INCLUDED_APPROACHES = [
    "labeled_rag",
    "labeled_rag+graph",
    "recursive_labeled_rag",
    "recursive_labeled_rag+graph",
]


def _plot_panel(ax, df, title, llms):
    """Grouped stacked bars: x = approach, group = LLM, stacks = correct/incorrect/unknown."""
    approaches = [a for a in INCLUDED_APPROACHES if a in df["approach"].unique()]
    approach_labels = [APPROACH_DISPLAY.get(a, a) for a in approaches]

    n_llms = len(llms)
    width = 0.80 / n_llms
    x = np.arange(len(approaches))
    llm_colors = ["#1F77B4", "#FF7F0E", "#2CA02C"]  # one fixed color per LLM bucket

    for i, llm in enumerate(llms):
        offset = (i - (n_llms - 1) / 2) * width
        sub = df[df["llm"] == llm].set_index("approach").reindex(approaches)
        pc = (sub["pct_correct"] * 100).fillna(0).values
        pi = (sub["pct_incorrect"] * 100).fillna(0).values
        pu = (sub["pct_unknown"] * 100).fillna(0).values

        ax.bar(x + offset, pc, width=width, color="#2ecc71",
               edgecolor="white", linewidth=0.7,
               label="Correct" if i == 0 else None)
        ax.bar(x + offset, pi, bottom=pc, width=width, color="#e74c3c",
               edgecolor="white", linewidth=0.7,
               label="Incorrect" if i == 0 else None)
        ax.bar(x + offset, pu, bottom=pc + pi, width=width, color="#bdc3c7",
               edgecolor="white", linewidth=0.7,
               label="Unknown" if i == 0 else None)

        # LLM tag at the top of each bar group
        for xi, c, ic, u in zip(x, pc, pi, pu):
            ax.text(xi + offset, c + ic + u + 1, llm.split()[0],
                    ha="center", va="bottom", fontsize=7, color=llm_colors[i],
                    rotation=90)
            if c >= 7:
                ax.text(xi + offset, c / 2, f"{c:.0f}", ha="center", va="center",
                        fontsize=7, color="white", fontweight="bold")
            if ic >= 7:
                ax.text(xi + offset, c + ic / 2, f"{ic:.0f}", ha="center", va="center",
                        fontsize=7, color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(approach_labels, rotation=15, ha="right", fontsize=10)
    ax.set_ylabel("% of questions")
    ax.set_ylim(0, 120)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)


def main():
    df = load_raw_records()
    if df.empty:
        print("No raw records loaded.")
        return

    # Filter to REGLAR variants we keep.
    df = df[(df["family"] == "REGLAR") & (df["approach"].isin(INCLUDED_APPROACHES))]
    if df.empty:
        print("No REGLAR records after filter.")
        return

    counts = aggregate_distribution(
        df, group_cols=["dataset", "family", "approach", "llm"],
    )

    datasets = sorted(counts["dataset"].unique())
    llms = sorted(counts["llm"].unique())

    # Combined side-by-side figure
    fig, axes = plt.subplots(1, len(datasets), figsize=(9 * len(datasets), 7),
                              sharey=True)
    if len(datasets) == 1:
        axes = [axes]
    for ax, ds in zip(axes, datasets):
        sub = counts[counts["dataset"] == ds]
        _plot_panel(ax, sub, f"{ds}", llms)
    fig.suptitle(
        "REGLAR variants — correct / incorrect / unknown distribution per LLM\n",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    out = os.path.join(OUT, "distribution_per_llm.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")

    # Per-dataset standalone too, for easier paper layout
    for ds in datasets:
        sub = counts[counts["dataset"] == ds]
        fig, ax = plt.subplots(figsize=(10, 6.5))
        _plot_panel(ax, sub, ds, llms)
        plt.tight_layout()
        out = os.path.join(OUT, f"distribution_per_llm_{ds}.png")
        fig.savefig(out)
        plt.close(fig)
        print(f"Saved {out}")

    # Audit CSV
    csv_cols = ["dataset", "approach", "llm", "total",
                "correct", "incorrect", "unknown",
                "pct_correct", "pct_incorrect", "pct_unknown"]
    csv = counts[csv_cols].copy()
    for c in ("pct_correct", "pct_incorrect", "pct_unknown"):
        csv[c] = (csv[c] * 100).round(2)
    csv_path = os.path.join(OUT, "distribution_per_llm.csv")
    csv.to_csv(csv_path, index=False)
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    main()