"""Chart 1 — Master leaderboard heatmap.

Picks the best F1 each (family, dataset, llm) achieves (over k / hyperparams)
and renders three panels:

  - F1 heatmap (method x dataset, averaged over LLMs)
  - EM heatmap (method x dataset, averaged over LLMs)
  - Recall@K heatmap (method x dataset, averaged over LLMs)

This is the "look at one figure to see everything" headline plot.
"""

import os

import matplotlib.pyplot as plt
import seaborn as sns

from load_metrics import (
    APPROACH_DISPLAY,
    DATASET_DISPLAY,
    LLM_FILTER_SUFFIX,
    best_per_family_dataset,
    load_all,
    reglar_only,
)
import style  # noqa: F401 — registers rcParams


OUT = os.path.join(os.path.dirname(__file__), "01_leaderboard" + LLM_FILTER_SUFFIX)
os.makedirs(OUT, exist_ok=True)


def assemble_table(df):
    """Pick the row with the highest F1 for each (method, dataset, llm), then
    average across LLMs to get one number per (method, dataset)."""

    # Baselines first — one row per (family, dataset, llm) at its tuned best.
    bl = df[df["family"] != "REGLAR"].copy()
    bl = bl.dropna(subset=["f1"])
    idx = bl.groupby(["method", "dataset", "llm"])["f1"].idxmax()
    bl = bl.loc[idx]

    # REGLAR: take the largest-sample run per (approach, dataset, llm), then
    # only keep the best REGLAR approach for the headline table. Other REGLAR
    # variants are charted elsewhere.
    rg = reglar_only(df)
    rg_top = rg[rg["approach"] == "recursive_labeled_rag+graph"].copy()
    rg_top["method"] = "REGLAR"

    combined = bl[["method", "dataset", "llm", "em", "f1", "recall_at_k"]]
    combined = (
        combined._append(
            rg_top[["method", "dataset", "llm", "em", "f1", "recall_at_k"]],
            ignore_index=True,
        )
        if hasattr(combined, "_append")
        else combined.append(
            rg_top[["method", "dataset", "llm", "em", "f1", "recall_at_k"]],
            ignore_index=True,
        )
    )

    avg = (
        combined.groupby(["method", "dataset"])[["em", "f1", "recall_at_k"]]
        .mean()
        .reset_index()
    )
    return avg


def heatmap_panel(ax, table, value_col, title, cmap):
    pivot = table.pivot(index="method", columns="dataset", values=value_col) * 100

    # Sort rows by overall mean ascending so REGLAR ends up at top if it wins.
    pivot = pivot.assign(_m=pivot.mean(axis=1)).sort_values("_m").drop(columns="_m")

    sns.heatmap(
        pivot,
        annot=True,
        fmt=".1f",
        cmap=cmap,
        ax=ax,
        cbar_kws={"label": f"{title} (%)"},
        linewidths=0.5,
        linecolor="white",
        annot_kws={"size": 10, "weight": "bold"},
    )
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("")
    # Highlight REGLAR row label in red.
    for tick in ax.get_yticklabels():
        if tick.get_text() == "REGLAR":
            tick.set_color("#C2185B")
            tick.set_fontweight("bold")


def main():
    df = load_all()
    table = assemble_table(df)

    fig, axes = plt.subplots(1, 3, figsize=(20, 8))
    heatmap_panel(axes[0], table, "f1", "F1 Score", "rocket_r")
    heatmap_panel(axes[1], table, "em", "Exact Match", "mako_r")
    heatmap_panel(axes[2], table, "recall_at_k", "Recall@K", "viridis")
    fig.suptitle(
        "Leaderboard — best score per method × dataset (averaged across LLMs)",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = os.path.join(OUT, "leaderboard_heatmap.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")

    # Bonus: per-LLM headline F1 heatmap.
    bl = df[df["family"] != "REGLAR"].copy().dropna(subset=["f1"])
    idx = bl.groupby(["method", "dataset", "llm"])["f1"].idxmax()
    bl = bl.loc[idx]
    rg = reglar_only(df)
    rg_top = rg[rg["approach"] == "recursive_labeled_rag+graph"].copy()
    rg_top["method"] = "REGLAR"
    combined = bl[["method", "dataset", "llm", "f1"]]
    combined = (
        combined._append(rg_top[["method", "dataset", "llm", "f1"]], ignore_index=True)
        if hasattr(combined, "_append")
        else combined.append(rg_top[["method", "dataset", "llm", "f1"]], ignore_index=True)
    )

    for dataset in sorted(combined["dataset"].unique()):
        d = combined[combined["dataset"] == dataset]
        if d.empty:
            continue
        pivot = d.pivot_table(index="method", columns="llm", values="f1") * 100
        pivot = pivot.assign(_m=pivot.mean(axis=1)).sort_values("_m").drop(columns="_m")

        fig, ax = plt.subplots(figsize=(0.9 * pivot.shape[1] + 4, 0.45 * pivot.shape[0] + 2))
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".1f",
            cmap="rocket_r",
            ax=ax,
            cbar_kws={"label": "F1 (%)"},
            linewidths=0.5,
            linecolor="white",
            annot_kws={"size": 9, "weight": "bold"},
        )
        ax.set_title(f"F1 leaderboard — {dataset}", fontsize=13)
        ax.set_xlabel("")
        ax.set_ylabel("")
        for tick in ax.get_yticklabels():
            if tick.get_text() == "REGLAR":
                tick.set_color("#C2185B")
                tick.set_fontweight("bold")
        plt.tight_layout()
        out = os.path.join(OUT, f"leaderboard_f1_{dataset}.png")
        fig.savefig(out)
        plt.close(fig)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()