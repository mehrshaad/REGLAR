"""Chart 10 — Per-LLM breakdown.

How well does each method pair with each LLM? Shows F1 (or EM) per LLM as
grouped bars, with one panel per method family. Helps you tell if REGLAR's
win is uniform across LLMs or driven by one strong combo.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from load_metrics import FAMILY_ORDER, load_all, reglar_only
import style


OUT = os.path.join(os.path.dirname(__file__), "10_llm_breakdown")
os.makedirs(OUT, exist_ok=True)


def _collapse(df):
    bl = df[df["family"] != "REGLAR"].dropna(subset=["f1"]).copy()
    idx = bl.groupby(["family", "dataset", "llm"])["f1"].idxmax()
    bl = bl.loc[idx]
    rg = reglar_only(df)
    rg_top = rg[rg["approach"] == "recursive_labeled_rag+graph"].copy()
    rg_top["family"] = "REGLAR"
    keep = ["family", "dataset", "llm", "em", "f1"]
    return pd.concat([bl[keep], rg_top[keep]], ignore_index=True)


def main():
    df = load_all()
    rolled = _collapse(df)

    # Grand heatmap: family rows x llm cols (averaged across datasets), F1
    pivot = rolled.groupby(["family", "llm"], observed=True)["f1"].mean().reset_index()
    pivot = pivot.pivot(index="family", columns="llm", values="f1") * 100
    pivot = pivot.reindex([f for f in FAMILY_ORDER if f in pivot.index])

    fig, ax = plt.subplots(figsize=(0.9 * pivot.shape[1] + 4, 0.5 * pivot.shape[0] + 2))
    import seaborn as sns
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".1f",
        cmap="rocket_r",
        ax=ax,
        cbar_kws={"label": "F1 (%)"},
        linewidths=0.5,
        linecolor="white",
        annot_kws={"size": 10, "weight": "bold"},
    )
    ax.set_title("F1 by method × LLM (averaged across datasets)")
    ax.set_xlabel("")
    ax.set_ylabel("")
    for tick in ax.get_yticklabels():
        if tick.get_text() == "REGLAR":
            tick.set_color(style.REGLAR_COLOR)
            tick.set_fontweight("bold")
    plt.tight_layout()
    out = os.path.join(OUT, "f1_method_x_llm.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")

    # Grouped bars per LLM: family on x, F1 on y
    families = [f for f in FAMILY_ORDER if f in rolled["family"].unique()]
    llms = sorted(rolled["llm"].unique())

    fig, ax = plt.subplots(figsize=(13, 6.5))
    x = np.arange(len(families))
    n = len(llms)
    width = 0.8 / n
    palette = sns.color_palette("Set2", n_colors=n)
    for i, llm in enumerate(llms):
        sub = rolled[rolled["llm"] == llm]
        avg = sub.groupby("family", observed=True)["f1"].mean()
        avg = avg.reindex(families)
        offset = (i - n / 2 + 0.5) * width
        bars = ax.bar(x + offset, avg.values * 100, width,
                      label=llm, color=palette[i], edgecolor="white", linewidth=1.0)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=7, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(families, rotation=15)
    ax.set_ylabel("F1 (%)")
    ax.set_title("F1 per family, broken down by judge LLM")
    ax.legend(title="LLM", loc="upper left", fontsize=9)
    plt.tight_layout()
    out = os.path.join(OUT, "f1_by_family_per_llm.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()