"""Chart 11 — Average ranks.

For each (dataset, llm), rank methods by F1 (best=1). Then plot the mean
rank per method across all (dataset, llm) combinations. Lower bar = wins
more often across conditions.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from load_metrics import FAMILY_ORDER, load_all, reglar_only, LLM_FILTER_SUFFIX
import style


OUT = os.path.join(os.path.dirname(__file__), "11_ranking" + LLM_FILTER_SUFFIX)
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

    rolled["rank"] = rolled.groupby(["dataset", "llm"])["f1"].rank(ascending=False, method="min")
    rank_summary = rolled.groupby("family", observed=True)["rank"].agg(["mean", "std", "count"]).reset_index()
    rank_summary = rank_summary.sort_values("mean")

    fig, ax = plt.subplots(figsize=(11, 6))
    colors = [style.FAMILY_COLORS.get(f, "#888") for f in rank_summary["family"]]
    bars = ax.barh(
        rank_summary["family"],
        rank_summary["mean"],
        xerr=rank_summary["std"].fillna(0),
        color=colors,
        edgecolor="white",
        linewidth=1.2,
        error_kw={"ecolor": "#444", "capsize": 4, "alpha": 0.6},
    )
    for bar, mean, count in zip(bars, rank_summary["mean"], rank_summary["count"]):
        ax.text(mean + 0.05, bar.get_y() + bar.get_height() / 2,
                f"{mean:.2f}   (n={count})", va="center", fontsize=9, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Average rank across (dataset × LLM) conditions  —  lower is better")
    ax.set_title("Average F1 rank per family (1 = best)")
    plt.tight_layout()
    out = os.path.join(OUT, "average_rank.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")

    # Win-rate matrix: how often family A beats family B (F1 within same dataset+llm)
    fams = [f for f in FAMILY_ORDER if f in rolled["family"].unique()]
    win = pd.DataFrame(0.0, index=fams, columns=fams)
    pair_counts = pd.DataFrame(0, index=fams, columns=fams)
    for (ds, llm), sub in rolled.groupby(["dataset", "llm"]):
        avail = sub.set_index("family")["f1"]
        for a in fams:
            if a not in avail.index:
                continue
            for b in fams:
                if b not in avail.index or a == b:
                    continue
                pair_counts.loc[a, b] += 1
                if avail[a] > avail[b]:
                    win.loc[a, b] += 1
    win_rate = win / pair_counts.replace(0, np.nan)

    import seaborn as sns
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        win_rate * 100,
        annot=True,
        fmt=".0f",
        cmap="RdYlGn",
        center=50,
        ax=ax,
        cbar_kws={"label": "Win rate (%)"},
        linewidths=0.5,
        linecolor="white",
        annot_kws={"size": 10, "weight": "bold"},
    )
    ax.set_title("Pairwise win rate — row beats column (% of shared dataset×LLM conditions)")
    ax.set_xlabel("")
    ax.set_ylabel("")
    for tick in list(ax.get_yticklabels()) + list(ax.get_xticklabels()):
        if tick.get_text() == "REGLAR":
            tick.set_color(style.REGLAR_COLOR)
            tick.set_fontweight("bold")
    plt.tight_layout()
    out = os.path.join(OUT, "win_rate_matrix.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()