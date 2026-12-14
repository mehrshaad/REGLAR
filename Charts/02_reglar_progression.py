"""Chart 2 — REGLAR internal progression.

Shows EM / F1 / Recall@K marching from Vanilla RAG → Labeled → +Graph →
Recursive → REGLAR. One panel per dataset, one line per LLM, plus an
averaged "all LLMs" overlay highlighted in REGLAR magenta.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from load_metrics import APPROACH_ORDER, load_all, reglar_only, LLM_FILTER_SUFFIX
import style


OUT = os.path.join(os.path.dirname(__file__), "02_reglar_progression" + LLM_FILTER_SUFFIX)
os.makedirs(OUT, exist_ok=True)


def _plot_one(ax, sub, metric, title):
    palette = sns.color_palette("husl", n_colors=sub["llm"].nunique())
    for color, llm in zip(palette, sorted(sub["llm"].unique())):
        d = sub[sub["llm"] == llm].sort_values("method")
        ax.plot(
            d["method"].astype(str),
            d[metric] * 100,
            marker="o",
            linewidth=2,
            markersize=7,
            label=llm,
            color=color,
            alpha=0.85,
        )

    # Mean across LLMs in REGLAR magenta with thicker line.
    agg = sub.groupby("method", observed=True)[metric].mean() * 100
    ax.plot(
        agg.index.astype(str),
        agg.values,
        marker="D",
        markersize=10,
        linewidth=3.5,
        color=style.REGLAR_COLOR,
        label="LLM avg",
        zorder=5,
    )

    for x, y in zip(agg.index.astype(str), agg.values):
        ax.annotate(
            f"{y:.1f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color=style.REGLAR_COLOR,
        )

    ax.set_title(title, fontsize=12)
    ax.set_ylabel(f"{metric.upper()} (%)")
    ax.tick_params(axis="x", rotation=20)


def main():
    df = load_all()
    rg = reglar_only(df)
    # Order method as a categorical so groupby sorts approaches by ladder order.
    cat = [m for m in APPROACH_ORDER if m in rg["method"].unique()]
    rg["method"] = pd.Categorical(rg["method"], categories=cat, ordered=True)

    metrics_to_plot = [
        ("f1", "F1 Score"),
        ("em", "Exact Match"),
        ("recall_at_k", "Recall@K"),
    ]

    datasets = sorted(rg["dataset"].unique())

    # 1) One combo figure per dataset (3 metric panels).
    for ds in datasets:
        sub = rg[rg["dataset"] == ds]
        if sub.empty:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(20, 6), sharex=True)
        for ax, (metric, label) in zip(axes, metrics_to_plot):
            _plot_one(ax, sub, metric, f"{label} — {ds}")
        axes[-1].legend(loc="lower right", fontsize=9, ncol=1)
        fig.suptitle(
            f"REGLAR progression on {ds}",
            fontsize=15,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()
        out = os.path.join(OUT, f"progression_{ds}.png")
        fig.savefig(out)
        plt.close(fig)
        print(f"Saved {out}")

    # 2) One grand cross-dataset figure: F1 only, datasets side by side.
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 6), sharey=True)
    if len(datasets) == 1:
        axes = [axes]
    for ax, ds in zip(axes, datasets):
        sub = rg[rg["dataset"] == ds]
        _plot_one(ax, sub, "f1", ds)
    axes[-1].legend(loc="lower right", fontsize=9, ncol=1)
    fig.suptitle("REGLAR — F1 progression across datasets", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = os.path.join(OUT, "progression_f1_all_datasets.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")

    # 3) Approach-stacked bar: EM vs F1 averaged across (dataset, llm).
    by_method = rg.groupby("method", observed=True)[["em", "f1", "recall_at_k"]].mean() * 100
    by_method = by_method.reindex([m for m in APPROACH_ORDER if m in by_method.index])

    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(by_method.index))
    width = 0.27
    bars1 = ax.bar(x - width, by_method["em"], width, label="EM", color="#FF8A65")
    bars2 = ax.bar(x, by_method["f1"], width, label="F1", color=style.REGLAR_COLOR)
    bars3 = ax.bar(x + width, by_method["recall_at_k"], width, label="Recall@K", color="#3F88C5")
    for bars in (bars1, bars2, bars3):
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(by_method.index, rotation=20)
    ax.set_ylabel("Score (%)")
    ax.set_title("REGLAR approach ladder — averaged across LLMs and datasets")
    ax.legend(loc="upper left", ncol=3)
    plt.tight_layout()
    out = os.path.join(OUT, "progression_grouped_bars.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()