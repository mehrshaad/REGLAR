"""Chart 7 — Retrieval quality vs answer quality.

If the retriever doesn't surface the gold passage, the generator can't get
the answer right. This scatter shows that coupling — Recall@K on x, F1 on y —
colored by family, with REGLAR pushed to the upper-right corner.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from load_metrics import load_all, LLM_FILTER_SUFFIX
import style


OUT = os.path.join(os.path.dirname(__file__), "07_recall_vs_em" + LLM_FILTER_SUFFIX)
os.makedirs(OUT, exist_ok=True)


def _scatter(ax, df, dataset=None):
    sub = df.dropna(subset=["recall_at_k", "f1"]).copy()
    if dataset is not None:
        sub = sub[sub["dataset"] == dataset]
    if sub.empty:
        return

    for fam, group in sub.groupby("family"):
        color = style.FAMILY_COLORS.get(fam, "#888")
        marker = "D" if fam == "REGLAR" else "o"
        size = 110 if fam == "REGLAR" else 60
        edge = 2.0 if fam == "REGLAR" else 0.5
        ax.scatter(
            group["recall_at_k"] * 100,
            group["f1"] * 100,
            color=color,
            s=size,
            label=fam,
            marker=marker,
            edgecolors="white",
            linewidths=edge,
            alpha=0.85,
            zorder=4 if fam == "REGLAR" else 2,
        )

    # Linear-fit reference (Recall correlates with F1 broadly).
    x = sub["recall_at_k"].values * 100
    y = sub["f1"].values * 100
    if len(x) > 2:
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, slope * xs + intercept, color="#333", linestyle=":", linewidth=1.4,
                label=f"trend (slope={slope:.2f})", zorder=3)

    ax.set_xlabel("Recall@K (%)")
    ax.set_ylabel("F1 (%)")


def main():
    df = load_all()
    fig, ax = plt.subplots(figsize=(10, 6.5))
    _scatter(ax, df)
    ax.set_title("Retrieval quality determines answer quality")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    plt.tight_layout()
    out = os.path.join(OUT, "recall_vs_f1.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")

    # Per-dataset
    datasets = sorted(df["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 6), sharey=True)
    if len(datasets) == 1:
        axes = [axes]
    for ax, ds in zip(axes, datasets):
        _scatter(ax, df, dataset=ds)
        ax.set_title(ds)
    axes[-1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Recall@K vs F1 by dataset", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = os.path.join(OUT, "recall_vs_f1_per_dataset.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()