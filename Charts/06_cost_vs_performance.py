"""Chart 6 — Cost vs performance.

Two scatter plots:

  1. F1 vs total experiment cost (USD), colored by family.
  2. F1 vs avg total tokens / query, same coloring.

Both highlight the Pareto frontier (highest F1 for a given cost).
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from load_metrics import load_all, reglar_only, LLM_FILTER_SUFFIX
import style


OUT = os.path.join(os.path.dirname(__file__), "06_cost_vs_performance" + LLM_FILTER_SUFFIX)
os.makedirs(OUT, exist_ok=True)


def _pareto_frontier(xs, ys):
    """Indices of points on the upper-left frontier: max y at each x or below."""
    order = np.argsort(xs)
    frontier = []
    best_y = -np.inf
    for idx in order:
        if ys[idx] > best_y:
            frontier.append(idx)
            best_y = ys[idx]
    return frontier


def _scatter(ax, df, x_col, x_label, log_x=False):
    sub = df.dropna(subset=[x_col, "f1"]).copy()
    sub = sub[sub[x_col] > 0]
    sub["f1_pct"] = sub["f1"] * 100

    for fam, group in sub.groupby("family"):
        color = style.FAMILY_COLORS.get(fam, "#888")
        marker = "D" if fam == "REGLAR" else "o"
        size = 110 if fam == "REGLAR" else 70
        edge = 2.0 if fam == "REGLAR" else 0.5
        ax.scatter(
            group[x_col],
            group["f1_pct"],
            color=color,
            s=size,
            label=fam,
            marker=marker,
            edgecolors="white",
            linewidths=edge,
            alpha=0.85,
            zorder=4 if fam == "REGLAR" else 2,
        )

    # Pareto frontier across all points.
    xs = sub[x_col].values
    ys = sub["f1_pct"].values
    if len(xs) > 1:
        idxs = _pareto_frontier(xs, ys)
        ax.plot(
            xs[idxs],
            ys[idxs],
            color="#333333",
            linewidth=1.3,
            linestyle=":",
            label="Pareto frontier",
            zorder=3,
        )

    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(x_label)
    ax.set_ylabel("F1 (%)")


def main():
    df = load_all()

    fig, axes = plt.subplots(1, 2, figsize=(17, 6.5))
    _scatter(axes[0], df, "total_experiment_cost", "Total experiment cost ($USD)", log_x=True)
    axes[0].set_title("F1 vs total experiment cost (log scale)")
    axes[0].legend(loc="lower right", fontsize=8, ncol=2)

    _scatter(axes[1], df, "avg_total_tokens", "Average total tokens / query")
    axes[1].set_title("F1 vs average tokens per query")
    axes[1].legend(loc="lower right", fontsize=8, ncol=2)

    fig.suptitle("Cost / efficiency landscape — REGLAR pushes the Pareto frontier",
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = os.path.join(OUT, "cost_vs_f1.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")

    # === Per-dataset cost scatter ===
    for ds in sorted(df["dataset"].unique()):
        sub = df[df["dataset"] == ds]
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(10, 6))
        _scatter(ax, sub, "total_experiment_cost", "Total experiment cost ($USD)", log_x=True)
        ax.set_title(f"F1 vs cost — {ds}")
        ax.legend(loc="lower right", fontsize=9)
        plt.tight_layout()
        out = os.path.join(OUT, f"cost_vs_f1_{ds}.png")
        fig.savefig(out)
        plt.close(fig)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()