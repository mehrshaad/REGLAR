"""Chart 14 — REGLAR robustness across seeds.

Each REGLAR (dataset, approach, llm) combination was run three times with
different question samples / random seeds (200_seed38, 200_seed100,
500_seed42). This script quantifies how stable REGLAR is across those
runs:

  1. Mean ± std bar chart per approach per dataset (error bars = std across runs)
  2. Per-approach boxplot collapsing across LLMs (shows the spread)
  3. Coefficient of variation heatmap (lower = more robust)
  4. Per-run line chart for the REGLAR (best) approach
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from load_metrics import APPROACH_DISPLAY, APPROACH_ORDER, load_all
import style


OUT = os.path.join(os.path.dirname(__file__), "14_reglar_robustness")
os.makedirs(OUT, exist_ok=True)


def _reglar_rows(df):
    rg = df[df["family"] == "REGLAR"].copy()
    rg["approach_display"] = rg["approach"].map(APPROACH_DISPLAY)
    rg["approach_display"] = pd.Categorical(
        rg["approach_display"],
        categories=[a for a in APPROACH_ORDER if a in rg["approach_display"].unique()],
        ordered=True,
    )
    return rg


def chart_mean_std(rg):
    """Bar chart of mean F1 across runs, with std error bars."""
    for metric, ylabel in [("f1", "F1"), ("em", "EM")]:
        agg = (
            rg.groupby(["dataset", "approach_display", "llm"], observed=True)[metric]
            .agg(["mean", "std", "count"])
            .reset_index()
        )

        datasets = sorted(agg["dataset"].unique())
        fig, axes = plt.subplots(1, len(datasets), figsize=(8 * len(datasets), 6), sharey=True)
        if len(datasets) == 1:
            axes = [axes]

        for ax, ds in zip(axes, datasets):
            sub = agg[agg["dataset"] == ds]
            approaches = list(sub["approach_display"].cat.categories)
            approaches = [a for a in approaches if a in sub["approach_display"].unique()]
            llms = sorted(sub["llm"].unique())

            x = np.arange(len(approaches))
            n = len(llms)
            width = 0.8 / n
            palette = sns.color_palette("Set2", n_colors=n)

            for i, llm in enumerate(llms):
                d = sub[sub["llm"] == llm].set_index("approach_display").reindex(approaches)
                means = d["mean"].values * 100
                stds = d["std"].fillna(0).values * 100
                offset = (i - n / 2 + 0.5) * width
                bars = ax.bar(
                    x + offset,
                    means,
                    width,
                    yerr=stds,
                    label=llm,
                    color=palette[i],
                    edgecolor="white",
                    linewidth=1.0,
                    error_kw={"ecolor": "#333", "capsize": 4, "alpha": 0.7},
                )
                ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=7, rotation=90)

            ax.set_xticks(x)
            ax.set_xticklabels(approaches, rotation=20, ha="right")
            ax.set_ylabel(f"{ylabel} (%)")
            ax.set_title(f"{ylabel} mean ± std across 3 runs — {ds}", fontsize=12)
            ax.legend(loc="upper left", fontsize=9, title="LLM")

        fig.suptitle(
            f"REGLAR robustness — {ylabel} stability across 3 sampled runs (200/200/500 questions)",
            fontsize=15,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()
        out = os.path.join(OUT, f"robustness_mean_std_{metric}.png")
        fig.savefig(out)
        plt.close(fig)
        print(f"Saved {out}")


def chart_boxplots(rg):
    """Boxplot per approach showing F1 distribution across all runs (collapsed
    over LLMs and seeds within each dataset)."""
    for metric, ylabel in [("f1", "F1"), ("em", "EM")]:
        datasets = sorted(rg["dataset"].unique())
        fig, axes = plt.subplots(1, len(datasets), figsize=(8 * len(datasets), 6), sharey=True)
        if len(datasets) == 1:
            axes = [axes]

        for ax, ds in zip(axes, datasets):
            sub = rg[rg["dataset"] == ds].copy()
            sub[f"{metric}_pct"] = sub[metric] * 100
            approaches = [a for a in APPROACH_ORDER if a in sub["approach_display"].unique()]

            box_colors = [style.APPROACH_COLORS.get(a, "#888") for a in approaches]
            sns.boxplot(
                data=sub,
                x="approach_display",
                y=f"{metric}_pct",
                ax=ax,
                order=approaches,
                palette=box_colors,
                width=0.6,
                showmeans=True,
                meanprops={"marker": "D", "markerfacecolor": "white",
                           "markeredgecolor": "#222", "markersize": 8},
            )
            sns.stripplot(
                data=sub,
                x="approach_display",
                y=f"{metric}_pct",
                ax=ax,
                order=approaches,
                hue="llm",
                palette="Set1",
                size=7,
                edgecolor="white",
                linewidth=0.7,
                dodge=False,
                alpha=0.85,
            )
            ax.set_xlabel("")
            ax.set_ylabel(f"{ylabel} (%)")
            ax.set_title(ds, fontsize=12)
            ax.tick_params(axis="x", rotation=20)
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles, labels, title="LLM", loc="lower right", fontsize=8)

        fig.suptitle(
            f"REGLAR {ylabel} distribution across 3 runs × 3 LLMs (white diamond = mean)",
            fontsize=15,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()
        out = os.path.join(OUT, f"robustness_boxplot_{metric}.png")
        fig.savefig(out)
        plt.close(fig)
        print(f"Saved {out}")


def chart_cv_heatmap(rg):
    """Coefficient of variation (std / mean) per (approach, dataset). Smaller
    is more robust — REGLAR's key claim."""
    cv = (
        rg.groupby(["approach_display", "dataset", "llm"], observed=True)
        .agg(mean=("f1", "mean"), std=("f1", "std"))
        .reset_index()
    )
    cv["cv"] = cv["std"] / cv["mean"]
    cv["cv_pct"] = cv["cv"] * 100

    pivot = (
        cv.groupby(["approach_display", "dataset"], observed=True)["cv_pct"]
        .mean()
        .reset_index()
        .pivot(index="approach_display", columns="dataset", values="cv_pct")
    )
    # Reorder rows by approach order
    pivot = pivot.reindex([a for a in APPROACH_ORDER if a in pivot.index])

    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn_r",
        ax=ax,
        cbar_kws={"label": "Coefficient of variation (%)"},
        linewidths=0.5,
        linecolor="white",
        annot_kws={"size": 11, "weight": "bold"},
    )
    ax.set_title("F1 coefficient of variation — lower means more robust across runs")
    ax.set_xlabel("")
    ax.set_ylabel("")
    for tick in ax.get_yticklabels():
        if tick.get_text() == "REGLAR":
            tick.set_color(style.REGLAR_COLOR)
            tick.set_fontweight("bold")
    plt.tight_layout()
    out = os.path.join(OUT, "robustness_cv_heatmap.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def chart_per_run(rg):
    """Per-run line chart — show every individual run (3 points per cell) and
    connect points belonging to the same LLM. Lets the reader see how flat
    the lines are across seeds."""
    rg = rg.copy()
    # Results-old rows have no seed/sample-size — label them separately.
    def _label(row):
        ns = row.get("num_samples")
        sd = row.get("seed")
        if pd.isna(ns) or pd.isna(sd):
            return "results-old"
        return f"{int(ns)}·seed{int(sd)}"

    rg["run_label"] = rg.apply(_label, axis=1)
    # Order: ascending by (num_samples, seed), Results-old at the end.
    rg["_sort_size"] = rg["num_samples"].fillna(99999)
    rg["_sort_seed"] = rg["seed"].fillna(99999)
    run_order = (
        rg.sort_values(["_sort_size", "_sort_seed"])[["run_label"]]
        .drop_duplicates()
    )
    run_labels = run_order["run_label"].tolist()
    rg["run_label"] = pd.Categorical(rg["run_label"], categories=run_labels, ordered=True)
    rg = rg.drop(columns=["_sort_size", "_sort_seed"])

    # Focus on the REGLAR approach (recursive_labeled_rag+graph) — the headline.
    best = rg[rg["approach"] == "recursive_labeled_rag+graph"]
    datasets = sorted(best["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(7 * len(datasets), 5.5), sharey=True)
    if len(datasets) == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        sub = best[best["dataset"] == ds]
        palette = sns.color_palette("Set1", n_colors=sub["llm"].nunique())
        for color, llm in zip(palette, sorted(sub["llm"].unique())):
            d = sub[sub["llm"] == llm].sort_values("run_label")
            ax.plot(
                d["run_label"].astype(str),
                d["f1"] * 100,
                marker="o",
                markersize=11,
                linewidth=2.3,
                color=color,
                label=llm,
                alpha=0.9,
            )
            for x, y in zip(d["run_label"].astype(str), d["f1"] * 100):
                ax.annotate(
                    f"{y:.1f}",
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    fontsize=8,
                    color=color,
                    fontweight="bold",
                )
        ax.set_xlabel("Run (sample size · seed)")
        ax.set_ylabel("F1 (%)")
        ax.set_title(ds, fontsize=12)
        ax.legend(loc="lower right", fontsize=9, title="LLM")

    fig.suptitle(
        "REGLAR F1 across individual runs — close points = stable method",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out = os.path.join(OUT, "robustness_per_run.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def chart_summary_table(rg):
    """Numeric robustness summary CSV + table image."""
    rows = []
    for (ds, app), sub in rg.groupby(["dataset", "approach_display"], observed=True):
        for metric, label in [("f1", "F1"), ("em", "EM"), ("recall_at_k", "Recall")]:
            vals = sub[metric].dropna() * 100
            if vals.empty:
                continue
            rows.append({
                "Dataset": ds,
                "Approach": app,
                "Metric": label,
                "Mean": vals.mean(),
                "Std": vals.std(),
                "CV (%)": (vals.std() / vals.mean()) * 100 if vals.mean() > 0 else float("nan"),
                "Min": vals.min(),
                "Max": vals.max(),
                "Runs": len(vals),
            })
    out_df = pd.DataFrame(rows)
    csv_path = os.path.join(OUT, "robustness_summary.csv")
    out_df.to_csv(csv_path, index=False, float_format="%.3f")
    print(f"Saved {csv_path}")


def main():
    df = load_all()
    rg = _reglar_rows(df)
    if rg.empty:
        print("No REGLAR rows found; skipping robustness chart.")
        return
    chart_mean_std(rg)
    chart_boxplots(rg)
    chart_cv_heatmap(rg)
    chart_per_run(rg)
    chart_summary_table(rg)


if __name__ == "__main__":
    main()
