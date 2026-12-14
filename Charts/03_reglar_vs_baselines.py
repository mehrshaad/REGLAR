"""Chart 3 — REGLAR vs each baseline family.

Renders grouped bar charts of F1 (and EM) where each baseline family's best
tuned variant stands next to REGLAR (best of the REGLAR approach family).
One figure per dataset, plus a cross-dataset summary.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from load_metrics import FAMILY_ORDER, load_all, reglar_only, LLM_FILTER_SUFFIX
import style


OUT = os.path.join(os.path.dirname(__file__), "03_reglar_vs_baselines" + LLM_FILTER_SUFFIX)
os.makedirs(OUT, exist_ok=True)


def _collapse_to_family(df):
    """For non-REGLAR rows, keep the best F1 per (family, dataset, llm).
    REGLAR rows: keep only the best approach (recursive_labeled_rag+graph),
    largest sample size. Returns one row per (family, dataset, llm)."""
    bl = df[df["family"] != "REGLAR"].dropna(subset=["f1"]).copy()
    idx = bl.groupby(["family", "dataset", "llm"])["f1"].idxmax()
    bl = bl.loc[idx]

    rg = reglar_only(df)
    rg_top = rg[rg["approach"] == "recursive_labeled_rag+graph"].copy()
    rg_top["family"] = "REGLAR"

    keep = ["family", "dataset", "llm", "em", "f1", "recall_at_k", "abstention_rate"]
    out = pd.concat([bl[keep], rg_top[keep]], ignore_index=True)
    return out


def _bar_panel(ax, mean_df, metric, title):
    families = [f for f in FAMILY_ORDER if f in mean_df["family"].unique()]
    mean_df = mean_df.set_index("family").reindex(families).reset_index()

    colors = [style.FAMILY_COLORS.get(f, "#888") for f in mean_df["family"]]
    bars = ax.bar(mean_df["family"], mean_df[metric] * 100, color=colors, edgecolor="white", linewidth=1.2)
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=12)
    ax.set_ylabel(f"{metric.upper()} (%)")
    ax.tick_params(axis="x", rotation=15)

    # Highlight REGLAR bar with a darker outline.
    for bar, fam in zip(bars, mean_df["family"]):
        if fam == "REGLAR":
            bar.set_edgecolor("#5a0a2a")
            bar.set_linewidth(2.5)


def main():
    df = load_all()
    rolled = _collapse_to_family(df)

    metrics_to_plot = [("f1", "F1"), ("em", "EM"), ("recall_at_k", "Recall@K")]

    # === Per-dataset grouped bars ===
    for ds in sorted(rolled["dataset"].unique()):
        sub = rolled[rolled["dataset"] == ds]
        avg = sub.groupby("family", observed=True)[["em", "f1", "recall_at_k"]].mean().reset_index()
        if avg.empty:
            continue

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        for ax, (metric, label) in zip(axes, metrics_to_plot):
            _bar_panel(ax, avg, metric, f"{label} — {ds}")
        fig.suptitle(
            f"REGLAR vs baselines on {ds} (best of each family, averaged over LLMs)",
            fontsize=15,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()
        out = os.path.join(OUT, f"vs_baselines_{ds}.png")
        fig.savefig(out)
        plt.close(fig)
        print(f"Saved {out}")

    # === Cross-dataset grouped: family x dataset for F1 ===
    pivot = (
        rolled.groupby(["family", "dataset"], observed=True)["f1"]
        .mean()
        .reset_index()
        .pivot(index="family", columns="dataset", values="f1")
        * 100
    )
    pivot = pivot.reindex([f for f in FAMILY_ORDER if f in pivot.index])

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(pivot.index))
    n_ds = pivot.shape[1]
    width = 0.8 / n_ds
    for i, ds in enumerate(pivot.columns):
        offset = (i - n_ds / 2 + 0.5) * width
        color = style.DATASET_COLORS.get(ds, sns.color_palette("Set2")[i])
        bars = ax.bar(
            x + offset,
            pivot[ds].values,
            width,
            label=ds,
            color=color,
            edgecolor="white",
        )
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=15)
    ax.set_ylabel("F1 (%)")
    ax.set_title("F1 by family across datasets (best per family, averaged over LLMs)")
    ax.legend(title="Dataset", loc="upper left")
    plt.tight_layout()
    out = os.path.join(OUT, "vs_baselines_grouped_by_dataset.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")

    # === REGLAR uplift bar — REGLAR F1 minus best baseline F1 per dataset ===
    uplift_rows = []
    for ds in pivot.columns:
        col = pivot[ds].dropna()
        if "REGLAR" not in col.index or col.drop(index=["REGLAR"], errors="ignore").empty:
            continue
        best_baseline = col.drop(index=["REGLAR"], errors="ignore").max()
        best_baseline_name = col.drop(index=["REGLAR"], errors="ignore").idxmax()
        uplift_rows.append(
            {
                "dataset": ds,
                "REGLAR": col["REGLAR"],
                "best_baseline": best_baseline,
                "best_baseline_name": best_baseline_name,
                "delta": col["REGLAR"] - best_baseline,
            }
        )
    if uplift_rows:
        up = pd.DataFrame(uplift_rows)
        fig, ax = plt.subplots(figsize=(9, 5))
        colors = ["#2ecc71" if d > 0 else "#e74c3c" for d in up["delta"]]
        bars = ax.bar(up["dataset"], up["delta"], color=colors, edgecolor="white", linewidth=1.5)
        for bar, name, val in zip(bars, up["best_baseline_name"], up["delta"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + (0.4 if val >= 0 else -0.6),
                f"{val:+.1f}\nvs {name}",
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=9,
                fontweight="bold",
            )
        ax.axhline(0, color="#333", linewidth=1)
        ax.set_ylabel("F1 advantage of REGLAR over best baseline (pp)")
        ax.set_title("REGLAR uplift over strongest baseline, per dataset")
        plt.tight_layout()
        out = os.path.join(OUT, "reglar_uplift.png")
        fig.savefig(out)
        plt.close(fig)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()