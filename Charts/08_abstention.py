"""Chart 8 — Abstention rates.

Abstention = answered "unknown". For closed-book QA, low abstention with
high F1 is the goal. This chart shows abstention as a stacked counterpart
to F1, so the reader can see if a method's low F1 is "wrong answers" or
"honestly declined".
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from load_metrics import FAMILY_ORDER, load_all, reglar_only, LLM_FILTER_SUFFIX
import style


OUT = os.path.join(os.path.dirname(__file__), "08_abstention" + LLM_FILTER_SUFFIX)
os.makedirs(OUT, exist_ok=True)


def _collapse(df):
    bl = df[df["family"] != "REGLAR"].dropna(subset=["f1", "abstention_rate"]).copy()
    idx = bl.groupby(["family", "dataset", "llm"])["f1"].idxmax()
    bl = bl.loc[idx]
    rg = reglar_only(df)
    rg_top = rg[rg["approach"] == "recursive_labeled_rag+graph"].copy()
    rg_top["family"] = "REGLAR"
    keep = ["family", "dataset", "llm", "f1", "abstention_rate"]
    return pd.concat([bl[keep], rg_top[keep]], ignore_index=True)


def main():
    df = load_all()
    rolled = _collapse(df)

    by_fam = (
        rolled.groupby("family", observed=True)[["f1", "abstention_rate"]].mean().reset_index()
    )
    families = [f for f in FAMILY_ORDER if f in by_fam["family"].values]
    by_fam = by_fam.set_index("family").reindex(families).reset_index()
    by_fam[["f1", "abstention_rate"]] = by_fam[["f1", "abstention_rate"]] * 100

    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(by_fam))
    width = 0.38

    colors_f1 = [style.FAMILY_COLORS.get(f, "#888") for f in by_fam["family"]]
    bars_f1 = ax.bar(x - width / 2, by_fam["f1"], width, color=colors_f1, label="F1",
                     edgecolor="white", linewidth=1.2)
    bars_ab = ax.bar(x + width / 2, by_fam["abstention_rate"], width,
                     color="#cccccc", edgecolor="white", linewidth=1.2, label="Abstention rate")
    ax.bar_label(bars_f1, fmt="%.1f", padding=2, fontsize=9, fontweight="bold")
    ax.bar_label(bars_ab, fmt="%.1f", padding=2, fontsize=9, color="#555")
    ax.set_xticks(x)
    ax.set_xticklabels(by_fam["family"], rotation=15)
    ax.set_ylabel("Score (%)")
    ax.set_title("F1 vs abstention — lower abstention with higher F1 is better")
    ax.legend(loc="upper left")
    plt.tight_layout()
    out = os.path.join(OUT, "abstention_vs_f1.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")

    # Per dataset breakdown
    for ds in sorted(rolled["dataset"].unique()):
        sub = rolled[rolled["dataset"] == ds]
        by_fam = sub.groupby("family", observed=True)[["f1", "abstention_rate"]].mean().reset_index()
        families = [f for f in FAMILY_ORDER if f in by_fam["family"].values]
        by_fam = by_fam.set_index("family").reindex(families).reset_index()
        by_fam[["f1", "abstention_rate"]] = by_fam[["f1", "abstention_rate"]] * 100

        fig, ax = plt.subplots(figsize=(10, 5.5))
        x = np.arange(len(by_fam))
        width = 0.38
        colors_f1 = [style.FAMILY_COLORS.get(f, "#888") for f in by_fam["family"]]
        bars_f1 = ax.bar(x - width / 2, by_fam["f1"], width, color=colors_f1, label="F1",
                         edgecolor="white", linewidth=1.2)
        bars_ab = ax.bar(x + width / 2, by_fam["abstention_rate"], width,
                         color="#cccccc", edgecolor="white", linewidth=1.2, label="Abstention")
        ax.bar_label(bars_f1, fmt="%.1f", padding=2, fontsize=9, fontweight="bold")
        ax.bar_label(bars_ab, fmt="%.1f", padding=2, fontsize=9, color="#555")
        ax.set_xticks(x)
        ax.set_xticklabels(by_fam["family"], rotation=15)
        ax.set_ylabel("Score (%)")
        ax.set_title(f"F1 vs abstention — {ds}")
        ax.legend(loc="upper left")
        plt.tight_layout()
        out = os.path.join(OUT, f"abstention_vs_f1_{ds}.png")
        fig.savefig(out)
        plt.close(fig)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()