"""Chart 12 — Cross-dataset difficulty.

How hard is each dataset for each family? Mean F1 per (family, dataset) as a
grouped bar — three colored bars per family. Use the same panel to show
that REGLAR's lead is largest where the dataset is hardest.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from load_metrics import FAMILY_ORDER, load_all, reglar_only, LLM_FILTER_SUFFIX
import style


OUT = os.path.join(os.path.dirname(__file__), "12_dataset_difficulty" + LLM_FILTER_SUFFIX)
os.makedirs(OUT, exist_ok=True)


def _collapse(df):
    bl = df[df["family"] != "REGLAR"].dropna(subset=["f1"]).copy()
    idx = bl.groupby(["family", "dataset", "llm"])["f1"].idxmax()
    bl = bl.loc[idx]
    rg = reglar_only(df)
    rg_top = rg[rg["approach"] == "recursive_labeled_rag+graph"].copy()
    rg_top["family"] = "REGLAR"
    keep = ["family", "dataset", "llm", "f1"]
    return pd.concat([bl[keep], rg_top[keep]], ignore_index=True)


def main():
    df = load_all()
    rolled = _collapse(df)

    avg = rolled.groupby(["family", "dataset"], observed=True)["f1"].mean().reset_index()
    avg["f1"] = avg["f1"] * 100

    families = [f for f in FAMILY_ORDER if f in avg["family"].unique()]
    datasets = ["2Wiki", "Hotpot", "MuSiQue"]
    datasets = [d for d in datasets if d in avg["dataset"].unique()]

    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(families))
    n = len(datasets)
    width = 0.8 / n
    for i, ds in enumerate(datasets):
        ys = []
        for fam in families:
            row = avg[(avg["family"] == fam) & (avg["dataset"] == ds)]
            ys.append(row["f1"].mean() if not row.empty else np.nan)
        offset = (i - n / 2 + 0.5) * width
        bars = ax.bar(x + offset, ys, width, label=ds,
                      color=style.DATASET_COLORS.get(ds, "#888"),
                      edgecolor="white", linewidth=1.0)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(families, rotation=15)
    ax.set_ylabel("F1 (%)")
    ax.set_title("F1 by family across datasets — REGLAR holds up where baselines struggle")
    ax.legend(title="Dataset", loc="upper left")
    plt.tight_layout()
    out = os.path.join(OUT, "family_by_dataset_f1.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")

    # Stripplot: each dot is one (llm, dataset) F1 within the family
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.stripplot(
        data=rolled.assign(f1=rolled["f1"] * 100),
        x="family", y="f1", hue="dataset",
        order=families,
        palette={d: style.DATASET_COLORS.get(d, "#888") for d in datasets},
        ax=ax,
        size=10,
        edgecolor="white",
        linewidth=1.0,
        jitter=0.18,
        alpha=0.85,
    )
    ax.set_xlabel("")
    ax.set_ylabel("F1 (%)")
    ax.set_title("F1 distribution per family — every (LLM × dataset) condition shown as one dot")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(title="Dataset", loc="lower left")
    plt.tight_layout()
    out = os.path.join(OUT, "f1_distribution_stripplot.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()