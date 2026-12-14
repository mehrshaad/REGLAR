"""Chart 4 — K-sensitivity curves.

For each retrieval baseline that exposes a top-K knob (BM25, Dense, Hybrid,
BM25+Rerank, MultiHop), plot F1 vs K to show how each method's quality scales
with retrieval breadth. REGLAR is overlaid as a flat reference line because
its retrieval is dynamic (no single K).
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from load_metrics import load_all, reglar_only, LLM_FILTER_SUFFIX
import style


OUT = os.path.join(os.path.dirname(__file__), "04_k_sensitivity" + LLM_FILTER_SUFFIX)
os.makedirs(OUT, exist_ok=True)

# Families we vary K over.
K_FAMILIES = ["BM25", "BM25+Rerank", "DenseRAG", "HybridRAG"]


def _curve(ax, df_family, family_name, color, metric="f1", marker="o", linestyle="-"):
    """Plot one line: mean F1 across (llm, dataset, sub-hyperparam) per K."""
    d = df_family.dropna(subset=["k", metric])
    if d.empty:
        return
    agg = d.groupby("k", observed=True)[metric].mean().reset_index().sort_values("k")
    ax.plot(
        agg["k"],
        agg[metric] * 100,
        marker=marker,
        markersize=9,
        linewidth=2.5,
        color=color,
        linestyle=linestyle,
        label=family_name,
        alpha=0.9,
    )


def main():
    df = load_all()

    # === All families on one chart, averaged across datasets+LLMs ===
    fig, ax = plt.subplots(figsize=(10, 6))
    for fam in K_FAMILIES:
        sub = df[df["family"] == fam]
        if sub.empty:
            continue
        _curve(ax, sub, fam, style.FAMILY_COLORS.get(fam, "#888"))

    # REGLAR reference: F1 averaged over all dataset/LLM/approach=REGLAR rows.
    rg = reglar_only(df)
    rg_top = rg[rg["approach"] == "recursive_labeled_rag+graph"]
    if not rg_top.empty:
        reglar_f1 = rg_top["f1"].mean() * 100
        ax.axhline(
            reglar_f1,
            color=style.REGLAR_COLOR,
            linewidth=2.8,
            linestyle="--",
            label=f"REGLAR (dynamic K) = {reglar_f1:.1f}",
            zorder=10,
        )

    ax.set_xlabel("Top-K retrieved")
    ax.set_ylabel("F1 (%)")
    ax.set_title("F1 vs retrieval depth — REGLAR adapts K, baselines must be tuned")
    ax.legend(loc="lower right", ncol=2, fontsize=9)
    plt.tight_layout()
    out = os.path.join(OUT, "k_sensitivity_all_families.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")

    # === Per-dataset breakdown ===
    for ds in sorted(df["dataset"].unique()):
        fig, ax = plt.subplots(figsize=(10, 6))
        for fam in K_FAMILIES:
            sub = df[(df["family"] == fam) & (df["dataset"] == ds)]
            if sub.empty:
                continue
            _curve(ax, sub, fam, style.FAMILY_COLORS.get(fam, "#888"))

        rg_ds = rg_top[rg_top["dataset"] == ds]
        if not rg_ds.empty:
            v = rg_ds["f1"].mean() * 100
            ax.axhline(
                v,
                color=style.REGLAR_COLOR,
                linewidth=2.8,
                linestyle="--",
                label=f"REGLAR = {v:.1f}",
                zorder=10,
            )
        ax.set_xlabel("Top-K retrieved")
        ax.set_ylabel("F1 (%)")
        ax.set_title(f"F1 vs K — {ds}")
        ax.legend(loc="lower right", fontsize=9)
        plt.tight_layout()
        out = os.path.join(OUT, f"k_sensitivity_{ds}.png")
        fig.savefig(out)
        plt.close(fig)
        print(f"Saved {out}")

    # === Recall@K vs K (same idea, different metric) ===
    fig, ax = plt.subplots(figsize=(10, 6))
    for fam in K_FAMILIES:
        sub = df[df["family"] == fam]
        if sub.empty:
            continue
        _curve(ax, sub, fam, style.FAMILY_COLORS.get(fam, "#888"), metric="recall_at_k")
    if not rg_top.empty:
        r = rg_top["recall_at_k"].mean() * 100
        ax.axhline(
            r,
            color=style.REGLAR_COLOR,
            linewidth=2.8,
            linestyle="--",
            label=f"REGLAR (dynamic K) = {r:.1f}",
            zorder=10,
        )
    ax.set_xlabel("Top-K retrieved")
    ax.set_ylabel("Recall@K (%)")
    ax.set_title("Retrieval recall vs K")
    ax.legend(loc="lower right", ncol=2, fontsize=9)
    plt.tight_layout()
    out = os.path.join(OUT, "k_sensitivity_recall.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()