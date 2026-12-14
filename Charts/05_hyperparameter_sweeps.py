"""Chart 5 — Baseline hyperparameter sweeps.

One figure per knob:
  - HybridRAG α (BM25 vs Dense weighting)
  - BM25+Rerank ntop (size of the rerank candidate pool)
  - MultiHopRAG hops
  - DenseRAG embedder (MiniLM vs mpnet)

In every case the REGLAR best is drawn as a horizontal reference line for
context — "no matter where you tune this knob, REGLAR sits at X".
"""

import os
import re

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from load_metrics import load_all, reglar_only, LLM_FILTER_SUFFIX
import style


OUT = os.path.join(os.path.dirname(__file__), "05_hyperparameter_sweeps" + LLM_FILTER_SUFFIX)
os.makedirs(OUT, exist_ok=True)


def _reglar_baseline(df, dataset=None):
    rg = reglar_only(df)
    rg = rg[rg["approach"] == "recursive_labeled_rag+graph"]
    if dataset is not None:
        rg = rg[rg["dataset"] == dataset]
    return rg["f1"].mean() * 100 if not rg.empty else None


def _line_panel(ax, df_family, x_col, x_label, title, color):
    d = df_family.dropna(subset=["f1", x_col]).copy()
    d["k_label"] = d["k"].fillna(-1).astype(int)
    agg = d.groupby([x_col, "k_label"], observed=True)["f1"].mean().reset_index()
    agg["f1"] = agg["f1"] * 100

    palette = sns.color_palette("viridis", n_colors=max(1, agg["k_label"].nunique()))
    for color_k, (k, sub) in zip(palette, agg.groupby("k_label")):
        if k < 0:
            continue
        sub = sub.sort_values(x_col)
        ax.plot(
            sub[x_col].astype(str),
            sub["f1"],
            marker="o",
            linewidth=2.2,
            markersize=8,
            color=color_k,
            label=f"K={k}",
        )

    ax.set_xlabel(x_label)
    ax.set_ylabel("F1 (%)")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=10)


def hybrid_alpha(df, reglar_avg):
    fam = df[df["family"] == "HybridRAG"]
    if fam.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    _line_panel(ax, fam, "hyper", "α (BM25↔Dense mix)", "HybridRAG — α sweep", style.FAMILY_COLORS["HybridRAG"])
    if reglar_avg is not None:
        ax.axhline(reglar_avg, linestyle="--", linewidth=2.4, color=style.REGLAR_COLOR,
                   label=f"REGLAR = {reglar_avg:.1f}", zorder=10)
    ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    out = os.path.join(OUT, "hybrid_alpha_sweep.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def rerank_ntop(df, reglar_avg):
    fam = df[df["family"] == "BM25+Rerank"]
    if fam.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    _line_panel(ax, fam, "hyper", "Rerank candidate pool size", "BM25+Rerank — ntop sweep",
                style.FAMILY_COLORS["BM25+Rerank"])
    if reglar_avg is not None:
        ax.axhline(reglar_avg, linestyle="--", linewidth=2.4, color=style.REGLAR_COLOR,
                   label=f"REGLAR = {reglar_avg:.1f}", zorder=10)
    ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    out = os.path.join(OUT, "bm25_rerank_ntop_sweep.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def multihop_hops(df, reglar_avg):
    fam = df[df["family"] == "MultiHopRAG"]
    if fam.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    _line_panel(ax, fam, "hyper", "Hops", "MultiHopRAG — hops sweep",
                style.FAMILY_COLORS["MultiHopRAG"])
    if reglar_avg is not None:
        ax.axhline(reglar_avg, linestyle="--", linewidth=2.4, color=style.REGLAR_COLOR,
                   label=f"REGLAR = {reglar_avg:.1f}", zorder=10)
    ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    out = os.path.join(OUT, "multihop_hops_sweep.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def dense_embedder(df, reglar_avg):
    fam = df[df["family"] == "DenseRAG"]
    if fam.empty:
        return
    agg = fam.dropna(subset=["f1"]).groupby(["hyper", "k"], observed=True)["f1"].mean().reset_index()
    if agg.empty:
        return
    agg["f1"] = agg["f1"] * 100
    agg["embedder"] = agg["hyper"].str.replace("embedder=", "")
    pivot = agg.pivot(index="k", columns="embedder", values="f1").sort_index()

    fig, ax = plt.subplots(figsize=(10, 6))
    palette = sns.color_palette("Set1", n_colors=pivot.shape[1])
    for color, col in zip(palette, pivot.columns):
        ax.plot(
            pivot.index,
            pivot[col].values,
            marker="o",
            linewidth=2.5,
            markersize=9,
            color=color,
            label=f"DenseRAG ({col})",
        )

    if reglar_avg is not None:
        ax.axhline(reglar_avg, linestyle="--", linewidth=2.4, color=style.REGLAR_COLOR,
                   label=f"REGLAR = {reglar_avg:.1f}", zorder=10)
    ax.set_xlabel("Top-K retrieved")
    ax.set_ylabel("F1 (%)")
    ax.set_title("DenseRAG — embedder × K sweep")
    ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    out = os.path.join(OUT, "dense_embedder_sweep.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    df = load_all()
    reglar_avg = _reglar_baseline(df)
    hybrid_alpha(df, reglar_avg)
    rerank_ntop(df, reglar_avg)
    multihop_hops(df, reglar_avg)
    dense_embedder(df, reglar_avg)


if __name__ == "__main__":
    main()