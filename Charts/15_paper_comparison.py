"""Chart 15 — REGLAR vs published baselines (Option A: cite-published-numbers).

Builds three views:

  1. comparison_grid.png       — F1 + EM on each of Hotpot and 2Wiki (4 panels).
  2. comparison_f1_<DS>.png    — single-dataset F1 bar chart.
  3. comparison_avg.png        — F1 and EM averaged across Hotpot+2Wiki, two bars
                                 per method side-by-side.

REGLAR's number on every chart comes from a SINGLE chosen LLM — whichever LLM
of our three has the highest mean F1 across Hotpot+2Wiki on the headline
recursive_labeled_rag+graph approach. The chosen LLM is named in the bar
label so the reader sees exactly which configuration is being compared.

Important: numbers labeled "as reported by [author]" are NOT run on our
identical question slices — most use the SiReRAG 1000-Q dev subset. This is
standard practice in RAG papers when re-implementation is out of scope.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from load_metrics import load_all, reglar_only
from paper_data import PAPER_RESULTS
import style


OUT = os.path.join(os.path.dirname(__file__), "15_paper_comparison")
os.makedirs(OUT, exist_ok=True)

DATASETS = ["Hotpot", "2Wiki"]  # MuSiQue excluded per project decision


def _reglar_top_llm(df):
    """Pick the single LLM with the highest mean F1 across DATASETS on the
    headline recursive_labeled_rag+graph approach. Returns the LLM name."""
    rg = reglar_only(df)
    rg = rg[(rg["family"] == "REGLAR")
            & (rg["approach"] == "recursive_labeled_rag+graph")
            & (rg["dataset"].isin(DATASETS))]
    if rg.empty:
        return None
    per_llm = (
        rg.groupby(["llm", "dataset"])["f1"]
        .max()
        .unstack()
    )
    per_llm["avg"] = per_llm.mean(axis=1)
    return per_llm["avg"].idxmax()


def _reglar_score(df, dataset, metric_key, llm):
    """Best `metric_key` for REGLAR on `dataset` with the given LLM, in %."""
    rg = reglar_only(df)
    rg = rg[(rg["family"] == "REGLAR")
            & (rg["approach"] == "recursive_labeled_rag+graph")
            & (rg["dataset"] == dataset)
            & (rg["llm"] == llm)]
    if rg.empty:
        return None
    return float(rg[metric_key].max() * 100)


def _paper_best(metric_label, dataset):
    """Best reported score for each paper on (dataset, metric). Returns a
    dict {paper_name: (score_pct, reader_llm, source_citation)}."""
    out = {}
    for name, info in PAPER_RESULTS.items():
        candidates = [
            s for s in info["scores"]
            if s["metric"] == metric_label and s["dataset"] == dataset
        ]
        if not candidates:
            continue
        best = max(candidates, key=lambda s: s["score"])
        out[name] = (best["score"], best["reader"], best["source"])
    return out


def _plot_metric(ax, df, metric_key, metric_label, dataset, reglar_llm):
    """One panel: bar chart of every paper + REGLAR on a single (dataset, metric)."""
    paper_scores = _paper_best(metric_label, dataset)
    reglar_v = _reglar_score(df, dataset, metric_key, reglar_llm)

    rows = [(name, v, reader) for name, (v, reader, _src) in paper_scores.items()]
    if reglar_v is not None:
        rows.append(("REGLAR (ours)", reglar_v, reglar_llm))

    rows.sort(key=lambda r: r[1])
    names = [r[0] for r in rows]
    values = [r[1] for r in rows]
    readers = [r[2] for r in rows]

    colors = [
        style.REGLAR_COLOR if n == "REGLAR (ours)" else PAPER_RESULTS[n]["color"]
        for n in names
    ]
    bars = ax.barh(names, values, color=colors, edgecolor="white", linewidth=1.4)
    for bar, v, reader in zip(bars, values, readers):
        ax.text(v + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}   ({reader})",
                va="center", fontsize=9)

    for bar, n in zip(bars, names):
        if n == "REGLAR (ours)":
            bar.set_edgecolor("#5a0a2a")
            bar.set_linewidth(2.5)

    ax.set_xlabel(f"{metric_label} (%)")
    ax.set_title(f"{metric_label} on {dataset}", fontsize=12)
    ax.set_xlim(0, max(values + [50]) * 1.25)


def _plot_avg_across_datasets(ax, df, reglar_llm):
    """Grouped bars: F1 and EM each averaged across DATASETS, per method."""
    # Collect per-method averages. Skip methods that don't report on BOTH
    # datasets we're averaging (otherwise the "average" would be a single
    # dataset masquerading as a 2-dataset mean).
    rows = []
    for name, info in PAPER_RESULTS.items():
        f1_per_ds, em_per_ds = [], []
        for ds in DATASETS:
            f1s = [s["score"] for s in info["scores"]
                   if s["metric"] == "F1" and s["dataset"] == ds]
            ems = [s["score"] for s in info["scores"]
                   if s["metric"] == "EM" and s["dataset"] == ds]
            if f1s:
                f1_per_ds.append(max(f1s))
            if ems:
                em_per_ds.append(max(ems))
        if len(f1_per_ds) == len(DATASETS) and len(em_per_ds) == len(DATASETS):
            rows.append((name, np.mean(em_per_ds), np.mean(f1_per_ds)))

    # REGLAR row from the chosen LLM
    rg_f1 = [
        _reglar_score(df, ds, "f1", reglar_llm) for ds in DATASETS
    ]
    rg_em = [
        _reglar_score(df, ds, "em", reglar_llm) for ds in DATASETS
    ]
    if None not in rg_f1 and None not in rg_em:
        rows.append(("REGLAR (ours)", np.mean(rg_em), np.mean(rg_f1)))

    rows.sort(key=lambda r: r[2])  # sort by F1
    names = [r[0] for r in rows]
    em_vals = [r[1] for r in rows]
    f1_vals = [r[2] for r in rows]

    y = np.arange(len(names))
    height = 0.38
    f1_colors = [
        style.REGLAR_COLOR if n == "REGLAR (ours)" else PAPER_RESULTS[n]["color"]
        for n in names
    ]
    em_colors = [
        # Slightly lighter for EM bars — same hue, lower saturation feel.
        ("#E58FB5" if n == "REGLAR (ours)" else PAPER_RESULTS[n]["color"])
        for n in names
    ]

    bars_f1 = ax.barh(y + height / 2, f1_vals, height=height,
                      color=f1_colors, edgecolor="white", linewidth=1.2,
                      label="F1")
    bars_em = ax.barh(y - height / 2, em_vals, height=height,
                      color=em_colors, edgecolor="white", linewidth=1.2,
                      label="EM", alpha=0.55)

    for bar, v in zip(bars_f1, f1_vals):
        ax.text(v + 0.4, bar.get_y() + bar.get_height() / 2,
                f"F1 {v:.1f}", va="center", fontsize=9, fontweight="bold")
    for bar, v in zip(bars_em, em_vals):
        ax.text(v + 0.4, bar.get_y() + bar.get_height() / 2,
                f"EM {v:.1f}", va="center", fontsize=8, color="#444")

    for bar, n in zip(bars_f1, names):
        if n == "REGLAR (ours)":
            bar.set_edgecolor("#5a0a2a")
            bar.set_linewidth(2.5)

    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("Score (%)")
    ax.set_title("F1 and EM averaged across Hotpot + 2Wiki", fontsize=12)
    ax.set_xlim(0, max(f1_vals + [50]) * 1.25)
    ax.legend(loc="lower right")


def main():
    df = load_all()
    metrics = [("f1", "F1"), ("em", "EM")]

    reglar_llm = _reglar_top_llm(df)
    if reglar_llm is None:
        print("No REGLAR rows; aborting.")
        return
    print(f"REGLAR's best-performing LLM (avg F1 across Hotpot+2Wiki): {reglar_llm}")

    # === One panel per (dataset, metric) ===
    fig, axes = plt.subplots(len(metrics), len(DATASETS),
                             figsize=(8 * len(DATASETS), 5 * len(metrics)))
    for r, (metric_key, metric_label) in enumerate(metrics):
        for c, ds in enumerate(DATASETS):
            _plot_metric(axes[r][c], df, metric_key, metric_label, ds, reglar_llm)
    fig.suptitle(
        "REGLAR vs published baselines — reader LLM shown in parentheses.",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    out = os.path.join(OUT, "comparison_grid.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")

    # === Per-dataset F1 chart ===
    for ds in DATASETS:
        fig, ax = plt.subplots(figsize=(11, 6))
        _plot_metric(ax, df, "f1", "F1", ds, reglar_llm)
        plt.tight_layout()
        out = os.path.join(OUT, f"comparison_f1_{ds}.png")
        fig.savefig(out)
        plt.close(fig)
        print(f"Saved {out}")

    # === Averaged-across-datasets chart (new) ===
    fig, ax = plt.subplots(figsize=(12, 6.5))
    _plot_avg_across_datasets(ax, df, reglar_llm)
    plt.tight_layout()
    out = os.path.join(OUT, "comparison_avg.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")

    # === Cross-paper / cross-dataset summary table ===
    rows = []
    for paper, info in PAPER_RESULTS.items():
        for s in info["scores"]:
            if s["dataset"] not in DATASETS + ["MuSiQue"]:
                continue
            rows.append({
                "Method":   paper,
                "Dataset":  s["dataset"],
                "Metric":   s["metric"],
                "Score":    s["score"],
                "Reader":   s["reader"],
                "k":        s["k"],
                "Source":   s["source"],
                "Citation": info["citation"],
            })
    for ds in DATASETS:
        for metric_key, metric_label in metrics:
            v = _reglar_score(df, ds, metric_key, reglar_llm)
            if v is None:
                continue
            rows.append({
                "Method":   "REGLAR (ours)",
                "Dataset":  ds,
                "Metric":   metric_label,
                "Score":    round(v, 2),
                "Reader":   reglar_llm,
                "k":        "dynamic",
                "Source":   "this work",
                "Citation": "this work",
            })
    out_df = pd.DataFrame(rows)
    csv_path = os.path.join(OUT, "all_published_results.csv")
    out_df.to_csv(csv_path, index=False)
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    main()
