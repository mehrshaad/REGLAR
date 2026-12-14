"""Chart 16 — LLM calls per query at inference time.

Two views of the same picture:

  1. Linear-axis bar chart sorted ascending.
  2. Log-axis bar chart (HopRAG dominates at ~40 calls, swamps a linear
     chart; log makes the order visible).

For each REGLAR variant we count calls per the design:
   Vanilla RAG               = 1
   Labeled RAG               = 2  (entity extraction + answer)
   Labeled-Graph RAG         = 2  (graph reused from indexing)
   Recursive Labeled RAG     = 3  (entity + recursive entity + answer)
   REGLAR (Rec. Lab. Graph)  = 3

For published baselines we use the count derived in `paper_data.py`,
extracted directly from each paper's algorithm description.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from paper_data import OUR_METHOD_CALLS, PAPER_RESULTS
import style


OUT = os.path.join(os.path.dirname(__file__), "16_llm_calls")
os.makedirs(OUT, exist_ok=True)


def _gather():
    rows = []
    # Our methods (the labels are the same `method` field the rest of the
    # charts use, so legends line up across the suite).
    for method, calls in OUR_METHOD_CALLS.items():
        family = "REGLAR" if method in {"Vanilla RAG", "Labeled RAG", "Labeled-Graph RAG",
                                         "Recursive Labeled RAG", "REGLAR"} else \
                 "BM25"        if method == "BM25" else \
                 "BM25+Rerank" if method == "BM25+Rerank" else \
                 "DenseRAG"    if method.startswith("Dense") else \
                 "HybridRAG"   if method == "HybridRAG" else "Other"
        rows.append({"method": method, "family": family, "calls": calls, "source": "this work"})

    # Published baselines.
    for name, info in PAPER_RESULTS.items():
        rows.append({
            "method": name,
            "family": name,
            "calls": info["llm_calls_per_query"],
            "source": info["llm_calls_breakdown"],
        })
    return rows


def _bar_chart(rows, log=False, suffix=""):
    rows = sorted(rows, key=lambda r: r["calls"])
    labels = [r["method"] for r in rows]
    values = [r["calls"] for r in rows]
    colors = []
    for r in rows:
        if r["method"] == "REGLAR":
            colors.append(style.REGLAR_COLOR)
        elif r["family"] in style.FAMILY_COLORS:
            colors.append(style.FAMILY_COLORS[r["family"]])
        elif r["method"] in PAPER_RESULTS:
            colors.append(PAPER_RESULTS[r["method"]]["color"])
        else:
            colors.append("#888")

    fig, ax = plt.subplots(figsize=(11, 7))
    bars = ax.barh(labels, values, color=colors, edgecolor="white", linewidth=1.3)
    for bar, v in zip(bars, values):
        x_offset = v * 1.04 if log else v + max(values) * 0.012
        ax.text(x_offset, bar.get_y() + bar.get_height() / 2,
                f"{v:.0f}" if v >= 1 else f"{v}",
                va="center", fontsize=10, fontweight="bold")
    for bar, label in zip(bars, labels):
        if label == "REGLAR":
            bar.set_edgecolor("#5a0a2a")
            bar.set_linewidth(2.5)

    if log:
        ax.set_xscale("log")
        ax.set_xlim(0.8, max(values) * 1.6)
        title_suffix = "(log scale)"
    else:
        ax.set_xlim(0, max(values) * 1.20)
        title_suffix = ""

    ax.set_xlabel("LLM calls per query (inference time)")
    ax.set_title(f"LLM cost per question — REGLAR uses 3 calls, HopRAG ≈ 40 {title_suffix}")
    plt.tight_layout()
    out = os.path.join(OUT, f"llm_calls{suffix}.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def _separated_chart(rows):
    """Two panels: our methods on the left, published baselines on the right."""
    ours = [r for r in rows if r["source"] == "this work"]
    pubs = [r for r in rows if r["source"] != "this work"]
    ours = sorted(ours, key=lambda r: r["calls"])
    pubs = sorted(pubs, key=lambda r: r["calls"])

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, group, title in [
        (axes[0], ours, "Our methods"),
        (axes[1], pubs, "Published baselines"),
    ]:
        labels = [r["method"] for r in group]
        values = [r["calls"] for r in group]
        colors = []
        for r in group:
            if r["method"] == "REGLAR":
                colors.append(style.REGLAR_COLOR)
            elif r["family"] in style.FAMILY_COLORS:
                colors.append(style.FAMILY_COLORS[r["family"]])
            elif r["method"] in PAPER_RESULTS:
                colors.append(PAPER_RESULTS[r["method"]]["color"])
            else:
                colors.append("#888")
        bars = ax.barh(labels, values, color=colors, edgecolor="white", linewidth=1.3)
        for bar, v in zip(bars, values):
            ax.text(v + max(values) * 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{v:.0f}", va="center", fontsize=10, fontweight="bold")
        for bar, label in zip(bars, labels):
            if label == "REGLAR":
                bar.set_edgecolor("#5a0a2a")
                bar.set_linewidth(2.5)
        ax.set_xlabel("LLM calls per query")
        ax.set_title(title)

    fig.suptitle("LLM-call inference cost — ours vs. published",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = os.path.join(OUT, "llm_calls_split.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    rows = _gather()
    _bar_chart(rows, log=False, suffix="_linear")
    _bar_chart(rows, log=True, suffix="_log")
    _separated_chart(rows)


if __name__ == "__main__":
    main()
