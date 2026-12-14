"""Chart 20 — Summary table: REGLAR (top LLM only) vs published baselines.

A tabular companion to chart 15's bar charts. One row per method:

  Method | Reader LLM | Calls/q | Hotpot F1 | Hotpot EM | 2Wiki F1 | 2Wiki EM | Avg F1 | Avg EM

REGLAR's row uses whichever of our 3 LLMs (GPT-4.1 mini / Gemini 2.5 Flash
Lite / LlaMa 3.3 70B) has the highest mean F1 across Hotpot + 2Wiki on the
headline `recursive_labeled_rag+graph` approach. Same picker as chart 15, so
the numbers line up exactly with `15_paper_comparison/comparison_avg.png`.

Published-method rows pull the highest reported F1 and EM per dataset from
`paper_data.PAPER_RESULTS` and tag each with the reader LLM the paper used.
Methods are sorted by Avg F1 descending; REGLAR row is highlighted in
REGLAR-magenta.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from load_metrics import LLM_FILTER_SUFFIX, load_all, reglar_only
from paper_data import OUR_METHOD_CALLS, PAPER_RESULTS
import style


OUT = os.path.join(os.path.dirname(__file__),
                   "20_published_comparison_table" + LLM_FILTER_SUFFIX)
os.makedirs(OUT, exist_ok=True)

DATASETS = ["Hotpot", "2Wiki"]


def _reglar_top_llm(df):
    """Pick the LLM with the highest mean F1 across DATASETS on REGLAR(graph)."""
    rg = reglar_only(df)
    rg = rg[(rg["family"] == "REGLAR")
            & (rg["approach"] == "recursive_labeled_rag+graph")
            & (rg["dataset"].isin(DATASETS))]
    if rg.empty:
        return None
    per_llm = rg.groupby(["llm", "dataset"])["f1"].max().unstack()
    per_llm["avg"] = per_llm.mean(axis=1)
    return per_llm["avg"].idxmax()


def _reglar_score(df, dataset, metric_key, llm):
    """Max metric value for REGLAR(graph) on (dataset, llm), scaled to %."""
    rg = reglar_only(df)
    rg = rg[(rg["family"] == "REGLAR")
            & (rg["approach"] == "recursive_labeled_rag+graph")
            & (rg["dataset"] == dataset)
            & (rg["llm"] == llm)]
    if rg.empty:
        return None
    return float(rg[metric_key].max() * 100)


def _published_row(name, info):
    """Pull max F1 + EM per dataset from PAPER_RESULTS for one method."""
    row = {"Method": name, "Reader LLM": "—", "Calls/q": info["llm_calls_per_query"]}
    best_reader_overall = None
    best_f1_overall = -1.0
    for ds in DATASETS:
        f1_cands = [s for s in info["scores"] if s["metric"] == "F1" and s["dataset"] == ds]
        em_cands = [s for s in info["scores"] if s["metric"] == "EM" and s["dataset"] == ds]
        f1_best = max(f1_cands, key=lambda s: s["score"]) if f1_cands else None
        em_best = max(em_cands, key=lambda s: s["score"]) if em_cands else None
        row[f"{ds} F1"] = f1_best["score"] if f1_best else float("nan")
        row[f"{ds} EM"] = em_best["score"] if em_best else float("nan")
        # Track the reader LLM responsible for the highest F1 across datasets
        if f1_best and f1_best["score"] > best_f1_overall:
            best_f1_overall = f1_best["score"]
            best_reader_overall = f1_best["reader"]
    row["Reader LLM"] = best_reader_overall or "—"
    return row


def _reglar_row(df, reglar_llm):
    row = {
        "Method": "REGLAR (ours)",
        "Reader LLM": reglar_llm,
        "Calls/q": OUR_METHOD_CALLS["REGLAR"],
    }
    for ds in DATASETS:
        row[f"{ds} F1"] = _reglar_score(df, ds, "f1", reglar_llm)
        row[f"{ds} EM"] = _reglar_score(df, ds, "em", reglar_llm)
    return row


def _avg_columns(df):
    f1_cols = [f"{ds} F1" for ds in DATASETS]
    em_cols = [f"{ds} EM" for ds in DATASETS]
    df["Avg F1"] = df[f1_cols].mean(axis=1)
    df["Avg EM"] = df[em_cols].mean(axis=1)
    return df


def main():
    df = load_all()
    reglar_llm = _reglar_top_llm(df)
    if reglar_llm is None:
        print("No REGLAR rows; aborting.")
        return

    rows = [_published_row(name, info) for name, info in PAPER_RESULTS.items()]
    rows.append(_reglar_row(df, reglar_llm))
    table = pd.DataFrame(rows)
    table = _avg_columns(table)
    table = table.sort_values("Avg F1", ascending=False).reset_index(drop=True)

    # === CSV ===
    csv_path = os.path.join(OUT, "summary_published_comparison.csv")
    table.to_csv(csv_path, index=False, float_format="%.2f")
    print(f"Saved {csv_path}")

    # === PNG table ===
    display = table.copy()
    for col in [c for c in display.columns if c.endswith(" F1") or c.endswith(" EM")
                or c.startswith("Avg")]:
        display[col] = display[col].map(lambda v: "—" if pd.isna(v) else f"{v:.1f}")
    display["Calls/q"] = display["Calls/q"].map(lambda v: f"{int(v)}")

    fig, ax = plt.subplots(figsize=(14, 0.5 * len(display) + 1.8))
    ax.axis("off")
    tbl = ax.table(
        cellText=display.values,
        colLabels=list(display.columns),
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.0, 1.5)

    # Header style
    for col in range(display.shape[1]):
        tbl[(0, col)].set_facecolor("#333")
        tbl[(0, col)].set_text_props(color="white", weight="bold")

    # Highlight REGLAR row
    for i, m in enumerate(table["Method"]):
        if m == "REGLAR (ours)":
            for col in range(display.shape[1]):
                tbl[(i + 1, col)].set_facecolor("#fce4ec")
                tbl[(i + 1, col)].set_text_props(weight="bold", color="#5a0a2a")

    # Color the "Calls/q" cell strongly when it's much larger than REGLAR's 3
    reglar_calls = OUR_METHOD_CALLS["REGLAR"]
    calls_col = list(display.columns).index("Calls/q")
    for i, c in enumerate(table["Calls/q"]):
        if pd.notna(c) and c > reglar_calls * 5:
            tbl[(i + 1, calls_col)].set_facecolor("#f39c12")  # warning amber

    fig.suptitle(
        "REGLAR vs published baselines — F1 / EM per dataset and averaged",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    png_path = os.path.join(OUT, "summary_published_comparison.png")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {png_path}")


if __name__ == "__main__":
    main()
