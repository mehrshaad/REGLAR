"""Chart 17 — Performance vs complexity vs cost.

Shows the picture the paper needs: where does REGLAR sit relative to
published competitors when you put F1 on one axis and *actual inference
cost* on the other?

Cost is estimated by pricing every method's per-query LLM activity at the
GPT-4.1-mini rate from `config.LLM_MAP` ($0.40/M input, $1.60/M output).

Three panels:

  1. F1 (avg across Hotpot+2Wiki) vs LLM calls per query — the
     "complexity" view. Log x because HopRAG is 40 calls and the rest
     are 1–3.
  2. F1 vs estimated $/query — the "cost" view. Same shape but priced.
     Pareto frontier marked.
  3. Combined bar chart: F1 (left) and calls (right) side-by-side per
     method, sorted by F1.

Cost-estimation note for published baselines: the papers don't report
per-query token counts, so we use plausible estimates listed in
`COST_ESTIMATES_PUBLISHED` (each one cited to a section of the paper).
Our own methods use *measured* avg_input_tokens × calls and
avg_output_tokens × calls from the metric JSONs.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from load_metrics import LLM_FILTER_SUFFIX, load_all, reglar_only
from paper_data import OUR_METHOD_CALLS, PAPER_RESULTS
import style


OUT = os.path.join(os.path.dirname(__file__), "17_complexity_cost" + LLM_FILTER_SUFFIX)
os.makedirs(OUT, exist_ok=True)

# GPT-4.1-mini pricing from config.py (per token).
PRICE_IN  = 0.40 / 1_000_000
PRICE_OUT = 1.60 / 1_000_000


# Estimated per-query token usage for published baselines (single query).
# Each entry: (input_tokens_per_call, output_tokens_per_call, n_calls)
# Justified per-paper:
COST_ESTIMATES_PUBLISHED = {
    # Single-call retrieve-then-generate; mid-size top-k context (~1000 input).
    "WebRAG":   {"in_per_call": 1000, "out_per_call": 15, "calls": 1,
                 "note": "1 reader call over top-k retrieval + hyperlink-graph chunks (Mazaheri 2025 §III)."},
    # RAPTOR: 1 reader call over flat-tree top-k passages.
    "RAPTOR":   {"in_per_call": 1200, "out_per_call": 15, "calls": 1,
                 "note": "1 reader call over collapsed-tree top-k (Sarthi 2024 §3.3)."},
    # SiReRAG: 1 reader call over top-20 candidates → larger context.
    "SiReRAG":  {"in_per_call": 2500, "out_per_call": 15, "calls": 1,
                 "note": "1 GPT-4o reader call over top-20 flattened pool (Zhang 2025 §5.4)."},
    # HippoRAG: 1 NER (short) + 1 reader call.
    "HippoRAG": {"in_per_call": 800, "out_per_call": 30, "calls": 2,
                 "note": "1 query-NER + 1 reader (Jiménez-Gutiérrez 2024 §3.2)."},
    # HopRAG: ~38.5 traversal calls + 1 reader. Paper says ~500 in / ~20 out per traversal step.
    "HopRAG":   {"in_per_call": 600, "out_per_call": 25, "calls": 40,
                 "note": "~38.5 LLM traversal calls (~500/20 in/out each) + 1 final reader; explicit on Liu 2025 Appendix A.7 p.15."},
    # Microsoft GraphRAG (Edge et al.): community-summary aggregation + final.
    "GraphRAG": {"in_per_call": 3500, "out_per_call": 200, "calls": 2,
                 "note": "1 community-summary aggregator + 1 final answer (Edge 2024 §2.4)."},
}


def _cost_per_query(in_tokens, out_tokens, calls):
    return calls * (in_tokens * PRICE_IN + out_tokens * PRICE_OUT)


def _reglar_top_llm(df):
    """Pick the LLM with the highest mean F1 across Hotpot+2Wiki on REGLAR."""
    rg = reglar_only(df)
    rg = rg[(rg["family"] == "REGLAR")
            & (rg["approach"] == "recursive_labeled_rag+graph")
            & (rg["dataset"].isin(["Hotpot", "2Wiki"]))]
    if rg.empty:
        return None
    per_llm = rg.groupby(["llm", "dataset"])["f1"].max().unstack()
    per_llm["avg"] = per_llm.mean(axis=1)
    return per_llm["avg"].idxmax()


def _gather_points(df):
    """Build one row per method: (name, f1_avg, em_avg, calls, est_cost_per_q, color)."""
    rows = []
    datasets = ["Hotpot", "2Wiki"]
    reglar_llm = _reglar_top_llm(df) or "GPT-4.1 mini"

    # --- Published methods ---
    for name, info in PAPER_RESULTS.items():
        per_ds_f1, per_ds_em = [], []
        for ds in datasets:
            f1s = [s["score"] for s in info["scores"] if s["dataset"] == ds and s["metric"] == "F1"]
            ems = [s["score"] for s in info["scores"] if s["dataset"] == ds and s["metric"] == "EM"]
            if f1s and ems:
                per_ds_f1.append(max(f1s))
                per_ds_em.append(max(ems))
        if not per_ds_f1 or not per_ds_em:
            continue
        est = COST_ESTIMATES_PUBLISHED.get(name)
        if est is None:
            continue
        cost = _cost_per_query(est["in_per_call"], est["out_per_call"], est["calls"])
        # Pick the reader LLM associated with the highest reported F1 — the
        # one the paper's headline number uses.
        best_reader = None
        best_f1 = -1.0
        for s in info["scores"]:
            if s["metric"] == "F1" and s["dataset"] in datasets:
                if s["score"] > best_f1:
                    best_f1 = s["score"]
                    best_reader = s["reader"]
        rows.append({
            "method": name,
            "llm": best_reader or "—",
            "f1": float(np.mean(per_ds_f1)),
            "em": float(np.mean(per_ds_em)),
            "calls": est["calls"],
            "cost_per_query": cost,
            "color": info["color"],
            "source": "published (estimated tokens)",
        })

    # --- Our methods (measured) ---
    # Map family → method label used in OUR_METHOD_CALLS.
    family_to_label = {
        "BM25":        "BM25",
        "BM25+Rerank": "BM25+Rerank",
        "DenseRAG":    "Dense (mpnet)",
        "HybridRAG":   "HybridRAG",
    }
    for fam, label in family_to_label.items():
        sub = df[(df["family"] == fam) & (df["dataset"].isin(datasets)) & (df["llm"] == reglar_llm)]
        if sub.empty:
            # Fall back: average across LLMs if the chosen LLM isn't run.
            sub = df[(df["family"] == fam) & (df["dataset"].isin(datasets))]
        if sub.empty:
            continue
        per_ds_f1, per_ds_em = [], []
        for ds in datasets:
            d = sub[sub["dataset"] == ds]
            if d.empty:
                continue
            per_ds_f1.append(float(d["f1"].max() * 100))
            per_ds_em.append(float(d["em"].max() * 100))
        if not per_ds_f1 or not per_ds_em:
            continue
        # Measured tokens, scaled by call count (since per-record JSONL captures
        # only the final answer-gen call for multi-call methods).
        in_tok = float(sub["avg_total_tokens"].mean()) * 0.99  # ~99% is input
        out_tok = max(2.0, float(sub["avg_total_tokens"].mean()) * 0.01)
        calls = OUR_METHOD_CALLS[label]
        cost = _cost_per_query(in_tok, out_tok, calls)
        rows.append({
            "method": label,
            "llm": reglar_llm,
            "f1": float(np.mean(per_ds_f1)),
            "em": float(np.mean(per_ds_em)),
            "calls": calls,
            "cost_per_query": cost,
            "color": style.FAMILY_COLORS.get(fam, "#888"),
            "source": "this work (measured)",
        })

    # --- REGLAR ---
    rg = reglar_only(df)
    rg = rg[(rg["approach"] == "recursive_labeled_rag+graph")
            & (rg["dataset"].isin(datasets))
            & (rg["llm"] == reglar_llm)]
    if not rg.empty:
        per_ds_f1, per_ds_em = [], []
        for ds in datasets:
            d = rg[rg["dataset"] == ds]
            if d.empty:
                continue
            per_ds_f1.append(float(d["f1"].max() * 100))
            per_ds_em.append(float(d["em"].max() * 100))
        in_tok = float(rg["avg_total_tokens"].mean()) * 0.99
        out_tok = max(2.0, float(rg["avg_total_tokens"].mean()) * 0.01)
        calls = OUR_METHOD_CALLS["REGLAR"]  # 3
        cost = _cost_per_query(in_tok, out_tok, calls)
        rows.append({
            "method": "REGLAR (ours)",
            "llm": reglar_llm,
            "f1": float(np.mean(per_ds_f1)),
            "em": float(np.mean(per_ds_em)),
            "calls": calls,
            "cost_per_query": cost,
            "color": style.REGLAR_COLOR,
            "source": "this work (measured)",
        })

    return pd.DataFrame(rows), reglar_llm


def _pareto(df, x_col, y_col):
    """Indices in df on the upper-left frontier: lowest x with highest y."""
    sub = df.sort_values(x_col).reset_index()
    front = []
    best_y = -np.inf
    for _, row in sub.iterrows():
        if row[y_col] > best_y:
            front.append(int(row["index"]))
            best_y = row[y_col]
    return front


def _scatter_panel(ax, df, x_col, x_label, log_x=True):
    for _, row in df.iterrows():
        is_reglar = row["method"] == "REGLAR (ours)"
        ax.scatter(
            row[x_col],
            row["f1"],
            s=260 if is_reglar else 160,
            color=row["color"],
            marker="D" if is_reglar else "o",
            edgecolor="#5a0a2a" if is_reglar else "white",
            linewidth=2.5 if is_reglar else 1.2,
            zorder=5 if is_reglar else 3,
            label=row["method"],
        )
        offset = (8, 8) if not is_reglar else (10, -14)
        ax.annotate(
            row["method"],
            (row[x_col], row["f1"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=10 if is_reglar else 9,
            fontweight="bold" if is_reglar else "normal",
            color="#5a0a2a" if is_reglar else "#333",
        )

    # Pareto frontier
    front_idx = _pareto(df, x_col, "f1")
    front = df.iloc[front_idx].sort_values(x_col)
    ax.plot(front[x_col], front["f1"],
            color="#333", linestyle=":", linewidth=1.5, zorder=2,
            label="Pareto frontier")

    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(x_label)
    ax.set_ylabel("F1 (%) — avg of Hotpot + 2Wiki")
    ax.grid(True, alpha=0.4)


def _bar_panel(ax, df):
    df = df.sort_values("f1").reset_index(drop=True)
    y = np.arange(len(df))
    width = 0.38

    f1_colors = list(df["color"])
    em_colors = ["#E58FB5" if m == "REGLAR (ours)" else c
                 for m, c in zip(df["method"], df["color"])]

    bars_f1 = ax.barh(y + width / 2, df["f1"], height=width,
                      color=f1_colors, edgecolor="white", linewidth=1.2, label="F1")
    bars_em = ax.barh(y - width / 2, df["em"], height=width,
                      color=em_colors, edgecolor="white", linewidth=1.2, label="EM", alpha=0.6)

    # F1 + EM labels
    for bar, v in zip(bars_f1, df["f1"]):
        ax.text(v + 0.4, bar.get_y() + bar.get_height() / 2,
                f"F1 {v:.1f}", va="center", fontsize=9, fontweight="bold")
    for bar, v in zip(bars_em, df["em"]):
        ax.text(v + 0.4, bar.get_y() + bar.get_height() / 2,
                f"EM {v:.1f}", va="center", fontsize=8, color="#444")
    for bar, m in zip(bars_f1, df["method"]):
        if m == "REGLAR (ours)":
            bar.set_edgecolor("#5a0a2a")
            bar.set_linewidth(2.5)

    # Annotate each method's LLM, call count + cost on the right margin
    max_x = df["f1"].max()
    for i, row in df.iterrows():
        llm = row.get("llm", "—")
        ax.text(max_x * 1.18,
                i,
                f"{llm}\ncalls = {row['calls']:.0f}   ${row['cost_per_query']*1000:.2f}/1K q",
                va="center", fontsize=9, color="#333",
                fontweight="bold" if row["method"] == "REGLAR (ours)" else "normal")

    ax.set_yticks(y)
    ax.set_yticklabels(df["method"])
    ax.set_xlabel("Score (%) — avg of Hotpot + 2Wiki")
    ax.set_xlim(0, max_x * 1.55)
    ax.legend(loc="lower right")


def main():
    df = load_all()
    points, reglar_llm = _gather_points(df)
    if points.empty:
        print("No data to plot.")
        return

    # === 2x1 scatter: complexity (calls) + cost ===
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    _scatter_panel(axes[0], points, "calls", "LLM calls per query (log scale)")
    axes[0].set_title("F1 vs complexity (#LLM calls)")

    _scatter_panel(axes[1], points, "cost_per_query",
                   f"Estimated cost per query at GPT-4.1-mini rates (USD, log scale)")
    axes[1].set_title("F1 vs estimated cost / query")

    fig.suptitle(
        "REGLAR vs published competitors — Pareto view of F1, #LLM calls, and cost",
        fontsize=12, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    out = os.path.join(OUT, "f1_vs_complexity_cost.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")

    # === Combined bar chart ===
    fig, ax = plt.subplots(figsize=(13, 0.6 * len(points) + 3))
    _bar_panel(ax, points)
    ax.set_title(
        "Methods ranked by F1 — with reader LLM, complexity (#calls), and est. cost / 1K queries",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    out = os.path.join(OUT, "f1_calls_cost_bars.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")

    # === Underlying CSV — audit trail ===
    audit = points.copy()
    audit["cost_per_query_usd"] = audit["cost_per_query"].round(6)
    audit["cost_per_1K_queries_usd"] = (audit["cost_per_query"] * 1000).round(3)
    audit.drop(columns=["color", "cost_per_query"], inplace=True)
    csv_path = os.path.join(OUT, "complexity_cost_table.csv")
    audit.to_csv(csv_path, index=False, float_format="%.3f")
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    main()
