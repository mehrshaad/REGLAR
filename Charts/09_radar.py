"""Chart 9 — Multi-metric radar.

For each dataset, draw a radar plot with six axes:
  EM, F1, Recall@K, 1−AbstentionRate,
  LLM-call efficiency  (= 1 / calls_per_query — anchored to call count, so
                        REGLAR's 3 calls map to 0.33 and 1-call baselines map
                        to 1.0; previous min-max version pushed REGLAR to 0,
                        which overstated the ratio.),
  Token efficiency     (min-max normalised true_tokens = avg_total_tokens ×
                        calls_per_query — REGLAR's per-query JSONL only logs
                        the final answer call so we multiply by call count
                        to estimate the real per-query token footprint.)

Each method gets one closed polygon. REGLAR drawn in bold magenta on top.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from load_metrics import FAMILY_ORDER, load_all, reglar_only, LLM_FILTER_SUFFIX
from paper_data import OUR_METHOD_CALLS
import style

# REGLAR's cost recorded in the per-record JSONL only covers the final answer
# generation call. The pipeline actually makes 3 LLM calls (entity extraction,
# recursive entity extraction, answer). Scale by call count for an honest
# cost/token figure on the radar.
FAMILY_LLM_CALLS = {
    "REGLAR":      OUR_METHOD_CALLS["REGLAR"],         # 3
    "BM25":        OUR_METHOD_CALLS["BM25"],           # 1
    "BM25+Rerank": OUR_METHOD_CALLS["BM25+Rerank"],    # 1
    "DenseRAG":    OUR_METHOD_CALLS["Dense (mpnet)"],  # 1
    "HybridRAG":   OUR_METHOD_CALLS["HybridRAG"],      # 1
    "GraphRAG":    1,
    "MultiHopRAG": 1,
}


OUT = os.path.join(os.path.dirname(__file__), "09_radar" + LLM_FILTER_SUFFIX)
os.makedirs(OUT, exist_ok=True)


METRIC_AXES = [
    ("em",                "EM"),
    ("f1",                "F1"),
    ("recall_at_k",       "Recall@K"),
    ("informativeness",   "1 − Abstention"),
    ("calls_efficiency",  "LLM-call efficiency"),
    ("token_efficiency",  "Token efficiency"),
]


def _per_family_table(df):
    bl = df[df["family"] != "REGLAR"].dropna(subset=["f1"]).copy()
    idx = bl.groupby(["family", "dataset", "llm"])["f1"].idxmax()
    bl = bl.loc[idx]
    rg = reglar_only(df)
    rg_top = rg[rg["approach"] == "recursive_labeled_rag+graph"].copy()
    rg_top["family"] = "REGLAR"
    keep = ["family", "dataset", "llm", "em", "f1", "recall_at_k", "abstention_rate",
            "avg_total_tokens", "total_experiment_cost"]
    return pd.concat([bl[keep], rg_top[keep]], ignore_index=True)


def _normalize_efficiency(s):
    """Convert tokens / cost (lower is better) into a 0-1 efficiency score
    via min-max scaling, then 1 - x."""
    s = s.astype(float)
    lo, hi = s.min(), s.max()
    if hi <= lo:
        return pd.Series(0.5, index=s.index)
    return 1 - (s - lo) / (hi - lo)


def _radar_one(ax, families, values_per_family, title):
    n = len(METRIC_AXES)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    for fam in families:
        vals = values_per_family[fam] + values_per_family[fam][:1]
        color = style.FAMILY_COLORS.get(fam, "#888")
        lw = 3.0 if fam == "REGLAR" else 1.6
        alpha_fill = 0.30 if fam == "REGLAR" else 0.08
        ax.plot(angles, vals, color=color, linewidth=lw, label=fam,
                zorder=4 if fam == "REGLAR" else 2)
        ax.fill(angles, vals, color=color, alpha=alpha_fill,
                zorder=3 if fam == "REGLAR" else 1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([label for _, label in METRIC_AXES], fontsize=10)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8"], fontsize=8, color="#888")
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=13, weight="bold", pad=20)


def _values_for(sub):
    """Average across LLMs per family, returning a dict family -> [v_em, v_f1, ...]"""
    agg = sub.groupby("family", observed=True).agg(
        em=("em", "mean"),
        f1=("f1", "mean"),
        recall_at_k=("recall_at_k", "mean"),
        abstention_rate=("abstention_rate", "mean"),
        avg_total_tokens=("avg_total_tokens", "mean"),
        total_experiment_cost=("total_experiment_cost", "mean"),
    ).reset_index()

    # Scale tokens by LLM-call count per query — the recorded numbers only
    # cover the final answer-generation call, which understates REGLAR (3 calls).
    agg["calls_per_query"] = agg["family"].map(FAMILY_LLM_CALLS).fillna(1).astype(int)
    agg["true_tokens"] = agg["avg_total_tokens"] * agg["calls_per_query"]

    agg["informativeness"] = 1 - agg["abstention_rate"]

    # Call efficiency: anchored to call count directly (NOT min-max). A method
    # using 1 call gets 1.0; REGLAR with 3 calls gets 0.33. This avoids the
    # earlier behaviour where min-max scaling pushed REGLAR to 0 — that made
    # REGLAR look infinitely worse than a 1-call baseline when it's actually
    # ~3x more expensive.
    agg["calls_efficiency"] = 1.0 / agg["calls_per_query"]

    # Token efficiency: still min-max because tokens-per-call also varies and
    # is meaningful only relatively. Uses call-adjusted `true_tokens`.
    agg["token_efficiency"] = _normalize_efficiency(agg["true_tokens"])

    metric_cols = [m for m, _ in METRIC_AXES]
    out = {}
    for _, row in agg.iterrows():
        out[row["family"]] = [float(row[c]) for c in metric_cols]
    return out, agg


def main():
    df = load_all()
    rolled = _per_family_table(df)

    datasets = [d for d in ["2Wiki", "Hotpot", "MuSiQue"] if d in rolled["dataset"].unique()]
    fig = plt.figure(figsize=(7 * len(datasets), 7))
    for i, ds in enumerate(datasets, 1):
        ax = fig.add_subplot(1, len(datasets), i, projection="polar")
        sub = rolled[rolled["dataset"] == ds]
        if sub.empty:
            continue
        values_per_family, _ = _values_for(sub)
        ordered = [f for f in FAMILY_ORDER if f in values_per_family]
        _radar_one(ax, ordered, values_per_family, ds)

    handles, labels = [], []
    for ax in fig.axes:
        h, l = ax.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 7),
               fontsize=10, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Multi-metric radar — bigger polygon = better", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = os.path.join(OUT, "radar_per_dataset.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")

    # Single all-data radar
    values_per_family, _ = _values_for(rolled)
    ordered = [f for f in FAMILY_ORDER if f in values_per_family]
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="polar")
    _radar_one(ax, ordered, values_per_family, "Overall (averaged across datasets)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.05), fontsize=10)
    plt.tight_layout()
    out = os.path.join(OUT, "radar_overall.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()