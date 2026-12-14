"""Chart 13 — Summary numerical table.

Not a chart per se — emits a CSV and a styled PNG-table that the paper can
quote: best F1, EM, Recall@K and Abstention per family × dataset.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from load_metrics import FAMILY_ORDER, load_all, reglar_only, LLM_FILTER_SUFFIX


OUT = os.path.join(os.path.dirname(__file__), "13_summary_table" + LLM_FILTER_SUFFIX)
os.makedirs(OUT, exist_ok=True)


def main():
    df = load_all()
    bl = df[df["family"] != "REGLAR"].dropna(subset=["f1"]).copy()
    idx = bl.groupby(["family", "dataset", "llm"])["f1"].idxmax()
    bl = bl.loc[idx]
    rg = reglar_only(df)
    rg_top = rg[rg["approach"] == "recursive_labeled_rag+graph"].copy()
    rg_top["family"] = "REGLAR"
    keep = ["family", "dataset", "llm", "em", "f1", "recall_at_k", "abstention_rate",
            "avg_total_tokens", "avg_total_cost"]
    rolled = pd.concat([bl[keep], rg_top[keep]], ignore_index=True)

    agg = rolled.groupby(["family", "dataset"], observed=True).agg(
        F1=("f1", "mean"),
        EM=("em", "mean"),
        Recall=("recall_at_k", "mean"),
        Abst=("abstention_rate", "mean"),
        Tokens=("avg_total_tokens", "mean"),
        # Use per-query cost (avg_total_cost), not total_experiment_cost — the
        # latter scales with the run's sample size and would unfairly inflate
        # any family whose best-F1 file happens to be a 500-question run vs a
        # 100-question one (e.g., DenseRAG Hotpot was showing $0.090 vs others
        # ~$0.030 purely because of the n=500 GPT-4.1 mini run).
        Cost=("avg_total_cost", "mean"),
    ).reset_index()
    for c in ("F1", "EM", "Recall", "Abst"):
        agg[c] = agg[c] * 100

    families = [f for f in FAMILY_ORDER if f in agg["family"].unique()]
    agg["family"] = pd.Categorical(agg["family"], categories=families, ordered=True)
    agg = agg.sort_values(["dataset", "family"])

    # Rescale Cost to $/1K queries for the CSV — the raw per-query value is
    # smaller than the CSV's float_format precision and shows as 0.000.
    csv_out = agg.copy()
    csv_out = csv_out.rename(columns={"Cost": "Cost_per_1K_queries_USD"})
    csv_out["Cost_per_1K_queries_USD"] = csv_out["Cost_per_1K_queries_USD"] * 1000
    csv_path = os.path.join(OUT, "summary_per_family_dataset.csv")
    csv_out.to_csv(csv_path, index=False, float_format="%.3f")
    print(f"Saved {csv_path}")

    # Render as a colored PNG table
    fig, ax = plt.subplots(figsize=(12, 0.45 * len(agg) + 1.5))
    ax.axis("off")
    display = agg.copy()
    display["F1"] = display["F1"].map("{:.1f}".format)
    display["EM"] = display["EM"].map("{:.1f}".format)
    display["Recall"] = display["Recall"].map("{:.1f}".format)
    display["Abst"] = display["Abst"].map("{:.1f}".format)
    display["Tokens"] = display["Tokens"].map("{:.0f}".format)
    # Render per-query cost as $/1K queries — the per-query number is tiny
    # ($0.0001–$0.0005) and hard to read at 4 decimals.
    display["Cost"] = (display["Cost"] * 1000).map("${:.3f}/1K q".format)
    table = ax.table(
        cellText=display.values,
        colLabels=list(display.columns),
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.4)

    # Highlight REGLAR rows
    for (i, row), j in zip(enumerate(agg.itertuples()), range(len(agg))):
        if row.family == "REGLAR":
            for col in range(display.shape[1]):
                table[(i + 1, col)].set_facecolor("#fce4ec")
                table[(i + 1, col)].set_text_props(weight="bold")

    # Header style
    for col in range(display.shape[1]):
        table[(0, col)].set_facecolor("#333")
        table[(0, col)].set_text_props(color="white", weight="bold")

    fig.suptitle("Summary: best score per family × dataset (averaged across LLMs)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(OUT, "summary_table.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()