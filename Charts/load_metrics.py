"""Shared metrics loader.

Walks Evaluation/Metrics/ and returns one row per metric file as a tidy
pandas DataFrame the chart scripts can pivot/filter on.

Columns
-------
family       REGLAR | BM25 | BM25+Rerank | DenseRAG | GraphRAG | HybridRAG | MultiHopRAG
method       Short label used on charts (e.g. "REGLAR", "BM25", "Dense (mpnet)").
approach     For REGLAR rows only: rag / labeled_rag / labeled_rag+graph / ...
dataset      2Wiki | Hotpot | MuSiQue
llm          Pretty LLM name (e.g. "GPT-4.1 mini", "LlaMa 3.3 70B").
provider     openrouter | ollama
model_raw    Raw model slug from the filename, for joins/debug.
k            Top-K retrieved (None when not applicable, e.g. REGLAR uses dynamic K).
n_samples    Number of questions evaluated.
seed         For REGLAR Data rows (38/100/42); None for benchmarks.
hyper        Benchmark hyperparameter string (alpha=0.7, ntop=20, hops=2, embedder=mpnet).
em, f1, recall_at_k, abstention_rate, avg_total_tokens,
avg_total_cost, total_experiment_cost
             Numeric metric columns. EM / F1 / Recall@K / Abstention are 0–1.
file_path    Source JSON for debugging.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

import pandas as pd


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
METRICS_ROOT = os.path.join(REPO_ROOT, "Evaluation", "Metrics")

# Optional global LLM filter: charts that aggregate across LLMs can use
# `CHART_LLM_FILTER=GPT-4.1 mini` in the env to produce a single-LLM variant.
# The `LLM_FILTER_SUFFIX` is appended to OUT directories so the two passes
# don't overwrite each other.
LLM_FILTER = os.environ.get("CHART_LLM_FILTER") or None
if LLM_FILTER:
    LLM_FILTER_SUFFIX = "_" + re.sub(r"[^a-z0-9]+", "-", LLM_FILTER.lower()).strip("-")
else:
    LLM_FILTER_SUFFIX = ""

# Display names used everywhere on charts. Keep in one place so all plots stay
# consistent.
DATASET_DISPLAY = {
    "2WikiMultihopQA": "2Wiki",
    "HotpotQA": "Hotpot",
    "MuSiQue": "MuSiQue",
    "2wiki": "2Wiki",
    "hotpot": "Hotpot",
    "musique": "MuSiQue",
}

LLM_DISPLAY = {
    "openrouter_gpt-4.1-mini": "GPT-4.1 mini",
    "openrouter_gemini-2.5-flash-lite": "Gemini 2.5 Flash Lite",
    "openrouter_llama-3.3-70b-instruct": "LlaMa 3.3 70B",
}

# Excluded from all charts. MuSiQue runs are incomplete; MultiHopRAG and
# GraphRAG didn't finish in time. Filtered out at load time so no chart
# script needs to know.
EXCLUDE_DATASETS = {"MuSiQue"}
EXCLUDE_FAMILIES = {"MultiHopRAG", "GraphRAG"}

APPROACH_DISPLAY = {
    "rag": "Vanilla RAG",
    "labeled_rag": "Labeled RAG",
    "labeled_rag+graph": "Labeled-Graph RAG",
    "recursive_labeled_rag": "Recursive Labeled RAG",
    "recursive_labeled_rag+graph": "REGLAR",
}

# Order used for x-axis on REGLAR progression charts.
APPROACH_ORDER = [
    "Vanilla RAG",
    "Labeled RAG",
    "Labeled-Graph RAG",
    "Recursive Labeled RAG",
    "REGLAR",
]

# Order baselines appear on grouped bar charts.
FAMILY_ORDER = [
    "BM25",
    "BM25+Rerank",
    "DenseRAG",
    "HybridRAG",
    "GraphRAG",
    "MultiHopRAG",
    "REGLAR",
]


def _pretty_llm(provider_model: str) -> str:
    """Pretty LLM name from a raw `<provider>_<model>` slug."""
    return LLM_DISPLAY.get(provider_model, provider_model)


def _parse_filename(stem: str) -> Dict[str, Optional[str]]:
    """Strip `_metrics(_<n>_seed<s>)?` and pull out (n_samples, k, seed)."""
    out = {"n_samples": None, "k": None, "seed": None, "raw_stem": stem}

    m_data = re.search(r"_metrics_(\d+)_seed(\d+)$", stem)
    if m_data:
        out["n_samples"] = int(m_data.group(1))
        out["seed"] = int(m_data.group(2))
        stem = stem[: m_data.start()]

    if stem.endswith("_metrics"):
        stem = stem[: -len("_metrics")]

    m_k = re.search(r"_k(\d+)(?:_\d+)?$", stem)
    if m_k:
        out["k"] = int(m_k.group(1))
        stem = stem[: m_k.start()]

    m_n = re.search(r"_(\d+)$", stem)
    if m_n:
        if out["n_samples"] is None:
            out["n_samples"] = int(m_n.group(1))
        stem = stem[: m_n.start()]

    out["after_strip"] = stem
    return out


def _load_one(file_path: str) -> Optional[Dict]:
    """Build one row dict from a metrics JSON; return None on bad file."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return None

    if not isinstance(raw, dict):
        return None

    rel = os.path.relpath(file_path, METRICS_ROOT)
    parts = rel.split(os.sep)
    fname = os.path.splitext(parts[-1])[0]

    row = {
        "em": raw.get("em"),
        "f1": raw.get("f1"),
        "recall_at_k": raw.get("recall@k"),
        "abstention_rate": raw.get("abstention_rate"),
        "avg_total_tokens": raw.get("avg_total_tokens"),
        "avg_total_cost": raw.get("avg_total_cost"),
        "total_experiment_cost": raw.get("total_experiment_cost"),
        "num_samples": raw.get("num_samples"),
        "file_path": file_path,
        "k": None,
        "seed": None,
        "hyper": None,
        "approach": None,
    }

    # --- REGLAR (Data) rows: Metrics/<DS>/<approach>/<provider>_<model>_metrics_<N>_seed<S>.json
    if parts[0] in ("2WikiMultihopQA", "HotpotQA", "MuSiQue"):
        row["family"] = "REGLAR"
        row["dataset"] = DATASET_DISPLAY.get(parts[0], parts[0])
        row["approach"] = parts[1]
        meta = _parse_filename(fname)
        row["seed"] = meta["seed"]
        if row["num_samples"] is None and meta["n_samples"] is not None:
            row["num_samples"] = meta["n_samples"]
        slug = meta.get("after_strip") or fname
        row["model_raw"] = slug
        row["provider"] = slug.split("_", 1)[0] if "_" in slug else None
        row["llm"] = _pretty_llm(slug)
        row["method"] = APPROACH_DISPLAY.get(row["approach"], row["approach"])
        return row

    # --- Benchmarks
    if parts[0] != "Benchmarks":
        return None

    family = parts[1]
    row["family"] = family
    meta = _parse_filename(fname)
    row["k"] = meta["k"]
    if row["num_samples"] is None and meta["n_samples"] is not None:
        row["num_samples"] = meta["n_samples"]

    # Each benchmark embeds its own tag in the filename (e.g. `_bm25_rag_`,
    # `_dense_rag_`). Strip that tag to recover the bare `<provider>_<model>`
    # slug.
    after = meta.get("after_strip") or fname
    benchmark_tags = (
        "_bm25_rerank_rag",
        "_bm25_rag",
        "_dense_rag",
        "_graph_rag",
        "_hybrid_rag",
        "_multihop_rag",
    )
    for tag in benchmark_tags:
        idx = after.find(tag)
        if idx > 0:
            after_tag = after[idx + len(tag):]
            slug = after[:idx]
            # MultiHopRAG embeds the dataset after the tag: _multihop_rag_<ds>_<n>
            m_ds = re.match(r"_([a-z0-9]+)$", after_tag)
            if m_ds:
                row.setdefault("_inline_dataset", m_ds.group(1))
            break
    else:
        slug = after

    row["model_raw"] = slug
    row["provider"] = slug.split("_", 1)[0] if "_" in slug else None
    row["llm"] = _pretty_llm(slug)

    # Dataset & per-family hyperparameter
    if family == "BM25":
        row["dataset"] = DATASET_DISPLAY.get(parts[2], parts[2])
        row["method"] = "BM25"

    elif family == "BM25_Rerank":
        row["family"] = "BM25+Rerank"
        row["dataset"] = DATASET_DISPLAY.get(parts[3], parts[3])
        row["hyper"] = parts[2]  # ntop10/20/30
        row["method"] = f"BM25+Rerank ({parts[2]})"

    elif family == "DenseRAG":
        embedder = parts[2]
        embedder_short = "MiniLM" if "MiniLM" in embedder else "mpnet"
        row["dataset"] = DATASET_DISPLAY.get(parts[3], parts[3])
        row["hyper"] = f"embedder={embedder_short}"
        row["method"] = f"Dense ({embedder_short})"

    elif family == "GraphRAG":
        row["dataset"] = DATASET_DISPLAY.get(parts[2], parts[2])
        row["method"] = "GraphRAG"

    elif family == "HybridRAG":
        alpha = parts[2]  # alpha0.7 etc
        row["dataset"] = DATASET_DISPLAY.get(parts[3], parts[3])
        row["hyper"] = alpha
        row["method"] = f"Hybrid ({alpha})"

    elif family == "MultiHopRAG":
        row["hyper"] = parts[2]  # hops1/2/3
        ds_inline = row.pop("_inline_dataset", None)
        row["dataset"] = DATASET_DISPLAY.get(ds_inline, ds_inline)
        row["method"] = f"MultiHop ({parts[2]})"

    else:
        return None

    return row


def load_all(metrics_root: str = METRICS_ROOT, apply_exclusions: bool = True) -> pd.DataFrame:
    """Walk metrics_root, returning a tidy DataFrame of every JSON found.

    Exclusions (MuSiQue dataset; MultiHopRAG, GraphRAG families) are applied
    by default. Set `apply_exclusions=False` for the raw view.
    """
    rows: List[Dict] = []
    for dirpath, _dirnames, filenames in os.walk(metrics_root):
        for fn in filenames:
            if not fn.endswith(".json"):
                continue
            row = _load_one(os.path.join(dirpath, fn))
            if row is not None:
                rows.append(row)
    df = pd.DataFrame(rows)

    if apply_exclusions and not df.empty:
        df = df[~df["dataset"].isin(EXCLUDE_DATASETS)]
        df = df[~df["family"].isin(EXCLUDE_FAMILIES)]
        df = df.reset_index(drop=True)

    # Global LLM filter (env-var driven). When set, every chart that calls
    # load_all() naturally sees a one-LLM view of the world.
    if LLM_FILTER and not df.empty:
        df = df[df["llm"] == LLM_FILTER].reset_index(drop=True)

    # Convenience: percent versions of the 0–1 metrics for readable axes.
    for col in ("em", "f1", "recall_at_k", "abstention_rate"):
        if col in df.columns:
            df[f"{col}_pct"] = df[col] * 100

    return df


def best_per_family_dataset(
    df: pd.DataFrame,
    metric: str = "f1",
    families: Optional[List[str]] = None,
) -> pd.DataFrame:
    """For each (family, dataset, llm), keep the row with the highest `metric`
    — collapses K / hyperparameter sweeps to one representative point so
    cross-family comparisons aren't biased by how thoroughly we tuned each."""
    sub = df.copy()
    if families is not None:
        sub = sub[sub["family"].isin(families)]
    sub = sub.dropna(subset=["dataset", "llm", metric])
    idx = sub.groupby(["family", "dataset", "llm"])[metric].idxmax()
    return sub.loc[idx].reset_index(drop=True)


def reglar_only(df: pd.DataFrame, prefer_size: int = 500) -> pd.DataFrame:
    """One row per (dataset, approach, llm), picking the highest-F1 row for
    that combo. `prefer_size` kept for back-compat callers, unused."""
    sub = df[df["family"] == "REGLAR"].dropna(subset=["f1"]).copy()
    sub = sub.sort_values("f1", ascending=False)
    sub = sub.drop_duplicates(subset=["dataset", "approach", "llm"], keep="first")
    sub["method"] = sub["approach"].map(APPROACH_DISPLAY)
    return sub


if __name__ == "__main__":
    df = load_all()
    print(f"Loaded {len(df)} rows")
    print(df["family"].value_counts())
    print()
    print(df.head())