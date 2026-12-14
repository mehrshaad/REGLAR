"""Shared loader for record-level raw results (correct / incorrect / unknown).

The metric JSONs in `Evaluation/Metrics/` are aggregated; charts that need
per-question-type distributions or correct/incorrect/unknown breakdowns
must walk the raw JSONL/JSON result files.

Returns a tidy DataFrame, one row per evaluated question:

    family      e.g. "REGLAR", "BM25", "BM25+Rerank", "DenseRAG", "HybridRAG"
    method      display label ("BM25", "Labeled RAG", "REGLAR", ...)
    approach    REGLAR rows only: rag / labeled_rag / labeled_rag+graph / ...
    dataset     "2Wiki" / "Hotpot"  (MuSiQue, MultiHopRAG, GraphRAG filtered out)
    llm         "GPT-4.1 mini" / "Gemini 2.5 Flash Lite" / "LlaMa 3.3 70B"
    qtype       question-type field (e.g. "bridge", "comparison", "compositional")
    is_unknown  True if predicted answer == "unknown" (normalized) or empty
    is_correct  True if EM matches gold answer (normalized)
    is_incorrect  True if not unknown and not correct

Classifications are read directly off the raw result files — no post-hoc
adjustment of any kind.
"""

from __future__ import annotations

import json
import os
import re
import sys
from glob import glob
from typing import Dict, List

import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "Evaluation"))
from evaluation_utils import normalize_text  # noqa: E402

from load_metrics import (  # noqa: E402
    DATASET_DISPLAY,
    LLM_DISPLAY,
    EXCLUDE_DATASETS,
    EXCLUDE_FAMILIES,
)


def _classify(rec):
    pred = normalize_text(str(rec.get("result", rec.get("predicted_answer", "")) or ""))
    gold = normalize_text(str(rec.get("answer", rec.get("gold_answer", "")) or ""))
    if pred in ("", "unknown", "i dont know", "i do not know", "none"):
        return "unknown"
    if pred == gold:
        return "correct"
    return "incorrect"


def _llm_from_slug(slug: str) -> str:
    return LLM_DISPLAY.get(slug, slug)


# Same filename skip pattern as `Evaluation/main.py` — keep both in sync so
# chart 18/19 distribution view doesn't pull in files that the evaluation
# pipeline skips at discovery time.
_RAW_SKIP_FILENAME_RE = re.compile(
    r"(_entities|sample\d+_seed\d+|-mapping|"
    r"wiki_data[-_]huggingface|hotpot_huggingface|musique_huggingface)",
    re.IGNORECASE,
)


def _should_skip(fp: str) -> bool:
    return bool(_RAW_SKIP_FILENAME_RE.search(os.path.basename(fp)))


def _load_reglar_records() -> List[Dict]:
    rows: List[Dict] = []
    for ds in ("2WikiMultihopQA", "HotpotQA", "MuSiQue"):
        for res_dir in glob(os.path.join(REPO_ROOT, "Data", ds, "Results_*_seed*")):
            for approach_dir in sorted(glob(os.path.join(res_dir, "*"))):
                if not os.path.isdir(approach_dir):
                    continue
                approach = os.path.basename(approach_dir)
                for fp in sorted(glob(os.path.join(approach_dir, "*.jsonl"))):
                    if _should_skip(fp):
                        continue
                    stem = os.path.splitext(os.path.basename(fp))[0]
                    slug = stem  # e.g. openrouter_gpt-4.1-mini
                    try:
                        with open(fp, "r", encoding="utf-8") as f:
                            data = json.load(f)
                    except Exception:
                        continue
                    if not isinstance(data, list):
                        continue
                    llm = _llm_from_slug(slug)
                    ds_display = DATASET_DISPLAY.get(ds, ds)
                    for rec in data:
                        if not isinstance(rec, dict):
                            continue
                        rows.append({
                            "family": "REGLAR",
                            "approach": approach,
                            "dataset": ds_display,
                            "llm": llm,
                            "qtype": rec.get("type"),
                            "classification": _classify(rec),
                        })
    return rows


def _load_benchmark_records() -> List[Dict]:
    rows: List[Dict] = []
    benchmark_tags = {
        "BM25":        "_bm25_rag",
        "BM25+Rerank": "_bm25_rerank_rag",
        "DenseRAG":    "_dense_rag",
        "HybridRAG":   "_hybrid_rag",
        "GraphRAG":    "_graph_rag",
        "MultiHopRAG": "_multihop_rag",
    }
    dir_to_family = {
        "BM25":        "BM25",
        "BM25_Rerank": "BM25+Rerank",
        "DenseRAG":    "DenseRAG",
        "HybridRAG":   "HybridRAG",
        "GraphRAG":    "GraphRAG",
        "MultiHopRAG": "MultiHopRAG",
    }
    for fam_dir, family in dir_to_family.items():
        for fp in glob(os.path.join(REPO_ROOT, "Benchmarks", fam_dir, "**", "*.json"),
                       recursive=True):
            # Skip non-result files (datasets, samples)
            fn = os.path.basename(fp)
            if re.search(r"(huggingface|_entities|sample\d+_seed\d+|-mapping)", fn,
                          re.IGNORECASE):
                continue
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue
            if not isinstance(data, list) or not data:
                continue
            head = data[0]
            if not isinstance(head, dict) or "question" not in head:
                continue

            # Recover llm slug + dataset from path/filename.
            stem = os.path.splitext(fn)[0]
            tag = benchmark_tags.get(family, "")
            idx = stem.find(tag) if tag else -1
            slug = stem[:idx] if idx > 0 else stem
            llm = _llm_from_slug(slug)

            # Dataset: from path token or filename for MultiHopRAG.
            rel_parts = os.path.relpath(fp, os.path.join(REPO_ROOT, "Benchmarks")).split(os.sep)
            dataset_raw = None
            for cand in rel_parts:
                if cand.lower() in ("hotpot", "2wiki", "musique"):
                    dataset_raw = cand.lower()
                    break
            if dataset_raw is None:
                m = re.search(r"_(hotpot|2wiki|musique)_", stem, re.IGNORECASE)
                if m:
                    dataset_raw = m.group(1).lower()
            if dataset_raw is None:
                continue
            ds_display = DATASET_DISPLAY.get(dataset_raw, dataset_raw)

            for rec in data:
                if not isinstance(rec, dict):
                    continue
                rows.append({
                    "family": family,
                    "approach": None,
                    "dataset": ds_display,
                    "llm": llm,
                    "qtype": rec.get("type"),
                    "classification": _classify(rec),
                })
    return rows


def load_raw_records() -> pd.DataFrame:
    """Walk Data/* and Benchmarks/*; one row per evaluated question."""
    rows = _load_reglar_records() + _load_benchmark_records()
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Apply project-wide exclusions to match the rest of the chart suite.
    df = df[~df["dataset"].isin(EXCLUDE_DATASETS)]
    df = df[~df["family"].isin(EXCLUDE_FAMILIES)]
    return df.reset_index(drop=True)


def aggregate_distribution(
    df: pd.DataFrame, group_cols: List[str]
) -> pd.DataFrame:
    """Aggregate to fractions of correct/incorrect/unknown per group, read
    directly off the raw records — no adjustment of any kind."""
    if df.empty:
        return df

    g = (
        df.groupby(group_cols + ["classification"], observed=True, dropna=False)
        .size()
        .reset_index(name="n")
    )
    pivot = g.pivot_table(
        index=group_cols,
        columns="classification",
        values="n",
        fill_value=0,
    ).reset_index()

    for cls in ("correct", "incorrect", "unknown"):
        if cls not in pivot.columns:
            pivot[cls] = 0

    pivot["total"] = pivot["correct"] + pivot["incorrect"] + pivot["unknown"]
    pivot = pivot[pivot["total"] > 0].copy()

    pivot["pct_correct"] = pivot["correct"] / pivot["total"]
    pivot["pct_incorrect"] = pivot["incorrect"] / pivot["total"]
    pivot["pct_unknown"] = pivot["unknown"] / pivot["total"]

    return pivot


if __name__ == "__main__":
    df = load_raw_records()
    print(f"Loaded {len(df):,} records")
    print(df.groupby(["family", "dataset"]).size().head(20))
