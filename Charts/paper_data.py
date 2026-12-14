"""Published baseline numbers extracted from the original papers.

Every score below is cited to a specific table + page + line in the PDF text
extracts under `/tmp/papers/`. We do NOT run these methods ourselves on our
slices — these are the headline numbers their authors report.

Three datasets are tracked (HotpotQA, 2WikiMultiHopQA, MuSiQue) because
that is the intersection of what (a) we evaluate on and (b) the cited papers
report on. Most use the same 1000-question dev subset following HippoRAG.

Important honesty notes
-----------------------

- RAPTOR (Sarthi et al., ICLR 2024) DOES NOT itself evaluate on HotpotQA /
  2Wiki / MuSiQue. Its eval is on NarrativeQA / QASPER / QuALITY. The
  numbers attributed to RAPTOR here are the RAPTOR re-runs that SiReRAG
  (Zhang et al., ICLR 2025) Table 4 published, using GPT-4o as the reader.

- The PDF in `Benchmarks/GraphRAG/GraphRAG.pdf` is the Han et al. 2025
  GraphRAG SURVEY, not Microsoft's "From Local to Global" paper (Edge et
  al., 2024). The GraphRAG numbers below are the Edge-et-al. re-runs that
  SiReRAG Table 4 published as a baseline.

- HippoRAG, HopRAG, SiReRAG, WebRAG all use the SiReRAG-style 1000-question
  validation subset + IRCoT-style retrieval corpus. Numbers are
  cross-comparable among them but NOT directly comparable to our own
  evaluation because we use different slices (200/seed38, 200/seed100,
  500/seed42) of the same datasets.

Field schema
------------
PAPER_RESULTS[paper_name] = {
    "citation":      pretty citation string
    "scores":        list of {dataset, metric, score, reader_llm, k, source}
    "llm_calls_per_query": int / float
    "llm_calls_breakdown": one-line text of how the calls decompose
    "indexing_cost":  one-line text of indexing-time LLM cost (informational)
}
"""

from __future__ import annotations

# Canonical dataset names used everywhere on charts.
DS_HOTPOT = "Hotpot"
DS_2WIKI = "2Wiki"
DS_MUSIQUE = "MuSiQue"


PAPER_RESULTS = {
    # =============================================================
    # HippoRAG — Jiménez-Gutiérrez et al., NeurIPS 2024
    # =============================================================
    "HippoRAG": {
        "citation": "Jiménez-Gutiérrez et al. (NeurIPS 2024)",
        "color": "#5DADE2",
        "scores": [
            # Single-step HippoRAG (ColBERTv2 retriever), GPT-3.5-turbo reader.
            # Table 4, page 7 line 370.
            {"dataset": DS_MUSIQUE, "metric": "EM", "score": 19.2,  "reader": "GPT-3.5", "k": 5, "source": "Table 4 p.7"},
            {"dataset": DS_MUSIQUE, "metric": "F1", "score": 29.8,  "reader": "GPT-3.5", "k": 5, "source": "Table 4 p.7"},
            {"dataset": DS_2WIKI,   "metric": "EM", "score": 46.6,  "reader": "GPT-3.5", "k": 5, "source": "Table 4 p.7"},
            {"dataset": DS_2WIKI,   "metric": "F1", "score": 59.5,  "reader": "GPT-3.5", "k": 5, "source": "Table 4 p.7"},
            {"dataset": DS_HOTPOT,  "metric": "EM", "score": 41.8,  "reader": "GPT-3.5", "k": 5, "source": "Table 4 p.7"},
            {"dataset": DS_HOTPOT,  "metric": "F1", "score": 55.0,  "reader": "GPT-3.5", "k": 5, "source": "Table 4 p.7"},
            # Stronger HippoRAG number as re-run with GPT-4o in SiReRAG Table 4 p.8 line 391.
            {"dataset": DS_MUSIQUE, "metric": "EM", "score": 32.60, "reader": "GPT-4o (SiReRAG re-run)", "k": 20, "source": "SiReRAG Table 4 p.8"},
            {"dataset": DS_MUSIQUE, "metric": "F1", "score": 43.78, "reader": "GPT-4o (SiReRAG re-run)", "k": 20, "source": "SiReRAG Table 4 p.8"},
            {"dataset": DS_2WIKI,   "metric": "EM", "score": 66.40, "reader": "GPT-4o (SiReRAG re-run)", "k": 20, "source": "SiReRAG Table 4 p.8"},
            {"dataset": DS_2WIKI,   "metric": "F1", "score": 74.01, "reader": "GPT-4o (SiReRAG re-run)", "k": 20, "source": "SiReRAG Table 4 p.8"},
            {"dataset": DS_HOTPOT,  "metric": "EM", "score": 59.90, "reader": "GPT-4o (SiReRAG re-run)", "k": 20, "source": "SiReRAG Table 4 p.8"},
            {"dataset": DS_HOTPOT,  "metric": "F1", "score": 74.29, "reader": "GPT-4o (SiReRAG re-run)", "k": 20, "source": "SiReRAG Table 4 p.8"},
        ],
        "llm_calls_per_query": 2,
        "llm_calls_breakdown": "1 NER call on query + 1 generation = 2",
        "indexing_cost": "2N LLM calls (NER + OpenIE per passage). ~$15 / 10K passages with GPT-3.5-turbo (Table 18 p.28).",
    },

    # =============================================================
    # HopRAG — Liu et al., 2025
    # =============================================================
    "HopRAG": {
        "citation": "Liu et al. (2025)",
        "color": "#F39C12",
        "scores": [
            # GPT-3.5-turbo reader, top-20, nhop=4 — Table 1 p.6 line 493
            {"dataset": DS_MUSIQUE, "metric": "EM", "score": 39.10, "reader": "GPT-3.5",  "k": 20, "source": "Table 1 p.6"},
            {"dataset": DS_MUSIQUE, "metric": "F1", "score": 53.00, "reader": "GPT-3.5",  "k": 20, "source": "Table 1 p.6"},
            {"dataset": DS_2WIKI,   "metric": "EM", "score": 61.60, "reader": "GPT-3.5",  "k": 20, "source": "Table 1 p.6"},
            {"dataset": DS_2WIKI,   "metric": "F1", "score": 68.93, "reader": "GPT-3.5",  "k": 20, "source": "Table 1 p.6"},
            {"dataset": DS_HOTPOT,  "metric": "EM", "score": 61.30, "reader": "GPT-3.5",  "k": 20, "source": "Table 1 p.6"},
            {"dataset": DS_HOTPOT,  "metric": "F1", "score": 78.34, "reader": "GPT-3.5",  "k": 20, "source": "Table 1 p.6"},
            # GPT-4o reader, top-20, nhop=4 — Table 2 p.6 line 507
            {"dataset": DS_MUSIQUE, "metric": "EM", "score": 42.20, "reader": "GPT-4o",   "k": 20, "source": "Table 2 p.6"},
            {"dataset": DS_MUSIQUE, "metric": "F1", "score": 54.90, "reader": "GPT-4o",   "k": 20, "source": "Table 2 p.6"},
            {"dataset": DS_2WIKI,   "metric": "EM", "score": 61.10, "reader": "GPT-4o",   "k": 20, "source": "Table 2 p.6"},
            {"dataset": DS_2WIKI,   "metric": "F1", "score": 68.26, "reader": "GPT-4o",   "k": 20, "source": "Table 2 p.6"},
            {"dataset": DS_HOTPOT,  "metric": "EM", "score": 62.00, "reader": "GPT-4o",   "k": 20, "source": "Table 2 p.6"},
            {"dataset": DS_HOTPOT,  "metric": "F1", "score": 76.06, "reader": "GPT-4o",   "k": 20, "source": "Table 2 p.6"},
        ],
        "llm_calls_per_query": 40,
        "llm_calls_breakdown": "~38.5 graph-traversal LLM calls (nhop=4, top-k=20) + 1 reader call. Paper states 'each question requires calling LLM 38.53 times' (Appendix A.7 p.15).",
        "indexing_cost": "~6 pseudo-queries × N passages via GPT-4o-mini (Appendix A.4).",
    },

    # =============================================================
    # RAPTOR — Sarthi et al., ICLR 2024
    # (numbers below are re-runs published by SiReRAG, since RAPTOR's own
    # eval is on different datasets)
    # =============================================================
    "RAPTOR": {
        "citation": "Sarthi et al. (ICLR 2024); multi-hop numbers via SiReRAG Table 4",
        "color": "#9B59B6",
        "scores": [
            # RAPTOR (GPT-4o) — SiReRAG Table 4 p.8 line 391
            {"dataset": DS_MUSIQUE, "metric": "EM", "score": 36.40, "reader": "GPT-4o",   "k": 20, "source": "SiReRAG Table 4 p.8"},
            {"dataset": DS_MUSIQUE, "metric": "F1", "score": 49.09, "reader": "GPT-4o",   "k": 20, "source": "SiReRAG Table 4 p.8"},
            {"dataset": DS_2WIKI,   "metric": "EM", "score": 53.80, "reader": "GPT-4o",   "k": 20, "source": "SiReRAG Table 4 p.8"},
            {"dataset": DS_2WIKI,   "metric": "F1", "score": 61.45, "reader": "GPT-4o",   "k": 20, "source": "SiReRAG Table 4 p.8"},
            {"dataset": DS_HOTPOT,  "metric": "EM", "score": 58.00, "reader": "GPT-4o",   "k": 20, "source": "SiReRAG Table 4 p.8"},
            {"dataset": DS_HOTPOT,  "metric": "F1", "score": 73.08, "reader": "GPT-4o",   "k": 20, "source": "SiReRAG Table 4 p.8"},
        ],
        "llm_calls_per_query": 1,
        "llm_calls_breakdown": "Top-k embedding retrieval over the flattened tree + 1 reader call = 1",
        "indexing_cost": "O(clusters) summarization calls; ~linear in #chunks (Figure 5).",
    },

    # =============================================================
    # GraphRAG (Microsoft — Edge et al., 2024)
    # (the local PDF labelled GraphRAG.pdf is actually the Han et al. 2025
    # survey; baseline numbers below are SiReRAG's re-run of Edge et al.)
    # =============================================================
    "GraphRAG": {
        "citation": "Edge et al. (Microsoft, 2024); multi-hop numbers via SiReRAG Table 4",
        "color": "#16A085",
        "scores": [
            # GraphRAG (GPT-4o) — SiReRAG Table 4 p.8 line 391
            {"dataset": DS_MUSIQUE, "metric": "EM", "score": 12.10, "reader": "GPT-4o",   "k": 20, "source": "SiReRAG Table 4 p.8"},
            {"dataset": DS_MUSIQUE, "metric": "F1", "score": 20.22, "reader": "GPT-4o",   "k": 20, "source": "SiReRAG Table 4 p.8"},
            {"dataset": DS_2WIKI,   "metric": "EM", "score": 22.50, "reader": "GPT-4o",   "k": 20, "source": "SiReRAG Table 4 p.8"},
            {"dataset": DS_2WIKI,   "metric": "F1", "score": 27.49, "reader": "GPT-4o",   "k": 20, "source": "SiReRAG Table 4 p.8"},
            {"dataset": DS_HOTPOT,  "metric": "EM", "score": 31.70, "reader": "GPT-4o",   "k": 20, "source": "SiReRAG Table 4 p.8"},
            {"dataset": DS_HOTPOT,  "metric": "F1", "score": 42.74, "reader": "GPT-4o",   "k": 20, "source": "SiReRAG Table 4 p.8"},
        ],
        "llm_calls_per_query": 2,
        "llm_calls_breakdown": "1 community-summary aggregation + 1 final generation (global search). Local search ≈ 1.",
        "indexing_cost": "Very heavy. ~1 LLM call per community summary, per entity, per claim. Edge et al. report it dominates inference cost.",
    },

    # =============================================================
    # SiReRAG — Zhang et al., ICLR 2025
    # =============================================================
    "SiReRAG": {
        "citation": "Zhang et al. (ICLR 2025)",
        "color": "#27AE60",
        "scores": [
            # SiReRAG (GPT-4o) — Table 4 p.8 line 394
            {"dataset": DS_MUSIQUE, "metric": "EM", "score": 40.50, "reader": "GPT-4o",   "k": 20, "source": "Table 4 p.8"},
            {"dataset": DS_MUSIQUE, "metric": "F1", "score": 53.08, "reader": "GPT-4o",   "k": 20, "source": "Table 4 p.8"},
            {"dataset": DS_2WIKI,   "metric": "EM", "score": 59.60, "reader": "GPT-4o",   "k": 20, "source": "Table 4 p.8"},
            {"dataset": DS_2WIKI,   "metric": "F1", "score": 67.94, "reader": "GPT-4o",   "k": 20, "source": "Table 4 p.8"},
            {"dataset": DS_HOTPOT,  "metric": "EM", "score": 61.70, "reader": "GPT-4o",   "k": 20, "source": "Table 4 p.8"},
            {"dataset": DS_HOTPOT,  "metric": "F1", "score": 76.48, "reader": "GPT-4o",   "k": 20, "source": "Table 4 p.8"},
        ],
        "llm_calls_per_query": 1,
        "llm_calls_breakdown": "Top-k over flattened similarity+relatedness pool + 1 GPT-4o reader = 1",
        "indexing_cost": "Heavy: per-chunk entity + proposition extraction + RAPTOR-style recursive summaries on TWO trees.",
    },

    # =============================================================
    # WebRAG — Mazaheri et al., 2025
    # =============================================================
    "WebRAG": {
        "citation": "Mazaheri et al. (2025, Brock University; arXiv)",
        "color": "#E74C3C",
        "scores": [
            # Best-per-(dataset, model) from Table II p.4
            # 2Wiki — best across readers is GPT-4 @ k=5
            {"dataset": DS_2WIKI,   "metric": "EM", "score": 43.0,  "reader": "GPT-4",        "k": 5, "source": "Table II p.4"},
            {"dataset": DS_2WIKI,   "metric": "F1", "score": 44.4,  "reader": "GPT-4",        "k": 5, "source": "Table II p.4"},
            # Hotpot — best across readers is GPT-4 @ k=7
            {"dataset": DS_HOTPOT,  "metric": "EM", "score": 80.0,  "reader": "GPT-4",        "k": 7, "source": "Table II p.4"},
            {"dataset": DS_HOTPOT,  "metric": "F1", "score": 82.2,  "reader": "GPT-4",        "k": 7, "source": "Table II p.4"},
            # Llama 3.3 70B reader for fairer comparison with our setup
            {"dataset": DS_2WIKI,   "metric": "EM", "score": 40.0,  "reader": "LlaMa 3.3 70B", "k": 9, "source": "Table II p.4"},
            {"dataset": DS_2WIKI,   "metric": "F1", "score": 40.2,  "reader": "LlaMa 3.3 70B", "k": 9, "source": "Table II p.4"},
            {"dataset": DS_HOTPOT,  "metric": "EM", "score": 66.7,  "reader": "LlaMa 3.3 70B", "k": 5, "source": "Table II p.4"},
            {"dataset": DS_HOTPOT,  "metric": "F1", "score": 75.8,  "reader": "LlaMa 3.3 70B", "k": 5, "source": "Table II p.4"},
        ],
        "llm_calls_per_query": 1,
        "llm_calls_breakdown": "Hyperlink-graph expansion is heuristic (no LLM) → top-k → 1 reader call",
        "indexing_cost": "Zero LLM calls — graph is harvested from existing hyperlinks; embeddings only.",
    },
}


# =============================================================
# Our own methods' LLM call counts at inference time.
# =============================================================
OUR_METHOD_CALLS = {
    "BM25":                  1,   # generation only
    "BM25+Rerank":           1,   # cross-encoder rerank uses no LLM
    "Dense (MiniLM)":        1,
    "Dense (mpnet)":         1,
    "HybridRAG":             1,
    "Vanilla RAG":           1,
    "Labeled RAG":           2,   # entity extraction + answer
    "Labeled-Graph RAG":     2,   # graph is built once at index time
    "Recursive Labeled RAG": 3,   # entity + recursive entity + answer
    "REGLAR":                3,   # entity + recursive entity + answer
}
