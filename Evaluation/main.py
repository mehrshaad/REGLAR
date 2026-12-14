import argparse
import json
import math
import os
import sys
import re

from termcolor import colored

sys.path.insert(0,
                os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import METRICS_MAP, PRINT_UPDATES
from evaluation_utils import *
from rag_metrics import compute_rag_metrics

# =========================================================
# Configuration
# =========================================================

K_FILTER = 0  # 0 = all
FILE_PATH = ("./Data/2WikiMultihopQA/Results_"
             "500_seed42/"
             "recursive_labeled_rag+graph/"
             "openrouter_gpt-4.1-mini.jsonl")

# Which individual metrics to print / save lives in
# `config.METRICS_MAP['enabled']`. Judge provider / model / sample size live
# in `config.METRICS_MAP['rag_judge']`. Edit there, not here.
ENABLED = METRICS_MAP.get("enabled", {})

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Built lazily by `_question_supporting_facts(id)`. Some result files (notably
# the Results-old/ batch) lost `supporting_facts`; we restore from
# Data/<DS>/Questions/questions_*.json by id so Recall@K still computes.
_QUESTION_SF_CACHE = None


def _question_supporting_facts(qid):
    global _QUESTION_SF_CACHE
    if _QUESTION_SF_CACHE is None:
        _QUESTION_SF_CACHE = {}
        for ds in ("2WikiMultihopQA", "HotpotQA", "MuSiQue"):
            q_dir = os.path.join(REPO_ROOT, "Data", ds, "Questions")
            if not os.path.isdir(q_dir):
                continue
            for fn in os.listdir(q_dir):
                if not fn.endswith(".json"):
                    continue
                try:
                    with open(os.path.join(q_dir, fn), "r", encoding="utf-8") as f:
                        items = json.load(f)
                except Exception:
                    continue
                if not isinstance(items, list):
                    continue
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    item_id = it.get("id")
                    sf = it.get("supporting_facts")
                    if item_id is not None and sf:
                        _QUESTION_SF_CACHE[str(item_id)] = sf
    return _QUESTION_SF_CACHE.get(str(qid))

_RAG_FLAGS = (
    "rag_faithfulness",
    "rag_answer_relevancy",
    "rag_contextual_precision",
    "rag_contextual_recall",
    "rag_contextual_relevancy",
)

_KEY_TO_FLAG = {
    "em": "exact_match",
    "f1": "f1",
    "recall@k": "recall@k",
    "abstention_rate": "abstention_rate",
    "avg_latency": "latency",
    "questions_per_second": "latency",
    "avg_input_tokens": "tokens",
    "avg_output_tokens": "tokens",
    "avg_total_tokens": "tokens",
    "avg_input_cost": "cost",
    "avg_output_cost": "cost",
    "avg_total_cost": "cost",
    "total_experiment_cost": "cost",
    "rag_faithfulness": "rag_faithfulness",
    "rag_answer_relevancy": "rag_answer_relevancy",
    "rag_contextual_precision": "rag_contextual_precision",
    "rag_contextual_recall": "rag_contextual_recall",
    "rag_contextual_relevancy": "rag_contextual_relevancy",
}
_ALWAYS_KEEP = {"num_samples", "rag_num_judged"}


def _is_enabled(flag: str) -> bool:
    """Default to True for any flag missing from config — additive metrics
    work without a config edit."""
    return ENABLED.get(flag, True)


# =========================================================
# Normalize / Path helpers (shared by single-file and batch flows)
# =========================================================


def _normalize_item(item):
    """Normalize one raw record into the schema `compute_metrics` expects.

    Handles both result schemas in this repo:
      - Data/Results_*: `retrieval_context.source_documents` -> list[dict]
        with `title` / `content` keys.
      - Benchmarks (BM25/BM25+Rerank/DenseRAG/HybridRAG, post Phase 2.8):
        `retrieval_context.retrieved_contexts` -> ALSO list[dict] with the
        same `title`/`content` shape, so recall uses the exact title-set
        path for these too, not the substring fallback.
      - Older/dormant benchmarks (GraphRAG/MultiHopRAG, untouched by this
        plan): `retrieval_context.retrieved_contexts` -> list[str] of raw
        chunks. `recall_at_k` falls back to substring matching for that
        list[str] case.
    """

    rc = item.get("retrieval_context") or {}

    source_documents = (rc.get("source_documents")
                       or rc.get("retrieved_contexts") or [])

    if source_documents and isinstance(source_documents[0], dict):

        retrieved_titles = [doc.get("title", "") for doc in source_documents]
        retrieved_texts = [doc.get("content", "") for doc in source_documents]

    else:

        raw = source_documents
        retrieved_titles = raw
        retrieved_texts = raw

    latency_field = item.get("latency")

    if isinstance(latency_field, dict):
        latency = latency_field.get("total_time", 0)
    else:
        latency = latency_field or 0

    # Benchmark files serialize supporting_facts as list[list[title, sent_id]]
    # (JSON has no tuple). `recall_at_k` only branches on tuple/dict, so
    # convert list-of-lists to list-of-tuples here. Also backfill from the
    # canonical Data/<DS>/Questions/ files when supporting_facts is missing —
    # the Results-old/ batch lost the field.
    supporting_facts = item.get("supporting_facts")
    if not supporting_facts:
        backfill = _question_supporting_facts(item.get("id"))
        if backfill:
            supporting_facts = backfill

    if isinstance(supporting_facts, list):
        supporting_facts = [
            tuple(sf) if isinstance(sf, list) else sf
            for sf in supporting_facts
        ]
    elif supporting_facts is None:
        supporting_facts = {}

    return {
        "id": item.get("id"),
        "question": item.get("question", ""),
        "predicted_answer": item.get("result",
                                     item.get("predicted_answer", "")),
        "gold_answer": item.get("answer", item.get("gold_answer", "")),
        # MuSiQue only; empty for Hotpot/2Wiki. Standard MuSiQue scoring
        # takes EM/F1 as the max over [gold_answer] + these aliases.
        "gold_answer_aliases": item.get("answer_aliases") or [],
        "retrieved_contexts": retrieved_titles,
        "retrieved_context_texts": retrieved_texts,
        "supporting_facts": supporting_facts,
        "latency": latency,
        "token_usage": rc.get("token_usage", {}),
        "cost": rc.get("cost", {}),
    }


def _metrics_output_path(file_path):
    """Mirror the single-file output convention.

      Data input  -> Evaluation/Metrics/<DS>/<exp>/<file>_metrics_<N>_seedX.json
      Benchmarks  -> Evaluation/Metrics/Benchmarks/<METHOD>/.../<file>_metrics.json
    """

    abs_in = os.path.abspath(file_path)
    rel = os.path.relpath(abs_in, REPO_ROOT)

    # Data-style: strip the Results_<N>_seed<N>/ segment and append it as a
    # suffix on the filename, then re-root under Evaluation/Metrics.
    results_match = re.search(r"Results_(\d+_seed\d+)/", rel)

    if results_match and rel.startswith("Data" + os.sep):

        suffix = f"_{results_match.group(1)}"
        out = re.sub(r"Results_\d+_seed\d+/", "", rel)
        out = out.replace("Data" + os.sep,
                          "Evaluation" + os.sep + "Metrics" + os.sep, 1)
        out = re.sub(r"\.(jsonl|json)$", f"_metrics{suffix}.json", out)

        return os.path.join(REPO_ROOT, out)

    # Results-old/: same layout as a regular Results_<N>_seed<N>/ run, but
    # without the size+seed suffix. Tag with `_resultsold` so it doesn't
    # collide with the canonical metric files.
    if "Results-old" + os.sep in rel and rel.startswith("Data" + os.sep):

        out = rel.replace("Results-old" + os.sep, "")
        out = out.replace("Data" + os.sep,
                          "Evaluation" + os.sep + "Metrics" + os.sep, 1)
        out = re.sub(r"\.(jsonl|json)$", "_metrics_resultsold.json", out)

        return os.path.join(REPO_ROOT, out)

    # Benchmarks: preserve the relative tree under Evaluation/Metrics/.
    if rel.startswith("Benchmarks" + os.sep) or rel.startswith("Data" +
                                                               os.sep):

        out = os.path.join("Evaluation", "Metrics", rel)
        out = re.sub(r"\.(jsonl|json)$", "_metrics.json", out)

        return os.path.join(REPO_ROOT, out)

    # Fallback for any other root: mirror under Evaluation/Metrics/.
    out = os.path.join("Evaluation", "Metrics", rel)
    out = re.sub(r"\.(jsonl|json)$", "_metrics.json", out)

    return os.path.join(REPO_ROOT, out)


# =========================================================
# Single-file evaluation
# =========================================================


def evaluate_single_file(file_path):
    """Load one results file, compute metrics, print, and save to the
    canonical Evaluation/Metrics/... path."""

    # =========================================================
    # Load Results
    # =========================================================

    try:

        with open(file_path, "r", encoding="utf-8") as f:
            results = json.load(f)

    except FileNotFoundError:

        print(colored(f"File not found: {file_path}", "red"))
        return None

    # =========================================================
    # Optional K Filtering
    # =========================================================

    filtered_results = []

    for item in results:

        retrieval_context = item.get("retrieval_context", {}) or {}
        k_value = retrieval_context.get("k", 1)

        if K_FILTER != 0 and k_value != K_FILTER:
            continue

        filtered_results.append(item)

    results = filtered_results

    # =========================================================
    # Normalize Results Schema
    # =========================================================

    normalized_results = [_normalize_item(item) for item in results]

    if not normalized_results:

        print(colored(f"No records after filtering: {file_path}", "yellow"))
        return None

    # =========================================================
    # Compute Metrics
    # =========================================================

    metrics = compute_metrics(normalized_results)

    # =========================================================
    # RAG Quality Metrics (DeepEval — LLM-judged)
    # =========================================================

    rag_metrics = {}
    _any_rag_enabled = any(_is_enabled(f) for f in _RAG_FLAGS)

    if _any_rag_enabled and normalized_results:
        print(
            colored(
                "\nRunning DeepEval RAG metrics "
                "(judge from config.METRICS_MAP['rag_judge'])...", "cyan"))
        rag_metrics = compute_rag_metrics(normalized_results)
        if not rag_metrics:
            print(
                colored(
                    "DeepEval RAG metrics produced no scores (deepeval not installed, "
                    "no api_keys configured for the judge provider, or no judgeable items).",
                    "yellow"))

    # =========================================================
    # Unknown / Abstention
    # =========================================================

    unknown_count = 0

    for item in normalized_results:

        pred = normalize_text(item["predicted_answer"])

        if pred == "unknown":
            unknown_count += 1

    abstention_rate = (unknown_count /
                       len(normalized_results) if normalized_results else 0)

    # =========================================================
    # Print Results
    # =========================================================

    if PRINT_UPDATES:
        print()
        print(colored(file_path, "yellow"))

        print("\n==============================")
        print("EVALUATION RESULTS")
        print("==============================")

        print(f"Total Samples:\t\t{len(normalized_results)}")

        _print_rows = (
            ("exact_match", "Exact Match", f"{metrics['em'] * 100:.2f}%"),
            ("f1", "F1 Score", f"{metrics['f1'] * 100:.2f}%"),
            ("recall@k", "Recall@K", f"{metrics['recall@k'] * 100:.2f}%"),
            ("abstention_rate", "Abstention Rate",
             f"{abstention_rate * 100:.2f}%"),
            ("latency", "Average Latency", f"{metrics['avg_latency']:.3f}s"),
            ("latency", "Questions / Second",
             f"{metrics['questions_per_second']:.3f}"),
            ("tokens", "Avg Input Tokens",
             f"{metrics['avg_input_tokens']:.1f}"),
            ("tokens", "Avg Output Tokens",
             f"{metrics['avg_output_tokens']:.1f}"),
            ("tokens", "Avg Total Tokens",
             f"{metrics['avg_total_tokens']:.1f}"),
            ("cost", "Avg Cost / Query", f"${metrics['avg_total_cost']:.6f}"),
            ("cost", "Total Experiment Cost",
             f"${metrics['total_experiment_cost']:.4f}"),
        )
        for flag, label, value in _print_rows:
            if _is_enabled(flag):
                print(f"{label}:\t\t{value}")

        if rag_metrics:
            rag_rows = (
                ("rag_faithfulness", "Faithfulness"),
                ("rag_answer_relevancy", "Answer Relevancy"),
                ("rag_contextual_precision", "Contextual Precision"),
                ("rag_contextual_recall", "Contextual Recall"),
                ("rag_contextual_relevancy", "Contextual Relevancy"),
            )
            visible_rag = [(k, l) for k, l in rag_rows if _is_enabled(k)]
            if visible_rag:
                print("\n-- RAG Quality (DeepEval) --")
                print(
                    f"Items Judged:\t\t{int(rag_metrics.get('rag_num_judged', 0))}"
                )
                for key, label in visible_rag:
                    value = rag_metrics.get(key, float("nan"))
                    if isinstance(value, float) and math.isnan(value):
                        print(f"{label}:\t\tn/a")
                    else:
                        print(f"{label}:\t\t{value * 100:.2f}%")

    # =========================================================
    # Save Metrics
    # =========================================================

    metrics["abstention_rate"] = abstention_rate
    metrics["num_samples"] = len(normalized_results)
    metrics.update(rag_metrics)

    metrics_to_save = {
        k: v
        for k, v in metrics.items()
        if k in _ALWAYS_KEEP or _is_enabled(_KEY_TO_FLAG.get(k, ""))
    }

    metrics_output_path = _metrics_output_path(file_path)

    os.makedirs(os.path.dirname(metrics_output_path), exist_ok=True)

    with open(metrics_output_path, "w", encoding="utf-8") as f:

        json.dump(metrics_to_save, f, indent=2)

    print(f"\nSaved metrics:\n{metrics_output_path}")

    return metrics_output_path


# =========================================================
# Batch evaluation (walk Data/ and Benchmarks/)
# =========================================================

# Directories under Data/ and Benchmarks/ that contain raw datasets, source
# code, vector stores, or aggregate summaries — none of which are per-question
# result files and must not be mistaken for them.
_SKIP_DIRS = {
    "__pycache__",
    "Questions",
    "ExtractedEntities",
    "Experiments",
    "SystemPrompts",
    "img",
    "RAG",
}

# Filename fragments that mark a file as a dataset / mapping / entity dump
# rather than an eval result. Match only the dataset-corpus naming patterns
# explicitly so we keep Results-old runs whose filenames happen to begin
# with `huggingface_` (those are real result files with that provider prefix).
_SKIP_FILENAME_RE = re.compile(
    r"(_entities|sample\d+_seed\d+|-mapping|"
    r"wiki_data[-_]huggingface|hotpot_huggingface|musique_huggingface)",
    re.IGNORECASE,
)


def _is_skip_path(rel_path):
    """True if `rel_path` (relative to repo root) is in a directory or has a
    filename pattern that we know is not a per-question results file."""

    parts = rel_path.split(os.sep)

    for p in parts[:-1]:

        if p in _SKIP_DIRS:
            return True

        if p.startswith("ChromaDB-"):
            return True

    # The WebRAG benchmark ships its own raw dataset under Benchmarks/WebRAG/Data/.
    if ("Benchmarks" + os.sep + "WebRAG" + os.sep + "Data") in rel_path:
        return True

    if _SKIP_FILENAME_RE.search(parts[-1]):
        return True

    return False


def _looks_like_result_file(records):
    """Content-based safety net — confirm a file is a per-question result list
    before evaluating, even if path-based filtering let it through."""

    if not isinstance(records, list) or not records:
        return False

    head = records[0]

    if not isinstance(head, dict):
        return False

    has_question = "question" in head
    has_prediction = ("result" in head) or ("predicted_answer" in head)
    has_gold = ("answer" in head) or ("gold_answer" in head)

    return has_question and has_prediction and has_gold


def discover_result_files(roots=("Data", "Benchmarks")):
    """Walk each root under the repo and return absolute paths of every file
    that looks like a per-question results file."""

    found = []

    for root in roots:

        root_abs = os.path.join(REPO_ROOT, root)

        if not os.path.isdir(root_abs):
            continue

        for dirpath, dirnames, filenames in os.walk(root_abs):

            dirnames[:] = [
                d for d in dirnames
                if d not in _SKIP_DIRS and not d.startswith("ChromaDB-")
            ]

            for fn in filenames:

                if not (fn.endswith(".json") or fn.endswith(".jsonl")):
                    continue

                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, REPO_ROOT)

                if _is_skip_path(rel):
                    continue

                try:

                    with open(full, "r", encoding="utf-8") as f:
                        data = json.load(f)

                except Exception:
                    continue

                if _looks_like_result_file(data):
                    found.append(full)

    return found


def evaluate_all_results(roots=("Data", "Benchmarks")):
    """Discover every per-question results file under the given roots and
    evaluate each, saving metrics to the canonical Evaluation/Metrics/... tree.
    Returns a (succeeded, failed) tuple of file lists."""

    files = discover_result_files(roots)

    print(
        colored(
            f"Found {len(files)} result files to evaluate under "
            f"{list(roots)}.", "cyan"))

    succeeded, failed = [], []

    for fp in files:

        try:

            evaluate_single_file(fp)
            succeeded.append(fp)

        except Exception as e:

            print(colored(f"FAIL {fp}: {e}", "red"))
            failed.append((fp, str(e)))

    print(
        colored(
            f"\nDone. ok={len(succeeded)} fail={len(failed)} total={len(files)}",
            "cyan"))

    return succeeded, failed


# =========================================================
# Entrypoint
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Compute evaluation metrics for one results file or for "
        "every result file under Data/ and Benchmarks/.")
    parser.add_argument("--all",
                        action="store_true",
                        help="Evaluate every per-question result file under "
                        "Data/ and Benchmarks/.")
    parser.add_argument("--file",
                        default=None,
                        help="Path to a single results file (overrides the "
                        "default FILE_PATH).")
    args = parser.parse_args()

    if args.all:
        evaluate_all_results()
    else:
        evaluate_single_file(args.file or FILE_PATH)
