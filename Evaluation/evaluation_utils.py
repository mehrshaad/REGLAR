import re
import string
from collections import Counter
from typing import List, Tuple

import numpy as np


def normalize_text(text: str) -> str:
    """
    Normalize text by removing punctuation, converting to lowercase,
    and removing extra whitespace.
    """
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Convert to lowercase
    text = text.lower()
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize(text: str) -> List[str]:
    """
    Simple tokenization by splitting on whitespace after normalization.
    """
    normalized = normalize_text(text)
    return normalized.split()


def exact_match(prediction: str, ground_truth: str) -> float:
    """
    Calculate Exact Match score between prediction and ground truth.
    
    Args:
        prediction: The predicted answer
        ground_truth: The ground truth answer
        
    Returns:
        1.0 if exact match, 0.0 otherwise
    """
    pred_normalized = normalize_text(prediction)
    gt_normalized = normalize_text(ground_truth)

    return 1.0 if pred_normalized == gt_normalized else 0.0


def f1_score(prediction: str, ground_truth: str) -> float:
    """
    Calculate F1 score between prediction and ground truth based on token overlap.
    
    Args:
        prediction: The predicted answer
        ground_truth: The ground truth answer
        
    Returns:
        F1 score (float between 0 and 1)
    """
    pred_tokens = tokenize(prediction)
    gt_tokens = tokenize(ground_truth)

    # Handle empty cases
    if len(pred_tokens) == 0 and len(gt_tokens) == 0:
        return 1.0
    if len(pred_tokens) == 0 or len(gt_tokens) == 0:
        return 0.0

    # Count token frequencies
    pred_counter = Counter(pred_tokens)
    gt_counter = Counter(gt_tokens)

    # Calculate intersection (common tokens)
    common_tokens = pred_counter & gt_counter
    num_common = sum(common_tokens.values())

    # Calculate precision and recall
    precision = num_common / len(pred_tokens)
    recall = num_common / len(gt_tokens)

    # Calculate F1 score
    if precision + recall == 0:
        return 0.0

    f1 = 2 * precision * recall / (precision + recall)
    return f1


def evaluate_batch(predictions: List[str],
                   ground_truths: List[str]) -> Tuple[float, float]:
    """
    Evaluate a batch of predictions against ground truths.
    
    Args:
        predictions: List of predicted answers
        ground_truths: List of ground truth answers
        
    Returns:
        Tuple of (average_em, average_f1)
    """
    if len(predictions) != len(ground_truths):
        raise ValueError(
            "Number of predictions must match number of ground truths")

    em_scores = []
    f1_scores = []

    for pred, gt in zip(predictions, ground_truths):
        em_scores.append(exact_match(pred, gt))
        f1_scores.append(f1_score(pred, gt))

    avg_em = sum(em_scores) / len(em_scores)
    avg_f1 = sum(f1_scores) / len(f1_scores)

    return avg_em, avg_f1


def evaluate_single(prediction: str, ground_truth: str) -> Tuple[float, float]:
    """
    Evaluate a single prediction against ground truth.
    
    Args:
        prediction: The predicted answer
        ground_truth: The ground truth answer
        
    Returns:
        Tuple of (em_score, f1_score)
    """
    em = exact_match(prediction, ground_truth)
    f1 = f1_score(prediction, ground_truth)

    return em, f1


def recall_at_k(retrieved_docs, supporting_facts):
    """
    Compute Recall@K based on supporting fact titles.

    retrieved_docs:
        list[str] OR list[dict]

    supporting_facts:
        list[tuple] OR dict structure
    """

    if not supporting_facts:
        return 0.0

    supporting_titles = set()

    if isinstance(supporting_facts, dict):

        titles = supporting_facts.get("title", [])

        for t in titles:
            supporting_titles.add(normalize_text(str(t)))

    else:

        for sf in supporting_facts:

            if isinstance(sf, tuple):
                supporting_titles.add(normalize_text(sf[0]))

            elif isinstance(sf, dict):

                if "title" in sf:
                    supporting_titles.add(normalize_text(sf["title"]))

    if not supporting_titles:
        return 0.0

    retrieved_titles = set()

    for doc in retrieved_docs:

        # Structured document
        if isinstance(doc, dict):

            title = doc.get("title")

            if title:
                retrieved_titles.add(normalize_text(title))

        # Raw string fallback
        elif isinstance(doc, str):

            doc_lower = normalize_text(doc)

            for title in supporting_titles:

                if title in doc_lower:
                    retrieved_titles.add(title)

    hits = len(supporting_titles & retrieved_titles)

    return hits / len(supporting_titles)


def compute_metrics(results):

    metrics = {

        # QA
        "em": [],
        "f1": [],

        # Retrieval
        "recall@k": [],

        # Token usage
        "input_tokens": [],
        "output_tokens": [],
        "total_tokens": [],

        # Cost
        "input_cost": [],
        "output_cost": [],
        "total_cost": [],

        # Latency
        "latency": [],
    }

    for item in results:

        # =========================
        # QA Metrics
        # =========================

        # Standard MuSiQue scoring: EM/F1 = max over [gold_answer] + any
        # answer_aliases. Hotpot/2Wiki items have no aliases, so this is a
        # no-op for them (single-element gold list, same as before).
        gold_answers = [item["gold_answer"]
                       ] + list(item.get("gold_answer_aliases") or [])
        gold_answers = [g for g in gold_answers if g] or [item["gold_answer"]]

        em = max(
            exact_match(item["predicted_answer"], g) for g in gold_answers)

        f1 = max(f1_score(item["predicted_answer"], g) for g in gold_answers)

        metrics["em"].append(em)
        metrics["f1"].append(f1)

        # =========================
        # Retrieval Metrics
        # =========================

        recall = recall_at_k(item["retrieved_contexts"],
                             item.get("supporting_facts", []))

        metrics["recall@k"].append(recall)

        # =========================
        # Token Usage
        # =========================

        token_usage = item.get("token_usage", {})

        metrics["input_tokens"].append(token_usage.get("input_tokens", 0))

        metrics["output_tokens"].append(token_usage.get("output_tokens", 0))

        metrics["total_tokens"].append(token_usage.get("total_tokens", 0))

        # =========================
        # Cost
        # =========================

        cost = item.get("cost", {})

        metrics["input_cost"].append(cost.get("input_cost", 0))

        metrics["output_cost"].append(cost.get("output_cost", 0))

        metrics["total_cost"].append(cost.get("total_cost", 0))

        # =========================
        # Latency
        # =========================

        metrics["latency"].append(item.get("latency", 0))

    # =========================
    # Aggregate Metrics
    # =========================

    avg_latency = np.mean(metrics["latency"])

    aggregated = {

        # QA
        "em": float(np.mean(metrics["em"])),
        "f1": float(np.mean(metrics["f1"])),

        # Retrieval
        "recall@k": float(np.mean(metrics["recall@k"])),

        # Tokens
        "avg_input_tokens": float(np.mean(metrics["input_tokens"])),
        "avg_output_tokens": float(np.mean(metrics["output_tokens"])),
        "avg_total_tokens": float(np.mean(metrics["total_tokens"])),

        # Cost
        "avg_input_cost": float(np.mean(metrics["input_cost"])),
        "avg_output_cost": float(np.mean(metrics["output_cost"])),
        "avg_total_cost": float(np.mean(metrics["total_cost"])),
        "total_experiment_cost": float(np.sum(metrics["total_cost"])),

        # Latency
        "avg_latency": float(avg_latency),
        "questions_per_second":
        float(1 / avg_latency) if avg_latency > 0 else 0,
    }

    return aggregated
