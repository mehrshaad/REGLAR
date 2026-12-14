"""RAG-quality metrics built on top of DeepEval.

These complement the lexical / operational metrics in
``evaluation_utils.compute_metrics`` (EM, F1, Recall@K, latency, tokens, cost)
by judging *how well the retrieval and generation actually serve the answer*:

  - faithfulness:          is the answer supported by the retrieved context?
                           (catches hallucination)
  - answer_relevancy:      does the answer address the question that was asked?
  - contextual_precision:  do the relevant chunks rank higher than the noise?
  - contextual_recall:     does the retrieved context cover the gold answer?
  - contextual_relevancy:  is the retrieved context on-topic for the question?

All judge calls are routed through OpenRouter via a ``DeepEvalBaseLLM``
wrapper, using the provider / model / key configured in
``config.METRICS_MAP['rag_judge']``. Override there, not in this file.

Cost note: each judged item triggers up to five LLM calls (one per metric).
Use ``METRICS_MAP['rag_judge']['sample_size']`` for dry runs before paying
for a full sweep.
"""

from __future__ import annotations

import os
import sys
from statistics import mean
from typing import Any, Dict, List, Optional

from tqdm.auto import tqdm

# Make the project root importable so this file can pull from config.py
# regardless of which directory python was invoked from.
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import LLM_MAP, METRICS_MAP  # noqa: E402

try:
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        ContextualRelevancyMetric,
        FaithfulnessMetric,
    )
    from deepeval.models.base_model import DeepEvalBaseLLM
    from deepeval.test_case import LLMTestCase
    _DEEPEVAL_AVAILABLE = True
except ImportError:  # pragma: no cover - environment without deepeval
    _DEEPEVAL_AVAILABLE = False
    DeepEvalBaseLLM = object  # type: ignore[assignment,misc]


# Order matters for the printed report — generation-side metrics first,
# retrieval-side metrics after.
_METRIC_SPECS = (
    ("faithfulness", "FaithfulnessMetric"),
    ("answer_relevancy", "AnswerRelevancyMetric"),
    ("contextual_precision", "ContextualPrecisionMetric"),
    ("contextual_recall", "ContextualRecallMetric"),
    ("contextual_relevancy", "ContextualRelevancyMetric"),
)


# ---------------------------------------------------------------------------
# OpenRouter-backed DeepEval judge
# ---------------------------------------------------------------------------


class _OpenRouterJudge(DeepEvalBaseLLM):
    """DeepEval judge that calls OpenRouter via its OpenAI-compatible API."""

    def __init__(self, model: str, api_key: str, base_url: str):
        from openai import OpenAI
        self._model = model
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def load_model(self):
        return self._client

    def generate(self, prompt: str) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
        )
        return (resp.choices[0].message.content or "")

    async def a_generate(self, prompt: str) -> str:
        # DeepEval offers an async path; we keep it sync — metrics are
        # instantiated with async_mode=False below, so this is only a fallback.
        return self.generate(prompt)

    def get_model_name(self) -> str:
        return self._model


def _build_judge() -> Optional[_OpenRouterJudge]:
    """Construct the judge from ``METRICS_MAP``; return ``None`` if unusable."""
    if not _DEEPEVAL_AVAILABLE:
        return None
    cfg = METRICS_MAP["rag_judge"]
    provider = cfg["provider"]
    api_keys = LLM_MAP.get(provider, {}).get("api_keys") or []
    if not api_keys:
        return None
    return _OpenRouterJudge(
        model=cfg["model"],
        api_key=api_keys[0],
        base_url=cfg.get("base_url", "https://openrouter.ai/api/v1"),
    )


# ---------------------------------------------------------------------------
# Result-item -> LLMTestCase conversion
# ---------------------------------------------------------------------------


def _extract_context_texts(item: Dict[str, Any]) -> List[str]:
    """Pull retrieved-chunk *texts* (not just titles) from a result item.

    Tries the explicit ``retrieved_context_texts`` key first; falls back to
    the raw ``retrieval_context.source_documents[].content`` shape that
    ``LabelRAG.run`` emits.
    """
    explicit = item.get("retrieved_context_texts")
    if explicit:
        return [str(t) for t in explicit if t]

    raw = item.get("retrieval_context") or {}
    if not isinstance(raw, dict):
        return []

    out: List[str] = []
    for doc in raw.get("source_documents", []) or []:
        if isinstance(doc, dict):
            content = doc.get("content") or doc.get("text") or ""
            if content:
                out.append(str(content))
        elif isinstance(doc, str):
            out.append(doc)
    return out


def _build_test_case(item: Dict[str, Any]):
    """Build a DeepEval ``LLMTestCase`` or return ``None`` if data is missing."""
    contexts = _extract_context_texts(item)
    question = item.get("question") or ""
    if not contexts or not question:
        return None

    return LLMTestCase(
        input=question,
        actual_output=str(item.get("predicted_answer", "") or ""),
        expected_output=str(item.get("gold_answer", "") or ""),
        retrieval_context=contexts,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def compute_rag_metrics(results: List[Dict[str, Any]]) -> Dict[str, float]:
    """Score a list of normalized result items with DeepEval's RAG metrics.

    Pulls every knob (judge provider / model / threshold / sample_size) from
    ``config.METRICS_MAP['rag_judge']`` — edit there to change behaviour.

    Returns ``{ "rag_faithfulness": mean, ..., "rag_num_judged": k }`` or
    ``{}`` if DeepEval is unavailable, no API key is configured, or no items
    were judgeable.
    """
    # Filter the metric list by the per-metric flags in METRICS_MAP['enabled'].
    # Missing flags default to True so adding a new metric here without
    # touching config remains backwards-compatible.
    enabled = METRICS_MAP.get("enabled", {})
    active_specs = [(name, cls_name) for name, cls_name in _METRIC_SPECS
                    if enabled.get(f"rag_{name}", True)]
    if not active_specs:
        return {}

    judge = _build_judge()
    if judge is None:
        return {}

    cfg = METRICS_MAP["rag_judge"]
    threshold = cfg.get("threshold", 0.5)
    sample_size = cfg.get("sample_size")

    items = results if sample_size is None else results[:sample_size]
    test_cases = [
        tc for tc in (_build_test_case(it) for it in items) if tc is not None
    ]
    if not test_cases:
        return {}

    metric_kwargs: Dict[str, Any] = {
        "threshold": threshold,
        "model": judge,
        "include_reason": False,
        "async_mode": False,
    }

    metric_classes = {
        "FaithfulnessMetric": FaithfulnessMetric,
        "AnswerRelevancyMetric": AnswerRelevancyMetric,
        "ContextualPrecisionMetric": ContextualPrecisionMetric,
        "ContextualRecallMetric": ContextualRecallMetric,
        "ContextualRelevancyMetric": ContextualRelevancyMetric,
    }

    scores: Dict[str, List[float]] = {name: [] for name, _ in active_specs}
    # One tqdm tick per fully-judged test case (1–5 LLM calls each, depending
    # on which rag_* flags are enabled). `file=sys.stderr` keeps the bar on
    # stderr while DeepEval's own status writes go to stdout/logging — so
    # the two streams interleave instead of stomping on each other.
    progress = tqdm(
        test_cases,
        desc=f"RAG metrics (DeepEval, {len(active_specs)}/item)",
        total=len(test_cases),
        dynamic_ncols=True,
        file=sys.stderr,
    )

    for tc in progress:
        for name, metric_cls_name in active_specs:
            try:
                metric = metric_classes[metric_cls_name](**metric_kwargs)
                metric.measure(tc)
                if metric.score is not None:
                    scores[name].append(float(metric.score))
            except Exception:
                # One bad item must not abort the whole sweep — DeepEval
                # raises on judge timeouts, malformed JSON, rate limits, etc.
                continue

    aggregated: Dict[str, float] = {
        f"rag_{name}": (mean(values) if values else float("nan"))
        for name, values in scores.items()
    }
    aggregated["rag_num_judged"] = float(len(test_cases))
    return aggregated