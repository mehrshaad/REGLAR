"""Where does the unreachable evidence actually live, and what could reach it?

§9 established that most missing gold documents are never MENTIONED in the text
the closure retrieved, so entity-mention expansion cannot reach them. This asks
the follow-up: is there any other signal in the question or in the already
retrieved text that locates them?

For every missing gold document we test which channel would have surfaced it:

  C1 dense_on_question   - top-K dense retrieval on the raw question
  C2 dense_on_q_plus_ctx - dense on question + retrieved text (a cheap stand-in
                           for a reformulated follow-up query)
  C3 bm25_on_question    - lexical retrieval on the raw question
  C4 gold_title_in_q     - the document's title words already appear in the
                           question (so it was findable from the start)
  C5 none_of_these       - no tested channel reaches it

This distinguishes "our expansion mechanism is too narrow" (some channel works)
from "the evidence is genuinely unlocatable at this step" (nothing works), which
is what decides whether a fix exists.

Retrieval only — no LLM calls.
"""

import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Evaluation"))

import numpy as np
from rank_bm25 import BM25Okapi

from config import CHROMADB_MAP
from evaluation_utils import normalize_text

TOP_K = 20
PROBES = {
    "MuSiQue": "/tmp/cmp/MuSiQue_probe.jsonl",
    "HotpotQA": "/tmp/cmp/HotpotQA_probe.jsonl",
}


def norm(s):
    s = normalize_text(str(s or ""))
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


def bare(title):
    return norm(re.sub(r"\(.*?\)", " ", str(title)))


def gold_titles(row):
    sf = row.get("supporting_facts")
    out = set()
    if isinstance(sf, dict):
        for t in sf.get("title", []):
            out.add(str(t))
    elif isinstance(sf, list):
        for it in sf:
            if isinstance(it, (list, tuple)) and it:
                out.add(str(it[0]))
            elif isinstance(it, str):
                out.add(it)
    return {t for t in out if str(t).strip()}


def main():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(CHROMADB_MAP["embedding_model"])

    for dataset, probe_path in PROBES.items():
        if not os.path.exists(probe_path):
            print(f"{dataset}: no probe file")
            continue

        corpus = json.load(open(CHROMADB_MAP["data_file"](dataset)))
        titles, texts = [], []
        for rec in corpus:
            for t, tx in rec.items():
                titles.append(t)
                texts.append(tx)
        key_of = {bare(t): i for i, t in enumerate(titles)}

        print(f"\n{'='*78}\n{dataset}: embedding {len(texts):,} docs\n{'='*78}")
        emb = model.encode(texts, batch_size=256, convert_to_numpy=True,
                           show_progress_bar=False, normalize_embeddings=True)
        bm25 = BM25Okapi([t.lower().split() for t in texts])

        rows = json.load(open(probe_path))
        verdicts = Counter()
        by_type = defaultdict(Counter)
        examples = defaultdict(list)

        for row in rows:
            rc = row.get("retrieval_context") or {}
            docs = rc.get("source_documents") or []
            got = {norm(d.get("title", "")) for d in docs if d.get("title")}
            ctx = " ".join(str(d.get("content", "")) for d in docs)
            if not ctx:
                continue
            missing = [g for g in gold_titles(row)
                       if norm(g) not in got and bare(g) not in got]
            if not missing:
                continue

            q = row.get("question", "")
            qn = norm(q)
            qv = model.encode([q], convert_to_numpy=True,
                              normalize_embeddings=True)[0]
            qcv = model.encode([q + " " + ctx[:2000]], convert_to_numpy=True,
                               normalize_embeddings=True)[0]
            d_q = set(np.argsort(-(emb @ qv))[:TOP_K].tolist())
            d_qc = set(np.argsort(-(emb @ qcv))[:TOP_K].tolist())
            b_q = set(np.argsort(-bm25.get_scores(q.lower().split()))[:TOP_K].tolist())

            for gt in missing:
                idx = key_of.get(bare(gt))
                if idx is None:
                    verdicts["not_in_corpus"] += 1
                    continue
                toks = [w for w in bare(gt).split() if len(w) > 3]
                in_q = bool(toks) and all(w in qn for w in toks)

                if in_q:
                    v = "C4_title_words_in_question"
                elif idx in d_q:
                    v = "C1_dense_on_question"
                elif idx in d_qc:
                    v = "C2_dense_on_q_plus_ctx"
                elif idx in b_q:
                    v = "C3_bm25_on_question"
                else:
                    v = "C5_none_of_these"
                verdicts[v] += 1
                by_type[row.get("type", "?")][v] += 1
                if len(examples[v]) < 3:
                    examples[v].append((q[:72], gt))

        tot = sum(verdicts.values())
        print(f"\n{tot} missing gold documents, by best channel that reaches "
              f"them (top-{TOP_K}):")
        for v in ["C4_title_words_in_question", "C1_dense_on_question",
                  "C2_dense_on_q_plus_ctx", "C3_bm25_on_question",
                  "C5_none_of_these", "not_in_corpus"]:
            if verdicts[v]:
                print(f"  {v:<30}{verdicts[v]:>5}  ({100*verdicts[v]/tot:>5.1f}%)")

        recoverable = tot - verdicts["C5_none_of_these"] - verdicts["not_in_corpus"]
        print(f"\n  REACHABLE BY SOME TESTED CHANNEL: {recoverable}/{tot} "
              f"({100*recoverable/tot:.1f}%)")

        print(f"\n  {'type':<12}" + "".join(f"{c:>10}" for c in
              ["C4_inQ", "C1_dense", "C2_d+ctx", "C3_bm25", "C5_none"]))
        for t in sorted(by_type):
            c = by_type[t]
            print(f"  {t:<12}" + "".join(f"{c[k]:>10}" for k in
                  ["C4_title_words_in_question", "C1_dense_on_question",
                   "C2_dense_on_q_plus_ctx", "C3_bm25_on_question",
                   "C5_none_of_these"]))

        for v in ["C1_dense_on_question", "C2_dense_on_q_plus_ctx",
                  "C5_none_of_these"]:
            if examples[v]:
                print(f"\n  --- {v} ---")
                for q, t in examples[v]:
                    print(f"    missing={t!r}\n      Q: {q}")


if __name__ == "__main__":
    main()
