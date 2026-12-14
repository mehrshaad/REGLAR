"""Does irrelevant retrieved context distract the reader?

The observational signal is confounded: questions that retrieve more documents
tend to be harder, so "more docs -> lower EM" could be difficulty, not
distraction. This holds the question AND the retrieval fixed and varies only
what the reader is shown:

  A_all_retrieved   every retrieved document (what we do today)
  B_gold_only       only the gold supporting documents (oracle upper bound —
                    not a deployable method, it measures the cost of noise)
  C_top3_similar    the 3 documents most similar to the question, by the same
                    embedder used for retrieval (a deployable filter)

Restricted to questions where retrieval already found ALL gold documents, so
every condition contains the full evidence and any difference is attributable
to the surrounding noise rather than to missing information.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "Evaluation"))

import numpy as np
from tqdm import tqdm

from evaluation_utils import exact_match, f1_score, normalize_text


def gold_titles(row):
    sf = row.get("supporting_facts")
    out = set()
    if isinstance(sf, dict):
        for t in sf.get("title", []):
            out.add(normalize_text(str(t)))
    elif isinstance(sf, list):
        for it in sf:
            if isinstance(it, (list, tuple)) and it:
                out.add(normalize_text(str(it[0])))
    return {t for t in out if t}


def fmt(docs):
    parts = []
    for i, d in enumerate(docs):
        parts.append(f"[Document {i+1} - Title: {d.get('title','?')}]")
        parts.append(f"Content: {d.get('content','')}")
        parts.append("")
    return "\n".join(parts).strip() or "No relevant context found."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="2WikiMultihopQA")
    ap.add_argument("--mode", default="recursive_labeled_rag_dconv")
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    from config import CHROMADB_MAP, LLM_MAP
    from openai import OpenAI
    from sentence_transformers import SentenceTransformer

    path = (f"Data/{args.dataset}/Results_500_seed42/{args.mode}/"
            f"openrouter_gpt-4.1-mini.jsonl")
    rows = json.load(open(path))

    sel = []
    for r in rows:
        gt = gold_titles(r)
        docs = (r.get("retrieval_context") or {}).get("source_documents") or []
        seen, uniq = set(), []
        for d in docs:
            t = normalize_text(str(d.get("title", "")))
            if t and t not in seen:
                seen.add(t)
                uniq.append(d)
        # full gold coverage AND some noise present, else conditions coincide
        if gt and gt <= seen and len(uniq) > len(gt):
            sel.append((r, gt, uniq))
    sel = sel[: args.limit]
    print(f"{args.dataset}: {len(sel)} questions with full gold coverage + noise")

    model = SentenceTransformer(CHROMADB_MAP["embedding_model"])
    client = OpenAI(api_key=LLM_MAP["openrouter"]["api_keys"][0],
                    base_url="https://openrouter.ai/api/v1")
    tmpl = open("Prompts/RAG/prompt.txt").read()

    def ask(prompt):
        try:
            r = client.chat.completions.create(
                model="openai/gpt-4.1-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=LLM_MAP["max_tokens"],
                temperature=LLM_MAP["temperature"])
            return (r.choices[0].message.content or "").strip()
        except Exception as e:
            return f"Error: {str(e)[:60]}"

    conditions = {}
    for cond in ("A_all_retrieved", "B_gold_only", "C_top3_similar"):
        preds = [None] * len(sel)
        bar = tqdm(total=len(sel), desc=cond, ncols=90, file=sys.stdout,
                   mininterval=1.0)

        def work(i):
            r, gt, uniq = sel[i]
            if cond == "A_all_retrieved":
                docs = uniq
            elif cond == "B_gold_only":
                docs = [d for d in uniq
                        if normalize_text(str(d.get("title", ""))) in gt]
            else:
                qv = model.encode([r["question"]], convert_to_numpy=True,
                                  normalize_embeddings=True)[0]
                dv = model.encode([d.get("content", "") for d in uniq],
                                  convert_to_numpy=True,
                                  normalize_embeddings=True)
                order = np.argsort(-(dv @ qv))[:3]
                docs = [uniq[j] for j in sorted(order)]
            preds[i] = ask(tmpl.replace("{context}", fmt(docs))
                           .replace("{question}", r["question"]))
            bar.update(1)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(work, range(len(sel))))
        bar.close()

        em = f1 = 0.0
        for (r, _, _), p in zip(sel, preds):
            g = [r.get("answer", "")] + list(r.get("answer_aliases") or [])
            g = [x for x in g if x]
            em += max((exact_match(p, x) for x in g), default=0)
            f1 += max((f1_score(p, x) for x in g), default=0.0)
        n = len(sel)
        conditions[cond] = (em / n, f1 / n)
        print(f"  {cond:<18} EM={em/n:.3f}  F1={f1/n:.3f}", flush=True)

    a = conditions["A_all_retrieved"]
    print(f"\n{'condition':<18}{'EM':>8}{'F1':>8}{'dEM vs A':>10}")
    for c, (em, f1) in conditions.items():
        print(f"{c:<18}{em:>8.3f}{f1:>8.3f}{em-a[0]:>+10.3f}")


if __name__ == "__main__":
    main()
