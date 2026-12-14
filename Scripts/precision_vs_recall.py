"""Is our margin over WebRAG explained by context precision, or by which
documents we pick?

Setup: on HotpotQA, WebRAG reaches 0.934 gold coverage against our 0.718 — its
retrieval is strictly better — yet it scores LOWER EM. Restricting to the 282
questions where BOTH methods retrieved every gold document, so the reader has
the full evidence either way, we still beat it by +0.128 EM (p=0.0002). The
only remaining difference is context size: 7.8 documents against 27.5.

That is consistent with two different stories, and they have different
implications for the paper:

  NOISE     the reader degrades as irrelevant context grows. Any method would
            gain by trimming, and our advantage is really "we retrieve less".
  SELECTION the specific documents entity-closure picks are better than a
            same-sized slice of WebRAG's, so the advantage is in what we
            choose, not how much.

Conditions, all on the same 282 questions with the same reader and prompt:

  W_full        WebRAG's full context (~27.5 docs)          — as it runs today
  W_trim_dense  WebRAG's context cut to 8 by dense similarity to the question
  W_trim_rand   WebRAG's context cut to 8 at random (seeded)
  C_full        our context (~7.8 docs)                     — as it runs today

W_trim_dense approaching C_full means NOISE. W_trim_dense staying well below it
means SELECTION. W_trim_rand separates "any 8 documents" from "the right 8".
"""

import argparse
import glob
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "Evaluation"))
sys.path.insert(0, os.path.join(REPO, "Scripts"))

import numpy as np
from tqdm import tqdm

from evaluation_utils import exact_match, f1_score, normalize_text
from final_table import gold_titles, load, boot


def docs_of(r):
    rc = r.get("retrieval_context") or {}
    docs = rc.get("source_documents") or rc.get("retrieved_contexts") or []
    seen, out = set(), []
    for d in docs:
        if not isinstance(d, dict):
            continue
        t = normalize_text(str(d.get("title", "")))
        if t and t not in seen:
            seen.add(t)
            out.append(d)
    return out


def fmt(docs):
    parts = []
    for i, d in enumerate(docs):
        parts.append(f"[Document {i+1} - Title: {d.get('title','?')}]")
        parts.append(f"Content: {d.get('content','')}")
        parts.append("")
    return "\n".join(parts).strip() or "No relevant context found."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trim", type=int, default=8,
                    help="target context size, matched to ours")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    from config import CHROMADB_MAP, LLM_MAP
    from openai import OpenAI
    from sentence_transformers import SentenceTransformer

    web = load(glob.glob(f"{REPO}/Benchmarks/WebRAG/hotpot/*loose*.json")[0])
    conv = load(f"{REPO}/Results_prefix_archive/HotpotQA_prefixfix/"
                f"recursive_labeled_rag_dconv/openrouter_gpt-4.1-mini.jsonl")
    wi = {r.get("qid", r.get("id")): r for r in web}
    ci = {r.get("qid", r.get("id")): r for r in conv}

    sel = []
    for q, w in wi.items():
        c = ci.get(q)
        if not c:
            continue
        gt = gold_titles(w)
        wt = {normalize_text(str(d.get("title", ""))) for d in docs_of(w)}
        ct = {normalize_text(str(d.get("title", ""))) for d in docs_of(c)}
        if gt and gt <= wt and gt <= ct:
            sel.append((q, w, c))
    print(f"matched set: {len(sel)} questions with full gold coverage in both")

    model = SentenceTransformer(CHROMADB_MAP["embedding_model"])
    client = OpenAI(api_key=LLM_MAP["openrouter"]["api_keys"][0],
                    base_url="https://openrouter.ai/api/v1")
    tmpl = open(f"{REPO}/Prompts/RAG/prompt.txt").read()

    def ask(prompt):
        for _ in range(3):
            try:
                r = client.chat.completions.create(
                    model="openai/gpt-4.1-mini",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=LLM_MAP["max_tokens"],
                    temperature=LLM_MAP["temperature"])
                return (r.choices[0].message.content or "").strip()
            except Exception as e:
                err = str(e)[:80]
        return f"Error: {err}"

    def score_preds(preds):
        em = f1 = 0.0
        per_q = {}
        for (q, w, _), p in zip(sel, preds):
            g = [w.get("answer", "")] + list(w.get("answer_aliases") or [])
            g = [x for x in g if x]
            e = max((exact_match(p, x) for x in g), default=0)
            em += e
            f1 += max((f1_score(p, x) for x in g), default=0.0)
            per_q[q] = e
        return em / len(sel), f1 / len(sel), per_q

    # Embed BEFORE the thread pool. Calling SentenceTransformer.encode from
    # worker threads segfaults the process with no traceback (same torch
    # threading issue that took out faiss earlier), so the pool below does
    # network calls only.
    trim_dense = []
    for q, w, c in tqdm(sel, desc="ranking", ncols=90, file=sys.stdout,
                        mininterval=1.0):
        d = docs_of(w)
        qv = model.encode([w["question"]], convert_to_numpy=True,
                          normalize_embeddings=True)[0]
        dv = model.encode([x.get("content", "") for x in d],
                          convert_to_numpy=True, normalize_embeddings=True)
        order = np.argsort(-(dv @ qv))[: args.trim]
        trim_dense.append([d[j] for j in sorted(order)])

    out = {}
    for cond in ("W_full", "W_trim_dense", "W_trim_rand", "C_full"):
        preds = [None] * len(sel)
        bar = tqdm(total=len(sel), desc=cond, ncols=90, file=sys.stdout,
                   mininterval=1.0)

        def work(i):
            q, w, c = sel[i]
            if cond == "C_full":
                docs = docs_of(c)
            elif cond == "W_full":
                docs = docs_of(w)
            else:
                d = docs_of(w)
                if cond == "W_trim_rand":
                    rnd = random.Random(42 + i)
                    docs = rnd.sample(d, min(args.trim, len(d)))
                else:
                    docs = trim_dense[i]
            preds[i] = ask(tmpl.replace("{context}", fmt(docs))
                           .replace("{question}", w["question"]))
            bar.update(1)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(work, range(len(sel))))
        bar.close()
        em, f1, per_q = score_preds(preds)
        out[cond] = {"em": em, "f1": f1, "per_q": per_q}
        print(f"  {cond:<14} EM={em:.3f} F1={f1:.3f}", flush=True)

    print(f"\n{'condition':<16}{'EM':>8}{'F1':>8}")
    for c, v in out.items():
        print(f"{c:<16}{v['em']:>8.3f}{v['f1']:>8.3f}")

    print("\npaired bootstrap:")
    for a, b, lbl in [("W_full", "W_trim_dense", "trimming WebRAG to 8"),
                      ("W_trim_dense", "C_full", "ours vs trimmed WebRAG"),
                      ("W_trim_rand", "W_trim_dense", "similarity vs random 8"),
                      ("W_full", "C_full", "ours vs full WebRAG")]:
        r = boot(out[a]["per_q"], out[b]["per_q"])
        if r:
            o, lo, hi, p = r
            sig = ("***" if p < 0.001 else "**" if p < 0.01
                   else "*" if p < 0.05 else "ns")
            print(f"  {lbl:<26}{o:>+8.3f}  [{lo:>+6.3f},{hi:>+6.3f}]  "
                  f"p={p:.4f} {sig}")

    json.dump({k: {"em": v["em"], "f1": v["f1"]} for k, v in out.items()},
              open(f"{REPO}/Evaluation/precision_vs_recall.json", "w"), indent=2)


if __name__ == "__main__":
    main()
