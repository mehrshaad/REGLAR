"""Swap the reader without re-running retrieval.

Ali's observation (2026-08-15): every saved run already stores the exact string
that was handed to the reader (`retrieval_context.context_used`), so testing a
new reader does not require executing the pipeline again. Replay costs ONE LLM
call per question instead of the 2-5 the pipeline makes, needs no ChromaDB, no
embedder and no worker processes — the qwen3-8b sweep was taking ~30-70 min per
job largely on memory pressure from those.

WHY THIS IS FAITHFUL, not an approximation:

  Retrieval does not depend on the reader. Entity extraction is pinned to
  gpt-4.1-mini for every run (config.py ENTITY_EXTRACTION_MAP), so switching
  --llm-model changes only who answers. Measured: 2Wiki CONV under
  gpt-4.1-mini vs qwen3-8b retrieved identical document sets on 82.6% of
  questions — and two runs of the SAME reader agree on only 83-86% (MuSiQue
  85.8% / 85.4%, 2Wiki 83.4%). The cross-reader difference is entirely
  pipeline nondeterminism, not a reader effect.

  Replay is in fact the CLEANER experiment: it holds retrieval fixed, removing
  that ~15% nondeterminism as a confound, so a reader difference is attributable
  to the reader alone.

WHERE IT DOES NOT APPLY:

  IRCoT interleaves retrieval with generation — the reader decides what to
  retrieve next, so its context cannot be replayed and it must be run
  end-to-end. Non-LLM retrievers (BM25, BM25+Rerank, Dense, WebRAG) are
  reader-independent by construction and replay exactly.

    python Scripts/replay_reader.py --reader qwen/qwen3-8b
    python Scripts/replay_reader.py --reader openai/gpt-4.1-mini --validate
"""

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "Evaluation"))
sys.path.insert(0, os.path.join(REPO, "Scripts"))

from tqdm import tqdm

from final_table import load, score

DS = [("2WikiMultihopQA", "2wiki"), ("HotpotQA", "hotpot"),
      ("MuSiQue", "musique")]
MODES = ["labeled_rag", "recursive_labeled_rag_dconv"]
DS_KEY = dict(DS)

# Benchmarks store retrieved documents but no `context_used`, so their context
# is rebuilt exactly as Benchmarks/func.py Generator._build_prompt does:
# " ".join(content), no titles, no separators. Reproducing that byte-for-byte
# is what makes the replayed number comparable to the original run.
BENCHES = ["BM25", "BM25_Rerank", "DenseRAG", "WebRAG"]


def bench_context(row):
    rc = row.get("retrieval_context") or {}
    docs = rc.get("retrieved_contexts") or rc.get("source_documents") or []
    return " ".join(d["content"] if isinstance(d, dict) else str(d)
                    for d in docs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", required=True)
    ap.add_argument("--source", default="openai/gpt-4.1-mini",
                    help="whose saved contexts to replay")
    ap.add_argument("--datasets", default="2WikiMultihopQA,HotpotQA,MuSiQue")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--benchmarks", action="store_true",
                    help="replay the retrieval-only benchmarks instead of the "
                         "REGLAR modes")
    ap.add_argument("--validate", action="store_true",
                    help="replay the SOURCE reader on its own contexts; EM "
                         "should reproduce the original run")
    args = ap.parse_args()

    from config import LLM_MAP
    from openai import OpenAI

    client = OpenAI(api_key=LLM_MAP["openrouter"]["api_keys"][0],
                    base_url="https://openrouter.ai/api/v1")
    tmpl = open(os.path.join(REPO, "Prompts/RAG/prompt.txt"),
                encoding="utf-8").read()
    src_name = args.source.split("/")[-1].split(":")[0].lower()
    tgt_name = args.reader.split("/")[-1].split(":")[0].lower()

    def ask(prompt):
        err = "unknown"
        for _ in range(4):
            try:
                r = client.chat.completions.create(
                    model=args.reader,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=LLM_MAP["max_tokens"],
                    temperature=LLM_MAP["temperature"])
                return (r.choices[0].message.content or "").strip()
            except Exception as e:
                err = str(e)[:80]
        return f"Error: {err}"

    summary = {}

    def replay(rows, ctx_of, label, out_path):
        """Ask the target reader the same question over the same context."""
        if os.path.exists(out_path) and not args.validate:
            print(f"{label}: exists, skipping")
            return
        if args.limit:
            rows = rows[: args.limit]
        preds = [None] * len(rows)
        bar = tqdm(total=len(rows), desc=label, ncols=90, file=sys.stdout,
                   mininterval=1.0)

        def work(i):
            preds[i] = ask(tmpl.replace("{context}", ctx_of(rows[i]))
                           .replace("{question}", rows[i]["question"]))
            bar.update(1)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(work, range(len(rows))))
        bar.close()

        new_rows = []
        for r, p in zip(rows, preds):
            q = dict(r)
            q["result"] = p
            q["llm_model"] = args.reader
            q["replayed_from"] = args.source
            new_rows.append(q)

        s_old, s_new = score(rows), score(new_rows)
        errs = sum(1 for p in preds if str(p).startswith("Error:"))
        summary[label] = (s_old["em"], s_new["em"])
        print(f"  {label}: source EM {s_old['em']:.3f} -> {tgt_name} EM "
              f"{s_new['em']:.3f} (F1 {s_new['f1']:.3f}, errors {errs})",
              flush=True)
        if not args.validate:
            json.dump(new_rows, open(out_path, "w", encoding="utf-8"),
                      indent=2, ensure_ascii=False)

    for ds in args.datasets.split(","):
        if args.benchmarks:
            for bench in BENCHES:
                d = f"{REPO}/Benchmarks/{bench}/{DS_KEY[ds]}"
                for src in sorted(glob.glob(f"{d}/*500_seed42*.json")):
                    base = os.path.basename(src)
                    if not base.startswith(f"openrouter_{src_name}_"):
                        continue
                    rows = load(src)
                    if not rows:
                        continue
                    out = os.path.join(d, base.replace(
                        f"openrouter_{src_name}_",
                        f"openrouter_{tgt_name}_", 1))
                    replay(rows, bench_context, f"{ds}/{bench}", out)
            continue

        for mode in args.modes.split(","):
            src = (f"{REPO}/Data/{ds}/Results_500_seed42/{mode}/"
                   f"openrouter_{src_name}.jsonl")
            rows = load(src)
            if not rows:
                print(f"{ds}/{mode}: no source run")
                continue
            rows = [r for r in rows
                    if (r.get("retrieval_context") or {}).get("context_used")]
            out = (f"{REPO}/Data/{ds}/Results_500_seed42/{mode}/"
                   f"openrouter_{tgt_name}.jsonl")
            replay(rows,
                   lambda r: (r["retrieval_context"] or {})["context_used"],
                   f"{ds}/{mode}", out)

    if args.validate:
        print("\nVALIDATION — replaying the source reader on its own contexts.")
        print("EM should land within run-to-run noise of the original:")
        for k, (a, b) in summary.items():
            print(f"  {k:<48} {a:.3f} -> {b:.3f}  (delta {b-a:+.3f})")


if __name__ == "__main__":
    main()
