"""Targeted retest of the two label-retrieval fixes.

WARNING — THIS MEASURES AN UPPER BOUND, NOT A NET EFFECT.

Selection here is "answered wrong AND missing gold", so every selected question
starts at EM 0 and the `broke` counter below can never fire. Read a zero there
as arithmetic, not as evidence of no regression. The full re-run found the
fixes cost 28 MuSiQue questions while gaining 15 (PAPER_NOTES §21) — a
regression this script is structurally incapable of seeing. Use it to size the
upside cheaply; use a full run to decide whether to keep a change.

Runs ONLY the questions the fixes can affect — those that answered wrong AND
were missing at least one gold document — instead of the full 1500.

Compares against the same questions' previous results:
  gold coverage  (the direct target of both fixes)
  EM / F1        (whether recovered evidence converts to answers)
  per-question flips

Fixes under test:
  1. reverse containment  — "Orhan Gazi" now matches the title "orhan"
  2. fair-share cropping  — a generic entity ("Robert" -> 507 chunks) can no
     longer consume the whole budget and evict a precise entity's document
"""

import argparse
import json
import os
import re
import sys
import unicodedata
from collections import Counter

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "Evaluation"))

import numpy as np
from tqdm import tqdm

from evaluation_utils import exact_match, f1_score, normalize_text
from LabelRAG import LabelRAG
from EntityExtraction import EntityExtractionAgent


def norm(s):
    s = normalize_text(str(s or ""))
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


def gold_titles(row):
    sf = row.get("supporting_facts")
    out = set()
    if isinstance(sf, dict):
        for t in sf.get("title", []):
            out.add(norm(str(t)))
    elif isinstance(sf, list):
        for it in sf:
            if isinstance(it, (list, tuple)) and it:
                out.add(norm(str(it[0])))
    return {t for t in out if t}


def score_row(pred, row):
    golds = [row.get("answer", "")] + list(row.get("answer_aliases") or [])
    golds = [g for g in golds if g]
    return (max((exact_match(pred, g) for g in golds), default=0),
            max((f1_score(pred, g) for g in golds), default=0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="2WikiMultihopQA,HotpotQA,MuSiQue")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    summary = {}
    for ds in args.datasets.split(","):
        old_path = (f"{REPO}/Data/{ds}/Results_500_seed42/"
                    f"recursive_labeled_rag_dconv/openrouter_gpt-4.1-mini.jsonl")
        rows = {r.get("qid"): r for r in json.load(open(old_path))}
        target_file = f"/tmp/target_{ds}.json"
        if not os.path.exists(target_file):
            print(f"{ds}: no target set")
            continue
        ids = json.load(open(target_file))
        if args.limit:
            ids = ids[: args.limit]

        agent = LabelRAG(dataset=ds, llm_provider="openrouter", hard_strict=False)
        agent.start()
        eea = EntityExtractionAgent(dataset=ds, check_existing=True)

        before = {"em": 0, "f1": 0.0, "cov": [], "full": 0}
        after = {"em": 0, "f1": 0.0, "cov": [], "full": 0}
        flips = Counter()

        for qid in tqdm(ids, desc=f"{ds} retest", ncols=90, file=sys.stdout,
                        mininterval=1.0):
            old = rows.get(qid)
            if not old:
                continue
            gt = gold_titles(old)

            # BEFORE — from the saved run
            o_rt = {norm(str(d.get("title", "")))
                    for d in (old.get("retrieval_context") or {}).get(
                        "source_documents", []) if d.get("title")}
            o_em, o_f1 = score_row(old.get("result", "") or "", old)
            before["em"] += o_em
            before["f1"] += o_f1
            if gt:
                before["cov"].append(len(gt & o_rt) / len(gt))
                before["full"] += 1 if gt <= o_rt else 0

            # AFTER — same question through the fixed retrieval
            ents = eea.extract_entities(question=old["question"])
            res = agent.run(question=old["question"], entities=ents,
                            partial_match=False, entity_extraction_agent=eea,
                            depth="conv") or {}
            n_rt = {norm(str(d.get("title", "")))
                    for d in res.get("source_documents", []) if d.get("title")}
            n_em, n_f1 = score_row(res.get("answer", "") or "", old)
            after["em"] += n_em
            after["f1"] += n_f1
            if gt:
                after["cov"].append(len(gt & n_rt) / len(gt))
                after["full"] += 1 if gt <= n_rt else 0
            if n_em and not o_em:
                flips["fixed"] += 1
            elif o_em and not n_em:
                flips["broke"] += 1

        eea.save_entities()
        n = len(ids)
        b_cov = sum(before["cov"]) / max(len(before["cov"]), 1)
        a_cov = sum(after["cov"]) / max(len(after["cov"]), 1)
        summary[ds] = dict(n=n, b_em=before["em"]/n, a_em=after["em"]/n,
                           b_f1=before["f1"]/n, a_f1=after["f1"]/n,
                           b_cov=b_cov, a_cov=a_cov,
                           b_full=before["full"]/n, a_full=after["full"]/n,
                           fixed=flips["fixed"], broke=flips["broke"])
        s = summary[ds]
        print(f"\n{ds}  (n={n} affected questions)")
        print(f"  {'metric':<16}{'before':>9}{'after':>9}{'delta':>9}")
        for k, lbl in [("em", "EM"), ("f1", "F1"), ("cov", "gold coverage"),
                       ("full", "full coverage")]:
            print(f"  {lbl:<16}{s['b_'+k]:>9.3f}{s['a_'+k]:>9.3f}"
                  f"{s['a_'+k]-s['b_'+k]:>+9.3f}")
        print(f"  flips: fixed={s['fixed']} broke={s['broke']}")

    out = f"{REPO}/Evaluation/retest_fixes_results.json"
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
