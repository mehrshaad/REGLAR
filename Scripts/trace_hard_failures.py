"""Step-by-step post-mortem of hard failures, reconstructed from saved runs.

Analysis only — nothing here changes the pipeline. It replays each failed
question's recursion using the logged `entities_per_round`, and asks at which
step the chain broke and why.

Per-round diagnosis, for questions that got the answer wrong:

  R0_BAD_ANCHOR   the question's own entities never resolved to a gold document,
                  so the chain started off the map
  DRIFT           later rounds added entities, but none of them were gold, and
                  a needed gold document was still mentioned in what we had
                  (the extractor had the bridge available and picked other things)
  STOPPED_EARLY   converged while a needed gold document was still MENTIONED in
                  the retrieved text (one more round could have reached it)
  UNREACHABLE     the missing gold document is mentioned nowhere in anything we
                  retrieved, so no amount of extra recursion finds it
  READER          every gold document was retrieved and the answer is still wrong

It also measures the per-round YIELD: of the entities a round adds, what
fraction resolve to gold documents. That is the direct test of whether later
rounds should be looking for something different from round 1.
"""

import argparse
import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "Evaluation"))

from evaluation_utils import exact_match, normalize_text


def norm(s):
    s = normalize_text(str(s or ""))
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


def bare(t):
    return norm(re.sub(r"\(.*?\)", " ", str(t)))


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


def resolves_to(entity, titles):
    """Gold titles an entity would plausibly match (same substring rule the
    retriever uses)."""
    e = norm(entity)
    if not e:
        return set()
    return {t for t in titles if e in t or t in e}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="2WikiMultihopQA,HotpotQA,MuSiQue")
    ap.add_argument("--mode", default="recursive_labeled_rag_dconv")
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args()

    for ds in args.datasets.split(","):
        path = (f"{REPO}/Data/{ds}/Results_500_seed42/{args.mode}/"
                f"openrouter_gpt-4.1-mini.jsonl")
        if not os.path.exists(path):
            print(f"\n{ds}: no results")
            continue
        rows = json.load(open(path))

        verdicts = Counter()
        by_type = defaultdict(Counter)
        samples = defaultdict(list)
        # yield per round: (gold entities added, total entities added)
        round_yield = defaultdict(lambda: [0, 0])

        for r in rows:
            golds = [r.get("answer", "")] + list(r.get("answer_aliases") or [])
            golds = [g for g in golds if g]
            pred = r.get("result", "") or ""
            correct = max((exact_match(pred, g) for g in golds), default=0)

            gt = gold_titles(r)
            rc = r.get("retrieval_context") or {}
            docs = rc.get("source_documents") or []
            rt = {norm(str(d.get("title", ""))) for d in docs if d.get("title")}
            ctx = norm(" ".join(str(d.get("content", "")) for d in docs))
            rounds = r.get("entities_per_round") or []

            # per-round yield (all questions, not just failures)
            for i, ents in enumerate(rounds):
                if i == 0 or not isinstance(ents, list):
                    continue
                for e in ents:
                    round_yield[i][1] += 1
                    if resolves_to(e, gt):
                        round_yield[i][0] += 1

            if correct or not gt:
                continue

            missing = gt - rt
            if not missing:
                v = "READER"
            else:
                r0 = rounds[0] if rounds else []
                r0_hits = set()
                for e in (r0 if isinstance(r0, list) else []):
                    r0_hits |= resolves_to(e, gt)
                later = [e for rr in rounds[1:] if isinstance(rr, list) for e in rr]
                later_hits = set()
                for e in later:
                    later_hits |= resolves_to(e, gt)
                # is any missing gold still visible in what we retrieved?
                visible = {m for m in missing if bare(m) and bare(m) in ctx}

                if not r0_hits:
                    v = "R0_BAD_ANCHOR"
                elif visible and not later_hits and later:
                    v = "DRIFT"
                elif visible:
                    v = "STOPPED_EARLY"
                else:
                    v = "UNREACHABLE"

            verdicts[v] += 1
            by_type[r.get("type", "?")][v] += 1
            if len(samples[v]) < args.examples:
                samples[v].append(r)

        n = len(rows)
        wrong = sum(verdicts.values())
        print("\n" + "=" * 78)
        print(f"{ds}  —  {wrong}/{n} wrong answers, diagnosed by where the chain broke")
        print("=" * 78)
        for v in ["R0_BAD_ANCHOR", "UNREACHABLE", "STOPPED_EARLY", "DRIFT", "READER"]:
            if verdicts[v]:
                print(f"  {v:<16}{verdicts[v]:>5}  ({100*verdicts[v]/wrong:>5.1f}% of failures)")

        print(f"\n  per-round entity yield (are later rounds still useful?)")
        print(f"    {'round':<8}{'entities added':>16}{'resolve to gold':>18}{'yield':>8}")
        for i in sorted(round_yield):
            g, t = round_yield[i]
            if t:
                print(f"    {i:<8}{t:>16}{g:>18}{100*g/t:>7.1f}%")

        print(f"\n  failure type by question type:")
        for t in sorted(by_type):
            tot = sum(by_type[t].values())
            top = " ".join(f"{k.split('_')[0]}:{v}" for k, v in by_type[t].most_common(3))
            print(f"    {t:<20}{tot:>4}   {top}")

        for v in ["R0_BAD_ANCHOR", "STOPPED_EARLY", "DRIFT"]:
            if not samples[v]:
                continue
            print(f"\n  --- {v} traces ---")
            for r in samples[v]:
                gt = gold_titles(r)
                rc = r.get("retrieval_context") or {}
                rt = {norm(str(d.get("title", "")))
                      for d in (rc.get("source_documents") or []) if d.get("title")}
                print(f"    Q: {r.get('question','')[:88]}")
                print(f"       gold answer : {r.get('answer')!r}   predicted: {(r.get('result') or '')[:44]!r}")
                print(f"       gold titles : {sorted(gt)}")
                print(f"       MISSING     : {sorted(gt - rt)}")
                for i, ents in enumerate(r.get("entities_per_round") or []):
                    tag = "question" if i == 0 else f"round {i}"
                    print(f"       {tag:<10}: {ents}")
                print(f"       stop={r.get('stop_reason')} depth={r.get('depth_reached')}")
                print()


if __name__ == "__main__":
    main()
