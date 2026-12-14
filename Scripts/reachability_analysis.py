"""Is the missing evidence reachable at all when the closure stops early?

The safety bounds never fire (see PAPER_NOTES §8.4): termination is almost
always "this round found no new entity". So the question is not how much budget
the closure has, but whether the next hop is *findable* from what it holds.

For every question whose gold supporting titles were not fully retrieved, this
checks whether each missing gold title is even MENTIONED in the text of the
documents that were retrieved:

  REACHABLE   - the missing title's name appears in retrieved text, so an
                extractor could in principle have surfaced it -> the ceiling is
                extraction quality
  UNREACHABLE - the name appears nowhere in the retrieved text, so no method
                that expands along entity mentions can get there from here ->
                a structural limit of label-based expansion on this corpus

Reachability is checked one hop out (mentions in currently-retrieved text) and,
for the unreachable ones, also against the whole corpus, to separate "not
reachable from here" from "not in the corpus at all".

No API calls — pure text analysis over saved results.
"""

import json
import os
import re
import sys
import unicodedata
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Evaluation"))

from config import CHROMADB_MAP
from evaluation_utils import normalize_text

PROBES = {
    "HotpotQA": "/tmp/cmp/HotpotQA_probe.jsonl",
    "2WikiMultihopQA": "/tmp/cmp/2WikiMultihopQA_probe.jsonl",
    "MuSiQue": "/tmp/cmp/MuSiQue_probe.jsonl",
}


def norm(s):
    s = normalize_text(str(s or ""))
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


def strip_paren(title):
    """'bajazet (opera)' -> 'bajazet' — disambiguators are not part of the
    surface form an article would use to mention the entity."""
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
    for dataset, path in PROBES.items():
        if not os.path.exists(path):
            print(f"{dataset}: missing {path}")
            continue
        rows = json.load(open(path))

        corpus_titles = set()
        cpath = CHROMADB_MAP["data_file"](dataset)
        if os.path.exists(cpath):
            for rec in json.load(open(cpath)):
                for t in rec:
                    corpus_titles.add(strip_paren(t))

        verdicts = Counter()
        by_type = Counter()
        examples = {"REACHABLE": [], "UNREACHABLE_but_in_corpus": [],
                    "NOT_IN_CORPUS": []}

        for row in rows:
            rc = row.get("retrieval_context") or {}
            docs = rc.get("source_documents") or []
            got = {norm(d.get("title", "")) for d in docs if d.get("title")}
            text = norm(" ".join(str(d.get("content", "")) for d in docs))
            if not text:
                continue

            for gt in gold_titles(row):
                key = norm(gt)
                if key in got or strip_paren(gt) in got:
                    continue  # retrieved
                surface = strip_paren(gt)
                if not surface:
                    continue
                if surface in text:
                    v = "REACHABLE"
                elif surface in corpus_titles:
                    v = "UNREACHABLE_but_in_corpus"
                else:
                    v = "NOT_IN_CORPUS"
                verdicts[v] += 1
                by_type[(row.get("type", "?"), v)] += 1
                if len(examples[v]) < 3:
                    examples[v].append((row.get("question", "")[:70], gt))

        total = sum(verdicts.values())
        print("\n" + "=" * 78)
        print(f"{dataset}: {total} missing gold documents across {len(rows)} questions")
        print("=" * 78)
        for v in ["REACHABLE", "UNREACHABLE_but_in_corpus", "NOT_IN_CORPUS"]:
            c = verdicts[v]
            print(f"  {v:<28} {c:>4}  ({100*c/total if total else 0:>5.1f}%)")

        types = sorted({t for t, _ in by_type})
        print(f"\n  {'type':<20}{'reachable':>10}{'unreachable':>13}{'not in corpus':>15}")
        for t in types:
            r = by_type[(t, "REACHABLE")]
            u = by_type[(t, "UNREACHABLE_but_in_corpus")]
            n = by_type[(t, "NOT_IN_CORPUS")]
            print(f"  {t:<20}{r:>10}{u:>13}{n:>15}")

        for v, ex in examples.items():
            if ex:
                print(f"\n  --- {v} examples ---")
                for q, t in ex:
                    print(f"    missing={t!r}")
                    print(f"      Q: {q}")


if __name__ == "__main__":
    main()
