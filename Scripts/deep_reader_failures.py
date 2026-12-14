"""Deep analysis of genuine reader failures (Ali's option D).

The compositional-gap hand-count suggested most "reader failures" are
answer-string mismatches. This separates them mechanically and, for the
residue, asks the question title-level coverage cannot answer:

    was the gold answer TEXT actually inside the context the reader saw?

Full gold-TITLE coverage does not imply that. Articles are chunked at 256
tokens, so the right article can be retrieved with the answer-bearing chunk
left behind. That splits genuine failures into:

  E1 answer_absent   - gold answer string not in context -> retrieval
                       granularity problem (right doc, wrong chunk), the
                       reader never had it
  E2 answer_present  - gold answer string WAS in context -> real reading /
                       composition failure
      E2a intermediate_hop - prediction matches an entity/title in the
                             context, i.e. the model answered an earlier hop
      E2b wrong_span       - prediction is some other span
      E2c abstained        - model said not specified / unknown

Format-mismatch cases are classified first and excluded, so the E-buckets
are the real residue:

  F1 containment  - prediction contains gold or gold contains prediction
  F2 nationality  - country/nationality adjective pair (Serbia/Serbian)
"""

import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Evaluation"))

from evaluation_utils import exact_match, f1_score, normalize_text

RESULTS = "Results_100_seed42"
MODE = "recursive_labeled_rag_dconv"
DATASETS = ["HotpotQA", "2WikiMultihopQA", "MuSiQue"]

NATIONALITY_SUFFIXES = ("n", "ian", "ish", "ese", "an", "i", "ic")


def norm(s):
    s = normalize_text(str(s or ""))
    # Fold diacritics so "Par La Fenetre" and "Par La Fenêtre" compare equal —
    # that difference is an encoding artifact, not a reading failure.
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]", " ", s).strip()


def looks_like_nationality_pair(a, b):
    a, b = norm(a), norm(b)
    if not a or not b or a == b:
        return False
    short, long_ = sorted([a, b], key=len)
    if not long_.startswith(short[: max(3, len(short) - 2)]):
        return False
    return long_.endswith(NATIONALITY_SUFFIXES) or short.endswith(NATIONALITY_SUFFIXES)


def containment(pred, gold):
    p, g = norm(pred), norm(gold)
    if not p or not g:
        return False
    return (p in g) or (g in p)


def golds_of(row):
    out = [row.get("answer", "")] + list(row.get("answer_aliases") or [])
    return [g for g in out if g]


def em_of(row):
    return max((exact_match(row.get("result", ""), g) for g in golds_of(row)),
               default=0)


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
            elif isinstance(it, str):
                out.add(normalize_text(it))
    return {t for t in out if t}


def context_of(row):
    rc = row.get("retrieval_context") or {}
    if rc.get("context_used"):
        return rc["context_used"]
    return " ".join(str(d.get("content", ""))
                    for d in (rc.get("source_documents") or []))


def retrieved_titles(row):
    rc = row.get("retrieval_context") or {}
    return {normalize_text(str(d.get("title", "")))
            for d in (rc.get("source_documents") or []) if d.get("title")}


def classify(row):
    pred = row.get("result", "")
    gold = row.get("answer", "")
    ctx = norm(context_of(row))

    if containment(pred, gold):
        return "F1_containment", None
    if looks_like_nationality_pair(pred, gold):
        return "F2_nationality", None

    if not any(norm(g) and norm(g) in ctx for g in golds_of(row)):
        # Split by whether retrieval had already found the right documents.
        # Same symptom, opposite fixes: with full title coverage the evidence
        # unit was retrieved and the answer-bearing text still got left out
        # (chunking / chunk-selection); without it, retrieval simply missed.
        gt, rt = gold_titles(row), retrieved_titles(row)
        if gt and gt <= rt:
            return "E1a_absent_despite_full_title_coverage", None
        return "E1b_absent_titles_also_missed", None

    if re.search(r"not specified|unknown|does not (provide|contain)|no informa",
                 str(pred), re.I):
        return "E2c_abstained", None

    # Did the model answer an entity that was in its context as a title
    # (i.e. an earlier hop) rather than the final value?
    p = norm(pred)
    for t in retrieved_titles(row):
        tn = norm(t)
        if tn and (p in tn or tn in p) and len(p) > 3:
            return "E2a_intermediate_hop", t
    for e in (row.get("entities") or []):
        en = norm(e)
        if en and (p in en or en in p) and len(p) > 3:
            return "E2a_intermediate_hop", e
    return "E2b_wrong_span", None


def main():
    grand = Counter()
    for ds in DATASETS:
        path = f"Data/{ds}/{RESULTS}/{MODE}/openrouter_gpt-4.1-mini.jsonl"
        if not os.path.exists(path):
            print(f"\n{ds}: not ready")
            continue
        rows = json.load(open(path))
        wrong = [r for r in rows if not em_of(r)]

        cats = Counter()
        samples = defaultdict(list)
        by_type = defaultdict(Counter)
        for r in wrong:
            cat, extra = classify(r)
            cats[cat] += 1
            grand[cat] += 1
            by_type[r.get("type", "?")][cat] += 1
            samples[cat].append((r, extra))

        n = len(rows)
        print("\n" + "=" * 78)
        print(f"{ds}: n={n}, EM-wrong={len(wrong)} ({100*len(wrong)/n:.0f}%)")
        print("=" * 78)
        fmt = cats["F1_containment"] + cats["F2_nationality"]
        real = len(wrong) - fmt
        print(f"  format-only mismatches : {fmt:3d} ({100*fmt/n:.1f}% of all questions)")
        print(f"  GENUINE failures       : {real:3d} ({100*real/n:.1f}% of all questions)")
        for c, v in cats.most_common():
            print(f"    {c:34}: {v:3d}")

        print(f"\n  genuine failures by question type:")
        for t, cc in sorted(by_type.items()):
            g = sum(v for k, v in cc.items() if k.startswith("E"))
            if g:
                detail = " ".join(f"{k.split('_')[0]}:{v}"
                                  for k, v in cc.items() if k.startswith("E"))
                print(f"    {t:<20} {g:3d}   {detail}")

        for cat in ["E1a_absent_despite_full_title_coverage",
                    "E1b_absent_titles_also_missed", "E2a_intermediate_hop",
                    "E2b_wrong_span", "E2c_abstained"]:
            if not samples[cat]:
                continue
            print(f"\n  --- {cat} (up to 4) ---")
            for r, extra in samples[cat][:4]:
                print(f"    Q: {r['question'][:84]}")
                print(f"       gold={r.get('answer')!r} pred={r.get('result')!r}")
                if extra:
                    print(f"       matched earlier hop: {extra!r}")
                print(f"       depth={r.get('answered_at_depth')} "
                      f"stop={r.get('stop_reason')} "
                      f"chunks={(r.get('retrieval_context') or {}).get('total_chunks_retrieved')}")

    print("\n" + "=" * 78)
    print(f"ALL DATASETS: {dict(grand)}")


if __name__ == "__main__":
    main()
