"""What can WebRAG actually reach on the recovered link graph?

Before spending a run on it, measure the ceiling: seeding on the question's
entities and following real Wikipedia links one hop, what fraction of each
question's gold documents becomes reachable? This is an upper bound on WebRAG's
retrieval — no reader or ranking involved.

Reported per dataset, with the same numbers for our own entity-closure
retrieval so the two are comparable, plus the leaked HotpotQA graph as a
reference point for how much that grouping was worth.
"""

import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "Benchmarks"))
sys.path.insert(0, os.path.join(REPO, "Evaluation"))
sys.path.insert(0, os.path.join(REPO, "Scripts"))

from fetch_wiki_links import norm, corpus_titles, DS_DIR
from func import load_questions_file
from EntityExtraction import EntityExtractionAgent


def gold_titles(row):
    sf = row.get("supporting_facts")
    out = set()
    if isinstance(sf, dict):
        for t in sf.get("title", []):
            out.add(norm(t))
    elif isinstance(sf, list):
        for it in sf:
            if isinstance(it, (list, tuple)) and it:
                out.add(norm(it[0]))
    return {t for t in out if t}


def main():
    for ds in ["musique", "2wiki", "hotpot"]:
        path = os.path.join(REPO, "Benchmarks/WebRAG/Data", f"{ds}-links.json")
        if not os.path.exists(path):
            print(f"{ds}: links not fetched yet")
            continue
        docs = json.load(open(path))
        links = {norm(d["title"]): [norm(m) for m in d.get("mentions") or []]
                 for d in docs}

        titles = corpus_titles(ds)
        by_norm = {}
        for t in titles:
            by_norm.setdefault(norm(t), t)
        keys = list(by_norm)

        questions = load_questions_file(ds, count=500, seed=42)
        eea = EntityExtractionAgent(dataset=DS_DIR[ds], check_existing=True)

        seed_cov, hop_cov, full_hop, nseed, nreach = [], [], 0, [], []
        for q in questions:
            gt = gold_titles(q)
            if not gt:
                continue
            seeds = set()
            for e in eea.extract_entities(question=q["question"]) or []:
                n = norm(e)
                if not n:
                    continue
                if n in by_norm:
                    seeds.add(n)
                elif len(n) >= 4:
                    hits = 0
                    for k in keys:
                        if n in k or k in n:
                            seeds.add(k)
                            hits += 1
                            if hits == 3:
                                break
            reach = set(seeds)
            for s in seeds:
                reach.update(links.get(s, []))
            reach &= set(by_norm)
            seed_cov.append(len(gt & seeds) / len(gt))
            hop_cov.append(len(gt & reach) / len(gt))
            full_hop += 1 if gt <= reach else 0
            nseed.append(len(seeds))
            nreach.append(len(reach))

        n = len(seed_cov)
        print(f"\n{ds}  (n={n} questions, real Wikipedia links)")
        print(f"  gold covered by seeds alone   {sum(seed_cov)/n:.3f}")
        print(f"  gold covered after one hop    {sum(hop_cov)/n:.3f}")
        print(f"  ALL gold reachable            {full_hop/n:.3f}")
        print(f"  docs: seeds {sum(nseed)/n:.1f} -> reachable "
              f"{sum(nreach)/n:.1f}")

    ctx_path = os.path.join(
        REPO, "Benchmarks/WebRAG/Data/HotpotQA/hotpot-dev-context.json")
    if os.path.exists(ctx_path):
        ctx = json.load(open(ctx_path))
        ml = [len(c.get("mentions") or []) for c in ctx]
        print(f"\nreference — HotpotQA's shipped (leaked) graph: "
              f"mean {sum(ml)/len(ml):.1f} 'links'/doc, and by construction "
              f"100% of gold reachable in one hop (PAPER_NOTES §20)")


if __name__ == "__main__":
    main()
