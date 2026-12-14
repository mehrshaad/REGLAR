"""Dev-set sweep of REGLAR's k_max, before any final run touches the test set.

k_max caps how many chunks the closure may keep after similarity cropping. It
currently binds on 6% / 21% / 1% of questions (2Wiki / HotpotQA / MuSiQue), so
raising it can only affect that minority — but on HotpotQA that minority is
large enough to matter.

Run on the seed-41 dev questions ONLY (disjoint from every eval set), pick the
winner on mean F1, freeze it, and never revisit after seeing test scores.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Evaluation"))

from tqdm import tqdm

import config
from config import DATA_MAP
from evaluation_utils import exact_match, f1_score, normalize_text
from LabelRAG import LabelRAG
from EntityExtraction import EntityExtractionAgent

DEV_COUNT, DEV_SEED = 100, 41
K_MAX_CANDIDATES = [15, 25, 40]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="2WikiMultihopQA,HotpotQA,MuSiQue")
    ap.add_argument("--llm-provider", default="openrouter")
    args = ap.parse_args()

    results = {}
    for ds in args.datasets.split(","):
        qpath = DATA_MAP[ds]["questions"]["fname"](DEV_COUNT, DEV_SEED)
        if not os.path.exists(qpath):
            print(f"{ds}: missing dev file {qpath}")
            continue
        questions = json.load(open(qpath))

        agent = LabelRAG(dataset=ds, llm_provider=args.llm_provider,
                         hard_strict=False)
        agent.start()
        eea = EntityExtractionAgent(dataset=ds, check_existing=True)

        print(f"\n{'='*70}\n{ds} (dev n={len(questions)}, seed {DEV_SEED})\n{'='*70}")
        results[ds] = {}
        for kmax in K_MAX_CANDIDATES:
            agent.k_max = kmax
            config.CHROMADB_MAP["k_max"] = kmax
            em = f1 = full = docs = 0.0
            for row in tqdm(questions, desc=f"k_max={kmax}", ncols=90,
                            file=sys.stdout, mininterval=1.0):
                eea.reset_session_accounting()
                ents = eea.extract_entities(question=row["question"])
                res = agent.run(question=row["question"], entities=ents,
                                partial_match=False,
                                entity_extraction_agent=eea, depth="conv")
                if not res:
                    continue
                golds = [row.get("answer", "")] + list(row.get("answer_aliases") or [])
                golds = [g for g in golds if g]
                pred = res.get("answer", "") or ""
                em += max((exact_match(pred, g) for g in golds), default=0)
                f1 += max((f1_score(pred, g) for g in golds), default=0.0)
                rt = {normalize_text(str(d.get("title", "")))
                      for d in res.get("source_documents", []) if d.get("title")}
                gt = gold_titles(row)
                full += 1 if (gt and gt <= rt) else 0
                docs += len(rt)
            n = len(questions)
            results[ds][kmax] = dict(em=em / n, f1=f1 / n, full=full / n,
                                     docs=docs / n)
            print(f"  k_max={kmax:<3} EM={em/n:.3f} F1={f1/n:.3f} "
                  f"full={full/n:.3f} avg_docs={docs/n:.1f}")
        eea.save_entities()

    config.CHROMADB_MAP["k_max"] = 15
    print(f"\n{'='*70}\nSUMMARY (mean F1 across datasets)\n{'='*70}")
    for kmax in K_MAX_CANDIDATES:
        vals = [results[ds][kmax]["f1"] for ds in results if kmax in results[ds]]
        if vals:
            print(f"  k_max={kmax:<3} mean F1={sum(vals)/len(vals):.4f}")
    json.dump(results, open("Evaluation/dev_sweep_kmax.json", "w"), indent=2)


if __name__ == "__main__":
    main()
