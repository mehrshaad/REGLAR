"""WebRAG (Dadashzadeh et al.) as a baseline on our unified corpus.

WebRAG answers multi-hop questions by exploiting the *hyperlink structure*
between documents: seed on the entities named in the question, then pull in the
documents those seeds link to. It is the closest prior method to ours — it
follows explicit links one hop, where we follow entity mentions to a fixed
point — so it is the baseline that most directly isolates our contribution.

Two deliberate departures from the original code, both required for a fair
comparison:

1.  SEED SELECTION.  The original picks seed titles with a capitalisation
    heuristic (relatedData.extract_titles_from_question). We substitute our own
    LLM entity extraction, the same cache every REGLAR mode uses. This is Ali's
    call (2026-08-15): holding the extractor fixed means the table compares
    link-following against entity-closure, not one entity extractor against
    another. It also strictly helps WebRAG — the heuristic misses lowercase and
    multi-word entities.

2.  NO GOLD LEAKAGE.  Two separate paths in the original leak the answer key.
    `relatedData.get_related_sentences_hotpot` reads `supporting_facts`
    straight out of the QA file to pick seed documents. And the shipped
    `mentions` field it otherwise retrieves through is not link structure at
    all but the HotpotQA question-to-paragraph grouping, so a document's
    "links" contain its question's gold paragraphs by construction
    (PAPER_NOTES §20). Neither is used. We apply the paper's algorithm — seed
    titles, then one hop — over real Wikipedia links instead.

All three datasets run, on real Wikipedia link structure fetched per corpus
(Scripts/fetch_wiki_links.py). The links are sparse once restricted to titles
inside each corpus — 2.2/doc on MuSiQue, 1.2 on 2Wiki — but they are genuine
outgoing links from article text, independent of any question or answer.

    python Scripts/run_webrag.py --dataset hotpot --count 500 --seed 42 \
        --mode rag+related_data --k 10 --workers 8
"""

import argparse
import json
import os
import re
import sys
import threading
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "Benchmarks"))

from tqdm import tqdm

# Real Wikipedia intro-section links, fetched per corpus by
# Scripts/fetch_wiki_links.py. The repo's own hotpot-dev-context.json is NOT
# used: its `mentions` field is the HotpotQA question-to-paragraph grouping, so
# every document's "links" contain that question's gold paragraphs by
# construction (PAPER_NOTES §20). Retrieving through it leaks the answer key.
LINK_FILES = {
    "hotpot": "Benchmarks/WebRAG/Data/hotpot-links.json",
    "2wiki": "Benchmarks/WebRAG/Data/2wiki-links.json",
    "musique": "Benchmarks/WebRAG/Data/musique-links.json",
}
DS_DIR = {"hotpot": "HotpotQA", "2wiki": "2WikiMultihopQA",
          "musique": "MuSiQue"}


def normalize(text):
    """WebRAG's own normalisation (relatedData.normalize)."""
    if not isinstance(text, str):
        return ""
    return unicodedata.normalize("NFKC", text).strip().lower()


def load_links(dataset):
    """title -> [linked titles], plus a mention index, from the link dump."""
    from config import QUESTION_SEED
    path = os.path.join(REPO, LINK_FILES[dataset])
    if QUESTION_SEED != 42:
        alt = path.replace("-links.json", f"-seed{QUESTION_SEED}-links.json")
        if os.path.exists(alt):
            path = alt
    docs = json.load(open(path))
    links, by_title, mention_index = {}, {}, defaultdict(list)
    for d in docs:
        t = normalize(d.get("title", ""))
        if not t:
            continue
        by_title[t] = d.get("title", "")
        links[t] = [normalize(m) for m in (d.get("mentions") or []) if m]
        for m in links[t]:
            mention_index[m].append(t)
    return links, by_title, mention_index


def expand(entities, links, by_title, mention_index, corpus, max_docs,
           match="loose", title_list=None):
    """WebRAG's two phases: seed on the question's entities, then one hop.

    Phase 1 mirrors extract_related_data — a normalised exact title match,
    falling back to the first document that *mentions* the entity. Phase 2
    follows every link out of every seed. Both phases are the original's;
    only the entity list feeding phase 1 is ours.

    `match` controls phase 1 only:
      strict  the original's exact-title rule
      loose   adds the bidirectional containment fallback our own retriever
              uses, so an entity like "Orhan Gazi" still reaches the title
              "Orhan"

    We report `loose` as WebRAG's headline number: under `strict` a large
    share of questions match no seed at all and the method degenerates to
    plain dense retrieval, which is a property of the matcher rather than of
    the link-following idea the paper is about.
    """
    seeds = []
    for e in entities:
        n = normalize(e)
        if not n:
            continue
        if n in title_list:
            seeds.append(n)
        elif n in mention_index:
            seeds.append(mention_index[n][0])
        elif match == "loose" and len(n) >= 4 and title_list:
            hits = 0
            for t in sorted(title_list):
                if n in t or t in n:
                    seeds.append(t)
                    hits += 1
                    if hits == 3:
                        break

    # Membership is tested against the CORPUS, not against `links`. The link
    # file only carries outgoing links for seed documents (WebRAG reads one
    # hop, so a hop target's own links are never used) — gating on `links`
    # here would discard almost every hop target and silently reduce WebRAG to
    # its seeds.
    valid = title_list
    collected = list(dict.fromkeys(seeds))
    for s in seeds:
        for ref in links.get(s, []):
            if ref in valid and ref not in collected:
                collected.append(ref)
                if max_docs and len(collected) >= max_docs:
                    break
        if max_docs and len(collected) >= max_docs:
            break

    out = []
    for t in collected:
        title = by_title.get(t)
        if title is not None and title in corpus:
            out.append({"title": title, "content": corpus[title]})
    return out, len(seeds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hotpot")
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=10,
                    help="dense top-k for the rag half of rag+related_data")
    ap.add_argument("--mode", default="rag+related_data",
                    choices=["rag+related_data", "related_data"])
    ap.add_argument("--max-docs", type=int, default=0,
                    help="0 = uncapped, as in the original")
    ap.add_argument("--match", default="loose", choices=["loose", "strict"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.dataset not in LINK_FILES:
        sys.exit(f"no link structure available for {args.dataset} — "
                 f"WebRAG needs hyperlinks and the repo ships none for it")

    from func import build_corpus_from_mapping, load_questions_file, Generator
    from EntityExtraction import EntityExtractionAgent

    titles, texts = build_corpus_from_mapping(args.dataset)
    corpus = dict(zip(titles, texts))
    questions = load_questions_file(args.dataset, count=args.count,
                                    seed=args.seed)
    links, _, mention_index = load_links(args.dataset)
    # Resolve titles against the whole corpus: the link file covers only seed
    # documents, so a by_title built from it could not name any hop target.
    by_title = {}
    for t in titles:
        by_title.setdefault(normalize(t), t)
    title_list = set(by_title)
    print(f"corpus {len(corpus)} docs | link graph {len(links)} nodes",
          flush=True)

    # Dense half of rag+related_data — the same unified embedder every other
    # embedding-based method in the table uses.
    retriever = None
    if args.mode == "rag+related_data":
        from DenseRAG import DenseRetriever
        t0 = time.time()
        retriever = DenseRetriever(titles, texts)
        print(f"dense retriever built in {time.time()-t0:.0f}s", flush=True)

    generator = Generator()
    eea = EntityExtractionAgent(dataset=DS_DIR[args.dataset],
                                check_existing=True)

    out_dir = os.path.join(REPO, "Benchmarks", "WebRAG", args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    llm = generator.model_name.split("/")[-1].split(":")[0].strip().lower()
    out_path = os.path.join(
        out_dir, f"{generator.provider}_{llm}_webrag_{args.count}_"
                 f"seed{args.seed}_{args.match}_"
                 f"{'linksonly' if args.mode == 'related_data' else 'hybrid'}"
                 f"_k{args.k}.json")
    if os.path.exists(out_path):
        print(f"exists, skipping: {out_path}")
        return

    results = [None] * len(questions)
    retrieve_lock = threading.Lock()
    ent_lock = threading.Lock()
    bar = tqdm(total=len(questions), desc=f"WebRAG/{args.dataset}", ncols=100,
               file=sys.stdout, mininterval=1.0)

    def work(i_item):
        i, item = i_item
        try:
            with ent_lock:
                ents = eea.extract_entities(question=item["question"])
            related, n_seeds = expand(ents, links, by_title, mention_index,
                                      corpus, args.max_docs,
                                      match=args.match, title_list=title_list)
            docs = list(related)
            if retriever is not None:
                with retrieve_lock:
                    dense = retriever.retrieve(item["question"], top_k=args.k)
                seen = {d["title"] for d in docs}
                docs += [d for d in dense if d["title"] not in seen]
            gen = generator.generate(item["question"], docs)
            results[i] = {
                "num": i + 1,
                "id": item["id"],
                "qid": item["id"],
                "type": item.get("type", "unknown"),
                "question": item["question"],
                "answer": item.get("answer", ""),
                "answer_aliases": item.get("answer_aliases", []),
                "result": gen["response"],
                "latency": gen["latency"],
                "mode": f"webrag_{args.mode}_{args.match}",
                "llm_model": generator.model_name,
                "supporting_facts": item.get("supporting_facts", []),
                "entities": ents,
                "seeds_matched": n_seeds,
                "retrieval_context": {
                    "answer": gen["response"],
                    "retrieved_contexts": docs,
                    "source_documents": docs,
                    "total_chunks_retrieved": len(docs),
                    "related_data_docs": len(related),
                    "k": args.k,
                    "token_usage": gen["token_usage"],
                    "cost": gen["cost"],
                },
            }
        except Exception as e:
            results[i] = {
                "num": i + 1, "id": item["id"], "qid": item["id"],
                "type": item.get("type", "unknown"),
                "question": item["question"],
                "answer": item.get("answer", ""),
                "answer_aliases": item.get("answer_aliases", []),
                "result": f"Error: {str(e)[:120]}",
                "latency": 0, "mode": f"webrag_{args.mode}",
                "llm_model": generator.model_name,
                "supporting_facts": item.get("supporting_facts", []),
                "retrieval_context": {"retrieved_contexts": [],
                                      "source_documents": [], "k": args.k,
                                      "total_chunks_retrieved": 0,
                                      "token_usage": {}, "cost": {}},
            }
        finally:
            bar.update(1)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, enumerate(questions)))
    bar.close()
    eea.save_entities()

    json.dump(results, open(out_path, "w"), indent=2, ensure_ascii=False)
    n_docs = [r["retrieval_context"]["total_chunks_retrieved"] for r in results]
    n_rel = [r["retrieval_context"].get("related_data_docs", 0) for r in results]
    print(f"\nsaved -> {out_path}")
    print(f"docs/question: mean {sum(n_docs)/len(n_docs):.1f} "
          f"(link-expanded {sum(n_rel)/len(n_rel):.1f})")
    print(f"questions with zero link expansion: {sum(1 for x in n_rel if not x)}")


if __name__ == "__main__":
    main()
