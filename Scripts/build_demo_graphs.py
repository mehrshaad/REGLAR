"""Build demo knowledge graphs for Neo4j, one per dataset.

Purpose is demonstration, not measurement: a graph small enough to open in the
Neo4j Browser and read on a slide, but built entirely from real project data so
the structure it shows is the structure REGLAR actually operates on.

Sources (nothing synthetic):

  Data/<ds>/Questions/questions_500_seed42.json
      the evaluation questions - id, type, answer and the gold
      `supporting_facts.title` list that defines each question's evidence set.

  Benchmarks/WebRAG/Data/<key>-links.json
      per corpus document, the in-corpus documents it links to (`mentions`),
      as fetched from Wikipedia by Scripts/fetch_wiki_links.py.

  Benchmarks/WebRAG/Data/<key>-rawlinks.json
      per corpus document, every raw outgoing Wikipedia link. Link targets
      outside the retrieval corpus are admitted as nodes and flagged
      `in_corpus: false` - they are real Wikipedia articles that corpus
      documents genuinely link to, and they are what carries the connectivity.
      Restricting nodes to the corpus leaves 2Wiki with 18 link edges in
      total and a largest component of 3.

Schema:

  (:Question {qid, question, answer, qtype, dataset, n_gold})
  (:Document {key, title, dataset, is_gold, in_corpus, out_links})
  (:Question)-[:SUPPORTED_BY {sent_id}]->(:Document)
  (:Document)-[:LINKS_TO]->(:Document)

Every node also carries a dataset-specific second label (:TwoWiki / :Hotpot /
:MuSiQue) so the Browser sidebar splits them without a WHERE clause.

Questions are drawn stratified by `type` in proportion to the dataset's own
distribution, so every question type is represented. The rest of the budget
goes on link structure, best-connected candidate first.

Every dataset is required to end up with one component of at least
`--min-core` nodes (default 100), so a connected slide-sized extract exists
for all three; the build fails loudly rather than quietly shipping a graph
that cannot produce one. Smaller components and isolated documents are still
kept rather than pruned - they are a real property of the data and showing
them is part of the point.

Usage:
    python Scripts/build_demo_graphs.py --budget 1000
    python Scripts/build_demo_graphs.py --budget 1000 --no-neo4j
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DATASETS = {
    "2Wiki": {"dir": "2WikiMultihopQA", "key": "2wiki", "label": "TwoWiki"},
    "Hotpot": {"dir": "HotpotQA", "key": "hotpot", "label": "Hotpot"},
    "MuSiQue": {"dir": "MuSiQue", "key": "musique", "label": "MuSiQue"},
}

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASS = os.environ.get("NEO4J_PASSWORD", "reglardemo")


def norm(title: str) -> str:
    """Match key for titles. Display keeps the original spelling."""
    return " ".join(str(title).lower().replace("_", " ").split())


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build(ds_name, budget, seed=42, question_share=0.25):
    cfg = DATASETS[ds_name]
    questions = load(f"{REPO}/Data/{cfg['dir']}/Questions/questions_500_seed42.json")
    links = load(f"{REPO}/Benchmarks/WebRAG/Data/{cfg['key']}-links.json")
    rawlinks = load(f"{REPO}/Benchmarks/WebRAG/Data/{cfg['key']}-rawlinks.json")

    # title -> canonical display spelling, and the link adjacency, both keyed
    # on the normalised title so gold titles and fetched titles meet.
    # `corpus` is the set of documents that actually exist in the retrieval
    # corpus; rawlinks also points at Wikipedia articles outside it, and those
    # are allowed to carry edges but never to become nodes.
    display = {}
    corpus = set()
    adjacency = collections.defaultdict(set)
    for doc in links:
        t = norm(doc["title"])
        corpus.add(t)
        display.setdefault(t, doc["title"])
        for m in doc.get("mentions") or []:
            adjacency[t].add(norm(m))
            display.setdefault(norm(m), m)
    for src, targets in rawlinks.items():
        s = norm(src)
        corpus.add(s)
        display.setdefault(s, src)
        for m in targets:
            adjacency[s].add(norm(m))
            display.setdefault(norm(m), m)
    # undirected view, for expansion only
    neighbours = collections.defaultdict(set)
    for s, ts in adjacency.items():
        for t in ts:
            neighbours[s].add(t)
            neighbours[t].add(s)

    # Stratified draw: walk the types round-robin, weighted by their share, so
    # a budget that stops early still holds the dataset's type mix.
    by_type = collections.defaultdict(list)
    for q in questions:
        by_type[q["type"]].append(q)
    rng = random.Random(seed)
    for v in by_type.values():
        rng.shuffle(v)
    order = sorted(by_type, key=lambda t: -len(by_type[t]))
    total = len(questions)
    queues = {t: iter(by_type[t]) for t in order}
    quota = {t: len(by_type[t]) / total for t in order}

    q_budget = int(budget * question_share)
    chosen, doc_keys = [], set()
    exhausted = set()
    progress = {t: 0.0 for t in order}
    while len(chosen) < q_budget and len(exhausted) < len(order):
        # pick the type currently furthest below its quota
        t = min((t for t in order if t not in exhausted),
                key=lambda t: progress[t] / quota[t] if quota[t] else 1e9)
        try:
            q = next(queues[t])
        except StopIteration:
            exhausted.add(t)
            continue
        progress[t] += 1.0
        chosen.append(q)
        for g in q["supporting_facts"]["title"]:
            k = norm(g)
            doc_keys.add(k)
            display.setdefault(k, g)

    gold_keys = set(doc_keys)

    # Spend the rest of the budget on real link structure: repeatedly admit
    # the document with the most links into the set already built. Taking the
    # best-connected candidate first is what turns a dust of per-question stars
    # into a navigable component. Candidates include link targets outside the
    # retrieval corpus - they are flagged `in_corpus: false`, and without them
    # 2Wiki has almost no link structure at all. Gold documents whose titles
    # were never fetched still have no candidates and stay in their own small
    # islands, which is left visible.
    frontier = collections.Counter()
    for k in doc_keys:
        for n in neighbours.get(k, ()):
            if n not in doc_keys:
                frontier[n] += 1
    while len(chosen) + len(doc_keys) < budget and frontier:
        cand, _ = frontier.most_common(1)[0]
        del frontier[cand]
        doc_keys.add(cand)
        for n in neighbours.get(cand, ()):
            if n not in doc_keys:
                frontier[n] += 1

    # If the frontier still runs dry before the budget, fill the remainder
    # with the best-connected corpus documents that were never reached. These
    # arrive with no edge into the rest, so they are exactly the isolated nodes
    # the overview figures show.
    if len(chosen) + len(doc_keys) < budget:
        rest = sorted((k for k in corpus if k not in doc_keys),
                      key=lambda k: -len(neighbours.get(k, ())))
        for k in rest:
            if len(chosen) + len(doc_keys) >= budget:
                break
            doc_keys.add(k)

    # LINKS_TO edges, restricted to documents already in the graph. No node is
    # created by this step, so the budget holds.
    edges = set()
    for s in doc_keys:
        for t in adjacency.get(s, ()):
            if t in doc_keys and t != s:
                edges.add((s, t))

    nodes_docs = [
        {"key": k, "title": display.get(k, k), "is_gold": k in gold_keys,
         "in_corpus": k in corpus,
         "out_links": len(adjacency.get(k, ()))}
        for k in sorted(doc_keys)
    ]
    q_edges = []
    for q in chosen:
        sf = q["supporting_facts"]
        titles, sent_ids = sf["title"], sf.get("sent_id") or []
        for i, g in enumerate(titles):
            q_edges.append({"qid": q["id"], "doc": norm(g),
                            "sent_id": int(sent_ids[i]) if i < len(sent_ids) else -1})

    return {
        "dataset": ds_name,
        "label": cfg["label"],
        "questions": [
            {"qid": q["id"], "question": q["question"], "answer": str(q["answer"]),
             "qtype": q["type"], "n_gold": len(set(q["supporting_facts"]["title"]))}
            for q in chosen
        ],
        "documents": nodes_docs,
        "supported_by": q_edges,
        "links_to": sorted(edges),
    }


def graph_stats(g):
    """Component structure over the undirected projection of the whole graph."""
    import networkx as nx
    G = nx.Graph()
    for q in g["questions"]:
        G.add_node(("Q", q["qid"]))
    for d in g["documents"]:
        G.add_node(("D", d["key"]))
    for e in g["supported_by"]:
        G.add_edge(("Q", e["qid"]), ("D", e["doc"]))
    for s, t in g["links_to"]:
        G.add_edge(("D", s), ("D", t))
    comps_sets = sorted(nx.connected_components(G), key=len, reverse=True)
    comps = [len(c) for c in comps_sets]
    giant = comps_sets[0] if comps_sets else set()
    return {
        "giant_questions": sum(1 for v in giant if v[0] == "Q"),
        "giant_documents": sum(1 for v in giant if v[0] == "D"),
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "questions": len(g["questions"]),
        "documents": len(g["documents"]),
        "supported_by": len(g["supported_by"]),
        "links_to": len(g["links_to"]),
        "components": len(comps),
        "largest_component": comps[0] if comps else 0,
        "isolated_nodes": sum(1 for c in comps if c == 1),
        "component_sizes": comps[:25],
        "pct_in_largest": round(100.0 * comps[0] / G.number_of_nodes(), 1) if comps else 0.0,
    }


def load_neo4j(graphs):
    from neo4j import GraphDatabase
    drv = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
    with drv.session() as s:
        s.run("MATCH (n) DETACH DELETE n")
        s.run("CREATE CONSTRAINT q_id IF NOT EXISTS "
              "FOR (q:Question) REQUIRE (q.dataset, q.qid) IS UNIQUE")
        s.run("CREATE CONSTRAINT d_key IF NOT EXISTS "
              "FOR (d:Document) REQUIRE (d.dataset, d.key) IS UNIQUE")
        for g in graphs:
            ds, lab = g["dataset"], g["label"]
            s.run(
                f"UNWIND $rows AS r CREATE (q:Question:{lab}) SET q = r, q.dataset = $ds",
                rows=g["questions"], ds=ds)
            s.run(
                f"UNWIND $rows AS r CREATE (d:Document:{lab}) SET d = r, d.dataset = $ds",
                rows=g["documents"], ds=ds)
            s.run(
                "UNWIND $rows AS r "
                "MATCH (q:Question {dataset:$ds, qid:r.qid}) "
                "MATCH (d:Document {dataset:$ds, key:r.doc}) "
                "CREATE (q)-[:SUPPORTED_BY {sent_id:r.sent_id}]->(d)",
                rows=g["supported_by"], ds=ds)
            s.run(
                "UNWIND $rows AS r "
                "MATCH (a:Document {dataset:$ds, key:r[0]}) "
                "MATCH (b:Document {dataset:$ds, key:r[1]}) "
                "CREATE (a)-[:LINKS_TO]->(b)",
                rows=[list(e) for e in g["links_to"]], ds=ds)
        counts = s.run(
            "MATCH (n) RETURN n.dataset AS ds, labels(n)[0] AS lab, count(*) AS c "
            "ORDER BY ds, lab").data()
        rels = s.run(
            "MATCH ()-[r]->() RETURN type(r) AS t, count(*) AS c ORDER BY t").data()
    drv.close()
    return counts, rels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=1000,
                    help="target node count per dataset")
    ap.add_argument("--min-core", type=int, default=100,
                    help="required size of the largest connected component, so "
                         "a connected slide-sized extract exists")
    ap.add_argument("--out", default="Data/DemoGraphs")
    ap.add_argument("--no-neo4j", action="store_true")
    args = ap.parse_args()

    outdir = os.path.join(REPO, args.out)
    os.makedirs(outdir, exist_ok=True)

    graphs, stats = [], {}
    for ds in DATASETS:
        g = build(ds, args.budget)
        graphs.append(g)
        stats[ds] = graph_stats(g)
        with open(os.path.join(outdir, f"{ds}_graph.json"), "w",
                  encoding="utf-8") as f:
            json.dump(g, f, ensure_ascii=False)
        st = stats[ds]
        print(f"{ds:8} nodes={st['nodes']:5} (Q {st['questions']}, D {st['documents']})  "
              f"edges={st['edges']:5} (SUPPORTED_BY {st['supported_by']}, "
              f"LINKS_TO {st['links_to']})")
        print(f"{'':8} components={st['components']:4}  largest={st['largest_component']:4}"
              f" ({st['pct_in_largest']}%)  isolated={st['isolated_nodes']}")
        print(f"{'':8} largest component holds {st['giant_questions']} questions "
              f"and {st['giant_documents']} documents")

    # The point of the gate: a connected extract of `min_core` nodes has to
    # exist in every dataset, or the slide-sized figures cannot all be
    # connected. 2Wiki is the one that fails it if link targets outside the
    # retrieval corpus are excluded - its ceiling is then 50 nodes, and no
    # selection can do better.
    short = {ds: s["largest_component"] for ds, s in stats.items()
             if s["largest_component"] < args.min_core}
    if short:
        detail = ", ".join(f"{ds} largest component {n}" for ds, n in short.items())
        raise SystemExit(
            f"FAILED connectivity gate: needed a component of at least "
            f"{args.min_core} nodes in every dataset, got {detail}. A connected "
            f"{args.min_core}-node extract does not exist in these graphs.")
    sizes = ", ".join(f"{ds} {s['largest_component']}"
                      for ds, s in stats.items())
    print()
    print(f"connectivity gate passed: every dataset has a component of "
          f"at least {args.min_core} nodes ({sizes})")

    with open(os.path.join(outdir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    if not args.no_neo4j:
        counts, rels = load_neo4j(graphs)
        print("\nLoaded into Neo4j at", NEO4J_URI)
        for r in counts:
            print(f"  {r['ds']:8} {r['lab']:9} {r['c']:5}")
        for r in rels:
            print(f"  {'rel':8} {r['t']:13} {r['c']:5}")


if __name__ == "__main__":
    main()
