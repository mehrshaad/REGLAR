# Neo4j demo graphs

Three demonstration knowledge graphs, one per dataset, 1,000 nodes each. They
exist to be looked at - in the Neo4j Browser during a demo, and as PNGs on a
slide. Nothing in them is synthetic: every node and every edge comes from data
already in this repository.

## Open it in the app

The graphs are loaded into a Neo4j 5.26 container named `reglar-neo4j`, set to
restart with Docker.

| | |
|---|---|
| Browser | <http://localhost:7474> |
| Bolt | `bolt://localhost:7687` |
| User / password | `neo4j` / `reglardemo` |

```bash
docker start reglar-neo4j          # if it is not already running
docker ps --filter name=reglar-neo4j
```

Open the browser URL, connect with the credentials above, then work through
`demo_queries.cypher` - twelve queries, each with a comment saying what it is
meant to show. Queries returning paths draw a graph; queries returning scalars
draw a table.

If the container is ever lost, this recreates and repopulates it:

```bash
docker run -d --name reglar-neo4j -p 7474:7474 -p 7687:7687 \
  -v reglar-neo4j-data:/data -e NEO4J_AUTH=neo4j/reglardemo \
  --restart unless-stopped neo4j:5.26
python Scripts/build_demo_graphs.py --budget 1000
```

All three datasets share one database, because Neo4j Community Edition only
has one. They are separated by a `dataset` property and by a second label
(`:TwoWiki`, `:Hotpot`, `:MuSiQue`), so the Browser sidebar splits them
without a `WHERE` clause.

## Schema

```
(:Question {qid, question, answer, qtype, dataset, n_gold})
(:Document {key, title, dataset, is_gold, in_corpus, out_links})

(:Question)-[:SUPPORTED_BY {sent_id}]->(:Document)
(:Document)-[:LINKS_TO]->(:Document)
```

`SUPPORTED_BY` is gold annotation - the question's `supporting_facts`, the
documents that actually answer it. `LINKS_TO` is real Wikipedia link
structure, fetched by `Scripts/fetch_wiki_links.py` and stored in
`Benchmarks/WebRAG/Data/*-links.json`. A document is `is_gold` when some
question in the graph cites it, and `in_corpus` when it is a retrievable
corpus document rather than a link target only.

## Sources

| Source | Supplies |
|---|---|
| `Data/<ds>/Questions/questions_500_seed42.json` | questions, types, answers, gold supporting facts |
| `Benchmarks/WebRAG/Data/<key>-links.json` | in-corpus document links |
| `Benchmarks/WebRAG/Data/<key>-rawlinks.json` | every outgoing Wikipedia link, including targets outside the corpus |

Selection, per dataset: 250 questions drawn stratified by `type` in
proportion to the seed-42 distribution, then their gold documents, then
repeatedly whichever document has the most links into the set already built.
That last step admits link targets outside the retrieval corpus - they are
flagged `in_corpus: false` and drawn as small aqua circles, and without them
2Wiki has almost no link structure at all.

Question-type proportions survive the sampling exactly: 2Wiki
compositional/comparison/bridge_comparison/inference 115/77/53/5, Hotpot
bridge/comparison 200/50, MuSiQue 2hop/3hop/4hop 180/55/15 - each exactly half
the 500-question counts.

## What the three graphs look like

| | 2WikiMultiHopQA | HotpotQA | MuSiQue |
|---|---|---|---|
| Nodes | 1,000 | 1,000 | 1,000 |
| Questions / documents | 250 / 750 | 250 / 750 | 250 / 750 |
| Gold / link-target-only documents | 600 / 331 | 499 / 384 | 476 / 485 |
| `SUPPORTED_BY` | 606 | 611 | 585 |
| `LINKS_TO` | 930 | 1,320 | 1,119 |
| Components | 83 | 115 | 75 |
| Largest component | 737 (73.7%) | 642 (64.2%) | 739 (73.9%) |
| Questions in it | 163 | 131 | 164 |

Every dataset has one dominant component of 640-740 nodes, with a tail of 75
to 115 small ones, so a connected 100-node extract exists for all three. The
build enforces that: `--min-core` (default 100) fails the run rather than
quietly shipping graphs that cannot produce a connected figure.

### Where 2Wiki's connectivity comes from

2Wiki is the dataset that makes the difference visible. Restricted to the
retrieval corpus, its documents link to each other **18 times in total**, and
the largest component is 3 nodes. Even using all 500 questions, every gold
document, every corpus document and every corpus-internal edge, its ceiling is
a 50-node component - no selection can beat that.

What connects it is the layer above: Wikipedia articles that corpus documents
link *out* to, which are admitted as nodes and flagged `in_corpus: false`.
Two 2Wiki documents are typically joined not by linking to each other but by
both citing the same general article - a country, a language, a film genre.
That is a real and quotable property of the dataset, and it is why the 2Wiki
figure shows evidence pairs strung together through green link-only nodes
rather than touching directly.

For comparison, corpus-internal link edges and largest corpus-only component:

| | 2Wiki | Hotpot | MuSiQue |
|---|---|---|---|
| Corpus-internal link edges | 18 | 369 | 159 |
| Largest corpus-only component | 3 | 206 | 101 |
| Ceiling using everything corpus-internal | 50 | 556 | 639 |

## Figures

In `images/neo4j_demo/`, each in a `_light` and a `_dark` variant:

| File | What it shows |
|---|---|
| `<ds>_overview_1000_*.png` | all 1,000 nodes, every component drawn whole and packed by size |
| `<ds>_demo_100_*.png` | a 100-node slide-sized extract |
| `structure_comparison_*.png` | component structure across the three datasets |

Every 100-node extract is a single connected component in all three datasets.
Each is grown outward from the best-connected question of the largest
component, always through an edge from something already kept, so the result
is connected by construction; the renderer asserts it before drawing. Edges to
the rest of the component are cut at the rim, which the figure says on its
subtitle. The 1,000-node overviews still show the full component structure,
small islands included.

Encoding: question = orange square, gold document = blue circle, linked
document = small aqua circle; `SUPPORTED_BY` solid, `LINKS_TO` dashed. Colour
is never the only channel - role also differs by shape and size, and the two
relationship types by line style. That redundancy is required: aqua and orange
sit in the colour-vision-deficiency floor band under tritanopia, and aqua is
below 3:1 contrast on the light surface.

## Rebuilding

```bash
python Scripts/build_demo_graphs.py --budget 1000   # rebuild + reload Neo4j
python Scripts/build_demo_graphs.py --no-neo4j      # JSON only
python Scripts/render_demo_graphs.py                # redraw the 14 PNGs
```

`build_demo_graphs.py` wipes the database (`MATCH (n) DETACH DELETE n`) before
loading, so it is safe to re-run but it will discard anything else you put
there. It also runs the connectivity gate and exits non-zero if any dataset
lacks a component of `--min-core` nodes. Both scripts are deterministic - same
seed, same sample, same layout.
