// REGLAR demo graphs - Neo4j Browser walkthrough
//
// Open http://localhost:7474, connect to bolt://localhost:7687 as
// neo4j / reglardemo, then paste these one at a time. Queries that return
// nodes and relationships draw a graph, while queries that return scalars
// draw a table, so alternate between them when presenting.
//
// All three datasets live in the one database (Community Edition has a single
// database). They are separated by the `dataset` property and by a second
// label: :TwoWiki, :Hotpot, :MuSiQue.


// ---------------------------------------------------------------- 1. Shape
// What is in here: 1,000 nodes per dataset, 250 questions + 750 documents.
MATCH (n)
RETURN n.dataset AS dataset, labels(n)[1] AS graph, labels(n)[0] AS kind,
       count(*) AS nodes
ORDER BY dataset, kind;


// Relationship totals.
MATCH ()-[r]->()
RETURN type(r) AS relationship, count(*) AS count;


// ------------------------------------------------- 2. One question's evidence
// The unit the whole graph is built from: a question and the documents its
// supporting_facts cite. Swap the dataset to compare.
MATCH p = (q:Question {dataset: 'MuSiQue'})-[:SUPPORTED_BY]->(:Document)
WITH q, collect(p) AS paths
WHERE size(paths) >= 4
RETURN paths LIMIT 1;


// ---------------------------------------------------------- 3. The bridge
// The case REGLAR's recursion exists for: a question whose two gold documents
// are joined by a Wikipedia link, so reaching the second requires following
// the first. This is the picture to show on the "why recursion" slide.
MATCH p = (q:Question {dataset: 'MuSiQue'})-[:SUPPORTED_BY]->(a:Document)
          -[:LINKS_TO]-(b:Document)<-[:SUPPORTED_BY]-(q)
RETURN p LIMIT 25;


// Same thing as a table, if you want to read the questions.
MATCH (q:Question)-[:SUPPORTED_BY]->(a:Document)-[:LINKS_TO]-(b:Document)
      <-[:SUPPORTED_BY]-(q)
WHERE elementId(a) < elementId(b)
RETURN q.dataset AS dataset, q.qtype AS type, q.question AS question,
       a.title AS gold_a, b.title AS gold_b
ORDER BY dataset LIMIT 30;


// ------------------------------------------------------- 4. Hub documents
// The generic pages that soak up links - "United States" and friends. These
// are why a link-following retriever needs a budget: they connect to
// everything and carry almost no answer-bearing signal.
MATCH (d:Document)
WITH d, size([(d)-[:LINKS_TO]-() | 1]) AS links
WHERE links > 0
RETURN d.dataset AS dataset, d.title AS document, links
ORDER BY links DESC LIMIT 15;


// Draw the biggest hub and its neighbourhood.
MATCH (d:Document {dataset: 'Hotpot'})
WITH d, size([(d)-[:LINKS_TO]-() | 1]) AS links
ORDER BY links DESC LIMIT 1
MATCH p = (d)-[:LINKS_TO]-(n)
RETURN p LIMIT 60;


// ------------------------------------------------- 5. Disconnected structure
// Documents that no question cites and no link reaches. This returns nothing
// on the current build - every document is attached to something - which is
// the point: run it to show there are no orphans left.
MATCH (d:Document)
WHERE NOT (d)--()
RETURN d.dataset AS dataset, count(*) AS isolated_documents
ORDER BY dataset;


// Questions whose evidence has no link structure at all: each is its own
// small island, outside the dominant component. This is the "how
// disconnected" number, and it is what the tail of small components in the
// overview figures is made of.
MATCH (q:Question)
WHERE NOT EXISTS {
  MATCH (q)-[:SUPPORTED_BY]->(:Document)-[:LINKS_TO]-(:Document)
}
RETURN q.dataset AS dataset, count(*) AS questions_with_no_link_structure
ORDER BY dataset;


// ------------------------------------------------------ 6. Question types
// The seed-42 type mix, carried into the demo graph by stratified sampling.
MATCH (q:Question)
RETURN q.dataset AS dataset, q.qtype AS type, count(*) AS questions
ORDER BY dataset, questions DESC;


// Four-hop MuSiQue questions and everything they touch - the hardest slice.
MATCH p = (q:Question {dataset: 'MuSiQue', qtype: '4hop'})-[:SUPPORTED_BY]->()
RETURN p LIMIT 80;


// --------------------------------------------------- 7. A slide-sized slice
// About a hundred nodes around the best-connected question in a dataset -
// the Browser equivalent of the *_demo_100_*.png figures.
MATCH (q:Question {dataset: '2Wiki'})
WITH q, size([(q)-[:SUPPORTED_BY]->() | 1]) AS golds
ORDER BY golds DESC LIMIT 6
MATCH p = (q)-[:SUPPORTED_BY]->(d:Document)
OPTIONAL MATCH l = (d)-[:LINKS_TO]-(:Document)
RETURN p, l;
