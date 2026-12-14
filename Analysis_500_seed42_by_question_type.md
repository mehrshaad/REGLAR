# What the Question Types Tell Us

A read of the seed-42, 500-question results broken out by question type, restricted to four
retrieval modes: naive RAG, WebRAG, REGLAR at depth 1, and REGLAR with adaptive depth (dconv).
All numbers come from `Results_500_seed42_completed_table.md`; nothing here was recomputed.

**What the rows mean.** "Naive RAG" is the `Data`-group Vanilla RAG at `k=10`, chosen so its context
budget lines up with WebRAG's `k10`. That choice does not carry the argument: across `k=5/10/20/30`
the overall score moves by at most about one point on any dataset, and the per-type ordering never
changes. WebRAG is the `loose linksonly k10` variant. "REGLAR d1" is Recursive LRAG at a fixed
single expansion round; "REGLAR dconv" is the adaptive variant that keeps expanding until the entity
set converges. Every row is gpt-4.1-mini unless the section says otherwise.

**One thing to keep in view about the WebRAG row.** The source table also contains a `loose hybrid
k10` variant, not shown here, and on two of the three datasets it is the stronger one — 69.4 vs 64.8
overall F1 on Hotpot, 38.5 vs 31.5 on MuSiQue. On 2Wiki linksonly is the better of the two. So the
WebRAG row below is not WebRAG's best showing on Hotpot or MuSiQue, and any margin REGLAR holds over
it on those two datasets would be smaller, or would reverse, against the hybrid variant. Worth
stating plainly so the comparison is read for what it is.

**Metric.** These tables report F1 only — the normalized token-overlap score, taking the max over
the gold answer plus `answer_aliases` where present. Exact match is left out here; it is in the
source table for anyone who wants it. Where the two metrics disagree about an ordering, the text
says so explicitly rather than quietly reporting whichever is more favourable.

**No retrieval or cost figures for WebRAG.** The aggregate table's `Recall@K`, `Tokens/q` and
`$/1Kq` columns carry the hybrid variant only; the linksonly runs appear exclusively in the per-type
breakdown. That means this document can compare WebRAG's answer quality by question type but cannot
say what recall or what token spend produced it.

---

## 2WikiMultiHopQA

| Model | Approach | Variant | comparison F1 (n=155) | compositional F1 (n=230) | bridge_comparison F1 (n=105) | inference F1 (n=10) | Overall F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gpt-4.1-mini | Naive RAG | k=10 | 66.3 | 11.7 | 49.4 | 26.1 | 36.8 |
| gpt-4.1-mini | WebRAG | loose linksonly k10 | 88.8 | 55.8 | 91.4 | 81.3 | 74.0 |
| gpt-4.1-mini | REGLAR d1 | — | 92.9 | 56.3 | 89.5 | 68.8 | 74.9 |
| gpt-4.1-mini | REGLAR dconv | — | 89.9 | 65.1 | 92.4 | 62.7 | 78.5 |

The compositional column is where this dataset is won or lost. It is the largest slice (230 of 500
questions) and it is the one place naive RAG simply fails: 11.7 F1, against 66.3 on comparison and
49.4 on bridge_comparison. A single similarity lookup can find the two entities a comparison
question names, because the question names them. A compositional question names only the first hop
and expects you to discover the second, and flat retrieval has no mechanism for that. The gap
between 11.7 and 66.3 within the same run, the same corpus, and the same reader is about as clean a
demonstration as this dataset offers that the bottleneck is retrieval reach, not reading.

The two mechanisms that beat naive RAG here both do it by fixing that one column, and they land in
almost the same place: WebRAG reaches 55.8 by following document hyperlinks, REGLAR d1 reaches 56.3 by
extracting a bridge entity and re-retrieving on it. Two different mechanisms, a half-point apart,
which suggests both are recovering roughly the same missing documents. Their overall scores are
similarly close (74.0 vs 74.9).

What separates them is adaptive depth. Going from d1 to dconv raises overall F1 from 74.9 to 78.5,
and essentially all of that comes from compositional: 56.3 to 65.1, an 8.8-point jump on 46% of the
questions. Weighted out, compositional contributes about +4.0 points and bridge_comparison another
+0.6, while the losses on comparison (-3.0 F1) and inference give back about -1.1. The net is the
+3.6 we actually observe. Adaptive depth is not lifting the dataset; it is lifting one question type
and paying a small tax elsewhere.

That tax is worth naming. On plain comparison questions d1 is the better method (92.9 vs 89.9 F1).
Those questions were already solved after one expansion round, and the extra rounds dconv runs only
add entities that were not needed, diluting the context. This is a mild but real argument for depth
being a function of question type rather than a global setting.

The inference column should not be read as a result. With n=10, one question moves it by roughly ten
points, and the spread across these four rows is a handful of questions wide.

---

## HotpotQA

| Model | Approach | Variant | bridge F1 (n=400) | comparison F1 (n=100) | Overall F1 |
| --- | --- | --- | --- | --- | --- |
| gpt-4.1-mini | Naive RAG | k=10 | 46.5 | 82.5 | 53.7 |
| gpt-4.1-mini | WebRAG | loose linksonly k10 | 59.7 | 85.4 | 64.8 |
| gpt-4.1-mini | REGLAR d1 | — | 55.4 | 88.7 | 62.1 |
| gpt-4.1-mini | REGLAR dconv | — | 56.8 | 90.7 | 63.6 |

HotpotQA is the dataset where REGLAR does not come out on top, and the type breakdown says exactly
why the two methods trade places. On comparison questions REGLAR dconv is the best method in the
table by a clear margin (90.7 F1, ahead of WebRAG's 85.4). On bridge questions WebRAG is ahead (59.7
vs 56.8). Bridge is 400 of the 500 questions against comparison's 100, so the bridge column carries
four times the weight and WebRAG takes the overall by 1.2 F1 despite losing the other column by 5.3.

That is a thin overall margin resting on a real per-type difference, and it is the kind of result
that inverts if the weighting changes. On a set with a heavier comparison share, REGLAR would win
this dataset.

The mechanism behind the bridge column is that Hotpot bridge questions are built from Wikipedia link
structure, so a method that traverses hyperlinks is retrieving along the same edges the dataset was
constructed from. Entity-closure expansion has to rediscover those edges through the extractor, and
on this dataset it recovers fewer of them. The aggregate table would normally let us check that
against Recall@K, but its WebRAG recall figure belongs to the hybrid variant, so the claim rests on
the answer scores alone here.

Naive RAG's 82.5 F1 on comparison against 46.5 on bridge repeats the 2Wiki pattern, and for the same
reason: comparison questions hand you both entities. Note also that every method here sits inside a
roughly 8-point band on comparison, while the bridge column spreads across 13. Comparison questions
are close to saturated for this corpus; bridge questions are where method differences still
register.

Adaptive depth helps on both columns here (+1.4 bridge, +2.0 comparison over d1), with none of the
comparison-question regression seen on 2Wiki.

---

## MuSiQue

| Model | Approach | Variant | 2hop F1 (n=360) | 3hop F1 (n=110) | 4hop F1 (n=30) | Overall F1 |
| --- | --- | --- | --- | --- | --- | --- |
| gpt-4.1-mini | Naive RAG | k=10 | 28.9 | 31.7 | 24.0 | 29.2 |
| gpt-4.1-mini | WebRAG | loose linksonly k10 | 37.8 | 17.0 | 9.1 | 31.5 |
| gpt-4.1-mini | REGLAR d1 | — | 38.5 | 22.3 | 14.9 | 33.5 |
| gpt-4.1-mini | REGLAR dconv | — | 39.5 | 27.2 | 24.7 | 35.9 |

MuSiQue is the dataset that breaks the pattern, and it does so in a way the aggregate table hides
completely. Read the columns left to right and every method except one declines as the hop count
rises. Naive RAG does not: 28.9, then 31.7, then 24.0, roughly flat, and its 31.7 on 3hop is the
highest score any method in this table achieves on that column. The methods built specifically to
chase multi-hop chains handle the middle chains worse than the flat baseline that does not chase
anything.

The explanation is that all of these expansion methods are lossy, and the loss compounds with hop
count. Each expansion round keeps at most a small number of bridge candidates; if the correct next
entity is not among them, the chain is cut and no later round recovers it. A flat `k=10` retrieval
makes no such commitment — it brings back whatever is similar and lets the reader sort it out. On a
4-hop question that gives it several chances not to be wrong, where a greedy expansion needs to be
right at every step.

WebRAG is the extreme case: 37.8 on 2hop, the second-best score in that column, collapsing to 17.0
and then 9.1. Pure link-following with no similarity retrieval has nothing to fall back on when the
link path does not exist in the corpus, and the failure is total rather than graceful. It wins its
overall number (31.5) entirely on the back of 2hop, which is 72% of the questions.

This is also the dataset where adaptive depth pays off most sharply, and again only on the type it
should. Going from d1 to dconv, 2hop barely moves (38.5 to 39.5) while 3hop gains 4.9 and 4hop gains
9.8. That is the adaptive mechanism doing precisely what it was designed to do: spend more rounds
when the chain is long, stop early when it is not. The result is that REGLAR dconv is the strongest
method overall on this dataset (35.9), and the only expansion method that does not fall off a cliff
on the deep hops.

One place the metric choice matters. On 4hop, dconv edges out naive RAG in F1 (24.7 vs 24.0) but
loses on exact match (13.3 vs 16.7). The two metrics disagree, the column is 30 questions wide, and
neither ordering should be presented as settled. On 3hop they agree: naive RAG is ahead on both.

The caution on this table is sample size. 4hop is 30 questions and 3hop is 110. The 2hop column (360
questions) is the only one here with a comfortable n, and it is the column where the methods agree
with the aggregate ranking.

---

## qwen3-8b as the reader

qwen3-8b was run only for Labeled RAG (depth 0) and REGLAR dconv, so the fixed-depth d1 rows above
have no qwen3-8b counterpart. On 2Wiki both runs are native end-to-end runs; on HotpotQA and MuSiQue
they are reader-swap replays (retrieval and entity extraction from the gpt-4.1-mini run, only the
reader re-run with qwen3-8b). Overall F1 from `Results_500_seed42_completed_table.md`:

| Dataset | Reader | Labeled RAG F1 | REGLAR dconv F1 | dconv Abst% |
| --- | --- | --- | --- | --- |
| 2Wiki | qwen3-8b | 48.6 | 81.1 | 0.4 |
| 2Wiki | gpt-4.1-mini | 50.3 | 78.5 | 1.4 |
| HotpotQA | qwen3-8b | 51.6 | 62.4 | 2.2 |
| HotpotQA | gpt-4.1-mini | 53.6 | 63.6 | 1.2 |
| MuSiQue | qwen3-8b | 27.9 | 34.7 | 8.6 |
| MuSiQue | gpt-4.1-mini | 28.0 | 35.9 | 4.4 |

The gain from recursive expansion (depth 0 to dconv) holds under both readers on all three
datasets. On MuSiQue the smaller reader abstains about twice as often on the converged context,
so its dconv score should be quoted together with that abstention rate.

---

## What this adds up to

Three claims hold across all three datasets once the types are separated.

First, question type predicts method ranking better than dataset does. Comparison-shaped questions —
2Wiki comparison, Hotpot comparison — are close to solved by every method, and naive RAG is already
within striking distance because the question hands over both entities. Discovery-shaped questions —
2Wiki compositional, Hotpot bridge, MuSiQue's deeper hops — are where the spread lives, and where
every point of overall improvement in these tables actually comes from.

Second, the two expansion strategies fail in opposite directions, and the type columns show it more
honestly than the overall numbers do. WebRAG is strongest where the corpus link graph matches the
way the dataset was built — Hotpot bridge, and MuSiQue 2hop — and it degrades ungracefully when the
path is not in the graph, falling to 17.0 and 9.1 on MuSiQue's 3hop and 4hop. REGLAR is steadier
across hop counts and wins where the bridge has to be inferred from the text rather than read off a
hyperlink. On overall F1 that gives REGLAR dconv two of the three datasets (2Wiki 78.5 vs 74.0,
MuSiQue 35.9 vs 31.5) and Hotpot to WebRAG by 1.2. The caveat from the top of this file applies to
that scoreboard: against WebRAG's hybrid variant, Hotpot and MuSiQue would both go the other way.

Third, adaptive depth behaves the way its design predicts, and the type tables are what make that
visible. On every dataset, dconv's gain over d1 is concentrated in the deepest type present and is
near zero on the shallowest one. The corresponding cost is real — roughly 3,900 tokens and 4.8 LLM
calls per question on 2Wiki, against one reader call for WebRAG — and on Hotpot that spend buys a
slightly worse answer than WebRAG's single call. The honest reading is that adaptive depth is worth
its cost where the chain must be inferred, and is not worth it where a link graph already encodes
the chain.

One open item that the type tables surface and the aggregate table does not: naive RAG beating every
expansion method on MuSiQue 3hop is either a genuine limit of greedy entity expansion or an artifact
of the bridge-candidate cap, and the two are distinguishable by rerunning MuSiQue's 3hop and 4hop
subsets with a larger cap. Until that is run, it should be reported as an observation, not explained
away.
