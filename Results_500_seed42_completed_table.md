# Completed Results: 500 Questions, Seed 42

Computed from completed local `Data/*/Results_500_seed42` and `Benchmarks/*/*500_seed42*.json` outputs. Each dataset/approach now has at most one qwen3-8b result file, `openrouter_qwen3-8b.jsonl` (see **qwen3-8b runs** below), so there is one qwen3-8b row per method. Scores are percentages except tokens, cost, and calls.

## How to Read This File

This table compares completed 500-question, seed-42 runs across three datasets: 2WikiMultiHopQA, HotpotQA, and MuSiQue. `Group=Benchmark` means the run came from `Benchmarks/...`; `Group=Data` means it came from the main REGLAR/LabelRAG result folders under `Data/.../Results_500_seed42`.

The metrics are computed from the saved result JSON files:

- `EM`: exact-match answer accuracy after normalization.
- `F1`: token-overlap answer F1 after normalization. For MuSiQue, aliases are included when present.
- `Recall@K`: fraction of gold supporting-fact titles retrieved in the context.
- `AvgCtx`: average retrieved context size per question, taken directly from the recorded `retrieval_context.total_chunks_retrieved` field of each result file.
- `Abst%`: percentage of answers treated as abstentions, such as `unknown` or `unknown based on ...`.
- `Tokens/q`: average recorded total LLM tokens per question.
- `$/1Kq`: recorded average generation cost scaled to 1,000 questions.
- `Calls`: average LLM calls per question.

## Method Explanations

### BM25

Code path: `Benchmarks/BM25/__init__.py`.

BM25 is the lexical sparse-retrieval baseline. It tokenizes each corpus paragraph with lowercase whitespace splitting, builds a `rank_bm25.BM25Okapi` index, scores each document against the raw question tokens, sorts by BM25 score, deduplicates by title, and returns the top `k` documents. The retrieved documents are passed to the shared benchmark `Generator`, which fills `Prompts/RAG/prompt.txt` with `{question}` and `{context}` and makes one reader LLM call. This method tests how far simple keyword matching plus one generation call can go without dense embeddings, entity labels, graph expansion, or iterative reasoning.

### BM25+Rerank

Code path: `Benchmarks/BM25_Rerank/__init__.py`.

BM25+Rerank first uses BM25 to collect a larger candidate pool (`bm25_top_n`, configured in the benchmark runner), then reranks those candidates with the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`. The cross-encoder scores each `(question, document)` pair jointly, which is more expensive than plain BM25 retrieval but does not add LLM calls. After reranking, the code deduplicates by document title and keeps the top `k` contexts. The same shared benchmark reader prompt then generates the answer in one LLM call.

### DenseRAG

Code path: `Benchmarks/DenseRAG/__init__.py`.

DenseRAG embeds every corpus document with SentenceTransformers using the unified embedder `all-mpnet-base-v2`. At query time, it embeds the question and performs exhaustive L2 nearest-neighbor search over the stored embeddings. The implementation uses NumPy instead of FAISS at runtime to avoid a local FAISS/OpenMP crash, but the retrieval objective is still exact dense vector search. Retrieved documents are deduplicated by title, then sent to the shared `Generator` for one reader LLM call. This baseline tests semantic retrieval without entity labels or graph expansion.

### IRCoT

Code path: `Benchmarks/IRCoT/__init__.py`.

IRCoT is an iterative retrieve-and-reason baseline. It starts with BM25 retrieval over the shared corpus, retrieving `K_STEP=4` paragraphs. The LLM is then prompted to write one next reasoning sentence. If that sentence contains a final answer in the expected form, the loop stops. Otherwise, the generated reasoning sentence becomes a new retrieval query, new BM25 paragraphs are added, and the process repeats up to `MAX_STEPS=6` with at most `MAX_PARAGRAPHS=15` accumulated paragraphs. If no final answer is produced during the loop, IRCoT falls back to a final reader prompt over the accumulated paragraphs. This is why IRCoT has multiple LLM calls per question and much higher token usage.

### WebRAG

Code paths: `Benchmarks/WebRAG/RAG/rag.py`, `Benchmarks/WebRAG/RAG/relatedData.py`, and benchmark output files under `Benchmarks/WebRAG/...`.

WebRAG augments retrieval with document-link structure. The `linksonly` variant retrieves documents through hyperlink/related-document expansion, while the `hybrid` variant combines normal RAG retrieval with related linked data. The retrieved linked documents are merged into the context before generation. In these result files, WebRAG still uses one final reader call per question, but its context is graph-expanded using document relationships instead of only query-to-document similarity. This makes it especially strong when the answer requires following a connected-document path.

### Vanilla RAG

Code path: `LabelRAG/label_rag.py`, `LabelRAG.run(..., k_list=[...])`.

Vanilla RAG is the main pipeline's dense-retrieval baseline. It embeds the question, retrieves ChromaDB chunks by similarity, over-fetches to avoid duplicate titles, deduplicates to `k` distinct documents, formats those documents as context, and calls the reader once. It does not perform entity extraction, label matching, recursion, or graph-style expansion. The saved Vanilla RAG files contain four complete `k` groups (`k=5,10,20,30`), so the table reports each group separately.

### Labeled RAG

Code path: `LabelRAG/label_rag.py`, `LabelRAG.run(..., depth=0)`.

Labeled RAG first extracts entities from the question using an entity-extraction LLM call outside the reader. It then matches those entities against cached ChromaDB document labels/titles. Matching supports exact matching, partial matching, underscore/space normalization, and a guarded reverse-containment fix for cases where an extracted entity is more specific than the stored title. Retrieved label-matched chunks are scored for relevance, formatted as context, and sent to the reader. This usually costs two LLM calls per question: one entity extraction call and one reader call.

### Recursive LRAG d1-d5

Code path: `LabelRAG/label_rag.py`, especially `_recursive_entity_closure`.

Recursive LRAG extends Labeled RAG by repeatedly expanding the entity set. Starting from the question entities, each round retrieves chunks for the current entity set, formats a compact extraction context, asks the entity extractor for new entities from that content, keeps up to `BRIDGE_CANDIDATES=3` new bridge entities, deduplicates them, and adds them to the entity set. Fixed-depth variants `d1` through `d5` run at most that many expansion rounds. After expansion, all discovered entities are used for label-based retrieval, and the reader answers from the resulting context. Deeper runs usually increase recall and token/call cost.

### REGLAR dconv

Code path: `LabelRAG/label_rag.py`, `LabelRAG.run(..., depth="conv")`.

REGLAR dconv is the adaptive recursive variant. It runs the same recursive entity-closure loop as Recursive LRAG, but instead of stopping at a fixed depth, it continues until the entity set converges, reaches the entity cap, or hits the safety ceiling `MAX_ADAPTIVE_ROUNDS=12`. The implementation keeps question-anchor entities, caps the final entity set with relevance ranking when needed, then retrieves label-matched chunks for the converged entity set and calls the reader. In the table, this is the flagship adaptive method: it aims to gather enough bridge evidence without choosing one manually fixed recursion depth.

### Shared Benchmark Generator

Code path: `Benchmarks/func.py`.

The benchmark methods use the same `run_evaluation` and `Generator` wrapper. `run_evaluation` loads the same seed-42 question files used by the main pipeline, calls the retriever, calls the generator, and saves a uniform JSON result containing the gold answer, prediction, supporting facts, retrieved contexts, latency, token usage, and cost. The `Generator` builds the reader prompt from `Prompts/RAG/prompt.txt`, counts tokens with `tiktoken`, and estimates cost from the local `LLM_PRICING` map. This shared wrapper is why BM25, BM25+Rerank, DenseRAG, IRCoT fallback calls, and WebRAG-style saved outputs can be evaluated with the same table code.

## Results

| Group     | Dataset | Model        | Approach               | Variant          | N   | EM   | F1   | Recall@K | AvgCtx | Abst% | Tokens/q | $/1Kq | Calls |
| --------- | ------- | ------------ | ---------------------- | ---------------- | --- | ---- | ---- | -------- | ------ | ----- | -------- | ----- | ----- |
| Benchmark | 2Wiki   | gpt-4.1-mini | BM25                   | k=10             | 500 | 30.8 | 33.1 | 39.7     | 10.00  | 11.6  | 1350     | 0.545 | 1.00  |
| Benchmark | 2Wiki   | gpt-4.1-mini | BM25+Rerank            | k=10             | 500 | 36.4 | 38.5 | 49.9     | 10.00  | 7.0   | 1421     | 0.574 | 1.00  |
| Benchmark | 2Wiki   | gpt-4.1-mini | DenseRAG               | k=10             | 500 | 40.6 | 43.9 | 57.7     | 10.00  | 4.4   | 1012     | 0.410 | 1.00  |
| Benchmark | 2Wiki   | gpt-4.1-mini | IRCoT                  |                  | 500 | 41.2 | 46.8 | 51.3     | 12.88  | 8.2   | 8561     | 3.609 | 5.18  |
| Benchmark | 2Wiki   | gpt-4.1-mini | WebRAG                 | loose hybrid k10 | 500 | 65.4 | 71.5 | 96.0     | 12.39  | 1.0   | 1412     | 0.570 | 1.00  |
| Benchmark | 2Wiki   | qwen3-8b     | IRCoT                  |                  | 500 | 28.8 | 33.2 | 41.2     | 8.77   | 15.8  | 7494     | 0.000 | 5.14  |
| Data      | 2Wiki   | gpt-4.1-mini | Vanilla RAG            | k=10             | 500 | 34.2 | 36.8 | 50.2     | 10.00  | 9.4   | 684      | 0.279 | 1.00  |
| Data      | 2Wiki   | gpt-4.1-mini | Vanilla RAG            | k=20             | 500 | 36.0 | 38.4 | 57.6     | 20.00  | 10.0  | 686      | 0.280 | 1.00  |
| Data      | 2Wiki   | gpt-4.1-mini | Vanilla RAG            | k=30             | 500 | 37.0 | 39.4 | 61.9     | 30.00  | 10.2  | 688      | 0.280 | 1.00  |
| Data      | 2Wiki   | gpt-4.1-mini | Vanilla RAG            | k=5              | 500 | 32.8 | 35.3 | 42.5     | 5.00   | 11.2  | 680      | 0.277 | 1.00  |
| Data      | 2Wiki   | gpt-4.1-mini | Labeled RAG            |                  | 500 | 48.0 | 50.3 | 67.2     | 5.36   | 12.8  | 955      | 0.399 | 2.00  |
| Data      | 2Wiki   | gpt-4.1-mini | Recursive LRAG d1      |                  | 500 | 69.4 | 74.9 | 98.0     | 6.61   | 1.4   | 1726     | 0.731 | 3.00  |
| Data      | 2Wiki   | gpt-4.1-mini | Recursive LRAG d2      |                  | 500 | 69.2 | 75.2 | 98.4     | 8.02   | 1.0   | 2643     | 1.124 | 3.92  |
| Data      | 2Wiki   | gpt-4.1-mini | Recursive LRAG d3      |                  | 500 | 70.2 | 76.4 | 98.5     | 8.36   | 1.6   | 3234     | 1.378 | 4.46  |
| Data      | 2Wiki   | gpt-4.1-mini | Recursive LRAG d4      |                  | 500 | 70.0 | 75.6 | 98.8     | 8.37   | 1.2   | 3533     | 1.511 | 4.68  |
| Data      | 2Wiki   | gpt-4.1-mini | Recursive LRAG d5      |                  | 500 | 69.2 | 75.3 | 98.5     | 8.26   | 1.6   | 3664     | 1.576 | 4.73  |
| Data      | 2Wiki   | gpt-4.1-mini | REGLAR dconv           |                  | 500 | 72.6 | 78.5 | 98.6     | 8.39   | 1.4   | 3936     | 1.703 | 4.85  |
| Data      | 2Wiki   | qwen3-8b     | Labeled RAG            |                  | 500 | 46.2 | 48.6 | 67.1     | 5.36   | 7.6   | 971      | 0.189 | 2.00  |
| Data      | 2Wiki   | qwen3-8b     | REGLAR dconv           |                  | 500 | 75.6 | 81.1 | 98.6     | 8.41   | 0.4   | 3953     | 1.385 | 4.89  |
| Benchmark | Hotpot  | gpt-4.1-mini | BM25                   | k=10             | 500 | 42.6 | 55.1 | 62.6     | 10.00  | 1.4   | 1415     | 0.570 | 1.00  |
| Benchmark | Hotpot  | gpt-4.1-mini | BM25+Rerank            | k=10             | 500 | 49.2 | 60.5 | 72.4     | 10.00  | 0.4   | 1439     | 0.581 | 1.00  |
| Benchmark | Hotpot  | gpt-4.1-mini | DenseRAG               | k=10             | 500 | 45.2 | 57.4 | 71.7     | 10.00  | 1.8   | 1371     | 0.553 | 1.00  |
| Benchmark | Hotpot  | gpt-4.1-mini | IRCoT                  |                  | 500 | 48.0 | 64.2 | 76.1     | 10.44  | 0.4   | 5260     | 2.249 | 4.16  |
| Benchmark | Hotpot  | gpt-4.1-mini | WebRAG                 | loose hybrid k10 | 500 | 54.8 | 69.4 | 87.1     | 15.54  | 0.2   | 2078     | 0.836 | 1.00  |
| Benchmark | Hotpot  | qwen3-8b     | IRCoT                  |                  | 500 | 40.2 | 51.5 | 63.0     | 7.32   | 4.0   | 3740     | 0.000 | 3.40  |
| Data      | Hotpot  | gpt-4.1-mini | Vanilla RAG            | k=10             | 500 | 41.2 | 53.7 | 68.4     | 10.00  | 1.0   | 841      | 0.343 | 1.00  |
| Data      | Hotpot  | gpt-4.1-mini | Vanilla RAG            | k=20             | 500 | 41.6 | 54.2 | 75.7     | 20.00  | 1.4   | 839      | 0.342 | 1.00  |
| Data      | Hotpot  | gpt-4.1-mini | Vanilla RAG            | k=30             | 500 | 41.2 | 53.7 | 79.1     | 30.00  | 1.6   | 838      | 0.341 | 1.00  |
| Data      | Hotpot  | gpt-4.1-mini | Vanilla RAG            | k=5              | 500 | 40.2 | 52.2 | 59.8     | 5.00   | 1.4   | 844      | 0.343 | 1.00  |
| Data      | Hotpot  | gpt-4.1-mini | Labeled RAG            |                  | 500 | 40.6 | 53.6 | 64.1     | 7.14   | 1.4   | 1308     | 0.541 | 2.00  |
| Data      | Hotpot  | gpt-4.1-mini | Recursive LRAG d1      |                  | 500 | 47.2 | 62.1 | 73.8     | 8.14   | 0.6   | 2070     | 0.854 | 3.00  |
| Data      | Hotpot  | gpt-4.1-mini | Recursive LRAG d2      |                  | 500 | 48.6 | 62.1 | 73.5     | 8.49   | 0.8   | 2664     | 1.099 | 3.59  |
| Data      | Hotpot  | gpt-4.1-mini | Recursive LRAG d3      |                  | 500 | 48.2 | 61.5 | 74.0     | 8.31   | 1.2   | 2864     | 1.182 | 3.76  |
| Data      | Hotpot  | gpt-4.1-mini | Recursive LRAG d4      |                  | 500 | 48.0 | 62.3 | 74.2     | 8.26   | 1.0   | 2792     | 1.149 | 3.73  |
| Data      | Hotpot  | gpt-4.1-mini | Recursive LRAG d5      |                  | 500 | 48.6 | 63.2 | 74.1     | 8.37   | 0.8   | 2901     | 1.196 | 3.77  |
| Data      | Hotpot  | gpt-4.1-mini | REGLAR dconv           |                  | 500 | 49.2 | 63.6 | 73.9     | 8.41   | 1.2   | 2947     | 1.215 | 3.79  |
| Data      | Hotpot  | qwen3-8b     | Labeled RAG            |                  | 500 | 40.8 | 51.6 | 62.4     | 7.06   | 4.0   | 1276     | 0.528 | 2.00  |
| Data      | Hotpot  | qwen3-8b     | REGLAR dconv           |                  | 500 | 48.6 | 62.4 | 73.9     | 8.41   | 2.2   | 2947     | 1.215 | 3.79  |
| Benchmark | MuSiQue | gpt-4.1-mini | BM25                   | k=10             | 500 | 12.4 | 21.7 | 34.1     | 10.00  | 6.6   | 2092     | 0.842 | 1.00  |
| Benchmark | MuSiQue | gpt-4.1-mini | BM25+Rerank            | k=10             | 500 | 15.6 | 26.1 | 43.1     | 10.00  | 3.4   | 2689     | 1.082 | 1.00  |
| Benchmark | MuSiQue | gpt-4.1-mini | DenseRAG               | k=10             | 500 | 20.8 | 30.5 | 52.6     | 10.00  | 2.0   | 2195     | 0.884 | 1.00  |
| Benchmark | MuSiQue | gpt-4.1-mini | IRCoT                  |                  | 500 | 26.6 | 39.9 | 55.9     | 12.61  | 3.6   | 11856    | 4.930 | 5.16  |
| Benchmark | MuSiQue | gpt-4.1-mini | WebRAG                 | loose hybrid k10 | 500 | 28.2 | 38.5 | 66.4     | 14.04  | 1.2   | 3987     | 1.601 | 1.00  |
| Data      | MuSiQue | gpt-4.1-mini | Vanilla RAG            | k=10             | 500 | 20.4 | 29.2 | 56.8     | 9.99   | 4.6   | 936      | 0.380 | 1.00  |
| Data      | MuSiQue | gpt-4.1-mini | Vanilla RAG            | k=20             | 500 | 20.2 | 29.2 | 63.4     | 20.00  | 3.8   | 935      | 0.379 | 1.00  |
| Data      | MuSiQue | gpt-4.1-mini | Vanilla RAG            | k=30             | 500 | 19.4 | 28.4 | 67.4     | 30.00  | 3.8   | 935      | 0.379 | 1.00  |
| Data      | MuSiQue | gpt-4.1-mini | Vanilla RAG            | k=5              | 500 | 20.6 | 29.7 | 50.7     | 4.98   | 4.6   | 935      | 0.380 | 1.00  |
| Data      | MuSiQue | gpt-4.1-mini | Labeled RAG            |                  | 500 | 18.8 | 28.0 | 51.6     | 6.66   | 4.6   | 1518     | 0.621 | 2.00  |
| Data      | MuSiQue | gpt-4.1-mini | Recursive LRAG d1      |                  | 500 | 24.4 | 33.5 | 56.7     | 7.44   | 4.0   | 2584     | 1.055 | 3.00  |
| Data      | MuSiQue | gpt-4.1-mini | Recursive LRAG d2      |                  | 500 | 26.0 | 35.4 | 57.7     | 7.68   | 4.6   | 3561     | 1.451 | 3.80  |
| Data      | MuSiQue | gpt-4.1-mini | Recursive LRAG d3      |                  | 500 | 26.0 | 34.7 | 57.3     | 7.83   | 4.6   | 3941     | 1.606 | 4.05  |
| Data      | MuSiQue | gpt-4.1-mini | Recursive LRAG d4      |                  | 500 | 27.0 | 36.2 | 58.0     | 7.84   | 4.0   | 3960     | 1.613 | 4.07  |
| Data      | MuSiQue | gpt-4.1-mini | Recursive LRAG d5      |                  | 500 | 25.8 | 35.0 | 57.4     | 7.88   | 4.4   | 4039     | 1.645 | 4.10  |
| Data      | MuSiQue | gpt-4.1-mini | REGLAR dconv           |                  | 500 | 27.0 | 35.9 | 57.7     | 7.84   | 4.4   | 3985     | 1.624 | 4.09  |
| Data      | MuSiQue | qwen3-8b     | Labeled RAG            |                  | 500 | 20.2 | 27.9 | 51.6     | 6.66   | 9.0   | 1518     | 0.621 | 2.00  |
| Data      | MuSiQue | qwen3-8b     | REGLAR dconv           |                  | 500 | 27.2 | 34.7 | 57.7     | 7.84   | 8.6   | 3985     | 1.624 | 4.09  |

## Notes

- Included 56 completed rows; skipped 0 non-500 groups/files. The three WebRAG `loose linksonly k10` runs are complete but are only shown in the per-question-type tables below.
- Vanilla RAG files contain four complete `k` groups, so each `k` is shown as a separate row.
- `$/1Kq` is derived from recorded per-query `retrieval_context.cost.total_cost`; benchmark rows without recorded token/cost fields show `0.000`.

---

## Results by Question Type

Same runs, same files, and same approach names as the **Results** table above, broken out by the `type` field recorded on every question. EM and F1 are the identical metrics used above (normalized exact match and token-overlap F1, max over gold answer plus `answer_aliases` where present), just computed over each type's subset instead of all 500 questions. The per-type question counts are fixed by the shared seed-42 sample, so they are the same for every method in a dataset and are given once in each table header. Each row's `Overall` EM/F1 equals that run's row in the aggregate table, which is how these numbers were verified.

### qwen3-8b runs

qwen3-8b was evaluated only for `Labeled RAG` and `REGLAR dconv` (plus the IRCoT benchmark). The 2Wiki `Labeled RAG` and `REGLAR dconv` files are native end-to-end runs. The HotpotQA and MuSiQue files are reader-swap replays (`Scripts/replay_reader.py`): retrieval and entity extraction are the saved gpt-4.1-mini run, and only the reader is qwen/qwen3-8b; each record carries `replayed_from: openai/gpt-4.1-mini`. Because retrieval is reused, their Recall/AvgCtx/token/cost columns are those of the gpt-4.1-mini retrieval, not separate measurements. No qwen3-8b results exist for fixed depths d1-d5.

### 2WikiMultiHopQA

| Group     | Model        | Approach          | Variant             | comparison EM (n=155) | comparison F1 | compositional EM (n=230) | compositional F1 | bridge_comparison EM (n=105) | bridge_comparison F1 | inference EM (n=10) | inference F1 | Overall EM | Overall F1 |
| --------- | ------------ | ----------------- | ------------------- | --------------------- | ------------- | ------------------------ | ---------------- | ---------------------------- | -------------------- | ------------------- | ------------ | ---------- | ---------- |
| Benchmark | gpt-4.1-mini | BM25              | k=10                | 55.5                  | 56.7          | 4.8                      | 7.5              | 52.4                         | 54.2                 | 20.0                | 34.2         | 30.8       | 33.1       |
| Benchmark | gpt-4.1-mini | BM25+Rerank       | k=10                | 63.9                  | 64.8          | 7.8                      | 10.4             | 59.0                         | 60.8                 | 30.0                | 44.5         | 36.4       | 38.5       |
| Benchmark | gpt-4.1-mini | DenseRAG          | k=10                | 73.5                  | 75.4          | 10.0                     | 14.3             | 62.9                         | 64.1                 | 0.0                 | 26.1         | 40.6       | 43.9       |
| Benchmark | gpt-4.1-mini | IRCoT             |                     | 64.5                  | 66.1          | 17.4                     | 26.8             | 60.0                         | 62.5                 | 30.0                | 42.7         | 41.2       | 46.8       |
| Benchmark | gpt-4.1-mini | WebRAG            | loose hybrid k10    | 86.5                  | 87.1          | 41.3                     | 52.8             | 89.5                         | 89.5                 | 40.0                | 70.5         | 65.4       | 71.5       |
| Benchmark | gpt-4.1-mini | WebRAG            | loose linksonly k10 | 87.7                  | 88.8          | 45.2                     | 55.8             | 90.5                         | 91.4                 | 60.0                | 81.3         | 68.2       | 74.0       |
| Benchmark | qwen3-8b     | IRCoT             |                     | 47.7                  | 51.8          | 12.6                     | 16.9             | 38.1                         | 41.9                 | 10.0                | 29.2         | 28.8       | 33.2       |
| Data      | gpt-4.1-mini | Vanilla RAG       | k=10                | 65.2                  | 66.3          | 8.7                      | 11.7             | 47.6                         | 49.4                 | 0.0                 | 26.1         | 34.2       | 36.8       |
| Data      | gpt-4.1-mini | Vanilla RAG       | k=20                | 67.1                  | 68.2          | 8.7                      | 11.5             | 53.3                         | 54.6                 | 0.0                 | 26.1         | 36.0       | 38.4       |
| Data      | gpt-4.1-mini | Vanilla RAG       | k=30                | 71.0                  | 71.8          | 8.3                      | 11.2             | 53.3                         | 54.3                 | 0.0                 | 27.2         | 37.0       | 39.4       |
| Data      | gpt-4.1-mini | Vanilla RAG       | k=5                 | 63.9                  | 64.8          | 7.4                      | 10.3             | 45.7                         | 47.5                 | 0.0                 | 26.1         | 32.8       | 35.3       |
| Data      | gpt-4.1-mini | Labeled RAG       |                     | 93.5                  | 93.5          | 7.4                      | 11.3             | 73.3                         | 73.3                 | 10.0                | 32.7         | 48.0       | 50.3       |
| Data      | gpt-4.1-mini | Recursive LRAG d1 |                     | 92.9                  | 92.9          | 45.2                     | 56.3             | 89.5                         | 89.5                 | 50.0                | 68.8         | 69.4       | 74.9       |
| Data      | gpt-4.1-mini | Recursive LRAG d2 |                     | 91.0                  | 91.0          | 46.1                     | 58.1             | 90.5                         | 90.5                 | 40.0                | 62.7         | 69.2       | 75.2       |
| Data      | gpt-4.1-mini | Recursive LRAG d3 |                     | 91.6                  | 91.9          | 47.0                     | 59.4             | 92.4                         | 92.4                 | 40.0                | 62.7         | 70.2       | 76.4       |
| Data      | gpt-4.1-mini | Recursive LRAG d4 |                     | 91.6                  | 91.6          | 47.0                     | 58.2             | 91.4                         | 91.4                 | 40.0                | 62.7         | 70.0       | 75.6       |
| Data      | gpt-4.1-mini | Recursive LRAG d5 |                     | 91.0                  | 91.0          | 46.1                     | 58.3             | 90.5                         | 90.5                 | 40.0                | 62.7         | 69.2       | 75.3       |
| Data      | gpt-4.1-mini | REGLAR dconv      |                     | 89.7                  | 89.9          | 53.5                     | 65.1             | 92.4                         | 92.4                 | 40.0                | 62.7         | 72.6       | 78.5       |
| Data      | qwen3-8b     | Labeled RAG       |                     | 98.7                  | 98.7          | 7.4                      | 11.2             | 56.2                         | 57.3                 | 20.0                | 40.1         | 46.2       | 48.6       |
| Data      | qwen3-8b     | REGLAR dconv      |                     | 98.1                  | 98.6          | 52.6                     | 62.9             | 95.2                         | 95.2                 | 50.0                | 80.5         | 75.6       | 81.1       |

### HotpotQA

| Group     | Model        | Approach               | Variant             | bridge EM (n=400) | bridge F1 | comparison EM (n=100) | comparison F1 | Overall EM | Overall F1 |
| --------- | ------------ | ---------------------- | ------------------- | ----------------- | --------- | --------------------- | ------------- | ---------- | ---------- |
| Benchmark | gpt-4.1-mini | BM25                   | k=10                | 36.0              | 49.8      | 69.0                  | 76.3          | 42.6       | 55.1       |
| Benchmark | gpt-4.1-mini | BM25+Rerank            | k=10                | 43.8              | 55.9      | 71.0                  | 78.9          | 49.2       | 60.5       |
| Benchmark | gpt-4.1-mini | DenseRAG               | k=10                | 38.5              | 51.6      | 72.0                  | 81.0          | 45.2       | 57.4       |
| Benchmark | gpt-4.1-mini | IRCoT                  |                     | 42.5              | 61.3      | 70.0                  | 75.8          | 48.0       | 64.2       |
| Benchmark | gpt-4.1-mini | WebRAG                 | loose hybrid k10    | 49.0              | 65.2      | 78.0                  | 86.6          | 54.8       | 69.4       |
| Benchmark | gpt-4.1-mini | WebRAG                 | loose linksonly k10 | 45.2              | 59.7      | 78.0                  | 85.4          | 51.8       | 64.8       |
| Benchmark | qwen3-8b     | IRCoT                  |                     | 36.0              | 48.8      | 57.0                  | 62.2          | 40.2       | 51.5       |
| Data      | gpt-4.1-mini | Vanilla RAG            | k=10                | 33.0              | 46.5      | 74.0                  | 82.5          | 41.2       | 53.7       |
| Data      | gpt-4.1-mini | Vanilla RAG            | k=20                | 33.2              | 46.8      | 75.0                  | 83.9          | 41.6       | 54.2       |
| Data      | gpt-4.1-mini | Vanilla RAG            | k=30                | 32.8              | 46.1      | 75.0                  | 83.9          | 41.2       | 53.7       |
| Data      | gpt-4.1-mini | Vanilla RAG            | k=5                 | 32.8              | 45.7      | 70.0                  | 78.3          | 40.2       | 52.2       |
| Data      | gpt-4.1-mini | Labeled RAG            |                     | 31.0              | 44.8      | 79.0                  | 88.7          | 40.6       | 53.6       |
| Data      | gpt-4.1-mini | Recursive LRAG d1      |                     | 39.2              | 55.4      | 79.0                  | 88.7          | 47.2       | 62.1       |
| Data      | gpt-4.1-mini | Recursive LRAG d2      |                     | 41.2              | 55.8      | 78.0                  | 87.7          | 48.6       | 62.1       |
| Data      | gpt-4.1-mini | Recursive LRAG d3      |                     | 40.2              | 54.6      | 80.0                  | 89.4          | 48.2       | 61.5       |
| Data      | gpt-4.1-mini | Recursive LRAG d4      |                     | 40.2              | 55.7      | 79.0                  | 88.7          | 48.0       | 62.3       |
| Data      | gpt-4.1-mini | Recursive LRAG d5      |                     | 40.8              | 56.7      | 80.0                  | 89.4          | 48.6       | 63.2       |
| Data      | gpt-4.1-mini | REGLAR dconv           |                     | 41.2              | 56.8      | 81.0                  | 90.7          | 49.2       | 63.6       |
| Data      | qwen3-8b     | Labeled RAG            |                     | 31.5              | 42.8      | 78.0                  | 86.8          | 40.8       | 51.6       |
| Data      | qwen3-8b     | REGLAR dconv           |                     | 40.0              | 55.3      | 83.0                  | 90.8          | 48.6       | 62.4       |

### MuSiQue

| Group     | Model        | Approach          | Variant             | 2hop EM (n=360) | 2hop F1 | 3hop EM (n=110) | 3hop F1 | 4hop EM (n=30) | 4hop F1 | Overall EM | Overall F1 |
| --------- | ------------ | ----------------- | ------------------- | --------------- | ------- | --------------- | ------- | -------------- | ------- | ---------- | ---------- |
| Benchmark | gpt-4.1-mini | BM25              | k=10                | 15.0            | 24.5    | 5.5             | 13.6    | 6.7            | 16.9    | 12.4       | 21.7       |
| Benchmark | gpt-4.1-mini | BM25+Rerank       | k=10                | 17.2            | 28.2    | 11.8            | 20.4    | 10.0           | 22.8    | 15.6       | 26.1       |
| Benchmark | gpt-4.1-mini | DenseRAG          | k=10                | 22.5            | 33.4    | 17.3            | 24.2    | 13.3           | 19.3    | 20.8       | 30.5       |
| Benchmark | gpt-4.1-mini | IRCoT             |                     | 30.3            | 44.6    | 14.5            | 25.7    | 26.7           | 35.7    | 26.6       | 39.9       |
| Benchmark | gpt-4.1-mini | WebRAG            | loose hybrid k10    | 33.1            | 43.9    | 16.4            | 25.6    | 13.3           | 21.0    | 28.2       | 38.5       |
| Benchmark | gpt-4.1-mini | WebRAG            | loose linksonly k10 | 29.2            | 37.8    | 10.0            | 17.0    | 0.0            | 9.1     | 23.2       | 31.5       |
| Data      | gpt-4.1-mini | Vanilla RAG       | k=10                | 20.0            | 28.9    | 22.7            | 31.7    | 16.7           | 24.0    | 20.4       | 29.2       |
| Data      | gpt-4.1-mini | Vanilla RAG       | k=20                | 19.7            | 29.0    | 22.7            | 31.1    | 16.7           | 24.0    | 20.2       | 29.2       |
| Data      | gpt-4.1-mini | Vanilla RAG       | k=30                | 18.9            | 28.2    | 21.8            | 30.3    | 16.7           | 24.0    | 19.4       | 28.4       |
| Data      | gpt-4.1-mini | Vanilla RAG       | k=5                 | 20.6            | 29.9    | 21.8            | 30.4    | 16.7           | 24.0    | 20.6       | 29.7       |
| Data      | gpt-4.1-mini | Labeled RAG       |                     | 20.6            | 30.1    | 15.5            | 23.4    | 10.0           | 19.9    | 18.8       | 28.0       |
| Data      | gpt-4.1-mini | Recursive LRAG d1 |                     | 28.9            | 38.5    | 15.5            | 22.3    | 3.3            | 14.9    | 24.4       | 33.5       |
| Data      | gpt-4.1-mini | Recursive LRAG d2 |                     | 29.7            | 39.8    | 19.1            | 25.7    | 6.7            | 18.3    | 26.0       | 35.4       |
| Data      | gpt-4.1-mini | Recursive LRAG d3 |                     | 30.0            | 38.9    | 17.3            | 24.6    | 10.0           | 21.6    | 26.0       | 34.7       |
| Data      | gpt-4.1-mini | Recursive LRAG d4 |                     | 30.3            | 40.3    | 21.8            | 28.0    | 6.7            | 18.3    | 27.0       | 36.2       |
| Data      | gpt-4.1-mini | Recursive LRAG d5 |                     | 29.7            | 39.4    | 17.3            | 24.2    | 10.0           | 21.6    | 25.8       | 35.0       |
| Data      | gpt-4.1-mini | REGLAR dconv      |                     | 29.7            | 39.5    | 21.8            | 27.2    | 13.3           | 24.7    | 27.0       | 35.9       |
| Data      | qwen3-8b     | Labeled RAG       |                     | 21.7            | 29.3    | 19.1            | 26.5    | 6.7            | 15.5    | 20.2       | 27.9       |
| Data      | qwen3-8b     | REGLAR dconv      |                     | 30.6            | 38.2    | 20.9            | 27.0    | 10.0           | 21.2    | 27.2       | 34.7       |

### Notes on this breakdown

- Rows are the runs shown in the aggregate table plus the three `WebRAG` `loose linksonly k10` runs. Those linksonly files are complete 500-question runs (`Benchmarks/WebRAG/*/openrouter_gpt-4.1-mini_webrag_500_seed42_loose_linksonly_k10.json`) that the aggregate table does not display; they carry the same `WebRAG` approach name and a distinct `Variant`.
- 2Wiki `inference` has only 10 questions in the seed-42 sample, so a single question moves its EM by 10 points; read that column with its n.
- MuSiQue `4hop` (n=30) and Hotpot `comparison` (n=100) are likewise small relative to the other columns in their tables.
- Type labels are taken verbatim from the `type` field of each result record; they are identical across every run of a dataset because all runs use the same seed-42 question file.
