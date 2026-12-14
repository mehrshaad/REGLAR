# REGLAR: Recursive Label-Driven Retrieval for Multi-Hop Question Answering

Code, prompts, and result files for the paper *Recursive Label-Driven Retrieval for Multi-Hop Question Answering* (Mazaheri, Dadashzadeh, Niroomand Alankesh, Dividino).

REGLAR extracts entities from the question, retrieves the documents whose titles (labels) match them, extracts new bridge entities from that evidence, and repeats. Each round can reach evidence the original question never names. The final entity set selects the passages given to the reader. No document graph is built: retrieval is driven only by the entities found along the way.

![REGLAR pipeline](./REGLAR%20Pipeline.png)

## Results (500 questions per dataset, seed 42, GPT-4.1-mini)

| Method | 2Wiki EM / F1 | HotpotQA EM / F1 | MuSiQue EM / F1 |
| --- | --- | --- | --- |
| BM25 (k=10) | 30.8 / 33.1 | 42.6 / 55.1 | 12.4 / 21.7 |
| BM25+Rerank (k=10) | 36.4 / 38.5 | 49.2 / 60.5 | 15.6 / 26.1 |
| DenseRAG (k=10) | 40.6 / 43.9 | 45.2 / 57.4 | 20.8 / 30.5 |
| Vanilla RAG (k=10) | 34.2 / 36.8 | 41.2 / 53.7 | 20.4 / 29.2 |
| IRCoT | 41.2 / 46.8 | 48.0 / 64.2 | 26.6 / 39.9 |
| WebRAG (hybrid, k=10) | 65.4 / 71.5 | 54.8 / 69.4 | 28.2 / 38.5 |
| Labeled RAG (depth 0) | 48.0 / 50.3 | 40.6 / 53.6 | 18.8 / 28.0 |
| Recursive, depth 1 | 69.4 / 74.9 | 47.2 / 62.1 | 24.4 / 33.5 |
| **REGLAR (convergent)** | **72.6 / 78.5** | 49.2 / 63.6 | 27.0 / 35.9 |

Every run, including fixed depths 1–5, per-question-type breakdowns, cost and token counts, and the Qwen3-8B reader runs, is in [`Results_500_seed42_completed_table.md`](Results_500_seed42_completed_table.md). The raw per-question outputs are under `Data/<dataset>/Results_500_seed42/` and `Benchmarks/<method>/`.

To recompute the table, with paired-bootstrap significance tests, from those files:

```bash
python Scripts/final_table.py
```

## Repository layout

```
LabelRAG/          core pipeline: label matching, recursive entity expansion, ChromaDB index
EntityExtraction/  LLM entity extraction
Prompts/           all prompts (entity extraction, reader)
Benchmarks/        baselines: BM25, BM25+Rerank, DenseRAG, IRCoT, WebRAG, plus the shared reader
Data/<dataset>/    question samples (Questions/) and result files (Results_500_seed42/, Results_500_seed43/)
Evaluation/        metrics and analysis outputs
Scripts/           data preparation, index building, parallel runners, analysis
Charts/            figure scripts
config.py          all settings (chunking, embedder, k_min/k_max, models, prices)
main.py            entry point
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env     # then set OPENROUTER_API_KEY_1
```

All reported runs use the OpenRouter API with `openai/gpt-4.1-mini` (temperature 0, max 512 output tokens). Embeddings use `sentence-transformers/all-mpnet-base-v2`. We built the indexes on a single NVIDIA A100 (80 GB). A GPU is recommended for indexing but not required.

## Reproducing the runs

1. **Build the corpora and question samples** from the Hugging Face validation splits of 2WikiMultiHopQA, HotpotQA, and MuSiQue. The 500-question seed-42 samples used in the paper are already in `Data/<dataset>/Questions/`.

   ```bash
   python Scripts/prepare_clean_data.py --all
   ```

2. **Build the ChromaDB indexes** (256-token chunks, 25-word overlap, all-mpnet-base-v2):

   ```bash
   python Scripts/build_chromadb.py --all
   ```

3. **Run REGLAR and its ablations.** `--depth` takes `1`–`6` or `conv` (the default):

   ```bash
   python main.py --dataset 2WikiMultihopQA --mode recursive_labeled_rag --depth conv
   python main.py --dataset 2WikiMultihopQA --mode recursive_labeled_rag --depth 1
   python main.py --dataset 2WikiMultihopQA --mode labeled_rag   # depth 0
   python main.py --dataset 2WikiMultihopQA --mode rag           # Vanilla RAG
   ```

   `Scripts/run_parallel.py` shards a run across processes for speed.

4. **Run the baselines:**

   ```bash
   python Scripts/run_benchmark_parallel.py --benchmark BM25 --dataset 2wiki --k 10
   python Scripts/run_ircot_parallel.py --dataset 2wiki
   python Scripts/run_webrag.py --dataset 2wiki --k 10 --match loose   # hybrid (default mode)
   ```

5. **Score everything** with `python Scripts/final_table.py`.

LLM outputs are not fully deterministic even at temperature 0, so re-runs can differ slightly from the saved results. The tables in the paper are computed from the saved result files in this repository.

**Qwen3-8B.** The Qwen3-8B reader runs (Labeled RAG and REGLAR convergent) were made through OpenRouter, which has since retired that model. On 2WikiMultiHopQA they are end-to-end runs. On HotpotQA and MuSiQue the saved GPT-4.1-mini contexts were re-read by Qwen3-8B (`Scripts/replay_reader.py`). Rerunning them needs another host for the model.

## Datasets

- 2WikiMultiHopQA (Ho et al., 2020)
- HotpotQA (Yang et al., 2018)
- MuSiQue (Trivedi et al., 2022)

Each dataset is distributed under its own license. The question samples and model outputs in this repository are derived from their validation splits.

## License

MIT, see [LICENSE](LICENSE). This covers the code in this repository, not the datasets.
