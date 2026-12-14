# 🎯 First: Your LLM choices

Pick **3 that are meaningfully different**:

### Recommended set:

- **OpenAI (strong reasoning)** → `gpt-4o-mini`
- **Gemini (fast + decent)** → `gemini-2.0-flash`
- **Ollama (weaker baseline)** → `llama3.3:70b`
- **HuggingFace (weaker baseline)** → `gpt-oss-12b`

👉 This gives:

- strong vs mid vs weak → **good contrast**

---

# 🧠 Key principle (don’t mess this up)

👉 Keep EVERYTHING else fixed when testing LLMs

Same:

- dataset split
- sampled questions (same seed)
- retrieval params


---

# 🥇 1. BM25 RAG

### Test:

- `top_k = {3, 5, 7, 10, 15}`

### Why:

- tests context size sensitivity

### LLM grid:

- all 3 LLMs

👉 Total:

```
5 configs × 3 LLMs = 15 runs
```

---

# 🥈 2. Dense RAG

### Test:

- embedding model =
  - `all-MiniLM-L6-v2` (fast baseline)
  - `all-mpnet-base-v2` (stronger)

- `top_k = 5`

👉 Total:

```
2 embeddings × 3 LLMs = 6 runs
```

---

# 🥉 3. Hybrid RAG

### Test:

- α = {0.3, 0.5, 0.7}

👉 This is VERY important — shows balance impact

👉 Total:

```
3 α × 3 LLMs = 9 runs
```

---

# 🧠 4. BM25 + Reranker

### Test:

- `bm25_top_n = {10, 20}`

👉 Shows reranker sensitivity

👉 Total:

```
2 configs × 3 LLMs = 6 runs
```

---

# 🔁 5. Multi-hop RAG

### Test:

- hops = {1, 2, 3}

👉 This is critical for your paper

👉 Total:

```
3 configs × 3 LLMs = 9 runs
```

---

# 🕸️ 6. GraphRAG (your lightweight one)

### Test:

- expansion weight = {0.3, 0.5}
- OR simply keep fixed (recommended)

👉 Keep simple unless you tune later

👉 Total:

```
1–2 configs × 3 LLMs = 3–6 runs
```

---

# 🔥 7. HopRAG (your main contribution baseline)

### Test:

- hops = {2, 3}
- with / without LLM reasoning

👉 VERY IMPORTANT comparison:

| Mode    | Meaning     |
| ------- | ----------- |
| non-LLM | pure graph  |
| LLM     | full HopRAG |

👉 Total:

```
2 hops × 2 modes × 3 LLMs = 12 runs
```

---

# 📦 Final experiment size (clean version)

| Approach  | Runs |
| --------- | ---- |
| BM25      | 15   |
| Dense     | 6    |
| Hybrid    | 9    |
| Reranker  | 6    |
| Multi-hop | 9    |
| Graph     | 3–6  |
| HopRAG    | 12   |

👉 Total ≈ **51–54 runs**

✔️ This is **perfect scale for a paper**

---

# ⚠️ What NOT to do

❌ Don’t:

- change multiple variables at once
- test random parameters
- use different samples per run

👉 That kills validity

---

# 📊 What you should report

## Table 1 — Main comparison

| Method | LLM | EM  | F1  |
| ------ | --- | --- | --- |

---

## Table 2 — Retrieval impact

| Method | Recall@5 |

---

## Table 3 — Sensitivity

- α (Hybrid)
- hops (Multi-hop / HopRAG)

---

# 🧠 Extra (this will impress reviewers)

## Add:

### 1. LLM robustness

Same method, different LLMs

👉 Shows:

> method vs model dependency

---

### 2. Efficiency

- time per query
- # LLM calls

👉 Especially for HopRAG (huge point)

---

# 🚀 My honest advice

If you want strong paper:

👉 Prioritize:

1. Hybrid
2. Reranker
3. Multi-hop
4. HopRAG

GraphRAG is secondary.

---

# 👉 If you want next

I can help you:

- automate all runs (script)
- log everything cleanly
- generate final tables

That’s the difference between “runs experiments” and “publishes paper”.
