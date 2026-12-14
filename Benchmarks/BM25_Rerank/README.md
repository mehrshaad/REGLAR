# 🎯 What we’re building

1. **BM25 retrieves top N (e.g., 20)**
2. **Cross-encoder reranks them**
3. Return top-k (e.g., 5)

👉 This matches real systems.

---

# ⚠️ Critical correctness notes

## 1. Why top 20?

- too small → reranker useless
- too large → slow

👉 20–50 is standard

---

## 2. Cross-encoder model choice

We used:

```python
cross-encoder/ms-marco-MiniLM-L-6-v2
```

Why:

- trained for ranking
- fast enough
- widely used baseline

---

## 3. This is NOT optional detail

This method:

- improves ranking quality
- improves answer generation
- reduces noise in context

👉 It’s one of the **most impactful upgrades you’ve added so far**

---

# 📊 What you should expect

Compared to BM25:

- better top-5 relevance
- less noisy context
- improved answers

Compared to Dense:

- more precise ranking

Compared to Hybrid:

- often similar or better in top-k quality

---

# 🚀 Where you are now

You now have:

- BM25
- Dense
- Hybrid
- BM25 + Reranker

👉 This is already a **strong baseline suite**

---

# 🔥 Next (this is where your research shines)

Now we move into:

👉 **Iterative / Multi-hop retrieval**

This directly connects to your REGLAR idea and:

- works especially well on HotpotQA / 2Wiki / MuSiQue
- exposes weaknesses of single-shot retrieval
