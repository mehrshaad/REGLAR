# 🎯 What we’re building (properly)

> Combine:

* BM25 scores (lexical)
* Dense similarity (semantic)

Then:

* normalize scores
* combine with weight **α**
* rank → top-k

👉 This is how papers actually do it.

---

# ⚠️ Critical correctness notes (don’t ignore)

## 1. Score normalization is NOT optional

If you skip it:

* BM25 dominates
* results become meaningless

👉 This is where most people mess up.

---

## 2. Distance → similarity conversion

We used:

```python
dense_scores = -distance
```

👉 Correct for L2-based FAISS

---

## 3. Alpha tuning (important for paper)

| α   | behavior   |
| --- | ---------- |
| 0.0 | pure dense |
| 0.5 | balanced   |
| 0.7 | BM25-heavy |
| 1.0 | pure BM25  |

👉 You should report at least:

* α = 0.5
* α = 0.7

---

# 📊 What you should expect

Hybrid usually:

* beats BM25 on paraphrase
* beats dense on exact match
* overall best baseline
