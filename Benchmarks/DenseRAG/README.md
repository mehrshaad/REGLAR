# ⚠️ Important observations (don’t skip)

## 1. Expect different behavior vs BM25

| Case          | BM25     | Dense        |
| ------------- | -------- | ------------ |
| keyword match | ✅ strong | ❌ weaker     |
| paraphrase    | ❌ weak   | ✅ strong     |
| multi-hop     | ❌ weak   | ❌ still weak |

👉 This contrast is exactly what you want in your paper.

---

## 2. Embedding model choice matters

Default:

```python
all-MiniLM-L6-v2
```

Good:

* fast
* decent baseline

Better (if you want later):

* `all-mpnet-base-v2`
* `bge-base-en`

---

## 3. Runtime warning

Dense = slower than BM25

* building index = expensive
* but search = fast

👉 Totally fine for 500 samples
