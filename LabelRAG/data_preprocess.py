import json
import os
import re
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from datasets import load_dataset
from termcolor import cprint

from config import CHROMADB_MAP, DATA_MAP

# =========================================================
# Dataset Loaders
# =========================================================


def load_2wiki_original(split="validation"):
    """
    Load the original 2WikiMultihopQA dataset structure.

    This preserves:
    - evidences
    - structured context
    - relations
    """

    dataset = load_dataset(DATA_MAP['2WikiMultihopQA']['huggingface'],
                           split=split)

    return list(dataset)


def load_hotpot_original(split="validation"):
    """
    Load original HotpotQA dataset.

    Preserves:
    - question
    - answer
    - supporting_facts
    - context

    Uses the "distractor" config: guarantees 2 gold + ~8 distractor
    paragraphs per question (the "fullwiki" config has no distractors and
    is not what this pipeline retrieves over).
    """

    dataset = load_dataset(DATA_MAP['HotpotQA']['huggingface'],
                           "distractor",
                           split=split)

    return list(dataset)


def load_musique_original(split="validation"):
    """
    Load the original MuSiQue dataset.

    Preserves:
    - question
    - answer
    - paragraphs (idx, title, paragraph_text, is_supporting)
    - question_decomposition (paragraph_support_idx, sub-questions, sub-answers)
    """

    dataset = load_dataset(DATA_MAP['MuSiQue']['huggingface'], split=split)

    return list(dataset)


# =========================================================
# Clean corpus builder (Phase 1.3 — replaces the gold-derived graph builders)
# =========================================================


def _dedupe_longest(pairs):
    """(title, text) pairs -> {title: text}, keeping the longest text seen
    for a given title and counting collisions (same title, different text)."""
    corpus = {}
    collisions = 0
    for title, text in pairs:
        title = str(title).strip()
        text = str(text).strip()
        if not title:
            continue
        if title in corpus:
            if text != corpus[title]:
                collisions += 1
            if len(text) > len(corpus[title]):
                corpus[title] = text
        else:
            corpus[title] = text
    return corpus, collisions


def _build_corpus_from_context(raw):
    """HotpotQA / 2Wiki: corpus = union of ALL context paragraphs across the
    ENTIRE split, deduped by title. No filtering by supporting_facts —
    filtering to gold-only titles is exactly the leakage this replaces.
    Same title recurring across items is typically a near-duplicate
    snippet of the same article; keep the longest version seen."""
    pairs = []
    for item in raw:
        context = item.get("context") or {}
        titles = context.get("title") or []
        sentences_list = context.get("sentences") or []
        for title, sentences in zip(titles, sentences_list):
            text = " ".join(str(s).strip() for s in sentences if str(s).strip())
            pairs.append((title, text))
    corpus, collisions = _dedupe_longest(pairs)
    cprint(f"  {len(corpus):,} unique titles, {collisions:,} title collisions (kept longest text)",
          'cyan')
    return corpus


def _build_corpus_from_musique_paragraphs(raw):
    """MuSiQue: paragraphs sharing a title are often DIFFERENT snippets of
    the article (not near-duplicates), so instead of keeping only the
    longest, concatenate every unique paragraph text seen under a title
    (exact-string dedupe, insertion order) — the chunker splits long docs
    anyway. No filtering by is_supporting."""
    parts_by_title = {}
    seen_by_title = {}
    for item in raw:
        paragraphs = item.get("paragraphs") or []
        for para in paragraphs:
            title = str(para.get("title", "") or "").strip()
            text = str(para.get("paragraph_text", "") or "").strip()
            if not title or not text:
                continue
            if title not in parts_by_title:
                parts_by_title[title] = []
                seen_by_title[title] = set()
            if text not in seen_by_title[title]:
                parts_by_title[title].append(text)
                seen_by_title[title].add(text)

    para_counts = [len(v) for v in parts_by_title.values()]
    if para_counts:
        cprint(
            f"  {len(parts_by_title):,} unique titles, per-title paragraph "
            f"count: min={min(para_counts)} max={max(para_counts)} "
            f"mean={sum(para_counts)/len(para_counts):.2f}", 'cyan')
    return {title: " ".join(parts) for title, parts in parts_by_title.items()}


_CORPUS_LOADERS = {
    '2WikiMultihopQA': (load_2wiki_original, _build_corpus_from_context),
    'HotpotQA': (load_hotpot_original, _build_corpus_from_context),
    'MuSiQue': (load_musique_original, _build_corpus_from_musique_paragraphs),
}


def build_clean_corpus(dataset, split="validation"):
    """
    Build the leak-free retrieval corpus for `dataset` from the ENTIRE
    chosen HF split (not just the sampled questions) — every context
    paragraph included, zero filtering by supporting_facts/is_supporting/
    evidences. Writes `{title: text}` pairs as a JSON array to
    `CHROMADB_MAP['data_file'](dataset)` (the exact path `LabelRAG`'s
    ChromaDB indexer already expects). Returns the raw HF split (list of
    dicts) so callers building question files can reuse it without a
    second download.
    """
    if dataset not in _CORPUS_LOADERS:
        raise ValueError(f"build_clean_corpus: unsupported dataset '{dataset}'")

    loader, builder = _CORPUS_LOADERS[dataset]

    cprint(f"Loading {dataset} ({split} split) for clean corpus build...", 'cyan')
    raw = loader(split=split)
    cprint(f"  {len(raw):,} items loaded.", 'cyan')

    cprint(f"Building corpus for {dataset}...", 'cyan')
    corpus = builder(raw)

    out_path = CHROMADB_MAP['data_file'](dataset)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump([{title: text} for title, text in corpus.items()], f,
                  ensure_ascii=False)

    cprint(f"Wrote clean corpus: {len(corpus):,} unique titles -> {out_path}",
          'light_green')
    return raw


# =========================================================
# MuSiQue Helpers
# =========================================================


def extract_musique_hop_type(item_id):
    """Return the hop label ('2hop' / '3hop' / '4hop') encoded in a MuSiQue id.

    Raw ids encode a finer sub-variant than the hop count alone (e.g.
    '3hop1__...', '4hop2__...' — confirmed by inspecting the actual HF
    validation split, Phase 1.1). This collapses to just the leading
    digit(s) + 'hop' so the result matches this function's own documented
    contract and `config.DATA_MAP['MuSiQue']['questions']['distribution']`'s
    keys ('2hop'/'3hop'/'4hop').
    """

    s = str(item_id or "")
    prefix = s.split("__", 1)[0] if "__" in s else ""
    m = re.match(r"^(\d+hop)", prefix)

    return m.group(1) if m else "unknown"


def musique_item_to_common_question_schema(item):
    """
    Convert a raw MuSiQue HF item into the question-file schema shared by
    the 2WikiMultihopQA and HotpotQA Questions/*.json files:

        {
          "id": str,
          "question": str,
          "answer": str,
          "type": "2hop" | "3hop" | "4hop" | "unknown",
          "supporting_facts": {"title": [...], "sent_id": [...]},
          "context":          {"title": [...], "sentences": [[...], [...], ...]},
        }

    The pipeline (main.py, evaluation_utils, etc.) only knows these fields,
    so MuSiQue-specific keys (paragraphs, question_decomposition,
    answer_aliases, answerable) are dropped. MuSiQue paragraphs aren't
    pre-segmented into sentences, so each paragraph contributes a
    single-element sentence list and the matching supporting_fact entry uses
    sent_id=0.
    """

    paragraphs = item.get("paragraphs") or []

    titles = []
    sentences_list = []
    support_titles = []
    support_sent_ids = []

    for para in paragraphs:

        title = str(para.get("title", "") or "").strip()
        text = str(para.get("paragraph_text", "") or "").strip()

        if not title:
            continue

        titles.append(title)
        sentences_list.append([text] if text else [])

        if para.get("is_supporting"):
            support_titles.append(title)
            support_sent_ids.append(0)

    return {
        "id": item.get("id"),
        "question": item.get("question", ""),
        "answer": item.get("answer", ""),
        "type": extract_musique_hop_type(item.get("id")),
        "supporting_facts": {
            "title": support_titles,
            "sent_id": support_sent_ids,
        },
        "context": {
            "title": titles,
            "sentences": sentences_list,
        },
    }

