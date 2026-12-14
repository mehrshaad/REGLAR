import sys
import os

import spacy

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import random
import re
import time
import tiktoken
from collections import defaultdict
import faiss
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from rank_bm25 import BM25Okapi
from LabelRAG.llm_clients import create_huggingface_client, create_ollama_client, create_openai_client, create_gemini_client, create_openrouter_client, create_claude_cli_client, cprint

# ========================
# General Utilities
# ========================


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text)  # collapse whitespace
    text = re.sub(r"\s+([.,!?])", r"\1",
                  text)  # fix spacing before punctuation
    return text.strip()


def estimate_difficulty(item):
    num_support = len(item.get("supporting_facts", []))
    context_len = sum(len(doc.split()) for doc in item["context"])

    if num_support <= 2 and context_len < 300:
        return "easy"
    elif num_support <= 4:
        return "medium"
    else:
        return "hard"


def stratified_sample(data, total_samples=500, seed=42):
    random.seed(seed)

    grouped = defaultdict(list)

    for item in data:
        q_type = item.get("type", "unknown")
        difficulty = estimate_difficulty(item)

        key = (q_type, difficulty)
        grouped[key].append(item)

    per_group = max(1, total_samples // len(grouped))

    sampled = []

    for key, items in grouped.items():
        random.shuffle(items)
        sampled.extend(items[:per_group])

    # fill if under-sampled
    if len(sampled) < total_samples:
        remaining = [item for item in data if item not in sampled]
        random.shuffle(remaining)
        sampled.extend(remaining[:total_samples - len(sampled)])

    return sampled[:total_samples]


def load_hotpotqa(split="train"):
    dataset = load_dataset("hotpot_qa", "fullwiki", split=split)

    data = []
    for item in dataset:
        context = []
        for title, sentences in zip(item["context"]["title"],
                                    item["context"]["sentences"]):
            joined = " ".join(sentences)
            context.append(f"{title}. {joined}")

        data.append({
            "id": item["id"],
            "question": item["question"],
            "answer": item["answer"],
            "context": context,
            "supporting_facts": item["supporting_facts"]["sent_id"],
            "type": item["type"]
        })
    return data


def load_2wiki(split="train"):
    dataset = load_dataset("framolfese/2WikiMultihopQA", split=split)

    data = []
    for item in dataset:
        context = []

        titles = item["context"]["title"]
        sentences_list = item["context"]["sentences"]

        for title, sentences in zip(titles, sentences_list):
            joined = " ".join(sentences)
            context.append(f"{title}. {joined}")

        data.append({
            "id":
            item["id"],
            "question":
            item["question"],
            "answer":
            item["answer"],
            "context":
            context,

            # structured properly
            "supporting_facts":
            list(
                zip(item["supporting_facts"]["title"],
                    item["supporting_facts"]["sent_id"])),
            "type":
            item.get("type", "unknown")
        })

    return data


def load_musique(split="train"):
    dataset = load_dataset("dgslibisey/MuSiQue", split=split)

    data = []
    for item in dataset:
        context = []

        for para in item.get("paragraphs", []):
            title = para.get("title", "")
            text = para.get("paragraph_text", "")

            if text.strip():
                context.append(f"{title}. {text}")

        data.append({
            "id": item["id"],
            "question": item["question"],
            "answer": item["answer"],
            "context": context,

            # usually indices of supporting paragraphs
            "supporting_facts": item.get("supporting_paragraphs", []),
            "type": "compositional"
        })

    return data


def build_corpus(data_source, use_full_corpus=True, full_data=None):
    source = full_data if use_full_corpus else data_source

    seen = set()
    corpus = []

    for item in source:
        for doc in item["context"]:
            key = normalize_text(doc)

            if key not in seen:
                seen.add(key)
                corpus.append(doc)  # keep ORIGINAL text

    print("Corpus size:", len(corpus))
    print("Unique size:", len(seen))
    return corpus


# Phase 1.3's dataset keys ("HotpotQA") vs these benchmark scripts'
# lowercase directory-naming convention ("hotpot") — load_metrics.py's
# chart-parsing depends on the lowercase directory names, so that
# convention is kept; this just maps into config.DATA_MAP's keys to reach
# the shared clean corpus/questions files.
DATASET_KEY_MAP = {
    "hotpot": "HotpotQA",
    "2wiki": "2WikiMultihopQA",
    "musique": "MuSiQue",
}


def build_corpus_from_mapping(dataset_key):
    """Load the Phase 1 clean corpus mapping file (JSON array of
    {title: text} single-key dicts) for `dataset_key` (a lowercase
    benchmark directory name — see DATASET_KEY_MAP). Returns (titles,
    texts) — two parallel lists, same order, ready for BM25 tokenization
    or dense embedding. This is the SAME corpus every REGLAR mode and
    every other benchmark reads — no per-benchmark re-derivation."""
    from config import CHROMADB_MAP

    ds = DATASET_KEY_MAP[dataset_key]
    path = CHROMADB_MAP['data_file'](ds)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    titles, texts = [], []
    for rec in data:
        for title, text in rec.items():
            titles.append(title)
            texts.append(text)

    print(f"Corpus loaded from {path}: {len(texts)} entries")
    return titles, texts


def load_questions_file(dataset_key, count=500, seed=42):
    """Load a Phase 1 disjoint stratified question set for `dataset_key`
    (see DATASET_KEY_MAP) — the SAME question files every REGLAR mode
    uses. Returns a list of dicts with the common schema (id, type,
    question, answer, supporting_facts, [answer_aliases])."""
    from config import DATA_MAP

    ds = DATASET_KEY_MAP[dataset_key]
    path = DATA_MAP[ds]['questions']['fname'](count, seed)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Questions loaded from {path}: {len(data)} items")
    return data


def tokenize_corpus(corpus):
    return [doc.lower().split() for doc in corpus]


def _context_text(c):
    """A retrieved context entry may be a plain string (older/dormant
    retrievers) or a {"title":..., "content":...} dict (Phase 2.8's
    structured format). Extract the text either way."""
    return c["content"] if isinstance(c, dict) else c


# ========================
# Token + Cost Utilities
# ========================


def get_token_count(text, model="gpt-4o-mini"):
    if not text:
        return 0

    try:
        encoding = tiktoken.encoding_for_model(model)
    except Exception:
        encoding = tiktoken.get_encoding("cl100k_base")

    return len(encoding.encode(text))


LLM_PRICING = {
    "llama-3.3-70b-instruct": {
        "input_per_token": 0.10 / 1_000_000,
        "output_per_token": 0.32 / 1_000_000,
    },
    "gpt-4.1-mini": {
        "input_per_token": 0.40 / 1_000_000,
        "output_per_token": 1.60 / 1_000_000,
    },
    "gemini-2.0-flash-001": {
        "input_per_token": 0.10 / 1_000_000,
        "output_per_token": 0.40 / 1_000_000,
    },
    "gpt-oss-120b": {
        "input_per_token": 0.039 / 1_000_000,
        "output_per_token": 0.18 / 1_000_000,
    },
}


def calculate_cost(model_name, input_tokens, output_tokens):
    model_key = model_name.split('/')[-1].split(':')[0].strip().lower()

    pricing = LLM_PRICING.get(model_key)

    if pricing is None:
        return {
            "input_cost": 0,
            "output_cost": 0,
            "total_cost": 0,
        }

    input_cost = input_tokens * pricing["input_per_token"]
    output_cost = output_tokens * pricing["output_per_token"]

    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": input_cost + output_cost,
    }


def run_evaluation(data,
                   rag,
                   mode,
                   top_k=5,
                   output_dir=".",
                   output_file="results.json"):
    llm = rag.generator.model_name.split('/')[-1].split(":")[0].strip().lower()
    output_path = os.path.join(
        "./Benchmarks/", output_dir,
        rag.generator.provider + "_" + llm + "_" + output_file)
    if os.path.exists(output_path):
        cprint(f"Results already exist at {output_path}, skipping evaluation.",
               "red")
        with open(output_path, "r") as f:
            return json.load(f)

    results = []

    random_color = "#{:06x}".format(random.randint(0xAAAAAA, 0xFFFFFF))

    for item in tqdm(data, colour=random_color):
        question = item["question"]
        gold_answer = item["answer"]

        retrieved_docs = rag.retriever.retrieve(question, top_k=top_k)
        generation_result = rag.generator.generate(question, retrieved_docs)

        generated_answer = generation_result["response"]

        # Phase 1 question-file items have no "context" field (unlike the
        # older load_hotpotqa/load_2wiki/load_musique item shape) — skip
        # difficulty estimation rather than crash for that item shape.
        difficulty = estimate_difficulty(item) if "context" in item else "unknown"

        results.append({
            "num": data.index(item) + 1,
            "id": item["id"],
            "type": item.get("type", "unknown"),
            "level": difficulty,
            "question": question,
            # ground truth
            "answer": gold_answer,
            "answer_aliases": item.get("answer_aliases", []),
            # generation
            "result": generated_answer,
            "latency": generation_result["latency"],
            "mode": mode,
            "llm_model": rag.generator.model_name,
            "entities": [],
            "supporting_facts": item.get("supporting_facts", []),

            # retrieval
            "retrieval_context": {
                "answer": generated_answer,
                "retrieved_contexts": retrieved_docs,
                "total_chunks_retrieved": len(retrieved_docs),
                "k": top_k,
                "token_usage": generation_result["token_usage"],
                "cost": generation_result["cost"],
            },
        })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    return results


# ========================
# Generator + LLM Utilities
# ========================


def create_llm(provider="huggingface", model="default"):
    if provider == "huggingface":
        return create_huggingface_client(model)
    elif provider == "ollama":
        return create_ollama_client(model)
    elif provider == "openai":
        return create_openai_client(model)
    elif provider == "gemini":
        return create_gemini_client(model)
    elif provider == "openrouter":
        return create_openrouter_client(model)
    elif provider == "claude_cli":
        return create_claude_cli_client(model)
    else:
        raise ValueError(f"Unsupported provider: {provider}")


class Generator:

    def __init__(
        self,
        provider="openrouter",
        model="default",
        # Was 4000 characters, which silently truncated every benchmark's
        # context while REGLAR's reader path (label_rag.py:926) truncates
        # nothing — so the baselines were competing on a fraction of what they
        # retrieved. Measured on HotpotQA/500q: WebRAG lost 77% of its text
        # (98.6% of questions truncated), BM25 and BM25+Rerank were cut on 100%
        # of questions at k=20 and k=30 — making those two sweep points
        # identical to each other — and IRCoT was cut on 67.4%. Raised to a
        # level nothing reaches (largest observed context ~17k chars), so it
        # stays a runaway guard rather than a handicap.
        max_context_length=200000,
    ):
        # Benchmarks have no CLI, so the overnight queue selects their reader
        # through the environment to keep every method on the same model.
        if model == "default":
            model = os.environ.get("REGLAR_READER_OVERRIDE", "default") or "default"
        self.llm, self.model_name = create_llm(provider, model)
        self.provider = provider
        self.max_context_length = max_context_length

    def _build_prompt(self, question, contexts):
        context_text = " ".join(_context_text(c) for c in contexts)

        # simple truncation (important for long contexts)
        if len(context_text) > self.max_context_length:
            context_text = context_text[:self.max_context_length]

        with open(r"Prompts/RAG/prompt.txt",
                  "r",
                  encoding="utf-8") as f:
            prompt_template = f.read()
        return prompt_template.replace("{question}", question).replace(
            "{context}", context_text)

    def generate(self, question, contexts):
        prompt = self._build_prompt(question, contexts)

        start_time = time.time()

        try:
            response = self.llm._call(prompt)

            latency = time.time() - start_time

            if not response or "Error:" in response:
                return {
                    "response": "Generation failed.",
                    "latency": latency,
                    "token_usage": {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                    },
                    "cost": {
                        "input_cost": 0,
                        "output_cost": 0,
                        "total_cost": 0,
                    }
                }

            response = response.strip()

            input_tokens = get_token_count(prompt, self.model_name)
            output_tokens = get_token_count(response, self.model_name)

            token_usage = {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            }

            cost = calculate_cost(
                self.model_name,
                input_tokens,
                output_tokens,
            )

            return {
                "response": response,
                "latency": latency,
                "token_usage": token_usage,
                "cost": cost,
            }

        except Exception as e:
            cprint(f"Generator Error: {str(e)}", "red")

            return {
                "response": "Generation error.",
                "latency": time.time() - start_time,
                "token_usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                },
                "cost": {
                    "input_cost": 0,
                    "output_cost": 0,
                    "total_cost": 0,
                }
            }

    def __repr__(self):
        return f"Generator(provider={self.provider}, model={self.model_name})"
