import json
import os
import random
import re
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tqdm import tqdm
from rank_bm25 import BM25Okapi
from func import (tokenize_corpus, Generator, get_token_count, calculate_cost,
                  build_corpus_from_mapping, load_questions_file, cprint)

# Fixed hyperparameters (PLAN_SONNET.md Phase 4.1) — do not sweep.
# MAX_PARAGRAPHS stays at 15 even though the flat baselines now sweep k up to
# 30: IRCoT accumulates evidence ITERATIVELY across steps rather than in one
# shot, so its paragraph budget is not the same knob as a one-shot retriever's
# k, and 15 matches both our k_max and the original paper's configuration
# (k in {2,4,6,8}, <=8 steps). Stated explicitly in the paper's setup section
# so the asymmetry is visible rather than silent.
K_STEP = 4
MAX_STEPS = 6
MAX_PARAGRAPHS = 15

_ANSWER_RE = re.compile(r"(?i)\banswer is[:\s]*(.+?)\.?\s*$")
# Sentence boundary = terminal punctuation followed by whitespace + an
# uppercase/quote/paren opener, or at end of text. The naive "any .!?"
# version cut mid-sentence at punctuation embedded in titles ("Villa!!",
# "Right On!"), turning retrieval queries into fragments — observed
# degrading a 2Wiki spot-check question (see DECISIONS.md 2026-08-14).
_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?]+(?=\s+[A-Z\"'(])|[.!?]+$")

_COT_STEP_PROMPT = (
    "You answer multi-hop questions by reasoning step by step. Below are "
    "Wikipedia paragraphs, a question, and the reasoning so far. Write the "
    "SINGLE next reasoning sentence. If the reasoning so far is sufficient "
    "to answer, write a final sentence of the exact form: "
    "\"So the answer is <answer>.\"\n\n"
    "{paragraphs}\n\n"
    "Question: {question}\n"
    "Reasoning so far: {cot_so_far}\n"
    "Next sentence:")


class IRCoTRetriever:
    """BM25 over the Phase 1 corpus at paragraph (title) level — one BM25
    doc per corpus title, matching the original IRCoT paper's retrieval
    granularity (not chunk-level, unlike REGLAR's own ChromaDB index)."""

    def __init__(self, titles, texts):
        self.titles = titles
        self.corpus = texts
        self.tokenized_corpus = tokenize_corpus(texts)
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def retrieve(self, query, top_k=K_STEP):
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = sorted(range(len(scores)),
                                key=lambda i: scores[i],
                                reverse=True)

        results = []
        seen = set()

        for i in ranked_indices:
            title = self.titles[i]

            if title not in seen:
                results.append({"title": title, "content": self.corpus[i]})
                seen.add(title)

            if len(results) == top_k:
                break

        return results


def _first_sentence(text):
    """First sentence of `text` (see _SENTENCE_BOUNDARY_RE). Falls back to
    the whole (stripped) text if no sentence boundary is found."""
    text = text.strip()
    match = _SENTENCE_BOUNDARY_RE.search(text)
    return text[:match.end()].strip() if match else text


def _format_paragraphs(paragraphs):
    if not paragraphs:
        return "No paragraphs retrieved yet."
    return "\n\n".join(f"Wikipedia Title: {p['title']}\n{p['content']}"
                       for p in paragraphs)


def _format_context_for_fallback(paragraphs):
    """Same visual convention as LabelRAG's `_format_context_from_chunks`
    ("[Document N - Title: X]" + "Content: Y" blocks) adapted to IRCoT's
    flat paragraph list (no entity grouping exists here) — see
    PLAN_SONNET.md Appendix B and DECISIONS.md for the reasoning."""
    if not paragraphs:
        return "No relevant context found."

    parts = []
    for i, p in enumerate(paragraphs):
        parts.append(f"[Document {i + 1} - Title: {p['title']}]")
        parts.append(f"Content: {p['content']}")
        parts.append("")

    return "\n".join(parts).strip()


def _fallback_answer_prompt(question, paragraphs):
    with open("Prompts/RAG/prompt.txt", "r", encoding="utf-8") as f:
        template = f.read()

    context = _format_context_for_fallback(paragraphs)

    return template.replace("{context}",
                           context).replace("{question}", question)


_EMPTY_TOKEN_USAGE = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
_EMPTY_COST = {"input_cost": 0, "output_cost": 0, "total_cost": 0}


class IRCoTRAG:

    def __init__(self, titles, texts):
        self.retriever = IRCoTRetriever(titles, texts)
        self.generator = Generator()

    def _call_llm(self, prompt):
        start_time = time.time()

        try:
            response = self.generator.llm._call(prompt)
            latency = time.time() - start_time

            if not response or "Error:" in response:
                return {
                    "response": "",
                    "latency": latency,
                    "token_usage": dict(_EMPTY_TOKEN_USAGE),
                    "cost": dict(_EMPTY_COST),
                }

            response = response.strip()
            input_tokens = get_token_count(prompt, self.generator.model_name)
            output_tokens = get_token_count(response, self.generator.model_name)

            token_usage = {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            }
            cost = calculate_cost(self.generator.model_name, input_tokens,
                                  output_tokens)

            return {
                "response": response,
                "latency": latency,
                "token_usage": token_usage,
                "cost": cost,
            }

        except Exception as e:
            cprint(f"IRCoT step error: {str(e)}", "red")
            return {
                "response": "",
                "latency": time.time() - start_time,
                "token_usage": dict(_EMPTY_TOKEN_USAGE),
                "cost": dict(_EMPTY_COST),
            }

    @staticmethod
    def _accumulate(total_tokens, total_cost, gen):
        for key in total_tokens:
            total_tokens[key] += gen["token_usage"].get(key, 0)
        for key in total_cost:
            total_cost[key] += gen["cost"].get(key, 0)

    def answer(self, question):
        """Run the IRCoT loop (PLAN_SONNET.md Phase 4.1) for one question.
        Returns final answer + full bookkeeping (CoT, paragraphs, calls,
        stop reason, summed token usage/cost)."""

        P = self.retriever.retrieve(question, top_k=K_STEP)
        seen_titles = {p["title"] for p in P}
        C = []
        llm_calls = 0
        total_tokens = dict(_EMPTY_TOKEN_USAGE)
        total_cost = dict(_EMPTY_COST)
        stop_reason = "max_steps"
        final_answer = None

        for _ in range(MAX_STEPS):
            prompt = _COT_STEP_PROMPT.format(
                paragraphs=_format_paragraphs(P),
                question=question,
                cot_so_far=" ".join(C))

            gen = self._call_llm(prompt)
            llm_calls += 1
            self._accumulate(total_tokens, total_cost, gen)

            sentence = _first_sentence(gen["response"]) if gen["response"] else ""
            if not sentence:
                break  # generation failed — fall through to the reader fallback

            C.append(sentence)

            m = _ANSWER_RE.search(sentence)
            if m:
                final_answer = m.group(1).strip()
                stop_reason = "answer_found"
                break

            new_docs = self.retriever.retrieve(sentence, top_k=K_STEP)
            for d in new_docs:
                if d["title"] not in seen_titles and len(P) < MAX_PARAGRAPHS:
                    P.append(d)
                    seen_titles.add(d["title"])

        if final_answer is None:
            prompt = _fallback_answer_prompt(question, P)
            gen = self._call_llm(prompt)
            llm_calls += 1
            self._accumulate(total_tokens, total_cost, gen)
            final_answer = gen["response"] or "Unknown"

        return {
            "answer": final_answer,
            "cot_sentences": C,
            "paragraphs": P,
            "llm_calls": llm_calls,
            "stop_reason": stop_reason,
            "token_usage": total_tokens,
            "cost": total_cost,
        }


def run_ircot_evaluation(data, rag, output_dir=".", output_file="results.json"):
    """Same conventions as `func.run_evaluation` (output path, skip-if-exists,
    result schema) adapted for IRCoT's multi-call-per-question loop instead
    of a single retrieve+generate call."""

    llm = rag.generator.model_name.split('/')[-1].split(":")[0].strip().lower()
    output_path = os.path.join("./Benchmarks/", output_dir,
                              rag.generator.provider + "_" + llm + "_" +
                              output_file)

    if os.path.exists(output_path):
        cprint(f"Results already exist at {output_path}, skipping evaluation.",
              "red")
        with open(output_path, "r") as f:
            return json.load(f)

    results = []
    random_color = "#{:06x}".format(random.randint(0xAAAAAA, 0xFFFFFF))

    for idx, item in enumerate(tqdm(data, colour=random_color)):
        question = item["question"]
        gold_answer = item["answer"]

        start_time = time.time()
        outcome = rag.answer(question)
        total_time = time.time() - start_time

        results.append({
            "num": idx + 1,
            "id": item["id"],
            "type": item.get("type", "unknown"),
            "question": question,
            "answer": gold_answer,
            "answer_aliases": item.get("answer_aliases", []),
            "result": outcome["answer"],
            "latency": total_time,
            "mode": "ircot",
            "llm_model": rag.generator.model_name,
            "llm_calls": outcome["llm_calls"],
            "stop_reason": outcome["stop_reason"],
            "supporting_facts": item.get("supporting_facts", []),
            "retrieval_context": {
                "answer": outcome["answer"],
                "retrieved_contexts": outcome["paragraphs"],
                "total_chunks_retrieved": len(outcome["paragraphs"]),
                "cot_sentences": outcome["cot_sentences"],
                "token_usage": outcome["token_usage"],
                "cost": outcome["cost"],
            },
        })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":

    DATASET_LIST = ["hotpot", "2wiki", "musique"]
    SAMPLE_SIZE = 500
    SEED = 42

    for DATASET in DATASET_LIST:
        titles, texts = build_corpus_from_mapping(DATASET)
        questions = load_questions_file(DATASET, count=SAMPLE_SIZE, seed=SEED)

        rag = IRCoTRAG(titles, texts)

        cprint(f"Evaluating IRCoT on {DATASET}...", "cyan")
        results = run_ircot_evaluation(
            questions,
            rag,
            output_dir=f"IRCoT/{DATASET}/",
            output_file=f"ircot_{SAMPLE_SIZE}.json")
