"""Recover real Wikipedia link structure so WebRAG can run on MuSiQue/2Wiki.

WebRAG needs document hyperlinks, and the repo ships none we can use.
`hotpot-dev-context.json`'s `mentions` field looked like link structure but is
not: it is the HotpotQA question-to-paragraph grouping, so every document's
"links" contain that question's gold paragraphs by construction (PAPER_NOTES
§20 — 100% of 3971 documents checked; only 5.1% of mentions appear in the
document's own text). Retrieving through it leaks the answer key. MuSiQue and
2Wiki have no link file at all, and transfer is not an option — only 4.9% of
MuSiQue titles and 2.7% of 2Wiki titles appear in the HotpotQA corpus.

So we fetch links from Wikipedia itself: the wikilinks in each article's INTRO
SECTION (section 0), which is the paragraph these corpora quote, kept only when
they point at another title in the same corpus. Real outgoing links, derived
from article text and independent of any question or answer.

Because the live article has grown since these corpora were snapshotted
(2017-2019), the recovered graph is not the one WebRAG's authors used. Report
link density and gold reachability with any result built on it.

This is real link structure, not inferred. We deliberately do NOT synthesise
links from "document A's text contains document B's title" — that rule is
precisely our own label index, so a WebRAG built on it would be our own method
truncated to depth 1, and any margin over it would be circular.

    python Scripts/fetch_wiki_links.py --validate          # fidelity vs HotpotQA
    python Scripts/fetch_wiki_links.py --dataset musique
"""

import argparse
import json
import os
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
API = "https://en.wikipedia.org/w/api.php"
FAILED = []
UA = "REGLAR-research/1.0 (academic multi-hop QA study)"
MAPPING = {
    "musique": "Data/MuSiQue/musique_huggingface-mapping.jsonl",
    "2wiki": "Data/2WikiMultihopQA/wiki_data_huggingface-mapping.jsonl",
    "hotpot": "Data/HotpotQA/hotpot_huggingface-mapping.jsonl",
}


def norm(t):
    return unicodedata.normalize("NFKC", str(t)).strip().lower()


def corpus_titles(dataset):
    d = json.load(open(os.path.join(REPO, MAPPING[dataset])))
    return [list(x.keys())[0] for x in d]


DS_DIR = {"hotpot": "HotpotQA", "2wiki": "2WikiMultihopQA",
          "musique": "MuSiQue"}


def seed_titles(dataset, titles, count=500, seed=None):
    """Titles WebRAG could actually seed on for the evaluation questions.

    WebRAG follows links exactly ONE hop, so only seed documents need outgoing
    links — a hop target just has to exist in the corpus, and its own links are
    never read. Fetching the full corpus (17k-66k titles, ~5.5h across three
    datasets against a throttled public API) would spend almost all of it on
    documents that can never be a seed. This reproduces run_webrag.expand()'s
    phase 1 so the fetch covers exactly the reachable set.
    """
    sys.path.insert(0, os.path.join(REPO, "Benchmarks"))
    from func import load_questions_file
    from EntityExtraction import EntityExtractionAgent

    if seed is None:
        from config import QUESTION_SEED
        seed = QUESTION_SEED
    questions = load_questions_file(dataset, count=count, seed=seed)
    eea = EntityExtractionAgent(dataset=DS_DIR[dataset], check_existing=True)
    by_norm = {}
    for t in titles:
        by_norm.setdefault(norm(t), t)
    keys = list(by_norm)

    wanted = set()
    for q in questions:
        for e in eea.extract_entities(question=q["question"]) or []:
            n = norm(e)
            if not n:
                continue
            if n in by_norm:
                wanted.add(by_norm[n])
            elif len(n) >= 4:
                # same 3-match cap as run_webrag.expand()'s loose fallback
                hits = 0
                for k in keys:
                    if n in k or k in n:
                        wanted.add(by_norm[k])
                        hits += 1
                        if hits == 3:
                            break
    eea.save_entities()
    return sorted(wanted)


def fetch_batch(titles, retries=6):
    """Intro-section wikitext for up to 50 titles -> {title: [linked titles]}.

    The public API rate-limits hard: six concurrent workers drew HTTP 429 on
    essentially every request, and because failures were swallowed the run
    looked like "those articles don't exist" rather than "we were throttled".
    Requests are therefore serial, and 429/5xx back off exponentially honouring
    Retry-After. Failures after the last retry are reported, not hidden.
    """
    q = {"action": "query", "prop": "revisions", "rvprop": "content",
         "rvslots": "main", "rvsection": "0", "format": "json",
         "redirects": "1", "titles": "|".join(titles)}
    url = API + "?" + urllib.parse.urlencode(q)
    delay = 1.0
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            data = json.load(urllib.request.urlopen(req, timeout=60))
            break
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and attempt < retries - 1:
                wait = float(e.headers.get("Retry-After") or 0) or delay
                time.sleep(min(wait, 60))
                delay = min(delay * 2, 60)
                continue
            if attempt == retries - 1:
                FAILED.append((titles[0], f"HTTP {e.code}"))
                return {}
            time.sleep(delay)
            delay = min(delay * 2, 60)
        except Exception as e:
            if attempt == retries - 1:
                FAILED.append((titles[0], type(e).__name__))
                return {}
            time.sleep(delay)
            delay = min(delay * 2, 60)

    # a redirect changes the title we asked for into the one we got back
    back = {}
    for r in data.get("query", {}).get("redirects", []) or []:
        back[r["to"]] = r["from"]

    out = {}
    for _, p in data.get("query", {}).get("pages", {}).items():
        revs = p.get("revisions")
        if not revs:
            continue
        try:
            txt = revs[0]["slots"]["main"]["*"]
        except (KeyError, TypeError):
            continue
        # [[Target]] / [[Target|label]]; drop anchors and namespaced links
        links = []
        for m in re.findall(r"\[\[([^\]|#<>\[]+)", txt):
            m = m.strip()
            if not m or ":" in m.split("|")[0]:
                continue
            links.append(m)
        title = p.get("title", "")
        out[back.get(title, title)] = links
    return out


def fetch_all(titles, workers=1, desc="fetch", cache_path=None):
    """Serial, throttled, and resumable — a 139k-title sweep across three
    corpora is long enough that losing progress to a throttle or a restart
    matters more than finishing a few minutes sooner."""
    result = {}
    if cache_path and os.path.exists(cache_path):
        result = json.load(open(cache_path))
        print(f"  resuming with {len(result)} cached pages", flush=True)

    todo = [t for t in titles if t not in result]
    batches = [todo[i:i + 50] for i in range(0, len(todo), 50)]
    for i, b in enumerate(batches, 1):
        got = fetch_batch(b)
        # record misses too, so a resume does not retry them forever
        for t in b:
            result.setdefault(t, got.get(t, []))
        result.update(got)
        if i % 20 == 0 or i == len(batches):
            print(f"  {desc}: {i}/{len(batches)} batches, {len(result)} titles,"
                  f" {len(FAILED)} failed requests", flush=True)
            if cache_path:
                json.dump(result, open(cache_path, "w"), ensure_ascii=False)
        time.sleep(1.0)
    if cache_path:
        json.dump(result, open(cache_path, "w"), ensure_ascii=False)
    return result


def validate(sample=200):
    """How faithfully does intro-section wikitext reproduce HotpotQA's
    shipped `mentions`? Anything we build for MuSiQue is only as trustworthy
    as this number."""
    ctx = json.load(open(os.path.join(
        REPO, "Benchmarks/WebRAG/Data/HotpotQA/hotpot-dev-context.json")))
    in_corpus = {norm(c["title"]) for c in ctx}
    ship = {c["title"]: [m for m in (c.get("mentions") or [])] for c in ctx}
    titles = [t for t in list(ship)[:sample * 3] if ship[t]][:sample]

    got = fetch_all(titles, desc="validate")
    rec, prec, n = [], [], 0
    for t in titles:
        if t not in got:
            continue
        gold = {norm(x) for x in ship[t]}
        mine = {norm(x) for x in got[t]} & in_corpus
        if not gold:
            continue
        n += 1
        rec.append(len(gold & mine) / len(gold))
        prec.append(len(gold & mine) / max(len(mine), 1))
    print(f"\nfidelity vs HotpotQA's shipped mentions (n={n} articles)")
    print(f"  recall    {sum(rec)/max(len(rec),1):.3f}  "
          f"(shipped links we recover)")
    print(f"  precision {sum(prec)/max(len(prec),1):.3f}  "
          f"(ours that are shipped; <1 is expected — the live article has "
          f"grown since the corpus snapshot)")
    print(f"  pages fetched {len(got)}/{len(titles)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="musique")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--all-titles", action="store_true",
                    help="fetch the whole corpus instead of just seed docs")
    args = ap.parse_args()

    if args.validate:
        validate(args.sample)
        return

    titles = corpus_titles(args.dataset)
    in_corpus = {norm(t) for t in titles}
    fetch_list = titles if args.all_titles else seed_titles(args.dataset, titles)
    print(f"{args.dataset}: {len(titles)} corpus titles, "
          f"fetching {len(fetch_list)}", flush=True)

    got = fetch_all(fetch_list, desc=args.dataset,
                    cache_path=os.path.join(
                        REPO, "Benchmarks/WebRAG/Data",
                        f"{args.dataset}{suffix}-rawlinks.json"))

    docs, kept, empty = [], 0, 0
    for t in fetch_list:
        links = [x for x in got.get(t, []) if norm(x) in in_corpus
                 and norm(x) != norm(t)]
        links = list(dict.fromkeys(links))
        kept += len(links)
        empty += 0 if links else 1
        docs.append({"id": str(len(docs)), "title": t, "sentences": [],
                     "mentions": links})

    from config import QUESTION_SEED
    suffix = "" if QUESTION_SEED == 42 else f"-seed{QUESTION_SEED}"
    out = os.path.join(REPO, "Benchmarks/WebRAG/Data",
                       f"{args.dataset}{suffix}-links.json")
    json.dump(docs, open(out, "w"), ensure_ascii=False)
    print(f"\nsaved -> {out}")
    n = len(fetch_list)
    print(f"  seed docs          {n} of {len(titles)} corpus titles")
    print(f"  links kept         {kept} (mean {kept/max(n,1):.1f}/doc)")
    print(f"  docs with no links {empty} ({100*empty/max(n,1):.1f}%)")
    if FAILED:
        print(f"  FAILED requests    {len(FAILED)} (first: {FAILED[:3]})")


if __name__ == "__main__":
    main()
