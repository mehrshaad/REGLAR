"""Run one (dataset, mode) across several worker PROCESSES, then merge.

Why processes and not threads: the pipeline keeps per-question state on shared
objects — `LabelRAG.current_question`, the extraction agent's session counters,
and its cache dict. Threads would interleave those and silently produce wrong
similarity scores and wrong per-question cost attribution. Each shard is a
separate `main.py` process with its own agents, so nothing is shared.

Cost is unchanged (same questions, same calls); only wall clock improves,
because ~all of the per-question time is API round-trip latency.

Usage:
    python Scripts/run_parallel.py --dataset HotpotQA \
        --mode recursive_labeled_rag --depth conv --workers 8
    python Scripts/run_parallel.py --dataset MuSiQue --mode labeled_rag \
        --question-count 100 --workers 6
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def result_dir(dataset, mode, count, seed):
    return os.path.join(REPO, "Data", dataset, f"Results_{count}_seed{seed}", mode)


def merge_results(shard_dir, final_path):
    """Concatenate shards in shard order and renumber `id` so the merged file
    is indistinguishable from a sequential run."""
    files = sorted(glob.glob(os.path.join(shard_dir, "*.shard*.jsonl")),
                   key=lambda p: int(p.rsplit(".shard", 1)[1].split(".")[0]))
    if not files:
        return 0

    merged = []
    for f in files:
        with open(f, "r", encoding="utf-8") as fh:
            merged.extend(json.load(fh))

    for i, row in enumerate(merged, start=1):
        row["id"] = i

    os.makedirs(os.path.dirname(final_path), exist_ok=True)
    with open(final_path, "w", encoding="utf-8") as fh:
        json.dump(merged, fh, ensure_ascii=False, indent=1)
    return len(merged)


def merge_caches(dataset, provider, model_name, workers, variant=""):
    """Fold per-shard entity caches back into the shared one so later runs
    start warm."""
    base = os.path.join(REPO, "Data", dataset, "ExtractedEntities")
    suffix = f"_{variant}" if variant else ""
    main_path = os.path.join(base, f"{provider}_{model_name}{suffix}_entities.json")

    combined = {}
    if os.path.exists(main_path):
        with open(main_path, "r", encoding="utf-8") as fh:
            combined = json.load(fh)

    merged_from = 0
    for i in range(workers):
        p = os.path.join(base, f"{provider}_{model_name}{suffix}_shard{i}_entities.json")
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8") as fh:
            combined.update(json.load(fh))
        os.remove(p)
        merged_from += 1

    if merged_from:
        os.makedirs(base, exist_ok=True)
        with open(main_path, "w", encoding="utf-8") as fh:
            json.dump(combined, fh)
    return len(combined), merged_from


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--mode", default="recursive_labeled_rag")
    ap.add_argument("--depth", default="conv")
    ap.add_argument("--question-count", type=int, default=0)
    ap.add_argument("--llm-provider", default="openrouter")
    ap.add_argument("--llm-model", default="default")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--keep-shards", action="store_true")
    args = ap.parse_args()

    from config import DATA_MAP, LLM_MAP

    count = args.question_count or DATA_MAP[args.dataset]["questions"]["count"]
    seed = DATA_MAP[args.dataset]["questions"]["random_state"]
    mode_name = (f"{args.mode}_d{args.depth}"
                 if args.mode == "recursive_labeled_rag" else args.mode)
    provider = args.llm_provider
    _model = (LLM_MAP[provider]["default"] if args.llm_model == "default"
              else args.llm_model)
    model_name = _model.split("/")[-1].split(":")[0].strip().lower()

    out_dir = result_dir(args.dataset, mode_name, count, seed)
    final_path = os.path.join(out_dir, f"{provider}_{model_name}.jsonl")
    shard_dir = os.path.join(out_dir, "shards")

    if os.path.exists(final_path):
        print(f"Results already exist: {final_path}\nDelete it to re-run.")
        return
    os.makedirs(shard_dir, exist_ok=True)

    cmd_base = [sys.executable, "main.py",
                "--dataset", args.dataset,
                "--mode", args.mode,
                "--depth", str(args.depth),
                "--llm-provider", provider,
                "--llm-model", args.llm_model]
    if args.question_count:
        cmd_base += ["--question-count", str(args.question_count)]

    print(f"{args.dataset} / {mode_name}: {count} questions across "
          f"{args.workers} processes")
    start = time.time()

    procs = []
    logs = []
    for i in range(args.workers):
        env = dict(os.environ)
        env["REGLAR_SHARD_ID"] = str(i)
        env["REGLAR_SHARD_COUNT"] = str(args.workers)
        env["TOKENIZERS_PARALLELISM"] = "false"
        log_path = os.path.join(shard_dir, f"worker{i}.log")
        logs.append(log_path)
        lf = open(log_path, "w")
        procs.append((i, subprocess.Popen(cmd_base, cwd=REPO, env=env,
                                          stdout=lf, stderr=subprocess.STDOUT), lf))

    # Live aggregate progress: each worker's main.py prints its own tqdm bar
    # to its log, so parse the "n/total" counters and sum them into one bar.
    total_q = count * (5 if args.mode == "rag" else 1)
    bar = tqdm(total=total_q, desc=f"{args.dataset}/{mode_name}", ncols=100,
               file=sys.stdout, mininterval=2.0)
    counter = re.compile(r"(\d+)/(\d+)\s*\[")
    while any(p.poll() is None for _, p, _ in procs):
        done = 0
        for path in logs:
            try:
                with open(path, "r", errors="replace") as fh:
                    tail = fh.read()[-4000:]
            except OSError:
                continue
            hits = counter.findall(tail.replace("\r", "\n"))
            if hits:
                done += int(hits[-1][0])
        bar.n = min(done, total_q)
        bar.refresh()
        time.sleep(2)

    failed = []
    for i, p, lf in procs:
        rc = p.wait()
        lf.close()
        status = "ok" if rc == 0 else f"FAILED rc={rc}"
        if rc != 0:
            failed.append(i)
    bar.n = total_q
    bar.close()
    for i, _, _ in procs:
        print(f"  worker {i}: {'FAILED' if i in failed else 'ok'}")

    elapsed = time.time() - start

    if failed:
        print(f"\n{len(failed)} worker(s) failed: {failed}")
        for i in failed:
            print(f"--- worker{i}.log (tail) ---")
            with open(logs[i], "r", errors="replace") as fh:
                print("".join(fh.readlines()[-15:]))
        print("Shards kept for inspection; not merging.")
        sys.exit(1)

    n = merge_results(shard_dir, final_path)
    total, merged_from = merge_caches(args.dataset, provider, model_name,
                                      args.workers)

    expected = count * (5 if args.mode == "rag" else 1)
    ok = (n == expected)
    print(f"\nmerged {n} rows -> {final_path}")
    print(f"expected {expected} rows: {'OK' if ok else 'MISMATCH'}")
    print(f"entity cache: {total} entries (merged {merged_from} shard caches)")
    print(f"wall clock: {elapsed/60:.1f} min "
          f"({elapsed/max(n,1):.2f}s/row, {args.workers} workers)")

    if ok and not args.keep_shards:
        shutil.rmtree(shard_dir)
    elif not ok:
        print("Row count mismatch — shards kept for inspection.")


if __name__ == "__main__":
    main()
