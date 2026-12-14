"""Unattended overnight experiment queue.

Runs a priority-ordered list of (dataset, mode) jobs to completion, and is
built to keep going without supervision:

  - a failing job is logged and SKIPPED, never halting the queue
  - every job is resumable: finished result files are detected and skipped, so
    re-launching after any interruption continues where it stopped
  - each job runs its questions across worker processes (see run_parallel.py)
  - progress and a live status file land in Logs/ for `Scripts/watch.sh`

Split across machines with --shard: `--shard laptop` and `--shard server` take
disjoint dataset sets so the two never contend for the same result files or
entity caches.

    python Scripts/run_overnight.py --shard laptop --workers 8
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

# REGLAR modes: (mode, depth). depth is ignored for non-recursive modes.
REGLAR_MODES = [
    ("labeled_rag", "0"),          # recursion-off ablation
    ("recursive_labeled_rag", "conv"),   # FLAGSHIP — run early
    ("rag", "0"),                  # RAG baseline, k sweep
    ("recursive_labeled_rag", "1"),
    ("recursive_labeled_rag", "2"),
    ("recursive_labeled_rag", "3"),
    ("recursive_labeled_rag", "4"),
    # d5 answers the obvious reviewer question — why stop the depth curve at 4?
    # It was originally run ad hoc on 2Wiki/MuSiQue only, which left HotpotQA
    # blank in the main table; queuing it keeps the curve complete everywhere.
    ("recursive_labeled_rag", "5"),
]

# Benchmarks now run through threaded runners (retriever built once, LLM
# calls pooled) instead of their single-process __main__ loops, which were
# ~57 min each and dominated the queue. HybridRAG and MultiHopRAG are dropped
# per Ali: slow, and Hybrid (BM25+dense) is covered by BM25 and DenseRAG
# separately.
BENCH_FLAT = ["BM25", "BM25_Rerank", "DenseRAG"]

# Lowercase benchmark directory names, matching Benchmarks/<X>/<ds>/.
DS_KEY = {"HotpotQA": "hotpot", "2WikiMultihopQA": "2wiki", "MuSiQue": "musique"}

SHARDS = {
    "laptop": ["2WikiMultihopQA", "MuSiQue"],
    "server": ["HotpotQA"],
    "all": ["2WikiMultihopQA", "HotpotQA", "MuSiQue"],
}

# PHASE 1 is the primary reader across every mode. PHASE 2 adds secondary
# readers, but only over the four modes the multi-LLM claim needs, so the
# secondary sweep does not cost as much as a second full matrix.
PRIMARY_READER = "openai/gpt-4.1-mini"
SECONDARY_READERS = ["google/gemini-2.5-flash-lite", "qwen/qwen3-8b"]
SECONDARY_MODES = [
    ("labeled_rag", "0"),
    ("recursive_labeled_rag", "conv"),
    # "rag" is deliberately absent. It sweeps every k (500 questions x 4 k
    # values), which the primary reader absorbs in minutes but a slow
    # open-weight reader does not: the qwen3-8b run measured 26.6 s/item,
    # i.e. ~15 h for that one job, and it blocks the modes the multi-reader
    # claim actually needs. Run it separately at a single k if wanted.
]
SECONDARY_BENCH = [("IRCoT", "Benchmarks/IRCoT/__init__.py")]


def log(msg, path):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(path, "a") as fh:
        fh.write(line + "\n")


def dev_k(dataset, benchmark):
    """Dev-selected k for (dataset, benchmark), written by the dev sweep.
    Falls back to None (full config sweep) when the dev pass has not run."""
    p = os.path.join(REPO, "Evaluation", "dev_selected_k.json")
    if not os.path.exists(p):
        return None
    try:
        with open(p) as fh:
            return json.load(fh).get(dataset, {}).get(benchmark)
    except Exception:
        return None


def result_exists(dataset, mode, depth, provider, model_name, count, seed):
    mode_name = (f"{mode}_d{depth}" if mode == "recursive_labeled_rag" else mode)
    p = os.path.join(REPO, "Data", dataset, f"Results_{count}_seed{seed}",
                     mode_name, f"{provider}_{model_name}.jsonl")
    return os.path.exists(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="all", choices=list(SHARDS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--provider", default="openrouter")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--skip-benchmarks", action="store_true")
    ap.add_argument("--phase", default="both", choices=["primary", "secondary", "both"])
    ap.add_argument("--readers", default="",
                    help="comma-separated secondary readers; default is all "
                         "of SECONDARY_READERS")
    args = ap.parse_args()

    secondary = ([r.strip() for r in args.readers.split(",") if r.strip()]
                 or SECONDARY_READERS)

    from config import DATA_MAP, LLM_MAP

    os.makedirs(os.path.join(REPO, "Logs"), exist_ok=True)
    logfile = os.path.join(REPO, "Logs", f"overnight_{args.shard}.log")
    status = os.path.join(REPO, "Logs", f"status_{args.shard}.json")

    datasets = SHARDS[args.shard]
    jobs = []
    # Phase 1: primary reader, everything.
    if args.phase in ("primary", "both"):
        for ds in datasets:
            for mode, depth in REGLAR_MODES:
                jobs.append(("reglar", ds, mode, depth, PRIMARY_READER))
            if not args.skip_benchmarks:
                jobs.append(("ircot", ds, "IRCoT", "", PRIMARY_READER))
                for name in BENCH_FLAT:
                    jobs.append(("bench", ds, name, "", PRIMARY_READER))
    # Phase 2: secondary readers, key modes only.
    if args.phase in ("secondary", "both"):
        for reader in secondary:
            for ds in datasets:
                for mode, depth in SECONDARY_MODES:
                    jobs.append(("reglar", ds, mode, depth, reader))
                if not args.skip_benchmarks:
                    jobs.append(("ircot", ds, "IRCoT", "", reader))

    log(f"=== overnight queue: shard={args.shard} datasets={datasets} "
        f"jobs={len(jobs)} workers={args.workers} phase={args.phase} ===", logfile)

    done, skipped, failed = [], [], []
    t0 = time.time()

    for i, job in enumerate(jobs, 1):
        kind, ds, reader = job[0], job[1], job[-1]
        seed = DATA_MAP[ds]["questions"]["random_state"]
        model_name = reader.split("/")[-1].split(":")[0].strip().lower()

        if kind == "reglar":
            mode, depth = job[2], job[3]
            label = (f"{ds}/{mode}"
                     + (f"_d{depth}" if mode == "recursive_labeled_rag" else "")
                     + f" [{model_name}]")
            if result_exists(ds, mode, depth, args.provider, model_name,
                             args.count, seed):
                log(f"[{i}/{len(jobs)}] SKIP (exists) {label}", logfile)
                skipped.append(label)
                continue
            cmd = [args.python, "Scripts/run_parallel.py",
                   "--dataset", ds, "--mode", mode,
                   "--question-count", str(args.count),
                   "--workers", str(args.workers),
                   "--llm-provider", args.provider,
                   "--llm-model", reader]
            if mode == "recursive_labeled_rag":
                cmd += ["--depth", str(depth)]
        elif kind == "ircot":
            label = f"{ds}/IRCoT [{model_name}]"
            cmd = [args.python, "Scripts/run_ircot_parallel.py",
                   "--dataset", DS_KEY[ds], "--count", str(args.count),
                   "--seed", str(seed), "--workers", str(args.workers)]
        else:
            name = job[2]
            label = f"{ds}/{name} [{model_name}]"
            # Test set is run at the DEV-SELECTED k only (Phase 2.5 protocol);
            # the full sweep lives in the dev results for the appendix. This
            # is both the documented plan and a 4x cost cut.
            k_sel = dev_k(ds, name)
            cmd = [args.python, "Scripts/run_benchmark_parallel.py",
                   "--benchmark", name, "--dataset", DS_KEY[ds],
                   "--count", str(args.count), "--seed", str(seed),
                   "--workers", str(args.workers)]
            if k_sel:
                cmd += ["--k", str(k_sel)]

        log(f"[{i}/{len(jobs)}] START {label}", logfile)
        safe = label.replace("/", "_").replace(" ", "").replace("[", "_").replace("]", "")
        job_log = os.path.join(REPO, "Logs", f"job_{safe}.log")
        started = time.time()
        with open(job_log, "w") as jl:
            env = dict(os.environ)
            env["TOKENIZERS_PARALLELISM"] = "false"
            # Benchmarks read their reader from config; override per job.
            env["REGLAR_READER_OVERRIDE"] = reader
            rc = subprocess.run(cmd, cwd=REPO, env=env,
                                stdout=jl, stderr=subprocess.STDOUT).returncode
        mins = (time.time() - started) / 60

        if rc == 0:
            log(f"[{i}/{len(jobs)}] OK   {label} ({mins:.1f} min)", logfile)
            done.append(label)
        else:
            # Never halt the queue on one bad job.
            log(f"[{i}/{len(jobs)}] FAIL {label} rc={rc} ({mins:.1f} min) "
                f"-> see {os.path.relpath(job_log, REPO)}", logfile)
            failed.append(label)

        with open(status, "w") as fh:
            json.dump({"shard": args.shard, "elapsed_min": (time.time()-t0)/60,
                       "position": i, "total": len(jobs), "done": done,
                       "skipped": skipped, "failed": failed}, fh, indent=2)

    log(f"=== QUEUE DONE in {(time.time()-t0)/60:.1f} min | "
        f"ok={len(done)} skipped={len(skipped)} failed={len(failed)} ===", logfile)
    if failed:
        log(f"failed jobs: {failed}", logfile)


if __name__ == "__main__":
    main()
