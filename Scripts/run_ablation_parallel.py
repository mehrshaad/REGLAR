"""Run the recursive-variant ablation as independent parallel processes.

The 9 units (3 datasets x 3 modes) share nothing, so each runs in its own
process and the per-unit JSONs are merged at the end. Sequentially this is
~900 question-runs; concurrently it is bounded by the slowest single unit.
"""

import argparse
import json
import os
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

DATASETS = ["HotpotQA", "2WikiMultihopQA", "MuSiQue"]
MODE_NAMES = [
    "recursive_labeled_rag_dconv",
    "recursive_labeled_rag_dconv+frontier",
    "recursive_labeled_rag_dconv+relation",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    work_dir = os.path.join(REPO, "Evaluation", "ablation_units")
    os.makedirs(work_dir, exist_ok=True)

    units, procs = [], []
    start = time.time()
    for ds in DATASETS:
        for mode in MODE_NAMES:
            tag = f"{ds}__{mode.replace('+', '_plus_')}"
            out = os.path.join(work_dir, f"{tag}.json")
            log = os.path.join(work_dir, f"{tag}.log")
            cmd = [args.python, "Scripts/ablation_recursive_variants.py",
                   "--seed", str(args.seed), "--count", str(args.count),
                   "--datasets", ds, "--modes", mode, "--out", out]
            lf = open(log, "w")
            env = dict(os.environ)
            env["TOKENIZERS_PARALLELISM"] = "false"
            # Spread units across available OpenRouter keys.
            env["REGLAR_SHARD_ID"] = str(len(procs))
            procs.append(subprocess.Popen(cmd, cwd=REPO, env=env,
                                          stdout=lf, stderr=subprocess.STDOUT))
            units.append((tag, out, log, lf))

    print(f"launched {len(procs)} units")
    failed = []
    for (tag, out, log, lf), p in zip(units, procs):
        rc = p.wait()
        lf.close()
        print(f"  {tag}: {'ok' if rc == 0 else f'FAILED rc={rc}'}")
        if rc != 0:
            failed.append((tag, log))

    if failed:
        print(f"\n{len(failed)} unit(s) failed:")
        for tag, log in failed:
            print(f"--- {tag} ---")
            with open(log, errors="replace") as fh:
                print("".join(fh.readlines()[-12:]))
        return

    merged = {}
    for tag, out, _, _ in units:
        if not os.path.exists(out):
            print(f"missing output for {tag}")
            continue
        with open(out) as fh:
            for ds, arms in json.load(fh).items():
                merged.setdefault(ds, {}).update(arms)

    final = os.path.join(REPO, "Evaluation",
                         "ablation_recursive_variants_results.json")
    with open(final, "w") as fh:
        json.dump(merged, fh, indent=2)
    print(f"\nmerged -> {final}")
    print(f"wall clock: {(time.time()-start)/60:.1f} min")


if __name__ == "__main__":
    main()
