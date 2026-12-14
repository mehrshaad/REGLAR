"""Run every numbered chart script in this folder, twice:

  Pass 1 — `CHART_LLM_FILTER` unset    -> charts aggregated across all LLMs,
                                          saved to e.g. `01_leaderboard/`.
  Pass 2 — `CHART_LLM_FILTER=GPT-4.1 mini` -> single-LLM variant, saved to
                                              e.g. `01_leaderboard_gpt-41-mini/`.

Charts that explicitly break down per LLM (10, 14) or that always use a single
LLM (15, 16) ignore the env var because their OUT path doesn't include
LLM_FILTER_SUFFIX.

Usage: ``python Charts/make_all.py`` (from anywhere; uses absolute paths).
"""

import glob
import os
import runpy
import subprocess
import sys


def _resolve_python():
    """Use the repo's venv Python so matplotlib/pandas/etc. are available."""
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(here)
    venv_py = os.path.join(repo_root, ".venv", "bin", "python")
    return venv_py if os.path.exists(venv_py) else sys.executable


def _run_one_pass(scripts, llm_filter=None):
    """Run all scripts in a fresh subprocess so the env var is honored at
    import time. Each script's `load_metrics` re-evaluates the filter."""
    env = os.environ.copy()
    if llm_filter:
        env["CHART_LLM_FILTER"] = llm_filter
        print(f"\n========== PASS: CHART_LLM_FILTER='{llm_filter}' ==========")
    else:
        env.pop("CHART_LLM_FILTER", None)
        print("\n========== PASS: all LLMs (no filter) ==========")

    py = _resolve_python()
    failures = []
    for path in scripts:
        name = os.path.basename(path)
        print(f"\n=== {name} ===")
        result = subprocess.run(
            [py, path],
            env=env,
            cwd=os.path.dirname(path),
        )
        if result.returncode != 0:
            failures.append((name, result.returncode))
    return failures


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    scripts = sorted(
        f for f in glob.glob(os.path.join(here, "[0-9][0-9]_*.py"))
        if os.path.basename(f) != os.path.basename(__file__)
    )
    if not scripts:
        print("No chart scripts found.")
        return

    all_failures = []
    # Pass 1 — all LLMs aggregated
    all_failures += [(n, "all-llms", rc) for n, rc in _run_one_pass(scripts, None)]
    # Pass 2 — GPT-4.1 mini only
    all_failures += [(n, "gpt-4.1-mini", rc) for n, rc in _run_one_pass(scripts, "GPT-4.1 mini")]

    print()
    if all_failures:
        print("Done with failures:")
        for n, pass_name, rc in all_failures:
            print(f"  [{pass_name}] {n}: exit={rc}")
    else:
        print(f"All {len(scripts)} chart scripts completed successfully in both passes.")


if __name__ == "__main__":
    main()
