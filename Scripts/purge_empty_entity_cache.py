"""Drop cached entity extractions that are empty.

363 HotpotQA / 275 MuSiQue questions were cached as [""] — produced by the
old extraction prompts, which explicitly instructed "if the question
contains no proper named entities, return an empty list: []" (HotpotQA's
final few-shot example demonstrated it too). Those cache entries would
survive the prompt fix and keep returning nothing, so they are removed and
will be re-extracted on the next run. Non-empty entries are kept — they are
unaffected by the fix and re-extracting them would cost money for nothing.

Writes a .bak alongside each cache file before modifying it.
"""

import json
import os
import shutil
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

CACHES = {
    "HotpotQA": "Data/HotpotQA/ExtractedEntities/openrouter_gpt-4.1-mini_entities.json",
    "2WikiMultihopQA": "Data/2WikiMultihopQA/ExtractedEntities/openrouter_gpt-4.1-mini_entities.json",
    "MuSiQue": "Data/MuSiQue/ExtractedEntities/openrouter_gpt-4.1-mini_entities.json",
}


def is_empty(value):
    if not value:
        return True
    return all(not str(v).strip() for v in value)


def main():
    for dataset, path in CACHES.items():
        if not os.path.exists(path):
            print(f"{dataset}: no cache at {path}, skipping")
            continue

        with open(path, "r", encoding="utf-8") as f:
            cache = json.load(f)

        empty_keys = [k for k, v in cache.items() if is_empty(v)]
        if not empty_keys:
            print(f"{dataset}: {len(cache)} entries, none empty — unchanged")
            continue

        shutil.copy(path, path + ".bak")
        for k in empty_keys:
            del cache[k]

        with open(path, "w", encoding="utf-8") as f:
            json.dump(cache, f)

        print(f"{dataset}: removed {len(empty_keys)} empty entries "
              f"({len(cache)} remain), backup at {os.path.basename(path)}.bak")


if __name__ == "__main__":
    main()
