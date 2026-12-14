"""Phase 1.1 — one-shot dataset inspection (PLAN_SONNET.md).

Prints configs, splits, split sizes, and one full example item (all keys)
for each of the three HF datasets this project uses. Run once, record the
output in DECISIONS.md, then move on — this script is not part of the
runtime pipeline.
"""

import json

from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset

TARGETS = [
    ("hotpot_qa", "distractor"),
    ("framolfese/2WikiMultihopQA", None),
    ("dgslibisey/MuSiQue", None),
]


def _preview(item, max_len=300):
    """Stringify one HF example, truncating long values so the printout stays readable."""
    def shrink(v):
        s = str(v)
        return s if len(s) <= max_len else s[:max_len] + f"... <{len(s)} chars total>"

    if isinstance(item, dict):
        return {k: shrink(v) for k, v in item.items()}
    return shrink(item)


def main():
    for name, config in TARGETS:
        print("=" * 100)
        print(f"DATASET: {name}" + (f"  (config={config})" if config else ""))
        print("=" * 100)

        try:
            configs = get_dataset_config_names(name)
            print(f"Available configs: {configs}")
        except Exception as e:
            print(f"Could not list configs: {e}")

        try:
            splits = get_dataset_split_names(name, config) if config else get_dataset_split_names(name)
            print(f"Available splits: {splits}")
        except Exception as e:
            print(f"Could not list splits: {e}")
            splits = []

        for split in splits:
            try:
                ds = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
                print(f"\n  split='{split}'  size={len(ds)}")
                if len(ds) > 0:
                    print(f"  keys: {list(ds[0].keys())}")
            except Exception as e:
                print(f"  split='{split}': FAILED to load: {e}")

        # Full example from the first loadable split (prefer validation/dev if present)
        preferred_order = [s for s in ("validation", "dev", "train") if s in splits] or splits[:1]
        for split in preferred_order:
            try:
                ds = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
                print(f"\n  FULL EXAMPLE from split='{split}':")
                print(json.dumps(_preview(ds[0]), indent=2, ensure_ascii=False, default=str))
                break
            except Exception as e:
                print(f"  Could not load example from split='{split}': {e}")

        print()


if __name__ == "__main__":
    main()
