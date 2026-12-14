import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Benchmarks.func import *

DATASET = "musique"  # "hotpot" | "2wiki" | "musique"
SAMPLE_SIZE = 500
SEED = 42
OUTPUT_DIR = "Data/MuSiQue"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# Load Dataset
# =========================

if DATASET == "hotpot":
    full_data = load_hotpotqa("train")

elif DATASET == "2wiki":
    full_data = load_2wiki("train")

elif DATASET == "musique":
    full_data = load_musique("train")

else:
    raise ValueError(f"Unsupported dataset: {DATASET}")

# =========================
# Create Stratified Sample
# =========================

sampled_data = stratified_sample(full_data,
                                 total_samples=SAMPLE_SIZE,
                                 seed=SEED)

# =========================
# Save Sample
# =========================

output_path = os.path.join(OUTPUT_DIR,
                           f"{DATASET}_sample{SAMPLE_SIZE}_seed{SEED}.json")

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(sampled_data, f, indent=2, ensure_ascii=False)

print(f"Saved {len(sampled_data)} samples to:")
print(output_path)
