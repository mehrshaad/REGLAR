#!/usr/bin/env bash
# setup.sh — REGLAR
# Run once after cloning the stripped repo.
# Downloads datasets, installs deps, and builds the vector store.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "========================================"
echo "  REGLAR — Setup"
echo "========================================"

# ── 1. Python virtual environment ────────────────────────────────────────────
if [ ! -d .venv ]; then
    echo "==> Creating .venv..."
    python3 -m venv .venv
fi
source .venv/bin/activate

echo "==> Installing dependencies..."
pip install -U pip
pip install -r requirements.txt

# ── 2. spaCy model ───────────────────────────────────────────────────────────
echo "==> Downloading spaCy model..."
python -m spacy download en_core_web_sm

# ── 3. Download datasets from HuggingFace ────────────────────────────────────
echo "==> Downloading datasets..."
python -c "
from datasets import load_dataset

# 2WikiMultiHopQA
print('Downloading 2WikiMultiHopQA...')
ds = load_dataset('framolfese/2WikiMultihopQA', split='train')
ds.to_json('./Data/2WikiMultihopQA/wiki_data_huggingface.json')

# HotpotQA
print('Downloading HotpotQA...')
ds = load_dataset('hotpotqa/hotpot_qa', 'distractor', split='train')
ds.to_json('./Data/HotpotQA/hotpot_huggingface.json')

# MuSiQue
print('Downloading MuSiQue...')
ds = load_dataset('dgslibisey/MuSiQue', split='train')
ds.to_json('./Data/MuSiQue/musique_huggingface.json')

print('All datasets downloaded.')
"

# ── 4. Build ChromaDB (one dataset at a time) ─────────────────────────────────
echo "==> Building ChromaDB for 2WikiMultihopQA (this may take a while)..."
python main.py --dataset 2WikiMultihopQA --create-chromadb

echo "==> Building ChromaDB for HotpotQA..."
python main.py --dataset HotpotQA --create-chromadb

echo "==> Building ChromaDB for MuSiQue..."
python main.py --dataset MuSiQue --create-chromadb

echo "========================================"
echo "  Setup complete!"
echo "  Run: python main.py --rag recursive_labeled_rag --graph --hard-strict"
echo "========================================"