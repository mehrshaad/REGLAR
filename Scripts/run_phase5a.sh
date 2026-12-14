#!/bin/bash
# Phase 5a driver: labeled_rag + recursive depth 1/2/3/4/conv + IRCoT,
# all 3 datasets, seed-42, gpt-4.1-mini via OpenRouter only.
# Resumable: main.py and IRCoT's run_ircot_evaluation both skip
# (dataset, mode) combos whose result file already exists, so re-running
# this script after a partial failure picks up where it left off.
# Does NOT use `set -e` — one failed run must not block the rest; failures
# are surfaced via each command's own exit code in the per-run log.

cd "$(dirname "$0")/.." || exit 1
source venv/bin/activate

DATASETS=("HotpotQA" "2WikiMultihopQA" "MuSiQue")
LOG_DIR="Phase5a_logs"
mkdir -p "$LOG_DIR"

run() {
    local dataset="$1"
    local mode="$2"
    local depth_args="$3"
    local tag="$4"
    local log_file="$LOG_DIR/${dataset}_${tag}.log"

    echo "=== $(date -Iseconds) START $dataset / $tag ===" | tee -a "$LOG_DIR/driver.log"
    python3 main.py --dataset "$dataset" --mode "$mode" $depth_args \
        --llm-provider openrouter > "$log_file" 2>&1
    local rc=$?
    echo "=== $(date -Iseconds) END $dataset / $tag (exit $rc) ===" | tee -a "$LOG_DIR/driver.log"
    if [ $rc -ne 0 ]; then
        echo "!!! FAILED: $dataset / $tag — see $log_file" | tee -a "$LOG_DIR/driver.log"
    fi
}

for ds in "${DATASETS[@]}"; do
    run "$ds" "labeled_rag" "" "labeled_rag"
    run "$ds" "recursive_labeled_rag" "--depth 1" "recursive_d1"
    run "$ds" "recursive_labeled_rag" "--depth 2" "recursive_d2"
    run "$ds" "recursive_labeled_rag" "--depth 3" "recursive_d3"
    run "$ds" "recursive_labeled_rag" "--depth 4" "recursive_d4"
    run "$ds" "recursive_labeled_rag" "--depth conv" "recursive_conv"
done

echo "=== $(date -Iseconds) START IRCoT (all 3 datasets) ===" | tee -a "$LOG_DIR/driver.log"
python3 Benchmarks/IRCoT/__init__.py > "$LOG_DIR/ircot_all.log" 2>&1
rc=$?
echo "=== $(date -Iseconds) END IRCoT (exit $rc) ===" | tee -a "$LOG_DIR/driver.log"
if [ $rc -ne 0 ]; then
    echo "!!! FAILED: IRCoT — see $LOG_DIR/ircot_all.log" | tee -a "$LOG_DIR/driver.log"
fi

echo "=== $(date -Iseconds) PHASE 5a DRIVER DONE ===" | tee -a "$LOG_DIR/driver.log"
echo "PHASE5A_DRIVER_DONE_MARKER" >> "$LOG_DIR/driver.log"
