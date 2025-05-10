#!/bin/bash
set -e

INPUT_DIR="${1:-dataset}"
OUTPUT_BASE="${2:-output}"
DEVICE="${3:-cuda}"
EPS="${4:-0.1254}"
NUM_ITERS="${5:-10}"
BATCH_SIZE="${6:-4}"

ATTACKS=("multi_adam" "multi_pca_minus" "multi_pca_plus")

for attack in "${ATTACKS[@]}"; do
    echo "=== Running $attack ==="
    python run_multi_attack.py \
        --attack "$attack" \
        --input-dir "$INPUT_DIR" \
        --output-dir "$OUTPUT_BASE/$attack" \
        --noise-path "$OUTPUT_BASE/$attack/noise.pt" \
        --device "$DEVICE" \
        --eps "$EPS" \
        --num-iters "$NUM_ITERS" \
        --batch-size "$BATCH_SIZE"
done

echo "All multi-image attacks done."
