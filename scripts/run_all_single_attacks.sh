#!/bin/bash
set -e

INPUT_DIR="${1:-dataset}"
OUTPUT_BASE="${2:-output}"
DEVICE="${3:-cuda}"
EPS="${4:-0.1254}"
NUM_ITERS="${5:-100}"

ATTACKS=("adam" "pgd" "fgsm" "pca_minus_pgd" "pca_minus_adam" "pca_plus_pgd" "pca_plus_adam" "autopgd")

for attack in "${ATTACKS[@]}"; do
    echo "=== Running $attack ==="
    python run_single_attack.py \
        --attack "$attack" \
        --input-dir "$INPUT_DIR" \
        --output-dir "$OUTPUT_BASE/$attack" \
        --device "$DEVICE" \
        --eps "$EPS" \
        --num-iters "$NUM_ITERS"
done

echo "All single-image attacks done."
