#!/bin/bash
set -e

OUTPUT_BASE="${1:-output}"
EDITS_BASE="${2:-output_edited}"
DEVICE="${3:-cuda}"

ALL_ATTACKS=("adam" "pgd" "fgsm" "pca_minus_pgd" "pca_minus_adam" "pca_plus_pgd" "pca_plus_adam" "autopgd" "multi_adam" "multi_pca_minus" "multi_pca_plus")

for attack in "${ALL_ATTACKS[@]}"; do
    ATTACK_DIR="$OUTPUT_BASE/$attack"
    if [ ! -d "$ATTACK_DIR" ]; then
        echo "Skipping $attack (no output found)"
        continue
    fi
    echo "=== Generating edits for $attack ==="
    python generate_edits.py \
        --input-dir "$ATTACK_DIR" \
        --output-dir "$EDITS_BASE/$attack" \
        --device "$DEVICE"
done

echo "All edits generated."
