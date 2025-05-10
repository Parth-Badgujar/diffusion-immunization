#!/bin/bash
set -e

NAT_EDITS="${1:-output_edited/natural}"
EDITS_BASE="${2:-output_edited}"
METRICS_DIR="${3:-metrics}"
DEVICE="${4:-cuda}"

mkdir -p "$METRICS_DIR"

ALL_ATTACKS=("adam" "pgd" "fgsm" "pca_minus_pgd" "pca_minus_adam" "pca_plus_pgd" "pca_plus_adam" "autopgd" "multi_adam" "multi_pca_minus" "multi_pca_plus")

for attack in "${ALL_ATTACKS[@]}"; do
    ADV_DIR="$EDITS_BASE/$attack"
    if [ ! -d "$ADV_DIR" ]; then
        echo "Skipping $attack (no edits found)"
        continue
    fi
    echo "=== Calculating metrics for $attack ==="
    python calculate_metrics.py \
        --nat-dir "$NAT_EDITS" \
        --adv-dir "$ADV_DIR" \
        --output "$METRICS_DIR/$attack.json" \
        --device "$DEVICE"
done

echo "All metrics saved to $METRICS_DIR/"
