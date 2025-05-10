#!/bin/bash
set -e

INPUT_DIR="${1:-dataset}"
OUTPUT_BASE="${2:-output}"
EDITS_BASE="${3:-output_edited}"
METRICS_DIR="${4:-metrics}"
DEVICE="${5:-cuda}"

echo "========================================="
echo "  Step 1: Generate natural edits"
echo "========================================="
python generate_edits.py \
    --input-dir "$INPUT_DIR" \
    --output-dir "$EDITS_BASE/natural" \
    --device "$DEVICE"

echo "========================================="
echo "  Step 2: Run single-image attacks"
echo "========================================="
bash scripts/run_all_single_attacks.sh "$INPUT_DIR" "$OUTPUT_BASE" "$DEVICE"

echo "========================================="
echo "  Step 3: Run multi-image attacks"
echo "========================================="
bash scripts/run_all_multi_attacks.sh "$INPUT_DIR" "$OUTPUT_BASE" "$DEVICE"

echo "========================================="
echo "  Step 4: Generate edits for all attacks"
echo "========================================="
bash scripts/run_all_edits.sh "$OUTPUT_BASE" "$EDITS_BASE" "$DEVICE"

echo "========================================="
echo "  Step 5: Calculate metrics"
echo "========================================="
bash scripts/run_all_metrics.sh "$EDITS_BASE/natural" "$EDITS_BASE" "$METRICS_DIR" "$DEVICE"

echo "========================================="
echo "  Pipeline complete!"
echo "  Metrics saved to: $METRICS_DIR/"
echo "========================================="
