#!/bin/bash
# Convert pickle data to COCO format
# Usage: bash scripts/convert_data.sh [pickle_dir]

PICKLE_DIR=${1:-"/home/skumar/Git/RCNN-OCT/pickle"}
OUTPUT_DIR="data"

echo "Converting pickle data to COCO format..."
echo "  Pickle directory: $PICKLE_DIR"
echo "  Output directory: $OUTPUT_DIR"

python tools/pkl_to_coco.py \
    --pkl_dir $PICKLE_DIR \
    --output_dir $OUTPUT_DIR

echo "Conversion complete!"
echo "  COCO JSONs: $OUTPUT_DIR/coco/"
echo "  Images: $OUTPUT_DIR/images/"
