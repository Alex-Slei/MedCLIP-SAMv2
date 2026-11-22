#!/bin/bash
set -e

# custom config

# Enter the path to your dataset
PROMPT_JSON=$1
PROMPT_ID=$2
SPLIT=$3
DATASET=data/breast_tumors
OUT=outputs/${SPLIT}/${PROMPT_ID}
SCORES=${OUT}/scores.csv

if [ -z "$PROMPT_JSON" ] || [ -z "$PROMPT_ID" ] || [ -z "$SPLIT" ]; then
    echo "Usage: bash experiments/run_prompt.sh <prompt_json> <prompt_id> <test|val>"
    exit 1
fi
if [ "$SPLIT" != "test" ] && [ "$SPLIT" != "val" ]; then
    echo "Error: split must be 'test' or 'val', got '$SPLIT'"
    exit 1
fi
if [ ! -f "$PROMPT_JSON" ]; then
    echo "Error: prompt file not found: $PROMPT_JSON"
    exit 1
fi
if [ -f "$SCORES" ]; then
    echo "[$PROMPT_ID/$SPLIT] already done, skipping."
    exit 0
fi

rm -rf "$OUT"
mkdir -p "$OUT"

# Keep a record of the exact prompt used.
cp "$PROMPT_JSON" "$OUT/prompt.json"

echo "[$PROMPT_ID/$SPLIT] starting"

python saliency_maps/generate_saliency_maps.py \
--input-path ${DATASET}/${SPLIT}_images \
--output-path ${OUT}/saliency \
--model-name BiomedCLIP \
--finetuned \
--json-path ${PROMPT_JSON} \
--reproduce \
--vvar 1.0 \
--vbeta 1.0 \
--vlayer 9 \
--seed 12

python postprocessing/postprocess_saliency_maps.py \
--input-path ${DATASET}/${SPLIT}_images \
--output-path ${OUT}/coarse \
--sal-path ${OUT}/saliency/ \
--postprocess kmeans \
--filter

python segment-anything/prompt_sam.py \
--input ${DATASET}/${SPLIT}_images \
--mask-input ${OUT}/coarse/ \
--output ${OUT}/sam/ \
--model-type vit_h \
--checkpoint segment-anything/sam_checkpoints/sam_vit_h_4b8939.pth \
--prompts boxes

python experiments/eval_per_image.py \
--gt_path ${DATASET}/${SPLIT}_masks \
--seg_path ${OUT}/sam/ \
--out_csv ${OUT}/scores.csv

echo "[$PROMPT_ID/$SPLIT] done, scores saved to $SCORES"
