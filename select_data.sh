#!/bin/bash
# SROT data selection.
# Usage: bash srot/scripts/select_data.sh
set -euo pipefail

# Gradient feature path templates: {} = dataset or task name, {} = checkpoint.
GRADIENT_PATH=${GRADIENT_PATH:-"./grads/<warmup_run>/{}-ckpt{}-adam/dim8192"}
VALIDATION_GRADIENT_PATH=${VALIDATION_GRADIENT_PATH:-"./grads/<warmup_run>/{}-ckpt{}-sgd/dim8192"}

# Source datasets and training files (same order).
TRAIN_FILE_NAMES=${TRAIN_FILE_NAMES:-"flan_v2 cot dolly oasst1"}
TRAIN_FILES=${TRAIN_FILES:-"./data/train/processed/flan_v2/flan_v2_data.jsonl ./data/train/processed/cot/cot_data.jsonl ./data/train/processed/dolly/dolly_data.jsonl ./data/train/processed/oasst1/oasst1_data.jsonl"}

# Warm-up checkpoints and per-checkpoint weights.
CKPTS=${CKPTS:-"<ckpt_1> <ckpt_2>"}
CHECKPOINT_WEIGHTS=${CHECKPOINT_WEIGHTS:-"<w_1> <w_2>"}

# Target tasks: mmlu, bbh, tydiqa.
TARGET_TASK_NAMES=${TARGET_TASK_NAMES:-"mmlu bbh tydiqa"}

# Selection ratio p and capacity parameter c (default: 1/p).
PERCENTAGE=${PERCENTAGE:-0.05}
C=${C:-}

OUTPUT_PATH=${OUTPUT_PATH:-"./selected_data/srot_p${PERCENTAGE}"}
mkdir -p "$OUTPUT_PATH"

# SROT matching.
python3 -m srot.data_selection.matching_srot \
  --gradient_path "$GRADIENT_PATH" \
  --train_file_names $TRAIN_FILE_NAMES \
  --ckpts $CKPTS \
  --checkpoint_weights $CHECKPOINT_WEIGHTS \
  --validation_gradient_path "$VALIDATION_GRADIENT_PATH" \
  --target_task_names $TARGET_TASK_NAMES \
  --output_path "$OUTPUT_PATH" \
  --percentage "$PERCENTAGE" \
  ${C:+--c "$C"}

# Top-p subset export.
python3 -m srot.data_selection.write_selected_data \
  --target_task_names $TARGET_TASK_NAMES \
  --train_file_names $TRAIN_FILE_NAMES \
  --train_files $TRAIN_FILES \
  --output_path "$OUTPUT_PATH" \
  --percentage "$PERCENTAGE"
