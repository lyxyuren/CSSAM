#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
RELEASE_ROOT=$(cd "${PROJECT_ROOT}/.." && pwd)

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${REFSEG_REFER_DATA_ROOT:-${RELEASE_ROOT}/refer_data_20250908}"
INITIAL_CHECKPOINT="${REFSEG_INITIAL_CHECKPOINT:-${RELEASE_ROOT}/checkpoints/M3RRSISD/M3RRSISD.initial.state_dict.pth}"
TEXT_MODEL_NAME="${REFSEG_TEXT_MODEL_NAME:-${RELEASE_ROOT}/checkpoints/bert-base-uncased}"
OUTPUT_ROOT="${REFSEG_OUTPUT_ROOT:-${RELEASE_ROOT}/outputs}"
RUN_TAG="${REFSEG_RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
WORK_DIR="${REFSEG_WORK_DIR:-${OUTPUT_ROOT}/train_cssam_from_scratch_${RUN_TAG}}"
DEVICE="${REFSEG_DEVICE:-cuda:0}"

TRAIN_ANN="${REFSEG_TRAIN_ANN_PATH:-${DATA_ROOT}/en_txt/merged_train_trimmed.txt}"
VAL_ANN="${REFSEG_VAL_ANN_PATH:-${DATA_ROOT}/en_txt/merged_val_trimmed.txt}"
ANN_FORMAT="${REFSEG_ANN_FORMAT:-auto}"

for path in "${TRAIN_ANN}" "${VAL_ANN}" "${INITIAL_CHECKPOINT}" "${TEXT_MODEL_NAME}"; do
  if [[ ! -e "${path}" ]]; then
    echo "Required path not found: ${path}" >&2
    exit 1
  fi
done

if [[ "${DEVICE}" == cuda* ]]; then
  "${PYTHON_BIN}" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' || {
    echo "CUDA is not available in the selected Python environment." >&2
    exit 1
  }
fi

export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export REFSEG_TRAIN_CONFIG_JSON
REFSEG_TRAIN_CONFIG_JSON=$(printf '{"infer_arch_from_checkpoint":false,"initial_checkpoint_path":"%s","text_model_name":"%s","freeze_backbone":true,"freeze_language_model":false,"freeze_language_backbone":true,"query_gate_cfg":{"enable":true,"hidden_dim":256,"gate_channels":256}}' "${INITIAL_CHECKPOINT}" "${TEXT_MODEL_NAME}")

mkdir -p "${WORK_DIR}"
cd "${PROJECT_ROOT}"

exec "${PYTHON_BIN}" -m refseg_runtime.train \
  --ann-path "${TRAIN_ANN}" \
  --ann-format "${ANN_FORMAT}" \
  --ann-split train \
  --data-root "${DATA_ROOT}" \
  --img-prefix images \
  --mask-prefix masked \
  --val-ann-path "${VAL_ANN}" \
  --val-ann-format "${ANN_FORMAT}" \
  --val-ann-split val \
  --val-data-root "${DATA_ROOT}" \
  --val-img-prefix images \
  --val-mask-prefix masked \
  --val-max-samples "${REFSEG_VAL_MAX_SAMPLES:-0}" \
  --batch-size "${REFSEG_BATCH_SIZE:-1}" \
  --num-workers "${REFSEG_NUM_WORKERS:-0}" \
  --max-samples "${REFSEG_MAX_SAMPLES:-0}" \
  --device "${DEVICE}" \
  --lr "${REFSEG_LR:-1e-5}" \
  --max-steps "${REFSEG_MAX_STEPS:-1000000000}" \
  --max-epochs "${REFSEG_MAX_EPOCHS:-40}" \
  --save-every "${REFSEG_SAVE_EVERY:-0}" \
  --grad-clip-norm "${REFSEG_GRAD_CLIP_NORM:-0.1}" \
  --amp \
  --val-interval "${REFSEG_VAL_INTERVAL:-1}" \
  --val-every-steps "${REFSEG_VAL_EVERY_STEPS:-0}" \
  --val-max-batches "${REFSEG_VAL_MAX_BATCHES:-0}" \
  --val-pred-threshold "${REFSEG_VAL_PRED_THRESHOLD:-0.3}" \
  --val-gt-mode gt_positive \
  --val-iou-thresholds 0.5,0.6,0.7,0.8,0.9 \
  --best-metric miou \
  --log-every "${REFSEG_LOG_EVERY:-50}" \
  --work-dir "${WORK_DIR}"
