#!/usr/bin/env bash
set -euo pipefail

VERSION_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(cd -- "${VERSION_DIR}/.." && pwd)"
SUBSET="val"
MAX_SAMPLES="${REFSEG_MAX_SAMPLES:-0}"
while (( $# )); do
  case "$1" in
    --subset)
      if (( $# < 2 )); then printf '%s\n' '--subset requires a value.' >&2; exit 2; fi
      SUBSET="$2"; shift 2 ;;
    --max-samples)
      if (( $# < 2 )); then printf '%s\n' '--max-samples requires a value.' >&2; exit 2; fi
      MAX_SAMPLES="$2"; shift 2 ;;
    -h|--help)
      printf '%s\n' 'Usage: bash TXT_version/eval.sh [--subset val|M1|M2|M3|L1|L2|L3|L4|L5] [--max-samples N]' 'Default N=0 evaluates all samples in the selected list. N=1 limits evaluation to one sample.' 'Other options use the original PYTHON_BIN and REFSEG_* environment variables.'
      exit 0 ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done
if [[ ! "${MAX_SAMPLES}" =~ ^[0-9]+$ ]]; then
  printf '%s\n' '--max-samples / REFSEG_MAX_SAMPLES must be a nonnegative integer.' >&2
  exit 2
fi
case "${SUBSET}" in
  val) ANN_NAME="merged_val_trimmed.txt" ;;
  M1) ANN_NAME="M1_val_trimmed.txt" ;;
  M2) ANN_NAME="M2_val_trimmed.txt" ;;
  M3) ANN_NAME="M3_val_trimmed.txt" ;;
  L1) ANN_NAME="M3_L1_val_trimmed.txt" ;;
  L2) ANN_NAME="M3_L2_val_trimmed.txt" ;;
  L3) ANN_NAME="M3_L3_val_trimmed.txt" ;;
  L4) ANN_NAME="M3_L4_val_trimmed.txt" ;;
  L5) ANN_NAME="M3_L5_val_trimmed.txt" ;;
  *) printf 'Unknown subset: %s\n' "${SUBSET}" >&2; exit 2 ;;
esac

export REFSEG_PROJECT_ROOT="${PACKAGE_ROOT}/project"
export REFSEG_DELIVERY_ROOT="${PACKAGE_ROOT}"
export REFSEG_REFER_DATA_ROOT="${PACKAGE_ROOT}/data"
export REFSEG_ANN_PATH="${VERSION_DIR}/annotations/${ANN_NAME}"
export REFSEG_ANN_FORMAT="txt"
export REFSEG_MAX_SAMPLES="${MAX_SAMPLES}"
export REFSEG_CHECKPOINT="${REFSEG_CHECKPOINT:-${PACKAGE_ROOT}/checkpoints/M3RRSISD/M3RRSISD.state_dict.pth}"
export REFSEG_TEXT_MODEL_NAME="${REFSEG_TEXT_MODEL_NAME:-${PACKAGE_ROOT}/checkpoints/bert-base-uncased}"
export REFSEG_OUTPUT_ROOT="${REFSEG_OUTPUT_ROOT:-${PACKAGE_ROOT}/outputs/TXT_version/eval_${SUBSET}}"
exec bash "${PACKAGE_ROOT}/project/delivery/scripts/eval_CSSAM.sh"
