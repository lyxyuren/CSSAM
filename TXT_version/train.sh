#!/usr/bin/env bash
set -euo pipefail

VERSION_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(cd -- "${VERSION_DIR}/.." && pwd)"
FROM_SCRATCH=0
while (( $# )); do
  case "$1" in
    --from-scratch) FROM_SCRATCH=1; shift ;;
    -h|--help)
      printf '%s\n' 'Usage: bash TXT_version/train.sh [--from-scratch]' 'Other training options use the original PYTHON_BIN and REFSEG_* environment variables.' 'The default loads CSSAM weights for continued training, not exact resume.'
      exit 0 ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done

export REFSEG_REFER_DATA_ROOT="${PACKAGE_ROOT}/data"
export REFSEG_TRAIN_ANN_PATH="${VERSION_DIR}/annotations/merged_train_trimmed.txt"
export REFSEG_VAL_ANN_PATH="${VERSION_DIR}/annotations/merged_val_trimmed.txt"
export REFSEG_ANN_FORMAT="txt"
export REFSEG_TEXT_MODEL_NAME="${REFSEG_TEXT_MODEL_NAME:-${PACKAGE_ROOT}/checkpoints/bert-base-uncased}"
if (( FROM_SCRATCH )); then
  export REFSEG_INITIAL_CHECKPOINT="${REFSEG_INITIAL_CHECKPOINT:-${PACKAGE_ROOT}/checkpoints/M3RRSISD/M3RRSISD.initial.state_dict.pth}"
  LAUNCHER="${PACKAGE_ROOT}/project/delivery/scripts/train_CSSAM_from_scratch.sh"
else
  export REFSEG_CHECKPOINT="${REFSEG_CHECKPOINT:-${PACKAGE_ROOT}/checkpoints/M3RRSISD/M3RRSISD.state_dict.pth}"
  LAUNCHER="${PACKAGE_ROOT}/project/delivery/scripts/train_CSSAM.sh"
fi
RUN_MODE="continued"
if (( FROM_SCRATCH )); then RUN_MODE="from_scratch"; fi
export REFSEG_WORK_DIR="${REFSEG_WORK_DIR:-${PACKAGE_ROOT}/outputs/TXT_version/train_${RUN_MODE}_$(date +%Y%m%d_%H%M%S_%3N)}"
# All unspecified training hyperparameters retain the original launcher's defaults.
exec bash "${LAUNCHER}"
