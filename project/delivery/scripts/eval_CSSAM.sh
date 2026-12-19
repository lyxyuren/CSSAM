#!/usr/bin/env bash
# Purpose: profile CSSAM efficiency on M3RRSIS-D for paper-level efficiency analysis.
#          This script records end-to-end evaluation latency, per-sample latency,
#          throughput, GPU memory usage, GPU utilization, checkpoint size, and metrics.
#
# Notes:
#   - Visualization should be disabled for efficiency profiling.
#   - The reported latency is end-to-end runtime of refseg_runtime.eval,
#     including model construction, checkpoint loading, data loading, inference,
#     metric computation, and report writing.
#   - For a pure model-forward latency analysis, additional timing inside eval.py
#     would be needed.

set -euo pipefail

# ============================================================
# User Configuration
# ============================================================

PYTHON_BIN="${PYTHON_BIN:-python3}"
DEVICE="${REFSEG_DEVICE:-cuda:0}"

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT="${REFSEG_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
DELIVERY_ROOT="${REFSEG_DELIVERY_ROOT:-$(cd "${PROJECT_ROOT}/.." && pwd)}"

# Dataset root.
# It should contain:
#   en_txt/merged_val_trimmed.txt
#   images/
#   masked/
DATA_ROOT="${REFSEG_REFER_DATA_ROOT:-${DELIVERY_ROOT}/refer_data_20250908}"

# Annotation file for M3RRSIS-D validation/test split.
ANN_PATH="${REFSEG_ANN_PATH:-${DATA_ROOT}/en_txt/merged_val_trimmed.txt}"
ANN_FORMAT="${REFSEG_ANN_FORMAT:-auto}"

ORIG_CHECKPOINT="${REFSEG_CHECKPOINT:-${DELIVERY_ROOT}/checkpoints/M3RRSISD/M3RRSISD.state_dict.pth}"

TEXT_MODEL_NAME="${REFSEG_TEXT_MODEL_NAME:-${DELIVERY_ROOT}/checkpoints/bert-base-uncased}"

IMG_PREFIX="images"
MASK_PREFIX="masked"

THRESHOLD="${REFSEG_PRED_THRESHOLD:-0.3}"

# 0 means evaluating all valid samples.
MAX_SAMPLES="${REFSEG_MAX_SAMPLES:-0}"

# Keep visualization disabled for fair efficiency profiling.
SAVE_VIS="0"

# Method name used in the generated table row.
METHOD_NAME="CSSAM (ours)"

# Whether this method uses sparse attention.
SPARSE_ATTN="yes"

# ============================================================
# Project paths
# ============================================================

OUTPUT_ROOT="${REFSEG_OUTPUT_ROOT:-${DELIVERY_ROOT}/outputs}"
RUN_TAG="${REFSEG_RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"

PROFILE_DIR="${REFSEG_PROFILE_DIR:-${OUTPUT_ROOT}/efficiency_cssam_m3rrsisd_${RUN_TAG}}"
REPORT_JSON="${PROFILE_DIR}/report.json"
STDOUT_LOG="${PROFILE_DIR}/stdout.log"
STDERR_LOG="${PROFILE_DIR}/stderr.log"
TIME_LOG="${PROFILE_DIR}/time.log"
GPU_LOG="${PROFILE_DIR}/gpu_usage.csv"
SUMMARY_JSON="${PROFILE_DIR}/profile_summary.json"
SUMMARY_CSV="${PROFILE_DIR}/profile_summary.csv"
LATEX_ROW="${PROFILE_DIR}/profile_table_row.tex"

# ============================================================
# Resolve checkpoint
# ============================================================

if [[ "${ORIG_CHECKPOINT}" == *.state_dict.pth ]]; then
  RAW_CHECKPOINT=""
  CHECKPOINT="${ORIG_CHECKPOINT}"
else
  RAW_CHECKPOINT="${ORIG_CHECKPOINT}"
  CHECKPOINT="${ORIG_CHECKPOINT%.pth}.state_dict.pth"
fi

# ============================================================
# Basic checks
# ============================================================

if [[ -z "${DATA_ROOT}" ]]; then
  echo "FAIL: DATA_ROOT is empty" >&2
  exit 1
fi

if [[ ! -d "${DATA_ROOT}" ]]; then
  echo "FAIL: DATA_ROOT does not exist: ${DATA_ROOT}" >&2
  exit 1
fi

if [[ ! -e "${ANN_PATH}" ]]; then
  echo "FAIL: annotation path not found: ${ANN_PATH}" >&2
  exit 1
fi

if [[ ! -d "${TEXT_MODEL_NAME}" ]]; then
  echo "FAIL: local BERT model directory not found: ${TEXT_MODEL_NAME}" >&2
  exit 1
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "FAIL: python interpreter not found: ${PYTHON_BIN}" >&2
  exit 1
fi

if [[ "${SAVE_VIS}" != "0" ]]; then
  echo "FAIL: SAVE_VIS must be 0 for efficiency profiling." >&2
  exit 1
fi

mkdir -p "${PROFILE_DIR}"

# ============================================================
# Convert checkpoint if needed
# ============================================================

if [[ -f "${CHECKPOINT}" ]]; then
  echo "Using sanitized checkpoint: ${CHECKPOINT}"
elif [[ -n "${RAW_CHECKPOINT}" && -f "${RAW_CHECKPOINT}" ]]; then
  echo "Converting checkpoint to sanitized .state_dict.pth ..."
  "${PYTHON_BIN}" <<EOF
import torch

src = "${RAW_CHECKPOINT}"
dst = "${CHECKPOINT}"

ckpt = torch.load(src, map_location="cpu")

if isinstance(ckpt, dict) and "model" in ckpt:
    state = ckpt["model"]
elif isinstance(ckpt, dict) and "state_dict" in ckpt:
    state = ckpt["state_dict"]
elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
    state = ckpt["model_state_dict"]
else:
    state = ckpt

torch.save(state, dst)
print(f"Saved sanitized checkpoint to {dst}")
EOF
  echo "Conversion done."
else
  echo "FAIL: checkpoint not found." >&2
  echo "  ORIG_CHECKPOINT: ${ORIG_CHECKPOINT}" >&2
  echo "  RAW_CHECKPOINT: ${RAW_CHECKPOINT:-<none>}" >&2
  echo "  CHECKPOINT: ${CHECKPOINT}" >&2
  exit 1
fi

# ============================================================
# Runtime environment
# ============================================================

export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

if [[ -n "${REFSEG_RUNTIME_SITE_PACKAGES:-}" ]]; then
  if [[ ! -d "${REFSEG_RUNTIME_SITE_PACKAGES}" ]]; then
    echo "FAIL: REFSEG_RUNTIME_SITE_PACKAGES does not exist: ${REFSEG_RUNTIME_SITE_PACKAGES}" >&2
    exit 1
  fi
  export PYTHONPATH="${REFSEG_RUNTIME_SITE_PACKAGES}${PYTHONPATH:+:${PYTHONPATH}}"
fi

export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PREDICTOR_CONFIG=$(printf '{"device":"%s","text_model_name":"%s","query_gate_cfg":{"enable":true,"hidden_dim":256,"gate_channels":256}}' "${DEVICE}" "${TEXT_MODEL_NAME}")

# Extract GPU index from cuda:N.
GPU_INDEX="0"
if [[ "${DEVICE}" =~ ^cuda:([0-9]+)$ ]]; then
  GPU_INDEX="${BASH_REMATCH[1]}"
fi

# ============================================================
# Print setup
# ============================================================

echo "========== CSSAM Efficiency Profiling =========="
echo "METHOD_NAME: ${METHOD_NAME}"
echo "PROJECT_ROOT: ${PROJECT_ROOT}"
echo "DATA_ROOT: ${DATA_ROOT}"
echo "ANN_PATH: ${ANN_PATH}"
echo "ANN_REALPATH: $(readlink -f "${ANN_PATH}")"
echo "ANN_FORMAT: ${ANN_FORMAT}"
if [[ -f "${ANN_PATH}" ]]; then
  echo "ANN_LINE_COUNT: $(wc -l < "${ANN_PATH}")"
fi
echo "IMG_PREFIX: ${IMG_PREFIX}"
echo "MASK_PREFIX: ${MASK_PREFIX}"
echo "ORIG_CHECKPOINT: ${ORIG_CHECKPOINT}"
echo "CHECKPOINT: ${CHECKPOINT}"
echo "TEXT_MODEL_NAME: ${TEXT_MODEL_NAME}"
echo "CHECKPOINT_SIZE_MB: $(du -m "${CHECKPOINT}" | awk '{print $1}')"
echo "DEVICE: ${DEVICE}"
echo "GPU_INDEX: ${GPU_INDEX}"
echo "THRESHOLD: ${THRESHOLD}"
echo "MAX_SAMPLES: ${MAX_SAMPLES}"
echo "PROFILE_DIR: ${PROFILE_DIR}"
echo "REPORT_JSON: ${REPORT_JSON}"
echo "SAVE_VIS: ${SAVE_VIS}"
echo "PREDICTOR_CONFIG: ${PREDICTOR_CONFIG}"
echo "================================================"

# ============================================================
# Build evaluation command
# ============================================================

EVAL_ARGS=(
  --ann-path "${ANN_PATH}"
  --ann-format "${ANN_FORMAT}"
  --ann-split val
  --data-root "${DATA_ROOT}"
  --img-prefix "${IMG_PREFIX}"
  --mask-prefix "${MASK_PREFIX}"
  --checkpoint "${CHECKPOINT}"
  --predictor-config-json "${PREDICTOR_CONFIG}"
  --pred-threshold "${THRESHOLD}"
  --gt-mode gt_positive
  --max-samples "${MAX_SAMPLES}"
  --report-json "${REPORT_JSON}"
)

# ============================================================
# Start GPU monitoring
# ============================================================

GPU_MONITOR_PID=""

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "timestamp,gpu_index,gpu_name,memory_used_mib,memory_total_mib,gpu_util_percent,power_draw_w" > "${GPU_LOG}"

  (
    while true; do
      nvidia-smi \
        --id="${GPU_INDEX}" \
        --query-gpu=timestamp,index,name,memory.used,memory.total,utilization.gpu,power.draw \
        --format=csv,noheader,nounits >> "${GPU_LOG}" 2>/dev/null || true
      sleep 0.2
    done
  ) &
  GPU_MONITOR_PID=$!
else
  echo "WARNING: nvidia-smi not found. GPU memory/utilization will not be recorded." >&2
  echo "timestamp,gpu_index,gpu_name,memory_used_mib,memory_total_mib,gpu_util_percent,power_draw_w" > "${GPU_LOG}"
fi

cleanup() {
  if [[ -n "${GPU_MONITOR_PID}" ]]; then
    kill "${GPU_MONITOR_PID}" >/dev/null 2>&1 || true
    wait "${GPU_MONITOR_PID}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

# ============================================================
# Run evaluation with wall-clock timing
# ============================================================

cd "${PROJECT_ROOT}"

START_NS=$(date +%s%N)
set +e

if command -v /usr/bin/time >/dev/null 2>&1; then
  /usr/bin/time -v -o "${TIME_LOG}" \
    "${PYTHON_BIN}" -m refseg_runtime.eval "${EVAL_ARGS[@]}" \
    > "${STDOUT_LOG}" 2> "${STDERR_LOG}"
  EXIT_CODE=$?
else
  "${PYTHON_BIN}" -m refseg_runtime.eval "${EVAL_ARGS[@]}" \
    > "${STDOUT_LOG}" 2> "${STDERR_LOG}"
  EXIT_CODE=$?
  echo "WARNING: /usr/bin/time not found." > "${TIME_LOG}"
fi

set -e
END_NS=$(date +%s%N)

cleanup
trap - EXIT

WALL_TIME_SEC=$("${PYTHON_BIN}" - <<EOF
start_ns = int("${START_NS}")
end_ns = int("${END_NS}")
print(f"{(end_ns - start_ns) / 1e9:.6f}")
EOF
)

# ============================================================
# Generate profiling summary
# ============================================================

"${PYTHON_BIN}" <<EOF
import csv
import json
import os
import re
from pathlib import Path

method_name = "${METHOD_NAME}"
sparse_attn = "${SPARSE_ATTN}"
project_root = "${PROJECT_ROOT}"
data_root = "${DATA_ROOT}"
ann_path = "${ANN_PATH}"
checkpoint = "${CHECKPOINT}"
device = "${DEVICE}"
gpu_index = "${GPU_INDEX}"
threshold = float("${THRESHOLD}")
max_samples = int("${MAX_SAMPLES}")
profile_dir = Path("${PROFILE_DIR}")
report_json = Path("${REPORT_JSON}")
gpu_log = Path("${GPU_LOG}")
time_log = Path("${TIME_LOG}")
stdout_log = Path("${STDOUT_LOG}")
stderr_log = Path("${STDERR_LOG}")
summary_json = Path("${SUMMARY_JSON}")
summary_csv = Path("${SUMMARY_CSV}")
latex_row = Path("${LATEX_ROW}")
exit_code = int("${EXIT_CODE}")
wall_time_sec = float("${WALL_TIME_SEC}")

status = "success" if exit_code == 0 else "failed"

stderr_text = stderr_log.read_text(encoding="utf-8", errors="ignore") if stderr_log.exists() else ""
stdout_text = stdout_log.read_text(encoding="utf-8", errors="ignore") if stdout_log.exists() else ""

if exit_code != 0 and (
    "CUDA out of memory" in stderr_text
    or "out of memory" in stderr_text.lower()
    or "OutOfMemoryError" in stderr_text
):
    status = "oom"

report = {}
if report_json.exists():
    try:
        report = json.loads(report_json.read_text(encoding="utf-8"))
    except Exception:
        report = {}

dataset = report.get("dataset", {})
results = report.get("results", {}).get("primary", {})

loaded_records = dataset.get("loaded_records")
valid_samples = dataset.get("valid_samples")
missing_img = dataset.get("missing_img")
missing_gt = dataset.get("missing_gt")

p_at = results.get("p_at", {})
miou = results.get("miou")
oiou = results.get("oiou")

if valid_samples is None:
    valid_samples = 0

avg_time_per_sample_sec = None
throughput_samples_per_sec = None
if valid_samples and valid_samples > 0 and wall_time_sec > 0:
    avg_time_per_sample_sec = wall_time_sec / valid_samples
    throughput_samples_per_sec = valid_samples / wall_time_sec

gpu_samples = []
gpu_name = ""
memory_total_mib = None

if gpu_log.exists():
    with gpu_log.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                mem_used = float(row.get("memory_used_mib", "").strip())
                mem_total = float(row.get("memory_total_mib", "").strip())
                util = float(row.get("gpu_util_percent", "").strip())
                power_raw = row.get("power_draw_w", "").strip()
                power = float(power_raw) if power_raw not in {"", "[N/A]", "N/A"} else None
                gpu_name = row.get("gpu_name", "").strip() or gpu_name
                memory_total_mib = mem_total
                gpu_samples.append(
                    {
                        "memory_used_mib": mem_used,
                        "memory_total_mib": mem_total,
                        "gpu_util_percent": util,
                        "power_draw_w": power,
                    }
                )
            except Exception:
                continue

peak_gpu_memory_mib = None
avg_gpu_memory_mib = None
peak_gpu_util_percent = None
avg_gpu_util_percent = None
avg_power_draw_w = None
peak_power_draw_w = None

if gpu_samples:
    mem_values = [x["memory_used_mib"] for x in gpu_samples]
    util_values = [x["gpu_util_percent"] for x in gpu_samples]
    power_values = [x["power_draw_w"] for x in gpu_samples if x["power_draw_w"] is not None]

    peak_gpu_memory_mib = max(mem_values)
    avg_gpu_memory_mib = sum(mem_values) / len(mem_values)
    peak_gpu_util_percent = max(util_values)
    avg_gpu_util_percent = sum(util_values) / len(util_values)

    if power_values:
        avg_power_draw_w = sum(power_values) / len(power_values)
        peak_power_draw_w = max(power_values)

max_cpu_rss_kb = None
time_text = time_log.read_text(encoding="utf-8", errors="ignore") if time_log.exists() else ""
m = re.search(r"Maximum resident set size \\(kbytes\\):\\s*(\\d+)", time_text)
if m:
    max_cpu_rss_kb = int(m.group(1))

checkpoint_size_mb = None
try:
    checkpoint_size_mb = os.path.getsize(checkpoint) / (1024 ** 2)
except Exception:
    pass

summary = {
    "method": method_name,
    "sparse_attention": sparse_attn,
    "status": status,
    "exit_code": exit_code,
    "project_root": project_root,
    "data_root": data_root,
    "ann_path": ann_path,
    "checkpoint": checkpoint,
    "checkpoint_size_mb": checkpoint_size_mb,
    "device": device,
    "gpu_index": gpu_index,
    "gpu_name": gpu_name,
    "threshold": threshold,
    "max_samples_setting": max_samples,
    "loaded_records": loaded_records,
    "valid_samples": valid_samples,
    "missing_img": missing_img,
    "missing_gt": missing_gt,
    "wall_time_sec": wall_time_sec,
    "avg_time_per_sample_sec": avg_time_per_sample_sec,
    "throughput_samples_per_sec": throughput_samples_per_sec,
    "peak_gpu_memory_mib": peak_gpu_memory_mib,
    "peak_gpu_memory_gib": None if peak_gpu_memory_mib is None else peak_gpu_memory_mib / 1024.0,
    "avg_gpu_memory_mib": avg_gpu_memory_mib,
    "avg_gpu_memory_gib": None if avg_gpu_memory_mib is None else avg_gpu_memory_mib / 1024.0,
    "gpu_memory_total_mib": memory_total_mib,
    "gpu_memory_total_gib": None if memory_total_mib is None else memory_total_mib / 1024.0,
    "peak_gpu_util_percent": peak_gpu_util_percent,
    "avg_gpu_util_percent": avg_gpu_util_percent,
    "avg_power_draw_w": avg_power_draw_w,
    "peak_power_draw_w": peak_power_draw_w,
    "max_cpu_rss_kb": max_cpu_rss_kb,
    "max_cpu_rss_gb": None if max_cpu_rss_kb is None else max_cpu_rss_kb / (1024 ** 2),
    "metrics": {
        "p_at": p_at,
        "miou": miou,
        "oiou": oiou,
    },
    "logs": {
        "stdout": str(stdout_log),
        "stderr": str(stderr_log),
        "time": str(time_log),
        "gpu_usage": str(gpu_log),
        "report_json": str(report_json),
    },
}

summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

csv_fields = [
    "method",
    "sparse_attention",
    "status",
    "valid_samples",
    "wall_time_sec",
    "avg_time_per_sample_sec",
    "throughput_samples_per_sec",
    "peak_gpu_memory_gib",
    "avg_gpu_memory_gib",
    "peak_gpu_util_percent",
    "avg_gpu_util_percent",
    "miou",
    "oiou",
    "checkpoint_size_mb",
    "gpu_name",
]

with summary_csv.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=csv_fields)
    writer.writeheader()
    writer.writerow({
        "method": method_name,
        "sparse_attention": sparse_attn,
        "status": status,
        "valid_samples": valid_samples,
        "wall_time_sec": wall_time_sec,
        "avg_time_per_sample_sec": avg_time_per_sample_sec,
        "throughput_samples_per_sec": throughput_samples_per_sec,
        "peak_gpu_memory_gib": summary["peak_gpu_memory_gib"],
        "avg_gpu_memory_gib": summary["avg_gpu_memory_gib"],
        "peak_gpu_util_percent": peak_gpu_util_percent,
        "avg_gpu_util_percent": avg_gpu_util_percent,
        "miou": miou,
        "oiou": oiou,
        "checkpoint_size_mb": checkpoint_size_mb,
        "gpu_name": gpu_name,
    })

def fmt(x, digits=2, empty="--"):
    if x is None:
        return empty
    try:
        return f"{float(x):.{digits}f}"
    except Exception:
        return str(x)

sparse_symbol = r"\\ding{51}" if sparse_attn.lower() in {"yes", "true", "1"} else r"\\ding{55}"
gpu_for_table = gpu_name if gpu_name else device
samples_for_table = valid_samples if valid_samples else "--"
peak_mem_for_table = "--" if summary["peak_gpu_memory_gib"] is None else f"{summary['peak_gpu_memory_gib']:.2f} GB"
total_latency_for_table = fmt(wall_time_sec, 2) + " s" if wall_time_sec is not None else "--"
avg_latency_for_table = fmt(avg_time_per_sample_sec, 4) + " s" if avg_time_per_sample_sec is not None else "--"
throughput_for_table = fmt(throughput_samples_per_sec, 2) if throughput_samples_per_sec is not None else "--"
status_for_table = "Success" if status == "success" else ("OOM" if status == "oom" else "Failed")

latex = (
    f"{method_name} & {sparse_symbol} & {gpu_for_table} & {samples_for_table} & "
    f"{peak_mem_for_table} & {total_latency_for_table} & {avg_latency_for_table} & "
    f"{throughput_for_table} & {status_for_table} \\\\\\n"
)
latex_row.write_text(latex, encoding="utf-8")

print("========== Profiling Summary ==========")
print(json.dumps(summary, indent=2, ensure_ascii=False))
print("=======================================")
print(f"Saved summary JSON: {summary_json}")
print(f"Saved summary CSV: {summary_csv}")
print(f"Saved LaTeX row: {latex_row}")
EOF

# ============================================================
# Print logs and return status
# ============================================================

echo "========== STDOUT LOG =========="
cat "${STDOUT_LOG}" || true

echo "========== STDERR LOG =========="
cat "${STDERR_LOG}" || true

echo "========== TIME LOG =========="
cat "${TIME_LOG}" || true

echo "========== OUTPUT FILES =========="
echo "PROFILE_DIR: ${PROFILE_DIR}"
echo "SUMMARY_JSON: ${SUMMARY_JSON}"
echo "SUMMARY_CSV: ${SUMMARY_CSV}"
echo "LATEX_ROW: ${LATEX_ROW}"
echo "GPU_LOG: ${GPU_LOG}"
echo "REPORT_JSON: ${REPORT_JSON}"

if [[ "${EXIT_CODE}" -ne 0 ]]; then
  echo "FAIL: evaluation exited with code ${EXIT_CODE}" >&2
  exit "${EXIT_CODE}"
fi

echo "Efficiency profiling completed successfully."
