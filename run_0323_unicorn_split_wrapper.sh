#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SPLIT_TAG="${SPLIT_TAG:-040303}"
DATA_ROOT="${DATA_ROOT:-/home/zongze/mengshichen_projects/datasets_joint_discovery_integration_split_work}"
DATASETS="${DATASETS:-wikidbs santos_benchmark magellan}"
SEEDS="${SEEDS:-0}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-1}"
RUNS_BASE="${RUNS_BASE:-/home/zongze/mengshichen_projects/runs/baseline_smoke_${SPLIT_TAG}}"
LOGS_BASE="${LOGS_BASE:-/home/zongze/mengshichen_projects/logs/baseline_smoke_${SPLIT_TAG}}"
PRECHECK_ONLY="${PRECHECK_ONLY:-0}"
DRY_RUN="${DRY_RUN:-0}"
STRICT_EVAL="${STRICT_EVAL:-1}"
PROFILE="${PROFILE:-0}"
PROFILE_INTERVAL_SEC="${PROFILE_INTERVAL_SEC:-1.0}"
PROFILE_OUT="${PROFILE_OUT:-}"
LOAD_PRETRAIN="${LOAD_PRETRAIN:-0}"
PRETRAIN_CKPT="${PRETRAIN_CKPT:-UnicornPlus}"

if [[ -n "${UNICORN_PYTHON_BIN:-}" ]]; then
  PYTHON_BIN="${UNICORN_PYTHON_BIN}"
elif [[ -x "/home/zongze/miniconda3/envs/unicorn/bin/python" ]]; then
  PYTHON_BIN="/home/zongze/miniconda3/envs/unicorn/bin/python"
else
  PYTHON_BIN="$(command -v python3)"
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "[ERROR] Unicorn python not executable: ${PYTHON_BIN}" >&2
  exit 2
fi

"${PYTHON_BIN}" - <<'PY'
import pandas        # noqa: F401
import numpy         # noqa: F401
import torch         # noqa: F401
import transformers  # noqa: F401
print("[PRECHECK] unicorn python imports ok")
PY

if [[ "${PRECHECK_ONLY}" == "1" ]]; then
  echo "[PRECHECK] unicorn wrapper ok"
  exit 0
fi

normalize_unicorn_datasets() {
  local out=()
  for ds in ${DATASETS}; do
    case "${ds}" in
      wikidbs|wikidbs_*) out+=("wikidbs") ;;
      santos|santos_benchmark|santos_benchmark_*) out+=("santos") ;;
      magellan|magellan_*) out+=("magellan") ;;
      *) out+=("${ds}") ;;
    esac
  done
  local joined
  joined="$(IFS=, ; echo "${out[*]}")"
  echo "${joined}"
}

UNICORN_DATASETS="$(normalize_unicorn_datasets)"

preflight_dataset() {
  local ds_root="$1"
  local required=(
    "${ds_root}"
    "${ds_root}/datalake_plus"
    "${ds_root}/label_plus/entity_matching/train.csv"
    "${ds_root}/label_plus/entity_matching/validate.csv"
    "${ds_root}/label_plus/entity_matching/test.csv"
    "${ds_root}/label_plus/schema_matching/train.csv"
    "${ds_root}/label_plus/schema_matching/validate.csv"
    "${ds_root}/label_plus/schema_matching/test.csv"
  )
  for p in "${required[@]}"; do
    if [[ ! -e "${p}" ]]; then
      echo "[ERROR] Missing required path: ${p}" >&2
      return 1
    fi
  done
}

for d in ${UNICORN_DATASETS//,/ }; do
  case "${d}" in
    wikidbs) preflight_dataset "${DATA_ROOT}/wikidbs_${SPLIT_TAG}" ;;
    santos) preflight_dataset "${DATA_ROOT}/santos_benchmark_${SPLIT_TAG}" ;;
    magellan) preflight_dataset "${DATA_ROOT}/magellan_${SPLIT_TAG}" ;;
    *) echo "[ERROR] Unsupported unicorn dataset alias in wrapper: ${d}" >&2; exit 2 ;;
  esac
done

mkdir -p "${RUNS_BASE}/unicorn" "${LOGS_BASE}/unicorn"

overall_rc=0
for seed in ${SEEDS}; do
  seed_tag="seed${seed}"
  run_root="${RUNS_BASE}/unicorn/${seed_tag}"
  log_root="${LOGS_BASE}/unicorn/${seed_tag}"
  mkdir -p "${run_root}" "${log_root}"

  ts="$(date +%Y%m%d_%H%M%S)"
  run_log="${log_root}/run_0323_unicorn_${SPLIT_TAG}_${seed_tag}_${ts}.log"

  cmd=(
    env
    "PYTHONHASHSEED=${seed}"
    "PYTHON=${PYTHON_BIN}"
    "DATASETS=${UNICORN_DATASETS}"
    "WIKIDBS_ROOT=${DATA_ROOT}/wikidbs_${SPLIT_TAG}"
    "SANTOS_ROOT=${DATA_ROOT}/santos_benchmark_${SPLIT_TAG}"
    "MAGELLAN_ROOT=${DATA_ROOT}/magellan_${SPLIT_TAG}"
    "OUT_BASE=${run_root}/converted"
    "RESULTS_DIR=${run_root}/results"
    "LOGS_DIR=${log_root}"
    "CKPT_NAME=ft_${SPLIT_TAG}_${seed_tag}_0323"
    "TRAIN_SEED=${seed}"
    "NUM_RUNS=1"
    "DO_CONVERT=auto"
    "STRICT_EVAL=${STRICT_EVAL}"
    "PROFILE=${PROFILE}"
    "PROFILE_INTERVAL_SEC=${PROFILE_INTERVAL_SEC}"
    "PROFILE_OUT=${PROFILE_OUT}"
    "LOAD_PRETRAIN=${LOAD_PRETRAIN}"
    "PRETRAIN_CKPT=${PRETRAIN_CKPT}"
    bash "${SCRIPT_DIR}/run_0311.sh"
  )

  echo "[UNICORN][${seed_tag}] log=${run_log}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[DRY_RUN] %q ' "${cmd[@]}"
    echo
    continue
  fi

  "${cmd[@]}" 2>&1 | tee "${run_log}"
  rc=${PIPESTATUS[0]}
  if [[ ${rc} -ne 0 ]]; then
    overall_rc=${rc}
    echo "[UNICORN][${seed_tag}] failed rc=${rc}" >&2
    if [[ "${CONTINUE_ON_ERROR}" != "1" ]]; then
      exit ${rc}
    fi
  else
    echo "[UNICORN][${seed_tag}] done"
  fi
done

exit ${overall_rc}
