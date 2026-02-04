#!/usr/bin/env bash
set -euo pipefail

# Train Unicorn sequentially on 3 datasets, then collect final test-set metrics
# into results/.
#
# Datasets:
#   - wikidbs_1218
#   - santos_benchmark_1218
#   - magellan_1218
#
# Assumes each dataset root contains:
#   - datalake_plus/
#   - label_plus/<task>/(train|validate|test).csv
#
# Customize via env vars:
#   MODEL=deberta_base EPOCHS=3 BATCH_SIZE=32 MAX_SEQ_LENGTH=128 OUT_BASE=data RESULTS_DIR=results LOGS_DIR=logs ./run_all.sh
# Tasks (default: 2 tasks):
#   TASKS="entity_matching schema_matching" ./run_all.sh
# Conversion control:
#   DO_CONVERT=1|0|auto (default: auto)
# Optional pretrained init:
#   LOAD_PRETRAIN=1 PRETRAIN_CKPT=UnicornPlus ./run_all.sh
# Optional run tag (affects checkpoint names):
#   CKPT_NAME=ft ./run_all.sh
# Dataset roots (must contain datalake_plus/ and label_plus/):
#   WIKIDBS_ROOT=... SANTOS_ROOT=... MAGELLAN_ROOT=...

MODEL="${MODEL:-deberta_base}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-128}"
OUT_BASE="${OUT_BASE:-data}"

RESULTS_DIR="${RESULTS_DIR:-results}"
LOGS_DIR="${LOGS_DIR:-logs}"
TS="$(date +%Y%m%d_%H%M%S)"

CKPT_NAME="${CKPT_NAME:-ft}"

LOAD_PRETRAIN="${LOAD_PRETRAIN:-0}"
PRETRAIN_CKPT="${PRETRAIN_CKPT:-UnicornPlus}"

TASKS="${TASKS:-entity_matching schema_matching}"
SPLITS="${SPLITS:-train valid test}"

# Conversion control:
#   DO_CONVERT=1    always reconvert
#   DO_CONVERT=0    never convert (expects OUT_BASE/<dataset>_unicorn already exists)
#   DO_CONVERT=auto convert only if outputs missing (default)
DO_CONVERT="${DO_CONVERT:-auto}"

WIKIDBS_ROOT="${WIKIDBS_ROOT:-/home/mengshi/table_quality/datasets_joint_discovery_integration/wikidbs_1218}"
SANTOS_ROOT="${SANTOS_ROOT:-/home/mengshi/table_quality/datasets_joint_discovery_integration/santos_benchmark_1218}"
MAGELLAN_ROOT="${MAGELLAN_ROOT:-/home/mengshi/table_quality/datasets_joint_discovery_integration/magellan_1218}"

mkdir -p "${RESULTS_DIR}" "${LOGS_DIR}"
SUMMARY_MD="${RESULTS_DIR}/summary_${TS}.md"
SUMMARY_JSON="${RESULTS_DIR}/summary_${TS}.json"

cat > "${SUMMARY_MD}" <<'MD'
| Dataset | Task | AUC | Accuracy | Precision | Recall | F1 |
| ------- | ---- | ---:| --------:| ---------:| ------:| ---:|
MD
python - <<PY
import json
from pathlib import Path
Path("${SUMMARY_JSON}").write_text(json.dumps([], indent=2), encoding="utf-8")
PY

append_results_from_log() {
  local dataset_name="$1"
  local log_file="$2"
  python - "${dataset_name}" "${log_file}" "${SUMMARY_MD}" "${SUMMARY_JSON}" "${TASKS}" <<'PY'
import ast
import json
import re
import sys
from pathlib import Path

dataset = sys.argv[1]
log_path = Path(sys.argv[2])
summary_md = Path(sys.argv[3])
summary_json = Path(sys.argv[4])
tasks = [t for t in sys.argv[5].split() if t]

text = log_path.read_text(encoding="utf-8", errors="ignore")

def find_last_list(prefix: str):
    matches = re.findall(rf"^{re.escape(prefix)}\s*(\[.*\])\s*$", text, flags=re.M)
    if not matches:
        raise SystemExit(f"Cannot find '{prefix} [..]' in log: {log_path}")
    return ast.literal_eval(matches[-1])

f1s = find_last_list("F1:")
recalls = find_last_list("Recall:")
accs = find_last_list("ACC.")

if not (len(f1s) == len(recalls) == len(accs) == len(tasks)):
    raise SystemExit(
        f"Unexpected metric lengths in {log_path}: "
        f"len(F1)={len(f1s)} len(Recall)={len(recalls)} len(ACC)={len(accs)} len(tasks)={len(tasks)}"
    )

def safe_precision(f1, r):
    denom = 2.0 * r - f1
    if abs(denom) < 1e-12:
        return None
    return (f1 * r) / denom

rows = []
for task, f1, r, acc in zip(tasks, f1s, recalls, accs):
    f1 = float(f1)
    r = float(r)
    acc = float(acc)
    p = safe_precision(f1, r)
    rows.append(
        {
            "dataset": dataset,
            "task": task,
            "auc": None,
            "accuracy": acc,
            "precision": p,
            "recall": r,
            "f1": f1,
        }
    )

existing = json.loads(summary_json.read_text(encoding="utf-8"))
existing.extend(rows)
summary_json.write_text(json.dumps(existing, indent=2), encoding="utf-8")

with summary_md.open("a", encoding="utf-8") as f:
    for row in rows:
        p = row["precision"]
        p_str = "-" if p is None else f"{p:.4f}"
        f.write(
            f"| {row['dataset']} | {row['task']} | - | {row['accuracy']:.4f} | {p_str} | {row['recall']:.4f} | {row['f1']:.4f} |\\n"
        )
PY
}

run_one() {
  local dataset_key="$1"
  local dataset_root="$2"
  local out_dir="${OUT_BASE}/${dataset_key}_unicorn"
  local ckpt_name="${dataset_key}_${CKPT_NAME}_${TS}"
  local log_file="${LOGS_DIR}/${dataset_key}_${TS}.log"

  echo "==============================" | tee -a "${log_file}"
  echo "[DATASET] ${dataset_key}" | tee -a "${log_file}"
  echo "[ROOT] ${dataset_root}" | tee -a "${log_file}"
  echo "[OUT]  ${out_dir}" | tee -a "${log_file}"
  echo "[CKPT] checkpoint/${ckpt_name}_*.pt" | tee -a "${log_file}"

  # Basic sanity checks (fail fast with a clear error).
  if [[ ! -d "${dataset_root}" ]]; then
    echo "[ERROR] Missing dataset root: ${dataset_root}" | tee -a "${log_file}"
    exit 1
  fi
  if [[ ! -d "${dataset_root}/datalake_plus" ]]; then
    echo "[ERROR] Missing datalake_plus/: ${dataset_root}/datalake_plus" | tee -a "${log_file}"
    exit 1
  fi
  if [[ ! -d "${dataset_root}/label_plus" ]]; then
    echo "[ERROR] Missing label_plus/: ${dataset_root}/label_plus" | tee -a "${log_file}"
    exit 1
  fi
  for t in ${TASKS}; do
    for s in train validate test; do
      if [[ ! -f "${dataset_root}/label_plus/${t}/${s}.csv" ]]; then
        echo "[ERROR] Missing split file: ${dataset_root}/label_plus/${t}/${s}.csv" | tee -a "${log_file}"
        echo "        You may need to run the dataset pipeline scripts under datasets_joint_discovery_integration/ first." | tee -a "${log_file}"
        exit 1
      fi
    done
  done

  echo "------------------------------" | tee -a "${log_file}"
  echo "[1/3] Convert to Unicorn JSON" | tee -a "${log_file}"
  local manifest="${out_dir}/manifest.json"
  local expected_json=()
  for task in ${TASKS}; do
    for split in train valid test; do
      expected_json+=("${out_dir}/${task}/${split}.json")
    done
  done
  local need_convert="0"
  if [[ "${DO_CONVERT}" == "1" ]]; then
    need_convert="1"
  elif [[ "${DO_CONVERT}" == "0" ]]; then
    need_convert="0"
  else
    if [[ ! -f "${manifest}" ]]; then
      need_convert="1"
    else
      for f in "${expected_json[@]}"; do
        if [[ ! -f "${f}" ]]; then
          need_convert="1"
          break
        fi
      done
    fi
  fi

  if [[ "${need_convert}" == "1" ]]; then
    python convert_wikidbs_1218.py \
      --dataset-root "${dataset_root}" \
      --out-dir "${out_dir}" \
      --tasks "${TASKS}" \
      --splits "${SPLITS}" 2>&1 | tee -a "${log_file}"
  else
    echo "[SKIP] conversion outputs already exist under: ${out_dir}" | tee -a "${log_file}"
  fi

  local train_paths=()
  local valid_paths=()
  local test_paths=()
  local metrics=()
  for task in ${TASKS}; do
    train_paths+=("${out_dir}/${task}/train.json")
    valid_paths+=("${out_dir}/${task}/valid.json")
    test_paths+=("${out_dir}/${task}/test.json")
    metrics+=("f1")
  done

  echo "------------------------------" | tee -a "${log_file}"
  echo "[2/3] Finetune" | tee -a "${log_file}"
  if [[ "${LOAD_PRETRAIN}" == "1" ]]; then
    python finetune.py \
      --load --ckpt "${PRETRAIN_CKPT}" \
      --model "${MODEL}" \
      --modelname "${ckpt_name}" \
      --pre_epochs "${EPOCHS}" \
      --batch_size "${BATCH_SIZE}" \
      --max_seq_length "${MAX_SEQ_LENGTH}" \
      --train_dataset_path "${train_paths[*]}" \
      --valid_dataset_path "${valid_paths[*]}" \
      --test_dataset_path "${test_paths[*]}" \
      --train_metrics "${metrics[*]}" \
      --test_metrics "${metrics[*]}" 2>&1 | tee -a "${log_file}"
  else
    python finetune.py \
      --model "${MODEL}" \
      --modelname "${ckpt_name}" \
      --pre_epochs "${EPOCHS}" \
      --batch_size "${BATCH_SIZE}" \
      --max_seq_length "${MAX_SEQ_LENGTH}" \
      --train_dataset_path "${train_paths[*]}" \
      --valid_dataset_path "${valid_paths[*]}" \
      --test_dataset_path "${test_paths[*]}" \
      --train_metrics "${metrics[*]}" \
      --test_metrics "${metrics[*]}" 2>&1 | tee -a "${log_file}"
  fi

  echo "------------------------------" | tee -a "${log_file}"
  echo "[3/3] Reload checkpoint + test" | tee -a "${log_file}"
  python test.py \
    --load --ckpt "${ckpt_name}" \
    --model "${MODEL}" \
    --batch_size "${BATCH_SIZE}" \
    --max_seq_length "${MAX_SEQ_LENGTH}" \
    --dataset_path "${test_paths[*]}" \
    --test_metrics "${metrics[*]}" 2>&1 | tee -a "${log_file}"

  append_results_from_log "${dataset_key}" "${log_file}"
  echo "[OK] appended results for ${dataset_key} -> ${SUMMARY_MD} and ${SUMMARY_JSON}" | tee -a "${log_file}"
}

# run_one "wikidbs_1218" "${WIKIDBS_ROOT}"
# run_one "santos_benchmark_1218" "${SANTOS_ROOT}"
run_one "magellan_1218" "${MAGELLAN_ROOT}"

echo "==============================" | tee -a "${LOGS_DIR}/run_${TS}.log"
echo "[DONE] summary written:" | tee -a "${LOGS_DIR}/run_${TS}.log"
echo "  ${SUMMARY_MD}" | tee -a "${LOGS_DIR}/run_${TS}.log"
echo "  ${SUMMARY_JSON}" | tee -a "${LOGS_DIR}/run_${TS}.log"
