#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
COMMON_ROOT="/home/zongze/mengshichen_projects/baseline_common"
PROFILE_HELPERS="${COMMON_ROOT}/profiling_helpers.sh"
PROFILE_AGGREGATE="${COMMON_ROOT}/profiling_aggregate.py"

# ============================================================
# run_0311.sh — Train Unicorn on wikidbs/santos/magellan
#
# 数据集选择（DATASETS 环境变量）:
#   all              — 运行全部 3 个数据集（默认）
#   wikidbs          — 仅 wikidbs_1218
#   santos           — 仅 santos_benchmark_1218
#   magellan         — 仅 magellan_1218
#   wikidbs,santos   — 多个用逗号分隔
#
# 示例:
#   bash run_0311.sh
#   DATASETS=all bash run_0311.sh
#   DATASETS=santos,magellan TRAIN_SEED=123 bash run_0311.sh
#   DATASETS=wikidbs NUM_RUNS=3 bash run_0311.sh
# ============================================================

PYTHON="${PYTHON:-/home/zongze/miniconda3/envs/unicorn/bin/python3}"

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

NUM_RUNS="${NUM_RUNS:-1}"
TRAIN_SEED="${TRAIN_SEED:-42}"

DO_CONVERT="${DO_CONVERT:-auto}"
STRICT_EVAL="${STRICT_EVAL:-1}"
PROFILE="${PROFILE:-0}"
PROFILE_INTERVAL_SEC="${PROFILE_INTERVAL_SEC:-1.0}"
PROFILE_OUT="${PROFILE_OUT:-}"

# 数据集选择：all | wikidbs,santos,magellan 或任意子集
DATASETS="${DATASETS:-all}"

WIKIDBS_ROOT="${WIKIDBS_ROOT:-/home/mengshi/table_quality/datasets_joint_discovery_integration/wikidbs_1218}"
SANTOS_ROOT="${SANTOS_ROOT:-/home/mengshi/table_quality/datasets_joint_discovery_integration/santos_benchmark_1218}"
MAGELLAN_ROOT="${MAGELLAN_ROOT:-/home/mengshi/table_quality/datasets_joint_discovery_integration/magellan_1218}"

if [[ -f "${PROFILE_HELPERS}" ]]; then
  # shellcheck disable=SC1090
  source "${PROFILE_HELPERS}"
fi

mkdir -p "${RESULTS_DIR}" "${LOGS_DIR}"
SUMMARY_MD="${RESULTS_DIR}/summary_${TS}.md"
SUMMARY_JSON="${RESULTS_DIR}/summary_${TS}.json"

cat > "${SUMMARY_MD}" <<'MD'
| Dataset | Run | Task | Threshold | Accuracy | Precision | Recall | F1 | AUC | F1@0.5 |
| ------- | ---:| ---- | ---------:| --------:| ---------:| ------:| ---:| ---:| ------:|
MD
"${PYTHON}" - <<PY
import json
from pathlib import Path
Path("${SUMMARY_JSON}").write_text(json.dumps([], indent=2), encoding="utf-8")
PY

# ============================================================
# append_results_from_log  <dataset> <log_file> <run_idx>
# ============================================================
append_results_from_log() {
  local dataset_name="$1"
  local log_file="$2"
  local run_idx="$3"
  local profiling_json="${4:-}"
  "${PYTHON}" - "${dataset_name}" "${log_file}" "${SUMMARY_MD}" "${SUMMARY_JSON}" "${TASKS}" "${run_idx}" "${profiling_json}" "${STRICT_EVAL}" <<'PY'
import ast, json, re, sys
from pathlib import Path

dataset   = sys.argv[1]
log_path  = Path(sys.argv[2])
summary_md   = Path(sys.argv[3])
summary_json = Path(sys.argv[4])
tasks     = [t for t in sys.argv[5].split() if t]
run_idx   = int(sys.argv[6])
profiling_path = Path(sys.argv[7]) if len(sys.argv) > 7 and sys.argv[7] else None
strict_enabled = len(sys.argv) > 8 and sys.argv[8] == "1"

text = log_path.read_text(encoding="utf-8", errors="ignore")

def find_last_list(prefix: str):
    matches = re.findall(rf"^{re.escape(prefix)}\s*(\[.*\])\s*$", text, flags=re.M)
    if not matches:
        raise SystemExit(f"Cannot find '{prefix} [..]' in log: {log_path}")
    return ast.literal_eval(matches[-1])

def find_last_dict(prefix: str):
    matches = re.findall(rf"^{re.escape(prefix)}\s*(\{{.*\}})\s*$", text, flags=re.M)
    if not matches:
        return None
    return ast.literal_eval(matches[-1])

try:
    f1s = find_last_list("F1 (best threshold):")
except SystemExit:
    f1s = find_last_list("F1:")
try:
    f1s_default = find_last_list("F1 (default 0.5):")
except SystemExit:
    f1s_default = [None] * len(f1s)
try:
    best_thresholds = find_last_list("Best Thresholds:")
except SystemExit:
    best_thresholds = [None] * len(f1s)
recalls = find_last_list("Recall:")
accs    = find_last_list("ACC.")
try:
    aucs = find_last_list("AUC.")
except SystemExit:
    aucs = [None] * len(f1s)

timing_finetune = find_last_dict("[TIMING_JSON]") or {}

strict_payload = None
strict_hits = re.findall(r"^\[STRICT_EVAL_JSON\]\s*(\{.*\})\s*$", text, flags=re.M)
for blob in reversed(strict_hits):
    try:
        strict_payload = json.loads(blob)
        break
    except Exception:
        continue

strict_rows = []
if isinstance(strict_payload, dict):
    tasks_payload = strict_payload.get("tasks")
    if isinstance(tasks_payload, list):
        for item in tasks_payload:
            if isinstance(item, dict):
                strict_rows.append(item)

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
for i, (task, f1, r, acc) in enumerate(zip(tasks, f1s, recalls, accs)):
    f1  = float(f1)
    r   = float(r)
    acc = float(acc)
    p   = safe_precision(f1, r)
    thr    = float(best_thresholds[i]) if best_thresholds[i] is not None else None
    f1_def = float(f1s_default[i])     if f1s_default[i] is not None else None
    strict_eval = strict_rows[i] if i < len(strict_rows) else None
    auc = None
    if strict_eval is not None:
        tm = strict_eval.get("test_metrics", {}) if isinstance(strict_eval, dict) else {}
        if isinstance(tm, dict) and tm.get("auc") is not None:
            try:
                auc = float(tm.get("auc"))
            except Exception:
                auc = None
    if auc is None and i < len(aucs) and aucs[i] is not None:
        try:
            auc = float(aucs[i])
        except Exception:
            auc = None
    if strict_eval is None:
        strict_eval = {
            "enabled": bool(strict_enabled),
            "threshold_source": "validate",
            "threshold": thr if thr is not None else 0.5,
            "valid_metrics": {},
            "test_metrics": {
                "f1": f1,
                "precision": None if p is None else float(p),
                "recall": r,
                "accuracy": acc,
                "auc": auc,
            },
            "coverage": {"valid_total": 0, "valid_used": 0, "test_total": 0, "test_used": 0},
            "skipped": {"valid": 0, "test": 0},
            "failed": {"valid": 0, "test": 0},
        }
    rows.append({
        "dataset": dataset, "run": run_idx, "task": task,
        "threshold": thr, "accuracy": acc, "precision": p,
        "recall": r, "f1": f1, "auc": auc, "f1_default": f1_def,
        "F1": f1, "Accuracy": acc, "Precision": p, "Recall": r, "AUC": auc,
        "timing": timing_finetune,
        "strict_eval": strict_eval,
    })

if profiling_path and profiling_path.exists():
    try:
        profiling = json.loads(profiling_path.read_text(encoding="utf-8"))
    except Exception:
        profiling = {}
    for row in rows:
        row["profiling"] = profiling

existing = json.loads(summary_json.read_text(encoding="utf-8"))
existing.extend(rows)
summary_json.write_text(json.dumps(existing, indent=2), encoding="utf-8")

with summary_md.open("a", encoding="utf-8") as f:
    for row in rows:
        p_str   = "-" if row["precision"]  is None else f"{row['precision']:.4f}"
        thr_str = "-" if row["threshold"]  is None else f"{row['threshold']:.3f}"
        auc_str = "-" if row["auc"] is None else f"{row['auc']:.4f}"
        f1d_str = "-" if row["f1_default"] is None else f"{row['f1_default']:.4f}"
        f.write(
            f"| {row['dataset']} | {row['run']} | {row['task']} | {thr_str}"
            f" | {row['accuracy']:.4f} | {p_str} | {row['recall']:.4f}"
            f" | {row['f1']:.4f} | {auc_str} | {f1d_str} |\n"
        )
PY
}

# ============================================================
# run_one  <dataset_key> <dataset_root> <run_idx>
# ============================================================
run_one() {
  local dataset_key="$1"
  local dataset_root="$2"
  local run_idx="$3"
  local out_dir="${OUT_BASE}/${dataset_key}_unicorn"
  local ckpt_name="${dataset_key}_${CKPT_NAME}_${TS}_run${run_idx}"
  local log_file="${LOGS_DIR}/${dataset_key}_${TS}_run${run_idx}.log"
  local profile_dir="${PROFILE_OUT:-${RESULTS_DIR}/profiling/${dataset_key}}"
  local profile_json=""

  echo "==============================" | tee -a "${log_file}"
  echo "[DATASET] ${dataset_key}  [RUN] ${run_idx}/${NUM_RUNS}" | tee -a "${log_file}"
  echo "[ROOT] ${dataset_root}" | tee -a "${log_file}"
  echo "[OUT]  ${out_dir}" | tee -a "${log_file}"
  echo "[CKPT] checkpoint/${ckpt_name}_*.pt" | tee -a "${log_file}"

  if [[ ! -d "${dataset_root}" ]]; then
    echo "[ERROR] Missing dataset root: ${dataset_root}" | tee -a "${log_file}"; exit 1
  fi
  if [[ ! -d "${dataset_root}/datalake_plus" ]]; then
    echo "[ERROR] Missing datalake_plus/: ${dataset_root}/datalake_plus" | tee -a "${log_file}"; exit 1
  fi
  if [[ ! -d "${dataset_root}/label_plus" ]]; then
    echo "[ERROR] Missing label_plus/: ${dataset_root}/label_plus" | tee -a "${log_file}"; exit 1
  fi
  for t in ${TASKS}; do
    for s in train validate test; do
      if [[ ! -f "${dataset_root}/label_plus/${t}/${s}.csv" ]]; then
        echo "[ERROR] Missing split file: ${dataset_root}/label_plus/${t}/${s}.csv" | tee -a "${log_file}"
        exit 1
      fi
    done
  done

  if [[ "${PROFILE}" == "1" && "$(type -t baseline_profile_start || true)" == "function" ]]; then
    mkdir -p "${profile_dir}"
    baseline_profile_start "${profile_dir}" "${dataset_key}_${TS}_run${run_idx}"
  fi

  # ---- [1/3] Convert ----
  echo "------------------------------" | tee -a "${log_file}"
  echo "[1/3] Convert to Unicorn JSON" | tee -a "${log_file}"
  local t_convert_start=${SECONDS}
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
        if [[ ! -f "${f}" ]]; then need_convert="1"; break; fi
      done
    fi
  fi

  if [[ "${need_convert}" == "1" ]]; then
    "${PYTHON}" "${SCRIPT_DIR}/convert_wikidbs_1218.py" \
      --dataset-root "${dataset_root}" \
      --out-dir "${out_dir}" \
      --tasks "${TASKS}" \
      --splits "${SPLITS}" 2>&1 | tee -a "${log_file}"
  else
    echo "[SKIP] conversion outputs already exist under: ${out_dir}" | tee -a "${log_file}"
  fi
  local t_convert=$(( SECONDS - t_convert_start ))
  echo "[SHELL_TIMING] convert: ${t_convert}s" | tee -a "${log_file}"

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

  # ---- [2/3] Finetune ----
  echo "------------------------------" | tee -a "${log_file}"
  echo "[2/3] Finetune" | tee -a "${log_file}"
  local t_finetune_start=${SECONDS}
  if [[ "${LOAD_PRETRAIN}" == "1" ]]; then
    "${PYTHON}" "${SCRIPT_DIR}/finetune.py" \
      --load --ckpt "${PRETRAIN_CKPT}" \
      --train_seed "${TRAIN_SEED}" \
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
    "${PYTHON}" "${SCRIPT_DIR}/finetune.py" \
      --train_seed "${TRAIN_SEED}" \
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
  local t_finetune=$(( SECONDS - t_finetune_start ))
  echo "[SHELL_TIMING] finetune: ${t_finetune}s" | tee -a "${log_file}"

  # ---- [3/3] Reload checkpoint + test ----
  echo "------------------------------" | tee -a "${log_file}"
  echo "[3/3] Reload checkpoint + test" | tee -a "${log_file}"
  local t_test_start=${SECONDS}
  "${PYTHON}" "${SCRIPT_DIR}/test.py" \
    --load --ckpt "${ckpt_name}" \
    --train_seed "${TRAIN_SEED}" \
    --model "${MODEL}" \
    --batch_size "${BATCH_SIZE}" \
    --max_seq_length "${MAX_SEQ_LENGTH}" \
    --dataset_path "${test_paths[*]}" \
    --valid_dataset_path "${valid_paths[*]}" \
    --test_metrics "${metrics[*]}" \
    $([[ "${STRICT_EVAL}" == "1" ]] && echo --strict-eval || echo --no-strict-eval) \
    2>&1 | tee -a "${log_file}"
  local t_test=$(( SECONDS - t_test_start ))
  echo "[SHELL_TIMING] test: ${t_test}s" | tee -a "${log_file}"

  local t_total=$(( t_convert + t_finetune + t_test ))
  echo "[SHELL_TIMING] total: ${t_total}s  (convert=${t_convert}s finetune=${t_finetune}s test=${t_test}s)" | tee -a "${log_file}"

  if [[ "${PROFILE}" == "1" && "$(type -t baseline_profile_stop || true)" == "function" ]]; then
    stage_json="$(printf '{"convert": %d, "finetune": %d, "test": %d, "total": %d}' "${t_convert}" "${t_finetune}" "${t_test}" "${t_total}")"
    profile_json="$(baseline_profile_stop "${stage_json}")"
  fi

  append_results_from_log "${dataset_key}" "${log_file}" "${run_idx}" "${profile_json}"

  if [[ -n "${profile_json}" && -f "${profile_json}" && -f "${PROFILE_AGGREGATE}" ]]; then
    "${PYTHON}" "${PROFILE_AGGREGATE}" \
      --baseline "unicorn" \
      --dataset "${dataset_key}" \
      --run-id "${TS}_run${run_idx}_seed${TRAIN_SEED}" \
      --profiling-json "${profile_json}" \
      --summary-json "${SUMMARY_JSON}" >/dev/null 2>&1 || true
  fi

  echo "[OK] appended results for ${dataset_key} run=${run_idx} -> ${SUMMARY_MD} and ${SUMMARY_JSON}" | tee -a "${log_file}"
}

# ============================================================
# Main: build DATASETS_TO_RUN from DATASETS env
# ============================================================
DATASETS_TO_RUN=()

add_dataset() {
  local key="$1"
  local root="$2"
  DATASETS_TO_RUN+=("${key}:${root}")
}

# 解析 DATASETS：all 或 wikidbs,santos,magellan
_sel="$(echo "${DATASETS}" | tr '[:upper:]' '[:lower:]' | tr -d ' ')"
if [[ "${_sel}" == "all" ]] || [[ -z "${_sel}" ]]; then
  add_dataset "wikidbs_1218" "${WIKIDBS_ROOT}"
  add_dataset "santos_benchmark_1218" "${SANTOS_ROOT}"
  add_dataset "magellan_1218" "${MAGELLAN_ROOT}"
else
  for p in $(echo "${_sel}" | tr ',' ' '); do
    p="$(echo "$p" | tr -d ' ')"
    [[ -z "$p" ]] && continue
    case "${p}" in
      wikidbs)   add_dataset "wikidbs_1218" "${WIKIDBS_ROOT}" ;;
      santos)    add_dataset "santos_benchmark_1218" "${SANTOS_ROOT}" ;;
      magellan)  add_dataset "magellan_1218" "${MAGELLAN_ROOT}" ;;
      *)         echo "[WARN] Unknown dataset: ${p}, skipping" ;;
    esac
  done
fi

if [[ ${#DATASETS_TO_RUN[@]} -eq 0 ]]; then
  echo "[ERROR] No datasets selected. DATASETS=${DATASETS}" && exit 1
fi

echo "========================================="
echo " DATASETS=${DATASETS}  -> ${#DATASETS_TO_RUN[@]} dataset(s)"
echo " NUM_RUNS=${NUM_RUNS}  TRAIN_SEED=${TRAIN_SEED}"
echo " TS=${TS}"
echo "========================================="

for entry in "${DATASETS_TO_RUN[@]}"; do
  dataset_key="${entry%%:*}"
  dataset_root="${entry#*:}"
  for (( run=1; run<=NUM_RUNS; run++ )); do
    echo ""
    echo "=============================================="
    echo " Dataset: ${dataset_key}  Run: ${run}/${NUM_RUNS}"
    echo " Started: $(date)"
    echo "=============================================="
    run_one "${dataset_key}" "${dataset_root}" "${run}"
  done
done

# ============================================================
# Aggregation
# ============================================================
echo ""
echo "=============================================="
echo " Aggregating results across ${NUM_RUNS} runs..."
echo "=============================================="

AGGREGATE_MD="${RESULTS_DIR}/aggregate_${TS}.md"

"${PYTHON}" - "${SUMMARY_JSON}" "${AGGREGATE_MD}" "${NUM_RUNS}" <<'PYAGG'
import json, sys, os
from pathlib import Path
from collections import defaultdict
import math

summary_json = Path(sys.argv[1])
aggregate_md = Path(sys.argv[2])
num_runs = int(sys.argv[3])

rows = json.loads(summary_json.read_text(encoding="utf-8"))

groups = defaultdict(list)
for r in rows:
    key = (r["dataset"], r["task"])
    groups[key].append(r)

def mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    m = sum(vals) / len(vals)
    if len(vals) > 1:
        s = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
    else:
        s = 0.0
    return m, s

def fmt(m, s):
    if m is None:
        return "-"
    if s is not None and s > 0:
        return f"{m:.4f} ± {s:.4f}"
    return f"{m:.4f}"

def fmt_time(m, s):
    if m is None:
        return "-"
    if s is not None and s > 0:
        return f"{m:.1f} ± {s:.1f}"
    return f"{m:.1f}"

lines = []
lines.append(f"# Unicorn Results — {num_runs} run(s)\n\n")

lines.append("## Metrics (mean ± std)\n\n")
lines.append("| Dataset | Task | Threshold | F1 | F1@0.5 | Precision | Recall | Accuracy | AUC |\n")
lines.append("| ------- | ---- | ---------:| ---:| ------:| ---------:| ------:| --------:| ---:|\n")

for (dataset, task), group in sorted(groups.items()):
    f1_m, f1_s = mean_std([r["f1"] for r in group])
    f1d_m, f1d_s = mean_std([r.get("f1_default") for r in group])
    p_m, p_s = mean_std([r.get("precision") for r in group])
    r_m, r_s = mean_std([r["recall"] for r in group])
    a_m, a_s = mean_std([r["accuracy"] for r in group])
    auc_m, auc_s = mean_std([r.get("auc") for r in group])
    thr_m, thr_s = mean_std([r.get("threshold") for r in group])

    thr_str = fmt(thr_m, thr_s)
    lines.append(
        f"| {dataset} | {task} | {thr_str}"
        f" | {fmt(f1_m, f1_s)} | {fmt(f1d_m, f1d_s)}"
        f" | {fmt(p_m, p_s)} | {fmt(r_m, r_s)} | {fmt(a_m, a_s)} | {fmt(auc_m, auc_s)} |\n"
    )

lines.append("\n## Timing (seconds, mean ± std)\n\n")
lines.append("| Dataset | Task | Data Loading | Training | Threshold+Test | Total |\n")
lines.append("| ------- | ---- | -----------:| --------:| --------------:| -----:|\n")

for (dataset, task), group in sorted(groups.items()):
    timings = [r.get("timing", {}) for r in group]
    dl_m, dl_s   = mean_std([t.get("data_loading") for t in timings])
    tr_m, tr_s   = mean_std([t.get("training") for t in timings])
    ts_m, ts_s   = mean_std([t.get("threshold_search_and_test") for t in timings])
    tot_m, tot_s = mean_std([t.get("total") for t in timings])
    lines.append(
        f"| {dataset} | {task}"
        f" | {fmt_time(dl_m, dl_s)} | {fmt_time(tr_m, tr_s)}"
        f" | {fmt_time(ts_m, ts_s)} | {fmt_time(tot_m, tot_s)} |\n"
    )

lines.append("\n## Per-run Detail\n\n")
lines.append("| Dataset | Run | Task | Threshold | F1 | F1@0.5 | Precision | Recall | Accuracy | AUC |\n")
lines.append("| ------- | ---:| ---- | ---------:| ---:| ------:| ---------:| ------:| --------:| ---:|\n")
for r in sorted(rows, key=lambda x: (x["dataset"], x.get("run", 0), x["task"])):
    p_str   = "-" if r.get("precision")  is None else f"{r['precision']:.4f}"
    thr_str = "-" if r.get("threshold")  is None else f"{r['threshold']:.3f}"
    auc_str = "-" if r.get("auc") is None else f"{r['auc']:.4f}"
    f1d_str = "-" if r.get("f1_default") is None else f"{r['f1_default']:.4f}"
    lines.append(
        f"| {r['dataset']} | {r.get('run', '-')} | {r['task']} | {thr_str}"
        f" | {r['f1']:.4f} | {f1d_str} | {p_str} | {r['recall']:.4f}"
        f" | {r['accuracy']:.4f} | {auc_str} |\n"
    )

aggregate_md.write_text("".join(lines), encoding="utf-8")
print(f"Aggregate report written to: {aggregate_md}")
print()
print("".join(lines))
PYAGG

echo "==============================" | tee -a "${LOGS_DIR}/run_${TS}.log"
echo "[DONE] NUM_RUNS=${NUM_RUNS}" | tee -a "${LOGS_DIR}/run_${TS}.log"
echo "  Per-run: ${SUMMARY_MD}" | tee -a "${LOGS_DIR}/run_${TS}.log"
echo "  JSON:    ${SUMMARY_JSON}" | tee -a "${LOGS_DIR}/run_${TS}.log"
echo "  Aggregate: ${AGGREGATE_MD}" | tee -a "${LOGS_DIR}/run_${TS}.log"
