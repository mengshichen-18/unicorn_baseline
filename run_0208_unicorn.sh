#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Unicorn baseline — 对齐学长参数版
# 用法:
#   GPU=1 NUM_RUNS=3 bash run_0208_unicorn.sh
# 特性:
#   - DeBERTa-base, 3 epochs, batch_size=32, 不加载预训练
#   - multi-task (EM + SM 一起训练)
#   - 在 validate 上搜索最佳阈值 (0.001 粒度)，apply 到 test
#   - 支持多次运行 (NUM_RUNS) 并汇总 mean ± std
#   - 记录每个阶段 (convert / finetune / test) 的耗时
# ============================================================

GPU="${GPU:-1}"
export CUDA_VISIBLE_DEVICES="${GPU}"

# 激活 conda 环境
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate unicorn

# 超参数 — 与学长完全一致
export MODEL=deberta_base
export EPOCHS=3
export BATCH_SIZE=32
export MAX_SEQ_LENGTH=128
export LOAD_PRETRAIN=0
export TASKS="entity_matching schema_matching"
export DO_CONVERT=auto
export NUM_RUNS="${NUM_RUNS:-1}"

echo "========================================="
echo " Unicorn Baseline"
echo " GPU=${GPU}  MODEL=${MODEL}  EPOCHS=${EPOCHS}"
echo " BATCH_SIZE=${BATCH_SIZE}  LOAD_PRETRAIN=${LOAD_PRETRAIN}"
echo " TASKS=${TASKS}"
echo " NUM_RUNS=${NUM_RUNS}"
echo " Started: $(date)"
echo "========================================="

bash run_all.sh

echo "========================================="
echo " All done: $(date)"
echo "========================================="
