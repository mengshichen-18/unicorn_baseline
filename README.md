# Unicorn Baseline

## 任务
多任务匹配二分类 baseline，默认覆盖：
- `entity_matching`
- `schema_matching`

目标是判断输入 pair 是否匹配（0/1）。

## Input
- 原始输入：`<dataset_root>/datalake_plus/*.csv` 与 `<dataset_root>/label_plus/<task>/{train,validate,test}.csv`
- `entity_matching` 常用字段：`ltable_name,l_id,rtable_name,r_id,label`
- `schema_matching` 常用字段：`table_name_1,renamed_column_name_1,table_name_2,renamed_column_name_2,label`
- 训练读取 JSON（`--train_dataset_path/--valid_dataset_path/--test_dataset_path`），每条样本格式：`[left_text, right_text, label]`

## Output
- 模型输出：2 类 logits（匹配/不匹配）
- 评估指标：`F1/Precision/Recall/Accuracy`
- checkpoint：`checkpoint/<modelname>_{encoder,moe,cls}.pt`
- 汇总：`results/summary_*.md`、`summary_*.json`、`aggregate_*.md`

## Loss Function
- 主损失：`CrossEntropyLoss`
- 若启用负载均衡：`CE + balance_loss * cvloss + entroloss * entropy_loss`

## Dataset Path
- 仓库内已转换数据示例：
  - `/home/zongze/mengshichen_projects/unicorn_baseline/data/wikidbs_1218_unicorn/...`
  - `/home/zongze/mengshichen_projects/unicorn_baseline/data/santos_benchmark_1218_unicorn/...`
  - `/home/zongze/mengshichen_projects/unicorn_baseline/data/magellan_1218_unicorn/...`
- 运行时常见原始根目录：
  - `/home/mengshi/table_quality/datasets_joint_discovery_integration/{wikidbs_1218,santos_benchmark_1218,magellan_1218}`
  - `/home/zongze/mengshichen_projects/datasets_joint_discovery_integration_split_work`
