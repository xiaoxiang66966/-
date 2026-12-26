# DataPrism 评测产物（evaluation/）

本目录所有实验数字均由 `scripts/run_evaluation.py` **真实运行生成**（不手填）；`notebooks/evaluation.ipynb`
已用 nbclient 实际执行并保存输出，Notebook 只读取本目录产物与真实 `dataprism` 函数。

## 产物

| 文件 | 内容 |
| --- | --- |
| `results.csv` | 参考 4 行（S0–S3）+ 75 个污染文件 × S0–S3 = **304 行**；每行一个 数据集+污染类型+比例+种子+方案 |
| `detection_metrics.csv` | 76 个文件（含 reference）× 5 个规则键 = **380 行**；含 TP/FP/FN/precision/recall 与基线计数 |
| `iqr_candidates.csv` | 76 个文件（含 reference）的 G3 IQR 候选信息；**不参与** precision/recall |
| `timings.csv` | 1,000 / 10,000 / 100,000 行合成表各 3 次计时（每次值 + 中位数/最小/最大）= **9 行** |
| `run_metadata.json` | 真实 UTC 时间、Python/依赖版本、平台/CPU/内存、命令、输入规模、步骤定义、复现摘要、产物 SHA-256 |
| `run_evaluation.log` | 最近一次 `scripts/run_evaluation.py` 的真实控制台输出（辅助证据） |

Notebook：`notebooks/evaluation.ipynb`。

## 复跑

在仓库根目录执行：

```powershell
.\.venv\Scripts\python.exe scripts\run_evaluation.py
.\.venv\Scripts\python.exe -m pytest tests\test_evaluation.py -q
```

`run_evaluation.py` 若发现 `data/injected` 缺失或过期（truth 源 SHA、`source_config` 或 75 个文件不完整），会调用
`scripts/inject_quality_issues.py` 重新生成（不改动注入器）；`--no-inject` 可禁止自动重生成；`--skip-timing` 只跑主实验；
`--output-dir` 可改产物目录。Notebook 可由 nbclient / `jupyter nbconvert` 在仓库根（或 `notebooks/` 启动，代码会
自动定位仓库根）执行。

## 实验设计

- **数据集**：`data/processed/student_mat.csv`（UCI Student Performance 数学，395 行 × 34 列，未污染参考）。
- **单一污染**：`random_missing`（随机缺失）、`duplicate_rows`（完全重复）、`type_error`（类型错误）、
  `range_error`（范围错误，G3→200）、`selective_missing`（选择性缺失）——每次只做一种，不做混合。
- **比例/种子**：名义 `[0.01, 0.05, 0.10]` × 种子 `[11, 22, 33, 44, 55]`，共 75 个污染文件：
  `data/injected/student_mat__{type}__p0.01|p0.05|p0.10__seed{seed}.csv` 与同名 `.truth.json`。
- **方案**：S0 基准、S1 缺失处理、S2 去重与过滤（IQR）、S3 中位数填补；每个方案都从同一 `typed_df` 独立开始。
- **参考行**：`experiment_id=student_mat__reference`、`contamination=reference`、`nominal_proportion=0.0`、
  `actual_proportion=0.0`、`seed` 为空，每方案一行；`reference` 行与自身比较，故 `absolute_deviation=0.0`、
  `direction_changed=False`（若参考本身不可计算则为空）。
- `experiment_id` 标识一个数据文件；一行由 `result_id = experiment_id__scenario_id`（或 `experiment_id + scenario_id`）唯一标识。
- `actual_proportion` 直接来自 truth 实测（受影响最终记录数 / 最终输出记录数；重复类型为 追加副本数/(原行数+副本数)）。

## 口径定义（与 `scripts/_evaluation.py`、Notebook、生成脚本注释一致）

### results.csv

- **`absolute_deviation`** = `abs(difference_processed − difference_reference)`，其中 `difference = mean_a − mean_b`。
  仅当同方案参考与污染文件两侧 `difference` 都是有限数时计算；否则为空字段（CSV null），**不删行**。
- **`direction_changed`**：两侧 `direction` 均非空时比较是否不同；否则为空。`direction` 由 `compare_groups` 按
  `config.zero_tolerance` 判定：`difference > tolerance → a_higher`，`difference < -tolerance → b_higher`，否则
  `approximately_equal`；任一有效组为 0 时 `status=insufficient_data`、`difference/direction` 为空。评测层不另设阈值。
- **`status` / `low_sample`**：`ok` 或 `insufficient_data`；低样本 = 任一有效组 `valid_n < min_group_n`（低样本仍可
  计算描述性统计）。不可计算/低样本行保留在 CSV，空值写空字符串。
- **`removed_count`** = 方案审计中**除 `retain_groups` 外**各步骤 `removed_row_ids` 的并集大小
  （当前步骤不重叠：`drop_duplicate_rows` + `drop_invalid_target` + `filter_iqr`）。`retain_groups` 排除的行单独记在
  `group_excluded_count`，不计入 `removed_count`。
- **`imputed_count`** = 方案审计中全部 `CellChange` 的数量（当前仅 S3 `impute_median` 产生；S0–S2 为 0）。
- **`iqr_removed_count`** = `filter_iqr` 步骤删除行数（步骤 skipped 时为 0）。
- **`iqr_candidate_count`** = `inspect_dataset` 对 G3 的 `iqr_candidate` 候选 row_id 数（体检信息项，**不是**人工错误
  真值，不参与任何 precision/recall/TP/FP/FN）。
- 附加列：`group_excluded_count`、`duplicate_removed_count`、`invalid_target_removed_count`、`iqr_filter_status`、
  `imputed_median`、`audit_operations`、分层摘要（`stratum_*`，对 S0–S3 都实际调用 `analyze_strata`）与
  `summarize_sensitivity` 摘要（`sensitivity_*`，同一文件四行重复记录）。它们来自真实函数，不是手填。
- **`source_sha256`** = 该行 `file` 指向的 CSV 字节 SHA-256（reference 行为参考文件）；`reference_file_sha256` =
  未污染参考文件 SHA-256（应等于 truth 的 `source_sha256`）。

### detection_metrics.csv

- 规则键（固定）：`missing:G3`、`conversion_failure:G3`、`range_violation:G3`、`duplicate_row`、
  `duplicate_key:record_id`。`conversion_failure` 预测来自 `apply_schema`，其余来自 `inspect_dataset`；按
  `rule_id` 与 `column` 收集 `row_ids` 并集；`skipped` 的体检项不计；**IQR 候选不进入任何预测集合**。
- 真值：`injected_rule_row_ids`（**注入增量**）用于 TP/FN；`baseline_rule_row_ids` 用于排除基线；
  `expected_rule_row_ids = baseline ∪ injected` 用于 truth 自洽校验。
- 集合口径：`baseline_only = (predicted ∩ baseline) − injected`；`scored = predicted − baseline_only`；
  `TP = |scored ∩ injected|`，`FP = |scored − injected|`，`FN = |injected − scored|`。
  因此 `predicted_count = TP + FP = raw_predicted_count − baseline_excluded_count`，`truth_count = TP + FN`。
- **基线不计 FP**：`baseline-only` 预测不算 FP，也不进 precision 的预测分母；若 row_id 同时在 baseline 与注入真值中，
  以注入真值为准。`baseline_count` 为 truth baseline 行集合大小，`baseline_excluded_count` 为被剔除的 baseline-only 预测数。
- **空分母约定**：`precision = TP/(TP+FP)`；`TP+FP=0` → `null`（空字段）。`recall = TP/(TP+FN)`；`TP+FN=0` → `null`。
  不使用 100% 填充；`precision=0` 只会在确有 scored 预测且无 TP 时出现。TP/FP/FN 均为整数。
- **reference 行**：没有注入真值，参考文件的原始体检预测全部作为 baseline 排除；truth_count=0、predicted_count=0、
  precision/recall 均为 null；`baseline_count`/`raw_predicted_count` 记录参考文件基线。基线与参考真实预测的逐规则
  一致性记录在 `run_metadata.json → detection.baseline_consistency`（Student 基线为 0）。

### iqr_candidates.csv

`iqr_candidate_count` 为体检 G3 候选数；`baseline_iqr_candidate_count` 为参考文件候选数；`candidate_delta_vs_reference`
仅描述性差值；`iqr_q1/q3/lower/upper/multiplier`、`iqr_skipped`、`iqr_candidate_row_ids`（1-based、`;` 分隔）来自体检。
**IQR 候选可能包含真实极端值，也可能因分位数漂移误伤合法值（如 range_error 中合法 G3=0）；不参与检测真值。**

### timings.csv

- 合成表：固定种子 42（`numpy.random.default_rng(42)`），4 列 `record_id, group, site, score`，数值无缺失；
  `score = round(rng.normal(70, 10, n), 3)`，group A/B 与 site1/site2/site3 平衡排布后 shuffle。100,000 行 CSV 约 1.98 MiB，
  4 列（满足 <20 MiB、≤100 列、≤100,000 行上传上限）。
- 计时范围（`time.perf_counter` 仅包住）：
  `load_csv → apply_schema → validate_config → inspect_dataset → 4×run_scenario(S0–S3) → summarize_sensitivity →
  analyze_strata(S0 processed_df)`。
- **不计入计时**：合成 DataFrame 生成、`DataFrame.to_csv(...).encode('utf-8')` 的 CSV bytes 准备、dataprism 模块导入
  （计时前预导入）、结果正确性验证、`gc.collect()`（每次重复前在计时外）。`csv_prep_timed=False`。
- 每规模 3 次重复（warmup=False）；`elapsed_seconds` 为单次值，`median_seconds`/`min_seconds`/`max_seconds` 为该规模
  3 次的统计并重复写在每行；`verified` 为计时后的校验（行数、4 方案 ok、sensitivity 可计算、S0 分层 3 层、无低样本）。
- 绝对秒数依赖机器与负载，不设跨机器硬阈值。

### run_metadata.json

`generated_at_utc` / `started_at_utc` / `finished_at_utc` 为真实 UTC；含 Python/依赖版本、平台/CPU/内存（psutil）、
命令、`config`、`inputs`（75 个文件 SHA-256、truth 元数据、pipeline 摘要）、`counts`/`summary`、`definitions`、
`detection`（基线一致性）、`timing`（步骤、排除项、每次与中位数）、`reproducibility`（参考与首个污染文件各独立
重复 2 次 + 主运行摘要比较）、`artifacts`（CSV 的 SHA-256/行数/字节数）、`limitations`。无 Git 信息时省略 `git`。

## 复现校验

`run_evaluation.py` 对参考文件与首个污染文件分别独立重复运行 2 次（同一 CSV bytes + 同一 schema/AnalysisConfig/CsvOptions），
对 issues、全部 comparison、审计步骤、sensitivity、strata 与每个 processed_df 的规范化 SHA-256 后计算摘要；两次新运行
摘要与主运行摘要必须完全一致（`reproducibility.all_identical`）。Notebook 第 8 节又实际运行两次，显示完整 SHA-256 并断言一致。

## 限制摘要

人工污染不等于自然发现；单一数据集（Student 数学）；无混合污染；Adult/Penguins 污染实验未做；IQR 候选不是真值；
只做描述性统计，不做显著性/因果/综合可信度；范围错误只检查不自动修复，S2 的 IQR 过滤可能顺带删除合法值；
计时为单机 4 列合成表，不代表真实大文件性能；未验证在线下载与其他机器耗时分布。完整列表见
`run_metadata.json → limitations`。
