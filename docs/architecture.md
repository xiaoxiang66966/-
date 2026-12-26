# DataPrism 架构说明

> 适用版本：v0.1.0。本文说明模块边界、数据流、核心对象与关键设计决定。
> 接口契约见 [接口约定](接口约定.md)，实现层面采用的取舍见
> [assumptions](assumptions.md)，算法与分母契约见 [methods](methods.md)，
> 验证范围见 [testing](testing.md)。

## 1. 设计目标与硬约束

DataPrism 是一个在本地运行的交互式数据分析工具：读取 CSV、确认字段类型、检查数据
质量问题、运行四个预设处理方案、比较两组数值指标、在总体与分层范围内判断方向是否
一致，并导出可审计的报告。它回答的核心问题是：

> 同一份数据，采用不同的合理处理方式，结论是否仍然成立？

架构围绕以下约束设计：

1. **可追溯**：每份输入以 SHA-256 标识；原始字符串表与类型化表分离；每条质量问题、
   每一步处理、每个统计量都能对应到稳定 `row_id` 与输入配置。
2. **方案独立**：S0～S3 都从同一份 `typed_df` 出发，任一步骤都不能把上一个方案的
   处理后数据带入下一个方案。
3. **描述性而非推断性**：只输出描述性统计和方向比较；不提供显著性检验、因果解释
   或综合可信度评分，也不画置信区间。
4. **核心与界面分离**：`src/dataprism/` 下的核心模块不导入 Streamlit；`app.py`
   只负责收集输入、维护会话状态、调用公开接口并展示结果。
5. **可复现、默认离线**：演示数据固定随机种子；应用运行、测试与评测不依赖网络；
   HTML 报告内嵌所需脚本，断网可打开。
6. **输入不被修改**：公开分析函数不原地修改输入 DataFrame；方案返回新的
   `processed_df`。

第一版范围：逗号分隔 CSV（UTF-8 BOM / UTF-8 / GB18030）、最多 20 MiB、100,000 行、
100 列；一个分类字段的两个组、一个数值指标；最多一个分类分层字段；四个预设方案；
四类图；HTML / JSON / 统计 CSV 导出。非目标（登录、云端数据库、外部模型 API、
Excel、机器学习、因果推断等）见 [指南的范围与已知限制](guide.md#scope)。

## 2. 分层与模块依赖

```mermaid
flowchart TB
    UI["app.py<br/>Streamlit 五页签与会话状态"]
    IO["io.load_csv"]
    SCH["schema<br/>infer_schema / apply_schema / validate_config"]
    QUA["quality.inspect_dataset"]
    SCN["scenarios.run_scenario"]
    STA["statistics.compare_groups"]
    SEN["sensitivity.summarize_sensitivity"]
    STR["stratification.analyze_strata"]
    CHA["charts.build_charts"]
    REP["reporting.render_html"]
    SER["serialization<br/>export_json / export_statistics_csv"]
    MOD["models<br/>dataclasses / 异常 / PRESET_SCENARIOS"]

    UI --> IO
    UI --> SCH
    UI --> QUA
    UI --> SCN
    UI --> SEN
    UI --> STR
    UI --> CHA
    UI --> REP
    UI --> SER
    SCN --> STA
    STR --> STA
    IO --> MOD
    SCH --> MOD
    QUA --> MOD
    SCN --> MOD
    STA --> MOD
    SEN --> MOD
    STR --> MOD
    CHA --> MOD
    REP --> MOD
    REP --> SER
    SER --> MOD
```

依赖规则：

- `models.py` 只依赖 pandas（用于 DataFrame 类型注解），不依赖业务模块；所有模块
  从 `dataprism.models` 导入共享对象，禁止各自重复定义同名结果对象。
- `scenarios` 依赖 `statistics.compare_groups`；`stratification` 依赖
  `statistics`；其余核心模块之间不形成环。
- `charts`、`reporting` 只从结果对象（`AnalysisBundle`、`QualityIssue` 等）作图与
  渲染，不读取 Streamlit 会话状态；`app.py` 是唯一导入 Streamlit 的模块。
- `reporting` 复用 `serialization` 中的 `METHODS`、`LIMITATIONS` 与
  `to_jsonable` 做安全 JSON 转换；`serialization` 不反向依赖 `reporting`。
  导出 JSON 与 HTML 各自从 `AnalysisBundle` 生成，且都不序列化 `processed_df`。
- 只有 `app.py` 组装 `AnalysisBundle`；核心模块不写文件、不发起网络请求。

## 3. 目录与职责

```text
.
├── app.py                          # Streamlit 单应用：五页签、侧栏配置、状态失效、导出
├── pyproject.toml                  # 包元数据、依赖、pytest/coverage 配置（src 布局）
├── requirements-lock.txt           # 由实际验证环境生成的依赖锁定（见文件头注释）
├── README.md / CONTRIBUTING.md / LICENSE
├── .github/workflows/ci.yml        # GitHub Actions：Python 3.11、演示数据校验、测试与覆盖率
├── src/dataprism/
│   ├── models.py                   # 共享数据对象、异常、四方案常量
│   ├── io.py                       # 编码/大小/表头校验 → LoadedDataset
│   ├── schema.py                   # 类型推断、类型化、配置校验
│   ├── quality.py                  # 缺失/重复/主键/转换/IQR/类别/范围检查
│   ├── scenarios.py                # S0～S3 处理、审计、统计调用
│   ├── statistics.py               # 两组描述性统计、方向判定
│   ├── sensitivity.py              # 跨方案方向反转、相对基准反转、差值范围
│   ├── stratification.py           # 匹配范围总体、各层比较、完整方向反转
│   ├── charts.py                   # Plotly 图：缺失率、箱线图、均值差、分层
│   ├── reporting.py                # Jinja2 自包含 HTML 报告
│   ├── serialization.py            # 严格 JSON、防注入统计 CSV
│   └── templates/report.html.j2    # 报告模板（Jinja2 自动转义）
├── scripts/
│   ├── generate_demo_data.py       # 固定种子 42 合成演示数据
│   ├── prepare_penguins.py         # 本地 Penguins 原始文件 → processed CSV/来源记录
│   ├── prepare_students.py         # 本地 Student Performance → processed CSV/来源记录
│   ├── inject_quality_issues.py    # 真实数据单类型污染副本 + .truth.json
│   └── run_evaluation.py           # 检测指标、方案敏感性/偏移、耗时与元数据
├── data/
│   ├── README.md / sources.json    # 来源、许可、引用、SHA-256、转换方法
│   ├── raw/                        # 第三方原始文件（字节原样保留用于校验）
│   ├── processed/                  # 标准 UTF-8 逗号 CSV（追加 record_id，不提前清洗）
│   ├── demo/                       # 合成演示数据与 injected_truth.json
│   └── injected/                   # 污染 CSV 与同名 .truth.json
├── configs/datasets/               # 3 个配置：2 个真实数据集 + 1 个合成注入演示（demo_injected.json）
├── notebooks/evaluation.ipynb      # 真实运行结果生成的评测表与图
├── evaluation/                     # 评测实际输出（results/detection_metrics/timings 等）
├── tests/                          # 单元、集成、数据准备、污染与评测测试
├── docs/
│   ├── 接口约定.md / assumptions.md
│   ├── guide.md / acceptance.md
│   └── architecture.md / methods.md / testing.md
```

> 生成脚本、评测输出与 Notebook 的具体文件清单以仓库实际内容为准；生成与复现命令见
> [指南的评测与复现](guide.md#evaluation)。根 `README.md` 保留原项目简介。

## 4. 主数据流

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户 / app.py
    participant IO as io
    participant S as schema
    participant Q as quality
    participant SC as scenarios
    participant ST as statistics
    participant SE as sensitivity
    participant SR as stratification
    participant R as charts / reporting / serialization

    U->>IO: load_csv(content, filename, CsvOptions)
    IO-->>U: LoadedDataset(raw_df, sha256, encoding)
    U->>S: infer_schema(raw_df) → 用户确认/编辑
    U->>S: apply_schema(raw_df, schema)
    S-->>U: typed_df + conversion_issues
    U->>S: validate_config(typed_df, schema, config)
    U->>Q: inspect_dataset(raw_df, typed_df, schema)
    Q-->>U: issues（与 conversion_issues 合并）
    loop 每个已选方案（互不共享处理结果）
        U->>SC: run_scenario(raw_df, typed_df, config, scenario)
        SC->>ST: compare_groups(processed_df, config)
        ST-->>SC: GroupComparison
        SC-->>U: ScenarioResult(processed_df, audit, comparison)
    end
    U->>SE: summarize_sensitivity(results, zero_tolerance)
    SE-->>U: SensitivitySummary
    U->>SR: analyze_strata(选定方案的 processed_df, config, scenario_id)
    SR->>ST: compare_groups（overall / matched_overall / 各层）
    SR-->>U: StratifiedResult
    U->>R: build_charts(bundle) / render_html(bundle, charts) / export_json(...) / export_statistics_csv(bundle)
    R-->>U: 图表对象、HTML 文本、JSON 文本、CSV 字节
```

数据流要点：

1. **导入**：`load_csv` 按 UTF-8 BOM → UTF-8 → GB18030 自动尝试（或使用显式编码），
   检查大小、行数、列数与原始表头；保留原始字符串表 `raw_df`，索引为从 1 开始、
   唯一且稳定的 `row_id`。`sha256` 基于上传的原始字节。
2. **字段确认**：`infer_schema` 只给建议，用户可以修改类型与数值范围并“应用字段
   配置”。`apply_schema` 从 `raw_df` 生成独立的 `typed_df` 与转换失败问题；
   `validate_config` 校验角色与参数，不合法时抛 `ConfigurationError`。
3. **体检**：`inspect_dataset` 针对**完整上传数据**检查；最终问题列表为
   `conversion_issues + inspect_dataset(...)`，转换失败与原始缺失分开计数。
4. **方案**：每个方案从同一 `typed_df` 独立执行，先保留 A/B 两组。`run_scenario`
   返回处理后表（内存中用于分层）、逐步审计和统计比较；四方案不读取前一个方案的
   输出。
5. **敏感性**：`summarize_sensitivity` 只汇总实际运行且可计算的方案，同时单列不可
   计算与低样本方案。
6. **分层**：`analyze_strata` 只接收用户选定方案的 `processed_df`，同时给出未匹配
   总体、匹配总体与各层结果；完整反转只看匹配范围内的比较。
7. **导出**：`app.py` 用当前数据、配置、问题、方案、敏感性和分层组装
   `AnalysisBundle`；图表与三种导出均从该对象生成。

作用范围（scope）必须分清：

| 分析 | 使用的数据 | 是否排除 A/B 之外 / 无效目标 / 分层缺失 |
| --- | --- | --- |
| 数据体检 | 完整 `raw_df` / `typed_df` | 不排除；分母见 [methods](methods.md#quality-rules) |
| 方案 S0～S3 | 同一 `typed_df`，先保留 A/B 组 | 各方案规则不同，见 [methods](methods.md#scenarios) |
| 分层 `overall` | 所选方案的 `processed_df` 全部 A/B 记录 | 不排除分层缺失；目标有效性按统计规则 |
| 分层 `matched_overall` 与各层 | 上述数据中分层字段非缺失者 | 分层缺失被排除并记录 `row_id` |
| 完整方向反转判定 | `matched_overall` 与各层 | **只**使用匹配范围，不混用 `overall` |

## 5. 核心对象与所有权

所有对象定义在 `src/dataprism/models.py`；字段在各模块间按对象传递，不用任意字典
替代。完整字段见该文件与 [接口约定](接口约定.md)。

| 对象 | 作用 | 关键不变式 |
| --- | --- | --- |
| `CsvOptions` | CSV 读取选项 | `encoding`、`missing_tokens`、体积/行/列上限；缺失标记顺序不影响状态键 |
| `LoadedDataset` | 导入结果 | `raw_df` 索引名 `row_id`；`sha256` 为原文件字节摘要 |
| `ColumnSpec` | 字段角色与范围 | `kind ∈ numeric/categorical/datetime/id/ignore`；min/max 只用于数值列 |
| `AnalysisConfig` | 比较配置 | A/B 不同且都是现存标签；目标不得是 ID/类别/分组/分层；约束见 `validate_config` |
| `QualityIssue` | 统一质量问题 | `count`/`denominator`/`row_ids`/`parameters`；分母为 0 时比例 `None` |
| `AuditStep` / `CellChange` | 逐步审计 | 操作名、状态、前后行数、删除 `row_id`、修改前后值；缺失值 JSON 为 `null` |
| `GroupSummary` | 单组描述统计 | `total_rows` 含目标无效行；`valid_n` 只数有限目标；`std` 为 `ddof=1`，`n<2` 为 `None` |
| `GroupComparison` | 两组比较 | `status ∈ ok/insufficient_data`；不可计算时 `difference`、`direction` 为 `None`；低样本 ≠ 不可计算 |
| `ScenarioResult` | 单个方案结果 | `processed_df` 仅在内存；`audit` 完整；`comparison` 来自 `statistics` |
| `SensitivitySummary` | 跨方案汇总 | 可计算/不可计算/低样本 ID 分开；差值范围只来自可计算方案 |
| `StratifiedResult` | 分层结果 | `overall` 与 `matched_overall` 分开；`strata` 按标签字符串排序；`complete_reversal` 严格按定义 |
| `AnalysisBundle` | 导出快照 | 项目版本、UTC 时间、文件指纹、字段配置、问题、方案、敏感性、可选分层 |

## 6. 关键边界与设计决定

以下决定来自 [assumptions](assumptions.md)，实现与文档共享同一套定义。

### 6.1 原始表、类型化表与 `row_id`

- `row_id` 是 CSV 表头之后的数据记录序号（从 1 开始），作为 DataFrame 索引；不是
  普通列，也不等于文本物理行号（空行忽略，引号内换行属于同一条记录）。
- `raw_df` 保留原始字符串（只做缺失归一化）；`typed_df` 独立生成。数值/日期转换
  失败与原始缺失分开统计。
- `record_id` 是真实数据准备脚本写入的普通 ID 列，用于追溯和污染复制；污染追加副本
  会复制 `record_id`，而通用导入器为每条输入记录重新分配唯一 `row_id`。因此
  “主键重复”可发现被复制的 `record_id`，而 `duplicate_row` 只指向后继重复行。
- 完全重复判断使用**原始完整字段**（忽略索引）：`duplicated(keep="first")`；业务
  `record_id` 若作为输入字段也参与比较。主键重复不会被预设方案自动删除。

### 6.2 方案独立与共同准备

- 四个方案都从同一 `typed_df` 开始；共同第一步“保留 A/B 两组”记录被排除的
  `row_id` 与数量。分组之外的数据不进入比较，但体检仍针对完整上传数据。
- S2 的顺序是：去重 → 删除目标不可用 → 在剩余 A/B 合并数据上计算 IQR 并过滤；
  S3 的顺序是：去重 → 在去重后的 A/B 合并目标上计算全局中位数并填补（不过滤
  异常值）。IQR 与中位数都不分组建模。
- S0 与 S1 的有效目标均值通常相同：S0 统计时跳过不可用目标，S1 删除不可用目标；
  区别在行数与有效样本数，不人为制造差异。
- 所有方案都返回新的 `processed_df`；纯函数不修改输入。

### 6.3 方向、低样本与不可计算

- `difference = mean(A) − mean(B)`；`> zero_tolerance` → `a_higher`，
  `< −zero_tolerance` → `b_higher`，其余 → `approximately_equal`。敏感性、相对
  基准反转、分层完全反转复用同一容差定义。
- 任一组 `valid_n == 0` → `insufficient_data`，`difference` 与 `direction` 为
  `None`；低样本（任一组 `valid_n < min_group_n`）仍可显示描述性统计，只是标记。
- 不使用百分比变化作为默认指标（基准接近零时会误导），不做显著性检验。

### 6.4 分层只比较匹配范围

- `overall` 用该方案全部 A/B 记录；`matched_overall` 与各层只使用分层字段非缺失
  记录；缺失标签（含空白）的 `row_id` 记入 `excluded_missing_row_ids`。
- 完整方向反转必须同时满足：匹配总体差值严格超出容差；所有观察层可比较且达到
  `min_group_n`；所有层方向严格与匹配总体相反。缺组层、低样本层、零差层、没有层
  都不能触发完整反转。
- 各层构成占比的分母是匹配范围中各组的有效目标样本数，不是 `overall` 或总记录数；
  分母为 0 时为 `None`。

### 6.5 审计、报告与序列化的边界

- 每个方案在内存中保留 `processed_df` 供分层使用；**导出永远不包含完整的原始表或
  `processed_df`**。
- JSON 默认只导出操作、参数、前后行数与删除/修改数量，不导出 `row_ids`、
  `removed_row_ids`、`CellChange`；只有显式 `include_row_audit=True`（页面勾选）
  时才包含逐行审计。所有模式都不导出完整原始表。逐行审计可能包含原始内容，页面
  已作提示。
- JSON 严格合法：`allow_nan=False`，numpy/pandas/时间标量显式转换；不允许
  `NaN`/`Infinity`，缺失为 `null`，时间为带 UTC 时区 ISO 字符串。
- HTML 由 Jinja2 自动转义上传内容；Plotly JS 内联一次，不引用 CDN；仅可信库生成
  的图表 HTML 可作为安全片段。报告包含版本、生成时间、输入指纹、字段配置、问题
  摘要、各方案操作与统计、敏感性、分层（若有）、方法与限制。
- 统计 CSV 固定列、UTF-8 BOM；文本单元格以 `= + - @` 开头时加单引号防电子表格
  公式注入，数值保持数值。

### 6.6 会话状态与旧结果失效

`app.py` 用下列输入计算 `compute_state_key`（SHA-256）：

- 文件字节的 SHA-256；
- `CsvOptions` 的规范化表示（`encoding`、排序后的 `missing_tokens`）；
- 完整字段配置（名称、类型、最小/最大值）；
- 完整 `AnalysisConfig`；
- 所选方案 ID 列表及项目版本。

`_effective_run` 只在会话中保存的 `run.state_key` 与当前状态键相等时返回结果；
数据、字段配置、比较配置、方案选择或版本变化后旧结果立即失效，页面提示重新运行。
重新执行分析会创建新的 `AnalysisRun`（`stratified=None`），分层必须重新运行；
切换“要分层分析的方案”后，页面会提示当前结果属于旧方案，直到重新运行。

### 6.7 错误处理与安全边界

- 输入类错误使用 `DatasetValidationError`，配置类错误使用 `ConfigurationError`；
  样本不足是可计算性状态，不是异常。
- 页面只捕获并展示可操作的中文错误信息，不向用户显示无关堆栈；意外异常也只显示
  简短消息。
- 不执行用户代码、不提供表达式求值；不写入上传的原始文件；上传数据只在当前会话
  内存中处理。CSV 只支持逗号分隔；分号格式的真实数据由准备脚本离线转换。
- 依赖仅限 `pyproject.toml` 列出的包；无网络数据下载作为测试或启动前置条件。

### 6.8 数据来源标签

页面数据源按 `upload` / `real` / `synthetic` / `injected` 显示标签：

- **真实数据**：Palmer Penguins 简化表、UCI Student Performance 数学数据；
- **合成数据**：`clean.csv`、`simpson.csv`、`outlier_sensitive.csv`（固定种子 42）；
- **人工污染副本**：`data/demo/injected.csv` 与 `data/injected/*.csv`，只用于验证
  检出与敏感性，不代表真实采集过程。

真实数据不保证出现方向反转；合成案例的已知答案只用于验证算法，不外推到真实数据。
来源、许可、引用与校验值见 [data/README.md](../data/README.md)。

## 7. 与实现对应的文件边界

- 修改公开字段、函数签名或方案定义：先更新 `models.py` / [接口约定](接口约定.md)，
  由 A/E 协调并在 PR 中说明影响，再同步下游模块与测试。
- 页面不得重复实现统计或质量规则；图表、报告与导出只消费结果对象。
- 数据准备、污染生成与评测脚本只写 `data/`、`evaluation/`、`notebooks/` 下约定的
  产物，不改原始上传文件或 `processed/` 参考数据（除准备脚本显式生成）。
- 测试不依赖网络与真实用户数据；真实数据测试使用仓库内已准备文件和本地 fixture。

具体算法、分母与空分母契约见 [methods](methods.md)；测试覆盖与未验证项见
[testing](testing.md)；贡献流程与模块分工见 [CONTRIBUTING](../CONTRIBUTING.md)。
