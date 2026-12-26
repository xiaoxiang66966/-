# 测试与验证说明

> 本文记录 DataPrism v0.1.0 的测试范围、边界用例、真实数据测试、CI 与实际验证
> 状态。**未运行或环境不允许的检查一律标为“未验证”，不以部分抽测或静态阅读
> 代替完整结果。** 最终验收数字已由 lead 在冻结版本上确认并写入
> [7.2](#verification)；本文数字均来自实际运行（pytest/coverage、`evaluation/`、
> Notebook 输出），不手填。

<a id="principles"></a>
## 1. 测试原则

- **不联网**：所有测试、应用启动与评测都不依赖网络。真实数据的 `--download`
  路径只用注入的假 opener 测试其校验/拒绝/回退逻辑，不发起真实请求。
- **不使用真实个人数据**：真实数据仅使用公开发布的 Palmer Penguins 与 UCI
  Student Performance 数学子集；其余测试使用小型本地 fixture 或固定种子合成数据。
- **行为断言优先**：覆盖手算均值、边界、异常、输入不变、空分母、跳过原因、严格
  JSON、HTML 转义、CSV 注入防护等可核对行为，而不是重复刷覆盖率数字。
- **核心与 UI 分层**：核心模块用纯函数测试；`app.py` 的状态键/配置建议/展示
  辅助函数可单测；`tests/test_app_flow.py` 使用 Streamlit `AppTest`（无需浏览器）
  覆盖欢迎页、完整流程、真实/非法 CSV 上传、失效与下载控件。仍没有真实浏览器
  自动化 E2E（见 [未验证项](#unverified)）。
- **确定性与可复现**：演示数据固定种子 42；污染生成固定比例与种子；评测产物
  来自真实运行；相同输入应得到相同内容。
- **不夸大**：测试通过、覆盖率、评测指标、耗时分开展示；不把“未发现问题”或
  “检测指标好”写成“数据可靠”或“偏差已修复”。

## 2. 运行环境与命令

已验证的本机环境（Windows）：Python 3.11.9（`.venv`），pandas 2.3.3、numpy
2.4.6、Streamlit 1.69.0、Plotly 6.9.0、Jinja2 3.1.6、icontract 2.7.3、pytest
9.2.0、coverage 7.18.0。CI 使用 `ubuntu-latest` + Python 3.11（同一
`pip install -e ".[dev]"` 与同一覆盖率命令）。

```powershell
# 全部测试（生成演示数据后；真实数据/评测产物已随仓库提供）
python -m pytest

# 只跑某个测试文件
python -m pytest tests/test_scenarios.py -q

# 覆盖率：与 CI 相同的命令
python -m coverage run --source=dataprism -m pytest
python -m coverage report --fail-under=80
```

- `coverage` 的 `--source=dataprism` 只统计 `src/dataprism` 包（`pyproject.toml`
  的 `[tool.coverage.run]` 也设了 `source`）；`app.py` 不计入包覆盖率，但
  `tests/test_app_ui.py` 仍会执行其纯辅助函数。
- 覆盖率门槛 80% 是 CI 的硬性检查（`--fail-under=80` 不达标返回非零）。
- `tests/test_evaluation.py` 中“已生成评测产物契约”测试在
  `evaluation/results.csv` 不存在时自动跳过；一旦生成，则校验 304 行 results、
  380 行 detection 等契约。CI 不生成评测产物，因此该测试在 CI 中会跳过（除非
  仓库已提交产物）。
- 测试不需要联网下载真实数据：`data/raw/`、`data/processed/` 已随仓库提供；
  `tests/test_preparation.py` 同时使用仓库文件与临时 fixture。

## 3. 测试矩阵

下表按测试文件列出覆盖范围与关键边界；“关键边界对照”把开发说明要求的必测项
映射到具体测试文件。

### 3.1 核心模型、统计、方案与分层

| 测试文件 | 覆盖内容与关键边界 |
| --- | --- |
| `tests/test_models.py` | `PRESET_SCENARIOS` 的 ID/名称/顺序（S0 基准、S1 缺失处理、S2 去重与过滤、S3 中位数填补）；领域异常是 `ValueError` 子类；`ColumnSpec`/`AnalysisConfig` 冻结；默认参数（iqr 1.5、min_group_n 5、zero_tolerance 1e-9） |
| `tests/test_statistics.py` | 手算均值/中位数/样本标准差（`ddof=1`）；`n=1` 时 `std=None`；缺失与 ±∞ 不进入均值；只有一组有效时 `insufficient_data`；正/负/零差与严格容差边界；非法统计配置 |
| `tests/test_scenarios.py` | S0 保留无效目标与 A/B 行；S0/S1 有效均值相同、行数不同；S2 去重→删除无效→IQR 的精确顺序；IQR=0 跳过过滤；S3 中用全局中位数并记录 `CellChange`；所有目标无效时 S3 跳过、不可计算；方案不修改输入；未知方案 ID |
| `tests/test_sensitivity.py` | 方向反转与相对基准反转；低样本可计算但单列；重复方案 ID 拒绝；不可计算/非有限差值；S0 近似零不产生相对反转；容差必须有限非负 |
| `tests/test_stratification.py` | 辛普森案例总体/分层手算；分层缺失时使用匹配范围总体并记录排除 `row_id`；缺组层不触发完整反转；各层 A/B 构成占比之和为 1 |
| `tests/test_core_edge_cases.py` | 去重忽略 `row_id` 且保留首条；异常值敏感案例 S0→S2 反转；S2 的 IQR 在 A/B 合并数据上计算而非分组；S3 先去重后全局中位数填补；S3 全无效；四个方案都不修改输入；S0/S1 均值相同但行数不同；严格容差边界；低样本独立列出（可与不可计算重叠）；无可用 S0 时的敏感性；用 `matched_overall`（不是 `overall`）判断反转；低样本层/不可比较层/零差层/容差阻止完整反转；分层 A/B 无有效值时占比 `None`；分层配置校验；类别分布图超过 20 类时聚合“其他”且保留完整参数 |

### 3.2 导入、字段类型与质量检查

| 测试文件 | 覆盖内容与关键边界 |
| --- | --- |
| `tests/test_io.py` | UTF-8 原始字符串与 `row_id` 索引；原文件字节 SHA-256；ID 前导零；默认只把空/纯空白当缺失、`NA` 不默认缺失；自定义缺失标记去空白后精确匹配；UTF-8 BOM/UTF-8/GB18030 自动与手动编码；UTF-8 先于 GB18030；UTF-16 BOM 拒绝；空列名、重复列名、首尾空白重复、保留列名 `row_id` 拒绝；空文件/仅空白/只有表头拒绝；引号内逗号/换行/双引号；物理空行与单列空白行；引号错误与字段数不符；NUL 字节；20 MiB / 100,000 行 / 100 列**含边界**限制；非法选项 |
| `tests/test_schema.py` | 类型推断：数值/日期/类别/ID、前导零、ID 名 + 唯一值、80% 数值阈值、ISO 日期、全缺失为 ignore；`apply_schema`：数值转换失败与原始缺失分开、零失败仍返回问题、nullable `Float64`、零分母、边界不回填；日期规范化与失败计数；类别/ID 去首尾空白保留前导零、数字代码不数值化；`ignore` 原样保留；输入不变与独立表；列覆盖/顺序；schema 结构/边界校验；`validate_config` 角色、标签、分层、参数、边界及“小样本不是配置错误” |
| `tests/test_quality_contract.py` | 质量契约：每列 `missing`（含零缺失）且与转换失败分开；`duplicate_row` 忽略索引保留首条；`duplicate_key` 列全部参与者并忽略缺失 ID、无 ID 列显式跳过；线性插值 IQR 严格边界；n<4、IQR=0、全缺失等跳过与原因；范围违反为闭区间且排除缺失/无效；只有带边界的数值列产生范围问题；类别分布完整计数与 top-20+“其他”参数、为 info 且 `row_ids=[]`；`inspect_dataset` 不修改输入；所有问题 JSON 可序列化且 ratio 合法（空分母为 `None`） |
| `tests/test_quality.py` | 质量模块的单元/边界用例；与 `test_quality_contract.py` 一起作为导入/类型/质量测试集合 |

### 3.3 页面、图表、报告与导出

| 测试文件 | 覆盖内容与关键边界 |
| --- | --- |
| `tests/test_charts.py` | 缺失率图与分母不可计算显示；空问题占位；均值差点图零参考线、低样本/不可计算标记；箱线图标题含样本量与方案标注；分层差值/构成图及空层占位；`build_charts` 必需键与有/无分层时的键集合；不画置信区间 |
| `tests/test_app_ui.py` | `compute_state_key` 确定性、缺失标记顺序无关；文件/CSV 选项/字段配置/比较配置/方案选择/版本变化使键变化；默认配置建议优先两组类别与数值指标；无合适列返回 `None`；方向文案；类型标签双射；比较表行含状态/方向/低样本 |
| `tests/test_app_flow.py` | Streamlit `AppTest`（非浏览器）流程：欢迎页选择 Simpson → 执行分析（S0–S3 差值 11）→ 生成 HTML/JSON/CSV 下载按钮 → 运行分层（完整反转，层内 −5）→ 改配置后提示“旧分析结果已失效”且下载按钮消失 → 重跑得到新结果；异常值演示 S0 A 较高 → S2 B 较高、相对基准反向方案 S2 → 改方案子集使旧结果失效 → 仅重跑 S0/S2；真实数据标签、人工污染副本标签与 `random_missing` 副本可运行并检出缺失；`demo_injected` truth 对账；真实 `file_uploader.set_value` 上传合法 CSV（S0 A/B 均值 12.5/15.5）→ 字段推断 → 执行 → 3 个下载按钮 → 同一上传控件替换文件触发“旧分析结果已失效”、下载消失 → 重跑得到新 A 均值 95/6≈15.8333；重复表头 `a,a` 上传仅显示“原始表头存在重复列名”友好错误、无 exception、无下载按钮；全程 0 exception |
| `tests/test_reporting.py` | HTML 含版本/时间/指纹/配置/问题/方案/敏感性/分层/方法与限制；自包含、无外部 CDN、Plotly JS 只内联一次；恶意字段名/文本被转义、图表 JSON 不能逃逸 `<script>`；损坏或缺失图表降级为占位；完整反转横幅；无问题/无方案时仍可渲染；默认不泄漏逐行审计 |
| `tests/test_serialization.py` | 严格 JSON 必需字段与可 `json.loads`；默认保留聚合但**不含** `row_ids`/`removed_row_ids`/`CellChange`/完整原始表/`processed_df`；`include_row_audit=True` 才包含逐行明细；numpy/pandas/NaN/±∞/时间戳显式转换及计数；空 bundle 仍合法；统计 CSV 为 UTF-8 BOM、固定列、数值保持数值、空值空单元格；`= + - @`（含前导空白/控制字符）文本防公式注入 |

### 3.4 数据准备、污染真值与评测

| 测试文件 | 覆盖内容与关键边界 |
| --- | --- |
| `tests/test_preparation.py` | 小型 fixture 的 Penguins/Student 转换：追加 `record_id`、保留 `NA`、保留零分、分号转逗号、zip 链（外层 zip → student.zip → student-mat.csv）、重复运行字节一致与顺序无关；`--download` 的未知哈希拒绝、哈希不匹配不写入、假 opener 成功、网络失败回退本地、CLI 非零退出；仓库原始文件字节与 LF；repo processed 结构/值；sources/configs/README 与实际文件一致；生成文本仅 LF。**不使用真实网络。** |
| `tests/test_demo_data.py` | 已提交演示文件与确定性重生成一致；CLI 自定义 `--output-dir` 与 `--check`；篡改/缺失文件可被 `--check` 检出；CSV 头与 UTF-8/LF；clean 90 行无质量问题；simpson 200 行已知均值/反转；outlier 敏感案例精确值与 S0→S2 反转；injected 操作精确且不重叠；truth 元数据、实际比例、IQR 非真值声明；生成器内部校验拒绝破坏设计 |
| `tests/test_injection.py` | 正式污染器：5 类型 × 3 比例 × 5 种子的实际输出与 truth 契约；`max(1, floor(p×N_eligible))` 抽样；实际比例；`duplicate_row` 只列后继、`duplicate_key` 列全部参与者；基线/注入增量/期望 `row_id` 分开；truth 操作字段与源 `record_id`/输出位置；相同种子可复现；参考文件不被修改；跳过候选的处理；真实 truth 元数据/源哈希/配置/JSON 严格性 |
| `tests/test_evaluation.py` | 绝对偏移与方向变化辅助；空分母 precision/recall 为 `null`；基线已有问题不计 FP；truth 解析与校验；预测集合不含 IQR、按 rule/column 匹配；零容差与空状态；审计指标（删除/填补/IQR）；分层字段与缺失；按文件聚合保留空值并按样本标准差；检测微聚合；CSV 缺失写空、JSON 严格；实验 ID 与配置加载；合成数据确定性与上限；1,000 行计时流水线；mini fixture 两次运行摘要一致；**已生成产物契约**（304/380/76/9 行、4 行参考、300 行污染、各污染 60 行、种子/比例/规则键/唯一 ID 等） |

<a id="boundary-map"></a>
### 3.5 关键边界对照（开发说明必测项 → 测试）

| 必测边界 | 主要覆盖 |
| --- | --- |
| 空文件、只有表头、重复列名、编码切换、引号内逗号、前导零 ID | `test_io.py`、`test_preparation.py` |
| 原始缺失与转换失败分开；无穷值不进入均值 | `test_schema.py`、`test_quality_contract.py`、`test_statistics.py` |
| 去重忽略 `row_id` 且保留首次出现 | `test_scenarios.py`、`test_core_edge_cases.py`、`test_quality_contract.py` |
| IQR=0、有效数据少于 4、全部目标缺失 | `test_scenarios.py`、`test_quality_contract.py`、`test_core_edge_cases.py` |
| 四方案互不污染、输入 DataFrame 不变 | `test_scenarios.py`、`test_core_edge_cases.py`（参数化四个方案） |
| 均值差正/负/零、只有一组有效、n=1 标准差 | `test_statistics.py`、`test_core_edge_cases.py` |
| S0/S1 均值一致且行数解释正确 | `test_scenarios.py`、`test_core_edge_cases.py` |
| 已知异常值敏感案例发生方向反转 | `test_core_edge_cases.py`、`test_demo_data.py`、`test_evaluation.py` |
| 辛普森案例总体与分层精确符合预期 | `test_stratification.py`、`test_demo_data.py` |
| 分层缺失使用匹配范围总体；缺组层不触发完整反转 | `test_stratification.py`、`test_core_edge_cases.py` |
| HTML 转义恶意文本；JSON 不含非法数值；默认无逐行原始值 | `test_reporting.py`、`test_serialization.py` |
| 配置/文件/方案变化使旧结果失效 | `test_app_ui.py`（`compute_state_key` 与 `_effective_run` 的键比较逻辑） |
| 多方案/低样本/不可计算不静默消失 | `test_sensitivity.py`、`test_core_edge_cases.py`、`test_serialization.py` |
| 真实数据准备不提前清洗、不修改原件、来源/哈希一致 | `test_preparation.py` |
| 污染真值、空分母、基线不计 FP、IQR 不参与检测 | `test_evaluation.py`、`test_injection.py`、`test_demo_data.py` |
| 持久化产物结构与数量契约 | `test_evaluation.py::test_generated_evaluation_artifacts_contract`（产物存在时） |

<a id="real-data-tests"></a>
## 4. 真实数据测试

- **不依赖网络**：`tests/test_preparation.py` 使用临时目录中的小型 fixture 验证
  准备逻辑，并对仓库内 `data/raw/`、`data/processed/`、`configs/datasets/`、
  `data/sources.json`、`data/README.md` 做真实文件校验（行数、列、关键值、
  SHA-256、来源字段、LF 等）。其中的下载测试全部注入假 opener，不发真实请求。
- **数据不提前清洗的验证**：Penguins 的 `NA` 保留、Student 的零分保留、原始
  `student+performance.zip → student.zip → student-mat.csv` 字节链与哈希校验、
  `record_id` 追加与顺序、源文件不被修改。
- **真实数据页面入口**：`app.py` 内置两个真实数据源，加载对应
  `configs/datasets/penguins.json`、`student_mat.json`；另有合成注入演示源
  `demo_injected` 使用 `configs/datasets/demo_injected.json`（显式把 `record_id`
  标为 `id`，以便与 `injected_truth.json` 的 `duplicate_key` 期望集合核对，见
  `test_app_flow.py` 的 `demo_injected` truth 对账测试）。真实数据不预设一定出现方向反转。
  `tests/test_demo_data.py` 的已知反转只用合成 `outlier_sensitive.csv` 验证，
  不冒充真实数据发现。
- **评测**：`tests/test_evaluation.py` 的产物契约测试针对真实生成的
  `evaluation/`；未生成产物时自动跳过。评测脚本只读仓库的
  `data/processed/student_mat.csv` 与 `data/injected/`，不联网。
- **未验证/未纳入**：真实 `--download` 下载（没有联网执行）、UCI Adult、其他
  真实数据集、真实个人数据、跨机器性能。详见 [未验证项](#unverified)。

<a id="evaluation-verification"></a>
## 5. 评测与 Notebook 验证

本次工作区中，`scripts/run_evaluation.py` 已实际运行并生成 `evaluation/` 产物
（原始记录见 `evaluation/run_metadata.json`）：

| 项 | 实际值（截至 2026-12-26T15:43:14Z 生成，dur 11.552 s） |
| --- | --- |
| 运行命令 | `python scripts/run_evaluation.py`（`argv = ["scripts\\run_evaluation.py"]`） |
| 污染文件 / 注入文件 | 75 个 CSV + 75 个 truth（`data/injected/` 共 150 文件） |
| `results.csv` | 304 行 = 参考 4 行 + 75×4；`status=ok` 304；`direction_changed=True` 15、`False` 289 |
| `detection_metrics.csv` | 380 行 = 76 文件（含参考）× 5 规则键；precision/recall 空值各 290（空分母按契约保留） |
| `iqr_candidates.csv` | 76 行 |
| `timings.csv` | 9 行（1,000 / 10,000 / 100,000 行 × 3 次；全部 `verified=True`） |
| 计时中位数（本机） | 1,000 行 0.0173 s；10,000 行 0.0756 s；100,000 行 0.8123 s（3 次重复的中位数；环境见 `run_metadata.json`） |
| 复现校验 | reference 与首个污染文件的两次独立运行摘要一致（`identical=true`） |
| 基线一致性 | truth 基线集合与参考文件预测逐规则一致，`baseline_mismatch_file_count=0` |

> 以上是本文档编写时 `evaluation/` 中的真实产物。lead 最终验收若重跑，以最终
> `evaluation/run_metadata.json`、`timings.csv` 与 Notebook 输出为准；本页不写死
> 未经验证的数字。耗时为 Windows 10（AMD64）+ Python 3.11.9 本机测量，不用于
> 跨机器比较，也不构成硬性阈值。

Notebook：`notebooks/evaluation.ipynb` 以实际产物生成表与图（已知问题检出/误报、
反转案例、相同输入统计复现、1k/10k/100k 行耗时），不得手写“通过”数字。截至文档
编写时，该 Notebook **已真实执行并保存输出**：39 个单元、27 个代码单元、
`execution_count` 1～27、95 项输出、0 个 error，`language_info` 为 3.11.9；其中
包含真实 CSV/元数据读取结果、3 个 Plotly 图输出与哈希一致性自检。本文档另用
README 的 `nbconvert` 命令在**临时副本**上重新执行成功（exit 0，约 8.4 s，未改写
仓库内 Notebook）。复跑命令与结果见 [验证状态](#verification)。

Notebook 中的实际检测聚合输出（来自当前 23:43:14Z 版评测产物，Notebook 亦于
23:43:24 重新执行）：75 个污染文件 ×
5 个规则键共 375 行；五个规则键微聚合均为 TP=truth、FP=0、FN=0（有定义时
precision=recall=1.0000），无预测/无真值的 285 个文件×规则组合保留 `null`；
范围错误 305 条全部被 `range_violation` 检出，但 S0～S3 没有针对范围错误的修复
步骤：S0/S1/S3 保留原值、偏移如实保留，S2 的 IQR 过滤会顺带删除部分极端值（不是
范围修复，不能当作偏差已恢复）；完整数值见 Notebook 输出与 `evaluation/` 文件。
**这些是本次实际运行结果，不是方法有效性的普遍证明，也不表示真实采集错误一定能
被检出。**

<a id="ci"></a>
## 6. CI 说明

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml)：

- 触发：`push` 到 `main`、`pull_request`、`workflow_dispatch`；`contents: read`；
  同一 ref 并发取消旧的进行中作业。
- 作业：`ubuntu-latest`、`timeout-minutes: 30`、Python 3.11 + pip 缓存。
- 步骤：
  1. `actions/checkout@v4`、`actions/setup-python@v5`（`python-version: "3.11"`）；
  2. `python -m pip install --upgrade pip` → `python -m pip install -e ".[dev]"`；
  3. `python scripts/generate_demo_data.py` →
     `python scripts/generate_demo_data.py --check` →
     `git diff --exit-code -- data/demo`（演示数据可确定性重生成、幂等、提交内容
     未被意外改变）；
  4. `python -m coverage run --source=dataprism -m pytest` →
     `python -m coverage report --fail-under=80`；
  5. 上传 `coverage.xml` / `.coverage` 工件（若生成）。
- CI **不下载真实数据、不联网**、不运行评测/Notebook；因此不需要网络凭据，也
  不会把真实数据下载作为测试前置条件。Windows 作业未配置。
- `git diff --exit-code -- data/demo` 只有在 `data/demo/` 已被 Git **跟踪**时才能
  发现内容漂移；生成或更新演示数据后必须 `git add data/demo` 并提交（不能只留在
  工作区或被忽略）。提交后可用 `git ls-files data/demo` 确认 5 个文件均在索引中。
  该命令只比较已跟踪文件，不会检查未跟踪文件；`--check` 已独立校验磁盘上的 5 个
  文件是否与确定性重生成一致。
- **未验证**：本工作区没有远端 GitHub Actions 运行记录；仅用 PyYAML 本地解析
  YAML（语法通过），未在 GitHub 上执行该 workflow。`workflow` 的最终运行状态
  以真实 Actions 页面为准，不能把本地 YAML 解析称为 CI 已通过。

<a id="verification"></a>
## 7. 验证状态

### 7.1 本次文档编写者可确认的实际运行

| 检查 | 实际结果 |
| --- | --- |
| 脚本 `--help`（`generate_demo_data.py`、`prepare_penguins.py`、`prepare_students.py`、`run_evaluation.py`） | 均正常输出；README 命令/选项按实际 help 校对 |
| `python scripts/generate_demo_data.py --check` | `OK: 5 demo files match deterministic regeneration (seed=42).`（exit 0） |
| `prepare_penguins.py --root <临时目录> --raw data/raw/penguins.csv` | exit 0；344 条、9 列，processed SHA-256 `2ab43189…d61d8e7` 与仓库一致 |
| `prepare_students.py --root <临时目录> --raw data/raw/student-mat.csv` | exit 0；395 条、34 列，processed SHA-256 `7863291d…19db390` 与仓库一致 |
| `python -m pytest --collect-only -q` | **310 tests collected**（最终测试数；collect-only 不执行测试） |
| `tests/test_app_flow.py`（Streamlit AppTest，非浏览器） | 最终实跑 **5 passed**（5.50 s）：Simpson 全流程、异常值反转、失效/重跑、真实数据与人工污染副本标签、`demo_injected` truth 对账；真实 `file_uploader.set_value` 上传合法 CSV → 字段推断 → 执行 → 导出 → 同一控件替换文件触发旧结果失效 → 重跑（新 A 均值 95/6≈15.8333）；重复表头仅友好错误、无下载按钮；0 exception |
| Streamlit 服务启动（`python -m streamlit run app.py` 路径） | 文档编写者用 headless + 临时端口 8765 实际启动：`/_stcore/health` 返回 **200 `ok`**、首页 200（2943 bytes）；检查后已停止进程 |
| Notebook 已执行 + 复跑命令 | lead 于 23:43:24 用 `python -m jupyter nbconvert --to notebook --execute --inplace notebooks/evaluation.ipynb` 原地执行（7.3 s）；`notebooks/evaluation.ipynb`：39 单元 / 27 代码单元、`execution_count` 1–27、95 项输出、0 error、779,522 bytes。文档编写者另在临时副本用同一 nbconvert 命令复跑：exit 0（约 8.4 s），未改写仓库 Notebook |
| CI YAML 语法 | 用 PyYAML 本地解析通过（未运行 actionlint；未在 GitHub 执行） |
| `evaluation/` 产物 | 已实际生成；metadata 与计数见 [第 5 节](#evaluation-verification) |
| 仓库数据/文档链接 | 文档中的路径、命令与常量按实际文件/`--help` 核对；本地 Markdown 相对链接与显式锚点脚本检查 **0 问题** |

### 7.2 项目级最终验收（lead 冻结版本，2026-12-26）

lead 在**最终冻结版本**上的复核结果（含新增的第 5 个 AppTest：真实上传合法
CSV／替换文件后旧结果失效／非法重复表头；evaluation 与 Notebook 仍为 23:43 的最终
产物）：

| 检查 | 结果 |
| --- | --- |
| 完整 `python -m pytest`（经 `coverage run --source=dataprism -m pytest -q`） | **310 passed, 106 subtests, 0 failed, 0 skipped, exit 0**；lead 最终完整运行用时 **37.01 s**；文档编写者独立同命令复核为 310 passed / 106 subtests、TOTAL 90%（1836 stmts，184 miss） |
| 覆盖率门槛（`python -m coverage report --fail-under=80`） | **TOTAL 90%（1836 stmts，184 miss），exit 0**；分模块（lead 最终复核）：charts 90 / io 92 / models 100 / quality 93 / reporting 87 / scenarios 74 / schema 90 / sensitivity 95 / serialization 88 / statistics 87 / stratification 96（%；各模块无单独 80% 门槛，CI 按 TOTAL 判定） |
| 评测最终重跑 | `generated_at_utc=2026-12-26T15:43:14Z`，`duration_seconds=11.552`，75 个注入文件 reused；results 304 / detection 380 / IQR 76 / timings 9；`status=ok` 304；`direction_changed=True` 15；`low_sample_rows=0`；基线不一致 0；`reproducibility.all_identical=True`；timings 中位数 **0.0173 / 0.0756 / 0.8123 s** |
| Notebook 实际执行 | 23:43:24 以 `python -m jupyter nbconvert --to notebook --execute --inplace notebooks/evaluation.ipynb` 真执行（7.3 s）：**39 cells / 27 code / 95 outputs / 0 errors**，779,522 bytes；Notebook 自检“全部单元格执行完成，无断言失败”与产物哈希一致 |
| Streamlit AppTest | **5 passed**（5.50 s）：欢迎页、Simpson 全流程（S0–S3 差值 11、完整分层反转）、异常值敏感（S0 A 较高 → S2 B 较高，反向方案 S2）、HTML/JSON/CSV 下载按钮、真实/人工污染标签、`demo_injected` truth 对账；真实 `file_uploader.set_value` 上传合法 CSV（A/B 均值 12.5/15.5）→ 字段推断 → 执行 → 导出 → 同一上传控件替换文件后提示“旧分析结果已失效”、下载消失 → 重跑（新 A 均值 95/6≈15.8333）；重复表头 `a,a` 上传仅显示“原始表头存在重复列名”友好错误、无 exception、无下载按钮；配置变化与方案子集失效亦已覆盖；0 exception |
| Streamlit 服务 | 文档编写者以 headless + 临时端口 8765 实际启动：health 200 `ok`、首页 200；检查后已停止进程。无 Selenium/Playwright 真实浏览器逐页人工点击 E2E（AppTest 为非浏览器） |
| 新环境按 README 安装 | 本机按 README 以 Python 3.11.9 新建 `.venv` + `pip install -e ".[dev]"` 成功（lead）；未在另一台全新机器或其他 OS 重做 |

> 本节数字来自 lead 冻结版最终验收与文档编写者独立复核（pytest/coverage 终端、
> `evaluation/run_metadata.json`、`evaluation/timings.csv`、Notebook 输出）；不把
> 本机/当前版本结果外推为其他环境或普遍结论。未验证项见 7.3。

### 7.3 未验证项

- **真实在线 `--download`**：没有联网执行；`data/sources.json` 的
  `download_verified=false`。仅用假 opener 测试校验/拒绝/回退逻辑。
- **GitHub 远端 PR / 审查 / 推送 / Actions**：当前只在本地分支
  `feature/integration-reporting-data` 工作，没有推送到远端、创建 PR 或审查
  记录；无法验证远端 Actions 运行；不伪造五人记录，也不声称 CI 远端已通过。
- **跨机器耗时 / 其他 OS / 其他硬件**：耗时只是 Windows 本机结果；未验证
  macOS/Linux 本地、Ubuntu CI 实跑；不设硬性耗时阈值。
- **真实浏览器 E2E / 逐页人工点击**：`tests/test_app_flow.py` 用 Streamlit
  `AppTest`（非浏览器）覆盖欢迎页、Simpson 全流程、异常值反转、下载控件、真实/
  重复表头 CSV 上传、文件替换后的失效与重跑（配置变化/方案子集失效亦已覆盖）；
  文档编写者验证了服务健康检查，但**没有** Selenium/Playwright 真实浏览器 E2E，
  也不声称做过逐页人工视觉/交互验收。AppTest 通过不等于真实浏览器中像素级布局或
  所有控件交互都已验证。
- **UCI Adult、混合污染、云端/认证/多用户、Excel/ML/因果**：第一版未实现或
  未纳入，未测试。
- **其他真实数据/真实个人数据**：未使用，也不应加入测试。
- **Windows GitHub Actions**：未配置；Windows 本机验收已完成（见 7.2），但未在
  GitHub 的 Windows runner 上验证。

<a id="unverified"></a>
## 8. 文档与复现一致性检查

- 本文、[README](../README.md)、[CONTRIBUTING](../CONTRIBUTING.md) 与
  [methods](methods.md)、[architecture](architecture.md) 中出现的脚本/测试命令
  以实际 `--help` 和仓库文件为准；若后续修改了 CLI 参数、路径、测试文件名或
  评测输出列，请同步更新这些文档。
- 实际数字只来自真实运行产物（`evaluation/`、Notebook 输出、lead 冻结版验收）与
  本页的验证状态记录；未验证/未运行项保持“未验证”，不把抽测或静态检查写成通过。
- 若实际环境与本文不一致（例如 Python 版本、依赖解析版本、操作系统），先核对
  `pyproject.toml` 与 `evaluation/run_metadata.json`，再在 PR 中说明并更新文档。
