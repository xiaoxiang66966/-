# DataPrism 数据集体检与偏差实验室

> 说明：项目根目录的 `README.md` 保留原项目简介（未改动）；本文件是 DataPrism 的完整使用与技术指南，由扩展版 README 迁入 `docs/`，相对链接已按本文件位置调整。

> **同一份数据，采用不同的合理处理方式，结论是否仍然成立？**

DataPrism 是一个在本地运行的交互式数据分析工具（Python 3.11 / Streamlit）。你可以
上传 CSV，或加载仓库内的合成演示数据与公开真实数据，确认字段类型，检查数据质量，
运行四个预设处理方案，比较两组数值指标，查看总体与分层结果是否一致，并导出可追溯
的 HTML 报告、严格 JSON 记录和统计 CSV。

本项目是五人协作的 Python 开源课程项目，版本 **v0.1.0**。系统只提供描述性统计与
探索性对比：**不自动推断因果，不做显著性检验，不输出综合可信度评分**；“未发现
质量规则命中”也不等于数据完全可靠。

**目录**：[项目简介](#overview) · [范围与已知限制](#scope) · [架构与目录](#architecture) ·
[安装与启动](#install) · [五页签流程](#workflow) · [方案与口径](#methods) ·
[数据来源](#data) · [评测与复现](#evaluation) · [导出与安全](#export) ·
[测试与 CI](#testing) · [验证状态](#verification) · [贡献与协作](#contributing) ·
[许可](#license)

<a id="overview"></a>
## 1. 项目简介与核心问题

一次分析往往要经过多个“合理但不同”的选择：缺失值删掉还是填补？完全重复行是否
删除？IQR 候选异常要不要过滤？分层之后总体差异是否还成立？DataPrism 把这些选择
固定为四个可复现的预设方案（S0～S3），在同一份数据上比较结果，让“结论是否依赖
处理方式”变得可观察、可核对、可导出。

主要贡献：

1. 将质量检查、处理操作、统计结果连接为可追溯的分析过程（稳定 `row_id`、逐步
   审计、文件 SHA-256、配置快照）。
2. 对比多个处理方案，指出组间差异方向是否变化；S0 与 S1 均值相同这一易误读现象
   也被明确解释。
3. 同时展示总体、匹配样本总体和分层结果，帮助识别样本构成对总体结果的影响；
   区分完整方向反转与一般的层间差异。
4. 提供固定随机种子的合成演示数据、真实数据污染实验、自动化测试、CI 与可重跑
   Notebook，而不只是展示图表。

<a id="scope"></a>
## 2. 范围与已知限制

### 2.1 第一版包含

- 本地上传逗号分隔 CSV：UTF-8 BOM、UTF-8、GB18030；上限 20 MiB / 100,000 行 /
  100 列；检查原始表头、编码、引号内逗号与换行。
- 数据预览（前 100 行）、字段类型确认（`numeric` / `categorical` / `datetime` /
  `id` / `ignore`）与 ID 字段标记；可选数值范围。
- 质量检查：`missing`（原始缺失）、`duplicate_row`（完全重复行）、
  `duplicate_key`（主键重复）、`conversion_failure`（类型转换失败）、
  `iqr_candidate`（IQR 候选异常）、`category_distribution`（类别分布）、
  `range_violation`（范围违反）。
- 一个分类字段中的两个组、一个数值指标的比较；最多一个分类分层字段；总体与分层
  比较。
- 四个预设方案 S0～S3 及逐步审计；方向、低样本与不可计算状态；方向反转、相对
  基准反转与差值范围。
- 四类必需图（缺失率、A/B 目标分布箱线图、各方案均值差、分层均值差与构成）及
  可选类别分布图。
- 自包含离线 HTML 报告、严格合法 JSON 分析记录、各方案统计 CSV。
- 合成演示数据、真实数据准备流程、单类型污染实验与评测 Notebook。
- 单元/集成/数据准备/污染/评测测试、GitHub Actions CI、完整文档与贡献指南。

### 2.2 第一版不包含

- 用户登录、多人在线共享、云端数据库、外部大模型 API。
- Excel、多表连接、机器学习训练、自动因果推断。
- 任意代码执行、用户自定义 Python 表达式。
- 自动删除所有“异常值”、自动选择所谓“最佳”清洗方案。
- 混合污染实验（正式实验只做单一污染类型）、UCI Adult 数据集（列为可选但第一版
  未纳入准备、页面或评测）、Windows GitHub Actions 作业。
- 加权统计、多组检验、多个目标指标、多个分层字段、重复测量模型。

### 2.3 已知限制

- **只描述、不推断**：没有假设检验、p 值、置信区间、多重比较校正、效应量或因果
  识别；方向变化不等于因果或统计显著。
- **没有综合可信度评分**：质量问题数、IQR 候选数、反转情况不能被压成一个“可信
  度”分数；报告只逐项陈述。
- **IQR 候选不是错误**：真实但极端的合法值也会被标记；S2 过滤候选可能损失有效
  信息。范围违反只报告、不自动修复，污染实验中的范围错误仍会留在统计里。
- **真实数据不保证方向反转**：Palmer Penguins 与 Student Performance 的结果只由
  实际运行决定；所谓“参考数据”只是未注入人工错误的版本，不是现实世界绝对真值。
- **分层范围有限**：完整反转要求所有观察层可比较、达到最小样本量且严格与匹配
  总体反向；缺组、低样本或零差层只描述、不触发反转。任何反转提示都不作因果解释。
- **污染实验范围有限**：只做 Student Performance 数学数据上的单一污染；机制是
  模拟，不代表真实采集/缺失机制；检测指标基于规则行集合匹配，不是对现实错误的
  全面评估；它也不能说明“处理后偏差已经恢复”。
- **性能与平台**：耗时只代表验证机器与给定输入规模，不设跨机器硬性阈值；其他
  OS/硬件未验证；CI 仅配置 `ubuntu-latest`，本机验收为 Windows；在线
  `--download` 路径未实际联网验证。
- **第一版边界**：只支持逗号 CSV；日期字段不参与数值比较；ID 不参与统计；结果
  未加权；分析结果不包含完整原始表，逐行审计需要显式 opt-in。
- **协作状态**：本地工作区无法创建真实的 GitHub 远端 PR/审查记录，本交付不声称
  五人 PR/审查或远端 CI 已通过；实际 GitHub 流程见 [CONTRIBUTING](../CONTRIBUTING.md)。

完整的方法局限见 [docs/methods.md](methods.md#limitations)；未验证项与实际
运行结果见 [验证状态](#verification) 与 [docs/testing.md](testing.md)。

<a id="architecture"></a>
## 3. 架构与目录

核心分析代码在 `src/dataprism/`，**不依赖 Streamlit**；`app.py` 只负责收集输入、
维护会话状态、调用公开接口并展示结果。`models.py` 定义共享数据对象，所有模块都从
它导入；四个方案各自从同一 `typed_df` 独立执行。数据流：

```text
CSV bytes + CsvOptions
    → io.load_csv → LoadedDataset(raw_df, sha256, encoding)
    → schema.infer_schema（用户确认/修改）→ schema.apply_schema → typed_df + conversion_failure
    → schema.validate_config
    → quality.inspect_dataset（完整数据）→ 与 conversion_failure 合并为问题列表
    → scenarios.run_scenario(S0..S3，各自独立) → statistics.compare_groups
    → sensitivity.summarize_sensitivity
    → stratification.analyze_strata（选定方案的 processed_df）
    → AnalysisBundle → charts.build_charts / reporting.render_html
                       / serialization.export_json / export_statistics_csv
```

模块职责与依赖图、对象不变式、状态失效与安全边界详见
[docs/architecture.md](architecture.md)。主要目录：

```text
.
├── app.py                         # Streamlit 单应用：五个页签、侧栏配置、状态失效、导出
├── pyproject.toml                 # 包元数据、依赖、pytest/coverage 配置（src 布局）
├── requirements-lock.txt          # 实际验证环境 pip freeze 锁定（CPython 3.11.9 / Windows）
├── README.md / CONTRIBUTING.md / LICENSE
├── docs/guide.md                   # 完整使用与技术指南（原扩展版 README；根 README 保留原介绍）
├── .github/workflows/ci.yml       # Python 3.11 测试、覆盖率、演示数据确定性检查
├── src/dataprism/
│   ├── models.py                  # 共享 dataclass、异常、PRESET_SCENARIOS
│   ├── io.py                      # 编码/大小/表头校验 → LoadedDataset
│   ├── schema.py                  # 类型推断、类型化、配置校验
│   ├── quality.py                 # 六类质量检查（外加 apply_schema 的 conversion_failure）
│   ├── scenarios.py               # S0～S3 处理与逐步审计
│   ├── statistics.py              # 两组描述统计与方向
│   ├── sensitivity.py             # 方向反转、相对基准反转、差值范围
│   ├── stratification.py          # 匹配范围总体、各层、完整方向反转
│   ├── charts.py                  # Plotly 图
│   ├── reporting.py / templates/  # 自包含离线 HTML 报告（Jinja2 自动转义）
│   └── serialization.py           # 严格 JSON、防公式注入统计 CSV
├── scripts/
│   ├── generate_demo_data.py      # 固定种子 42 合成演示数据；--check 校验
│   ├── prepare_penguins.py        # 本地 Penguins 原始文件 → processed CSV / 来源记录
│   ├── prepare_students.py        # 本地 Student Performance → processed CSV / 来源记录
│   ├── inject_quality_issues.py   # Student 单类型污染副本 + 同名 .truth.json
│   └── run_evaluation.py          # 检测指标、结果偏移、IQR 候选、耗时与元数据
├── data/
│   ├── README.md / sources.json   # 来源、许可、引用、接收日期、SHA-256、转换方法
│   ├── raw/                       # 第三方原始文件（原样保留）
│   ├── processed/                 # 标准 UTF-8 逗号 CSV（追加 record_id，不提前清洗）
│   ├── demo/                      # 合成演示数据与 injected_truth.json
│   └── injected/                  # 75 个污染 CSV + 同名 truth（5 类型×3 比例×5 种子）
├── configs/datasets/              # penguins.json、student_mat.json（真实）；demo_injected.json（合成注入演示）
├── notebooks/evaluation.ipynb     # 由真实运行结果生成表与图的评测 Notebook
├── evaluation/                    # results.csv、detection_metrics.csv、timings.csv 等
└── tests/                         # 单元、边界、报告、数据准备、污染、评测测试
```

<a id="install"></a>
## 4. 安装、数据准备与启动

### 4.1 环境要求

- **Python 3.11**（`pyproject.toml`：`requires-python = ">=3.11,<3.12"`）。
  如果系统默认 `python` 是 3.12 等其他版本，请用 `py -3.11` 或明确的 Python 3.11
  可执行文件创建虚拟环境。
- 首次安装依赖时需要访问 PyPI（或你的本地镜像）；应用运行、测试与评测本身**不
  依赖网络**。
- Git 仅协作时需要。Windows PowerShell 与 macOS/Linux 命令任选其一。

本次本机验收环境（Windows）实际使用 Python 3.11.9，以及以下实际安装版本（来自
实际验证环境，非人为编造）：pandas 2.3.3、numpy 2.4.6、Streamlit 1.69.0、
Plotly 6.9.0、Jinja2 3.1.6、icontract 2.7.3、pytest 9.2.0、coverage 7.18.0。

仓库**已提供** [`requirements-lock.txt`](../requirements-lock.txt)：由该成功安装环境用
`pip freeze --exclude-editable` 生成，文件头注明 CPython 3.11.9 / Windows 10
（AMD64），包含运行时与 `[dev]` 测试/Notebook 依赖（可编辑项目本身按本文命令
单独安装）。常规安装仍以 `pyproject.toml` 的 `.[dev]` 为准；锁定文件用于记录本次
验收实际使用的完整依赖版本，二者不互相替代。

### 4.2 创建虚拟环境并安装（Windows PowerShell）

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

若 PowerShell 阻止激活脚本，无需修改系统执行策略，直接调用虚拟环境解释器：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

### 4.3 创建虚拟环境并安装（macOS / Linux）

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

`.[dev]` 安装运行时依赖与 pytest、coverage、Jupyter/nbclient/nbformat/ipykernel
等开发与 Notebook 依赖。安装后可用 `python -c "import dataprism; print(dataprism.__version__)"`
确认可编辑安装可导入。

### 4.4 生成合成演示数据

```powershell
python scripts/generate_demo_data.py
python scripts/generate_demo_data.py --check
```

- 默认输出到 `data/demo/`：`clean.csv`（90 行）、`injected.csv`、
  `injected_truth.json`、`simpson.csv`（200 行）、`outlier_sensitive.csv`（14 行）。
  生成器使用**固定种子 42**；`--check` 只读校验磁盘文件是否与重新生成的字节一致，
  不写文件。CI 会运行生成与 `--check`。
- 可选 `--output-dir DIR` 改变输出目录、`--seed N` 改变种子（仅实验用；演示与
  评测预期答案基于种子 42）。演示数据已随仓库提供，但可随时重新生成。
- 实际检查（本次文档编写时运行）：
  `python scripts/generate_demo_data.py --check` 输出
  `OK: 5 demo files match deterministic regeneration (seed=42).`。

### 4.5 准备真实数据（本地优先；可选下载）

仓库已包含处理好的 `data/processed/penguins.csv`（344 行 × 9 列）与
`data/processed/student_mat.csv`（395 行 × 34 列），**仅启动应用或做评测时无需
重新准备**。如需从本地原件重建：

```powershell
# 仓库已有 data/raw 时可直接运行；否则用 --raw 指向本地原始文件
python scripts/prepare_penguins.py
python scripts/prepare_students.py

# 指定本地原件（路径换成你的实际位置；只读，不修改输入文件）
python scripts/prepare_penguins.py --raw "D:\path\to\penguins.csv"
python scripts/prepare_students.py --raw "D:\path\to\student+performance.zip"
# Student 也接受分号分隔的 student-mat.csv
python scripts/prepare_students.py --raw "D:\path\to\student-mat.csv"
```

- 两个脚本为数据追加从 1 开始的唯一 `record_id`，把 Student 的分号 CSV 转为
  UTF-8 逗号 CSV，保持记录顺序与原始值，不提前清洗；输出 `data/raw/`、
  `data/processed/`、`configs/datasets/penguins.json`、`configs/datasets/student_mat.json`、
  `data/sources.json` 与 `data/README.md`。
- 本次交付的原始文件由用户在本地提供（接收日期 2026-12-26），**不是在线下载**。
  `--download` 是显式的可选操作，会按已知 SHA-256 校验并拒绝覆盖哈希不同的已有
  文件；**本交付没有联网验证该路径**，`data/sources.json` 中 `download_verified`
  为 `false`。下载失败时若本地有可用原件会回退并警告。
- 其他选项：`--received-date YYYY-MM-DD`（本地接收日期）、`--root ROOT`（临时
  输出根目录，用于测试）、`--help`。完整来源、许可、引用、SHA-256 与转换方法见
  [data/README.md](../data/README.md)。

### 4.6 启动应用

```powershell
python -m streamlit run app.py
```

终端会显示本地地址（默认 <http://localhost:8501>）；用浏览器打开即可。按 `Ctrl+C`
停止。首次启动可能需要几秒加载依赖，期间不访问外部网络；若端口已占用，以终端
显示的实际地址为准。应用没有登录或云端服务，上传数据只在当前会话内存中处理。

### 4.7 测试与覆盖率

```powershell
python -m pytest
python -m coverage run --source=dataprism -m pytest
python -m coverage report --fail-under=80
```

- 完整测试不依赖网络或真实个人数据；真实数据准备测试读取仓库文件与本地 fixture。
  若 `evaluation/` 尚未生成，评测产物契约测试会自动跳过；生成后则会校验其结构。
- 覆盖率目标为 `dataprism` 包行覆盖率 ≥ 80%；CI 使用同一套命令。当前实际结果见
  [验证状态](#verification) 与 [docs/testing.md](testing.md)。

<a id="workflow"></a>
## 5. 五页签使用流程

推荐流程：**选数据 → 确认字段 → 体检 → 配置比较 → 执行方案 → 分层 → 导出**。

侧栏（所有页签共用）：

1. **数据源**：可上传 CSV，或选择页面内置的 8 个数据源（上传、2 个真实数据、
   3 个合成演示、2 个人工污染副本：演示 `injected.csv` 与真实数据的
   `random_missing` 5% / seed 11 副本）。上传时可选择编码（自动检测 / UTF-8 BOM /
   UTF-8 / GB18030）并填写额外缺失标记（逗号分隔；留空表示只把空字符串与纯空白
   当缺失）。
2. **全局分析配置**：分组字段、A 组标签、B 组标签、目标数值字段、分层字段
   （可不使用）、IQR 倍数、最小样本数、方向判定容差；已选字段必须通过配置校验
   才可执行。
3. **参与比较的方案**：默认 S0～S3 全选。
4. 点击 **执行体检与方案分析**。字段配置需要先在「数据与配置」中修改后点击
   **应用字段配置** 才会生效。

五个页签：

| 页签 | 主要操作 | 展示内容 |
| --- | --- | --- |
| 数据与配置 | 选择数据源/上传；编辑字段类型与范围并应用 | 文件信息（名称、行数、列数、编码、SHA-256）；原始字符串前 100 行预览；字段配置编辑器；配置校验结果 |
| 数据体检 | 查看或重新执行体检（“重新执行体检与方案分析”） | 问题对象数与严重级别计数；每列缺失率条形图；按规则筛选；各问题说明、参数、`row_id` 预览（前 100 条）；完整结果由分析对象/导出承载 |
| 方案对比 | 执行后查看；选择方案查看箱线图与审计 | 方案统计表（状态、原因、有效样本数、均值、中位数、标准差、均值差、方向、低样本）；敏感性提示与可计算/不可计算/低样本方案数、差值范围；带零参考线的均值差图；所选方案处理后 A/B 目标箱线图；逐步审计（操作、状态、前后行数、参数、删除/修改预览） |
| 分层分析 | 选择一个方案（默认 S0）并点击“运行分层分析” | 该方案全部记录总体 vs 匹配样本范围总体（含被排除的缺失分层记录数）；完整反转提示或未满足条件的说明；各层样本、均值差、方向、A/B 构成占比、低样本；分层均值差图与构成堆叠图 |
| 报告与导出 | 查看配置摘要；按需勾选逐行审计；下载 | 自包含 HTML 报告；JSON 分析记录；各方案统计 CSV。配置摘要含文件、SHA-256、编码、缺失标记、生成时间（UTC）、版本、字段与比较配置、已运行方案与分层状态 |

**旧结果失效**：数据文件、CSV 选项、字段配置、比较配置、所选方案或应用版本任一
变化，会话中的旧结果即不再作为当前结果显示，侧栏提示“数据或配置已变化，旧分析
结果已失效，请重新执行分析”；重新执行后需重新运行分层分析。切换“要分层分析的
方案”而未重跑时，页面会提示当前展示的分层结果属于旧方案。旧的统计不会残留为当前
结论。

数据源标签：真实数据（Palmer Penguins / Student Performance）、合成数据
（clean / simpson / outlier_sensitive）、人工污染副本（injected）、用户上传，在
页面顶部与报告区有明确标注（详见 [数据来源](#data)）。

<a id="methods"></a>
## 6. 四方案、质量规则与统计口径

完整推导、参数与边界见 [docs/methods.md](methods.md)；本节给出使用与核对
所需的精确定义。

### 6.1 四个预设处理方案（固定顺序 S0 → S1 → S2 → S3）

每个方案都从**同一份 `typed_df` 独立开始**，不能把前一方案的处理结果传给下一
方案；共同第一步是保留 A/B 两组的记录并记录被排除的 `row_id`。体检始终针对完整
上传数据，不因方案保留 A/B 而改变。

| ID | 名称 | 按顺序执行 |
| --- | --- | --- |
| `S0` | 基准方案 | 保留 A/B 两组 → 不修改目标值 → 统计时跳过不可用目标值 |
| `S1` | 缺失处理 | 保留 A/B 两组 → 删除目标数值不可用（缺失、转换失败、非有限）的记录 → 统计 |
| `S2` | 去重与过滤 | 保留 A/B 两组 → 删除完全重复记录（按原始完整字段，保留首条）→ 删除目标数值不可用的记录 → 在剩余 A/B **合并**数据上计算 IQR 并过滤候选异常 |
| `S3` | 中位数填补 | 保留 A/B 两组 → 删除完全重复记录（按原始完整字段，保留首条）→ 用去重后 A/B **合并**目标列的全局中位数填补不可用目标值 → 统计；**不过滤**异常值 |

- 去重使用 `raw_df` 的原始完整字段（忽略 `row_id`），`keep="first"`；`record_id`
  若作为输入字段参与比较；主键重复不自动删除。
- S2 的 IQR 边界在去重、删除无效目标之后、A/B 合并数据上计算（不分组）；边界
  为 `Q1 − iqr_multiplier × IQR` 与 `Q3 + iqr_multiplier × IQR`，保留闭区间内
  的值。有效样本 `n<4`、IQR=0（或非有限/边界溢出）时**跳过过滤**并在审计中记
  `status="skipped"` 与原因；不能视为成功过滤。边界值保留。
- S3 的中位数在去重后、A/B 合并的目标列上计算，不分组；每个被填补单元格记录
  `row_id`、列、修改前/后值与原因。若没有有效目标值，则跳过填补、统计为
  `insufficient_data`，不填造数值。
- 审计每步记录操作名、状态（`applied`/`skipped`）、处理前后行数、删除
  `row_id`、修改单元格清单与参数；S2 记录 Q1/Q3/边界/乘数，S3 记录填补值与
  数量。跳过步骤不改变行数。
- **S0 与 S1 的有效均值通常相同**，这是正确结果：S0 在统计时跳过无效目标，S1
  先删除无效目标；区别在行数和有效样本数。不人为制造均值差。

### 6.2 质量规则、分母与跳过

质量检查在**完整上传数据**上执行；`conversion_failure` 由 `apply_schema` 返回，
其余六类（含范围检查）由 `inspect_dataset` 返回，最终列表为两者相加。比例一律为
`count / denominator`；**分母为 0 时比例不可计算（`None`，页面显示“不可计算”），
不写成 0% 或 100%**。

| rule_id | 规则 | 分子 / 分母 | 跳过或边界 |
| --- | --- | --- | --- |
| `missing` | 原始缺失 | 该列缺失数 / 总记录数；每列都输出（含零缺失列） | 分母为 0 → 比例 `None` |
| `duplicate_row` | 完全重复行 | `duplicated(keep="first")` 的后继重复行数 / 总记录数 | 忽略 `row_id`，比较原始全部字段；保留首条 |
| `duplicate_key` | 主键重复 | 参与重复的全部记录数（含首条）/ 该 ID 列非缺失数 | 每个 `id` 列分别检查；只对非缺失 ID；无 ID 列或全列无有效 ID → `skipped` info |
| `conversion_failure` | 类型转换失败 | 原始非缺失但转换后不可用数 / 该列原始非缺失数 | 与原始缺失分开，不重叠；±∞ 也记为不可用；对每个 numeric/datetime 列输出（含零失败） |
| `iqr_candidate` | IQR 候选异常 | 严格越界数值数 / 该列有限有效数值数 | 质量检查固定 1.5×IQR（线性插值）；`n<4`、IQR=0 或边界非有限 → 不标记，`skipped` info 记录原因与 n/Q1/Q3/IQR；边界值保留 |
| `range_violation` | 范围违反 | 闭区间 `[minimum, maximum]` 外的有限数值数 / 该列有限有效数值数 | 仅对配置了边界的数值列；只报告，**不自动修复**、不在方案中自动删除 |
| `category_distribution` | 类别分布 | 非缺失记录数（`count` 不是问题数）/ 总记录数 | 每列一个 `info`；完整类别计数在 `parameters.categories`；仅陈述事实，不断言不公平或错误 |

补充：IQR 是**候选**，不是错误真值；S2 使用页面的 `iqr_multiplier`（默认 1.5，
可调），质量检查固定 1.5。类别分布图最多显示前 20 类（数量降序、标签升序打破
平局），其余合并为“其他”，完整计数保留在参数中。命中问题/转换失败为
`warning`，零命中、跳过与类别分布为 `info`。`row_ids` 在结果对象中完整保留，
页面只预览前 100 条；默认导出不包含逐行 `row_ids`。

### 6.3 统计方向、低样本与不可计算

- 对每组输出 `total_rows`（含目标无效行）、`valid_n`（有限目标值数）、均值、
  中位数与样本标准差（`ddof=1`；`valid_n < 2` 时 `std=None`）。
- `difference = mean(A) − mean(B)`。`difference > zero_tolerance` → A 较高
  （`a_higher`）；`< −zero_tolerance` → B 较高（`b_higher`）；其余（含等于容差）
  → 近似相同（`approximately_equal`）。容差在方案敏感性、相对基准反转、分层
  完全反转中复用同一 `zero_tolerance`。
- 任一组**没有有效目标值** → `status="insufficient_data"`，`difference` 与
  `direction` 为 `None`，保留各组描述统计与原因。
- 任一组 `valid_n < min_group_n` → `low_sample=True` 提示，但**仍可计算并展示**
  描述性统计；低样本不等于不可计算。低样本方案单独列出，可与不可计算重叠。
- 不计算 p 值、置信区间或效应量，不输出“显著/不显著”；不默认使用百分比变化
  （基准接近零时会误导）。

**跨方案敏感性**（只覆盖实际运行的方案）：

- `calculable_ids`：状态可计算且差值有限的方案；`incalculable_ids`：其余方案，
  保留不删除；`low_sample_ids`：所有被标记低样本的方案。
- `direction_reversed`：可计算方案中同时存在严格正差（`> tolerance`）与严格
  负差（`< −tolerance`）。
- `reversed_vs_baseline_ids`：仅当 S0 可计算且差值严格超出容差时，列出与 S0
  严格反向的方案；S0 近似相等或不可计算时为空。
- `difference_min` / `difference_max`：所有可计算方案差值的最小/最大值；无可计算
  方案时为 `None`。提示明确“仅覆盖已运行方案”，不是因果或显著性结论。

### 6.4 分层：匹配样本范围与完整方向反转

分层分析针对**一个选定方案**的 `processed_df`，要求设置了 `stratum_col`。同时
给出：

1. `overall`：该方案全部 A/B 记录（含分层字段缺失者）；
2. `matched_overall`：排除分层字段缺失后的 A/B 记录；
3. `strata`：匹配范围内按层标签（字符串、去首尾空白、排序）的各层比较。

分层字段为 `NaN`、空字符串或纯空白的记录被排除，其 `row_id` 记入
`excluded_missing_row_ids` 并显示数量。某层缺一组时仍保留该层并标注不可比较。
构成占比 `a_share` = 该层 A 有效样本数 ÷ 匹配总体 A 有效样本数，`b_share` 同理；
分母为 0 时为 `None`；非零时各组层占比之和为 1。构成图使用这两个占比。

**完整方向反转**依据 `matched_overall`（**不**用含缺失分层的 `overall`）判断，
以下条件必须**全部**成立：

1. 匹配总体可计算、差值有限且**严格超出容差**（`a_higher` 或 `b_higher`，不是
   近似相同）；
2. 至少有一个观察层；
3. 每一个观察层都可比较、达到最小样本量（`low_sample=False`），且差值方向严格
   与匹配总体相反（总体 `a_higher` → 每层 `b_higher`；反之亦然）。

任一层缺组、低样本、零差（在容差内）或与总体同向，均不触发完整反转；页面列出
不可比较层/低样本层并说明未满足条件。反转只描述当前方案与分层下的数据现象，
**不作因果解释**。

<a id="data"></a>
## 7. 数据来源与三类数据

页面会明确区分三类数据，并在文件信息与报告导出区显示来源标签：

| 标签 | 含义 | 文件示例 |
| --- | --- | --- |
| **合成数据**（synthetic） | 固定种子 42 生成，用于已知答案验证与教学演示；不是真实人群数据 | `data/demo/clean.csv`、`simpson.csv`、`outlier_sensitive.csv` |
| **真实数据**（real） | 公开发布的研究/课程数据集，只做格式转换与追加 `record_id`，不提前清洗 | `data/processed/penguins.csv`、`data/processed/student_mat.csv` |
| **人工污染副本**（injected） | 人工注入单一类型问题（`demo/injected.csv` 是在合成 clean 上注入的演示副本；正式实验在真实数据上注入）；**不代表真实采集过程或自然发现** | 页面示例：`data/injected/student_mat__random_missing__p0.05__seed11.csv`；全部 `data/injected/*.csv`、`data/demo/injected.csv` |

合成演示（当前生成器实际输出，可用 `--check` 复核）：

- `clean.csv`：90 行，双组、三层、无预设质量问题；均值 A=78、B=70，IQR 候选 0。
- `injected.csv`：92 行，在 clean 基础上注入 9 次已知操作（缺失 5 行、非法数值 2
  行、整行复制追加 2 行）；配套 `injected_truth.json` 记录操作、输出位置与精确
  `row_id` 期望集合。这是混合类型的**演示副本**；正式实验不做混合污染。页面为该
  演示源使用 `configs/datasets/demo_injected.json` 显式把 `record_id` 标为 `id`
  （否则通用推断在 ID 不再唯一时会保守建议 `categorical`），以便展示被复制的
  `record_id` 触发 `duplicate_key`，并与 truth 的期望集合核对。
- `simpson.csv`：200 行辛普森教学案例；总体 A=88、B=77（差 11），两个年级层内
  均为 A−B=−5。
- `outlier_sensitive.csv`：14 行异常值敏感案例；S0 的 A−B 约为 127.143（A 较高），
  S2 过滤唯一候选后 A−B=−10（B 较高），合并 IQR=10。用于验证方向反转。
- 已知答案由 `tests/` 与 Notebook 中的实际运行核对；合成案例不用于推断现实。

真实数据（详细来源、许可、引用、接收与哈希、转换方法见 [data/README.md](../data/README.md)
与 [data/sources.json](../data/sources.json)）：

| 数据集 | 使用范围 | 记录数（含 `record_id` 列） | 许可 |
| --- | --- | ---: | --- |
| Palmer Penguins（简化 `penguins` 表，8 源字段） | 真实缺失值演示；比较 `sex` 的 `male`/`female` 的 `body_mass_g`，按 `species` 分层；`NA` 由专属配置声明为缺失 | 344 行 × 9 列 | CC0-1.0 |
| UCI Student Performance（数学 `student-mat.csv`，33 源字段） | 真实数据演示与污染实验基础；比较 `school` 的 `GP`/`MS` 的 `G3`（范围 0～20，零分合法），按 `address` 分层 | 395 行 × 34 列 | CC-BY-4.0 |

- 来源页面：<https://allisonhorst.github.io/palmerpenguins/>；
  <https://archive.ics.uci.edu/dataset/320/student+performance>。
- 引用：Horst AM, Hill AP, Gorman KB (2020). *palmerpenguins: Palmer Archipelago
  (Antarctica) penguin data*. R package. doi:10.5281/zenodo.3960218；
  P. Cortez and A. Silva. *Using Data Mining to Predict Secondary School Student
  Performance*. Proceedings of 5th FUBUTEC 2008, pp. 5–12, Porto, Portugal, 2008。
- **接收方式与日期**：原始文件由用户在本地提供，接收日期 2026-12-26；
  `retrieval_method = local_user_supplied_file`，`download_verified = false`。
  **这不是在线下载记录**；`--download` 路径未联网验证。
- **SHA-256（由实际文件计算，完整记录见 [data/sources.json](../data/sources.json)）**：

  | 文件 | SHA-256 |
  | --- | --- |
  | `data/raw/penguins.csv` | `f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93` |
  | `data/processed/penguins.csv` | `2ab43189e0ea7dde681b2050881fa09c4963d4ac79f9d3d6fafb8a032d61d8e7` |
  | `data/raw/student-mat.csv` | `e47f9ee225e1ee6e69b7564e6dac7123e80b8486677fe111f351964cef5dec80` |
  | `data/raw/student+performance.zip` | `82ae9d66437b9808df42e8c89d2bb179c46e9cfbcf06f38abc1d20b3b747e177` |
  | `data/processed/student_mat.csv` | `7863291d9db2166684630c5a0efefa2e6aa7c2f85e4bdfe40db207ff519db390` |

- 转换：Penguins 原样追加 `record_id`，保留 `NA` 字符串，不改写其他值；Student
  从 zip 链内存解压、按分号解析后追加 `record_id` 并重写为 UTF-8 逗号 CSV，不
  拼接葡萄牙语表，不删除零分，不提前清洗。完整转换方法、archive 链与引用见
  [data/README.md](../data/README.md)。
- **UCI Adult 未纳入第一版**（仅列为可选，未下载、未验证）；真实数据不保证方向
  反转；“参考数据”不是绝对真值。人工污染实验详见下一节。

<a id="evaluation"></a>
## 8. 评测与复现

### 8.1 实验设计

评测以 `data/processed/student_mat.csv` 为参考（未注入人工错误），正式实验使用
**5 种单一污染类型 × 3 个名义比例 × 5 个随机种子 = 75 个污染文件**；比例为
`1% / 5% / 10%`，种子为 `11 / 22 / 33 / 44 / 55`。每种污染单独生成，不做混合污染。
`scripts/inject_quality_issues.py` 生成 `data/injected/` 下的 CSV 与同名
`.truth.json`；`scripts/run_evaluation.py` 在 `data/injected` 缺失或过期时可自动
调用注入器（`--no-inject` 禁止并直接报错）。

污染类型：随机缺失（`random_missing`）、完全重复（`duplicate_rows`）、类型错误
（`type_error`，将 `G3` 置为 `unknown`）、范围错误（`range_error`，将 `G3` 置为
`200`）、选择性缺失（`selective_missing`，只从 GP 组原始 `G3` 低于该组中位数的
记录中抽取）。每个组合的抽样数为 `max(1, floor(p × N_eligible))`；实际比例、操作
清单、源 `record_id`、输出位置、原值/新值、基线/注入增量/最终期望 `row_id` 集合
都写入 truth。`record_id` 随重复记录复制，通用导入器给追加副本分配新的 `row_id`。

### 8.2 指标与空分母

- **问题检测**：按规则（必要时含列）把系统在最终污染文件上报出的 `row_id` 集合
  与注入增量真值比较，计算 TP、FP、FN、precision = TP/(TP+FP)、recall =
  TP/(TP+FN)。真值取 `injected_rule_row_ids`；`baseline_rule_row_ids` 中原数据已有
  的问题不计 FP，也不进入预测分母。**无预测时 precision=null，无真值时
  recall=null**，不写成 100%。IQR 候选不是人工错误真值，不参与 precision/recall，
  单独记录在 `evaluation/iqr_candidates.csv`。
- **处理结果偏移**：每个污染文件运行 S0～S3，并与**同一方案**的未污染参考结果
  比较：`absolute_deviation = abs(difference_processed − difference_reference)`、
  方向是否改变（按同一容差的方向类别）、有效样本、组均值、删除/填补/IQR 过滤
  数量、低样本或不可计算状态。任一侧不可计算时偏移与方向变化为空，状态行保留，
  不静默删除。范围错误只检查、不自动修复，其影响如实体现在偏移里；不能把“检出
  好”理解为“偏差已恢复”或“处理后更好”。
- 注意：IQR 过滤可能删除真实极端值，中位数填补会改变分布；这些都不是“修复
  真值”。真实数据样本有限、只取数学子集与当前配置，结论不外推到其他人群/科目。

### 8.3 运行评测

```powershell
# 完整运行：生成/校验注入器（必要时）、参考 + 75 污染文件 × S0–S3、检测指标、
# IQR 候选、1k/10k/100k 行计时与 run_metadata
python scripts/run_evaluation.py

# 可选：跳过计时基准（不写 timings.csv；其余产物照常生成）；重新指定重复次数
python scripts/run_evaluation.py --skip-timing
python scripts/run_evaluation.py --timing-repeats 3

# 其他选项：--output-dir DIR、--no-inject；用 --help 查看说明
python scripts/run_evaluation.py --help
```

默认产物（完整运行时）在 `evaluation/`：`results.csv`、`detection_metrics.csv`、
`iqr_candidates.csv`、`timings.csv`、`run_metadata.json`；逐列口径、复现校验与
限制摘要见 [验收记录](acceptance.md) 与 [评测结果](../evaluation/results.csv)。本次实际完整运行生成
`results.csv` 304 行（参考 4 行 + 75×4）、`detection_metrics.csv` 380 行（76 个
文件 × 5 个规则键）、`iqr_candidates.csv` 76 行、`timings.csv` 9 行；**实际数字与
耗时以最终重跑后的 `evaluation/` 产物与 Notebook 输出为准**（见
[验证状态](#verification)），本指南不写死未经验证的实验结论。耗时只测核心流水线
`load_csv → apply_schema → validate_config → inspect_dataset → 4×run_scenario →
summarize_sensitivity → analyze_strata(S0)`；合成表与 CSV 字节构造、导入模块等
不计时。输入 1,000 / 10,000 / 100,000 行，每种规模重复 3 次，报告中位数并保留
单次值；环境、依赖与步骤定义记在 `evaluation/run_metadata.json` 与 Notebook 中。
不设跨机器硬性耗时阈值。

### 8.4 Notebook 重新执行

`notebooks/evaluation.ipynb` 只从真实运行产物与真实函数调用取数，不手写“实验
通过”数字；保存的输出由实际执行产生。完整运行评测后，在仓库根目录重新执行并
原地保存：

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/evaluation.ipynb
```

（等价地，可在 Jupyter 中打开 Notebook 并 Restart & Run All；执行需要已安装
`.[dev]` 的 Jupyter/nbclient/ipykernel。若只想检查而不改写文件，可去掉
`--inplace` 并指定 `--output`。）Notebook 读取 `evaluation/` 与 `data/` 的现有
产物，不联网、不重新抽样；其结果与耗时属于验证环境，不要求其他电脑一致。

lead 于 23:43:24 用上面的 `nbconvert --execute --inplace` 命令真实执行并原地保存
输出（7.3 s；779,522 bytes；39 个单元、27 个代码单元、`execution_count` 1～27、
输出 95 项、0 个 error）。文档编写者另在**临时副本**上用同一 nbconvert 命令复跑
成功（exit 0，约 8.4 s，未改写仓库内 Notebook）；Notebook 自检显示全部单元格
执行完成、产物哈希一致。实际状态以 [验证状态](#verification) 与
`evaluation/run_metadata.json` 为准。

<a id="export"></a>
## 9. 导出、离线与安全边界

- **HTML 报告**（`<输入文件名主干>_dataprism_report.html`）：自包含、可断网打开；
  Plotly JS 从已安装的 plotly 包内联一次，不引用 CDN。Jinja2 自动转义上传字段名
  与文本；仅可信库生成的图表片段可作为安全 HTML。报告含版本、UTC 生成时间、
  文件 SHA-256、CSV 选项、字段配置、问题摘要、各方案审计与统计、敏感性、分层
  （若有）、方法与限制。默认不输出逐行审计，也不含完整原始表/处理后表。
- **JSON 分析记录**（`<输入文件名主干>_dataprism_analysis.json`）：严格合法 JSON
  （`allow_nan=False`）；numpy/pandas/时间标量显式转换；无条件将非有限浮点转为
  `null` 并在 `serialization.nonfinite_values_to_null` 记录数量；时间为 UTC ISO
  字符串。始终含版本、`generated_at`、SHA-256、维度、配置、问题、方案审计
  （操作/参数/行数/删除与修改数量）、统计、敏感性、可选分层、方法与限制。
  **默认不导出** `processed_df`、完整原始表、`QualityIssue.row_ids`、
  `AuditStep.removed_row_ids`、`CellChange` 明细与 `excluded_missing_row_ids`；
  只保留聚合计数。**逐行审计是显式 opt-in**：在「报告与导出」勾选
  “JSON 中导出逐行审计明细（removed_row_ids / 单元格修改；可能包含原始内容）”
  后，额外写出 `row_ids`、`removed_row_ids`、`changes`（`row_id`/`column`/
  `before`/`after`/`reason`）与分层排除的 `row_id`。这些明细可能包含原始内容，
  请谨慎分享；任何模式都不导出完整原始表。
- **统计 CSV**（`<输入文件名主干>_dataprism_statistics.csv`）：UTF-8 BOM；
  固定列 `scenario_id, scenario_name, status, reason, n_a, n_b, mean_a, mean_b,
  difference, direction, low_sample`；不可计算方案保留行、数值空单元格；
  `low_sample` 为 `true`/`false`。文本单元格若以 `=`、`+`、`-`、`@` 开头（含前导
  空白/控制字符）前加单引号防电子表格公式注入；数值保持数值。
- 上传数据只在当前会话内存中处理；不写回原始文件、不提交到 Git、不发送到外部
  服务。应用不执行用户代码或表达式；`row_id` 保留列名被拒绝；文件最大 20 MiB /
  100,000 行 / 100 列。异常只显示可操作的中文错误信息，不展示无关堆栈。
- 详细契约与实现边界见 [docs/methods.md](methods.md#reporting) 与
  [docs/architecture.md](architecture.md)。

<a id="testing"></a>
## 10. 测试与 CI

- **本地**：`python -m pytest`；覆盖率命令见 [4.7](#install)。测试分为模型/统计/
  方案/敏感性/分层、导入/类型/质量、图表/UI 状态键、报告/序列化、真实数据准备、
  合成数据/污染真值、评测指标/计时等；不联网、不使用真实个人数据。测试矩阵与
  未验证项见 [docs/testing.md](testing.md)。
- **页面流程（AppTest）**：`tests/test_app_flow.py` 用 Streamlit `AppTest`（非浏览器）
  覆盖欢迎页、Simpson/异常值全流程、真实与人工污染标签、HTML/JSON/CSV 下载按钮、
  配置/方案子集/上传文件替换后的旧结果失效与重跑，以及 `file_uploader.set_value`
  真实上传合法 CSV 与重复表头友好错误（5 passed）。仍没有真实浏览器 E2E。
- **CI**：[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) 在 `push` 到
  `main`、Pull Request 与手动触发时运行，主作业为 `ubuntu-latest` + Python 3.11：
  1. `actions/checkout`、`actions/setup-python`（3.11，pip 缓存）；
  2. `python -m pip install -e ".[dev]"`；
  3. `python scripts/generate_demo_data.py` → `python scripts/generate_demo_data.py --check`
     → `git diff --exit-code -- data/demo`（校验演示数据可复现/幂等、提交内容与
     生成结果一致）；
  4. `python -m coverage run --source=dataprism -m pytest` →
     `python -m coverage report --fail-under=80`；上传覆盖率报告。
- CI **不下载真实数据、不联网获取数据、不重跑评测 Notebook/完整评测**（评测耗时
  项本地验证，见 [docs/testing.md](testing.md)）；只使用仓库内数据与测试
  fixture。Windows CI 未配置；是否在 GitHub 远端实际通过以 Actions 页面为准
  （本交付未验证远端运行，见 [验证状态](#verification)）。
- 若 `evaluation/` 产物未生成，产物契约测试自动跳过；生成后测试会校验 304 行
  results、380 行 detection 等结构与不变量。

<a id="verification"></a>
## 11. 验证状态

> 下表只记录**实际运行过**的检查及结果；未运行的明确写“未验证”。以下为 lead 在
> 冻结版本上的最终验收（2026-12-26）与文档编写者的交叉核对；详细证据、分模块覆盖率
> 与测试矩阵见 [docs/testing.md](testing.md#verification)。当前分支为
> `feature/integration-reporting-data`，功能分支已推送到 origin；未创建 PR，因此
> 没有可核验的远端审查/Actions 记录。

| 检查项 | 状态 | 说明 / 结果 |
| --- | --- | --- |
| 环境安装（Windows，Python 3.11.9，`.venv`，`pip install -e ".[dev]"`） | 已实际运行 | 实际依赖版本见 [4.1](#install)；本机新建 `.venv` 安装成功 |
| 脚本 `--help`（`generate_demo_data.py`、`prepare_penguins.py`、`prepare_students.py`、`run_evaluation.py`） | 已实际运行 | 文档命令与选项按实际 help 校对 |
| `python scripts/generate_demo_data.py --check` | 已实际运行（文档编写时） | `OK: 5 demo files match deterministic regeneration (seed=42).` |
| 两个真实数据准备脚本（临时 `--root` + `--raw` 本地文件） | 已实际运行（文档编写时） | 生成 344/395 条记录、处理后哈希与 `data/README.md` 一致；未改动仓库数据 |
| 完整 pytest（冻结版最终验收） | 已实际运行 | **310 passed, 106 subtests, 0 failed, 0 skipped, exit 0**；lead 最终完整运行（含 coverage）用时 37.01 s；文档编写者独立复核同为 310 passed / 106 subtests、TOTAL 90% |
| coverage + `--fail-under=80` | 已实际运行 | **TOTAL 90%（1836 stmts，184 miss），exit 0**；分模块覆盖率见 [docs/testing.md](testing.md#verification) |
| 评测（最终重跑 15:43:14Z） | 已实际运行 | 75 注入 reused；304 results / 380 detection / 76 IQR / 9 timings；ok 304；direction_changed 15；low_sample 0；基线不一致 0；repro `all_identical=True`；timings 中位数 **0.0173 / 0.0756 / 0.8123 s** |
| Notebook | 已实际运行 | 23:43:24 `nbconvert ... --execute --inplace`（7.3 s）：39 cells / 27 code / 95 outputs / 0 errors；779,522 bytes |
| Streamlit AppTest | 已实际运行 | **5 passed**（5.50 s）、0 exception：欢迎页、Simpson 全流程、异常值反转、下载控件、真实/污染标签、`demo_injected` truth 对账；真实 `file_uploader.set_value` 上传合法 CSV → 字段推断 → 执行 → 导出 → 同一控件替换文件触发旧结果失效 → 重跑（新 A 均值 95/6≈15.8333）；重复表头仅显示友好错误、无下载按钮；配置变化/方案子集失效亦已覆盖 |
| Streamlit 服务启动 | 已实际运行（文档编写者） | `python -m streamlit run app.py` 路径以 headless + 8765 端口启动：health 200 `ok`、首页 200；检查后已停止进程。未做真实浏览器逐页人工 E2E |
| GitHub Actions 远端运行（`ubuntu-latest`） | **未验证** | 仅本地用 PyYAML 校验 YAML 语法；没有远端 Actions 运行记录 |
| 真实在线 `--download`（两个准备脚本） | **未验证** | 默认关闭；本地文件均来自用户提供，`download_verified=false` |
| 真实 GitHub 远端 PR / 审查 / Actions | **未验证** | 功能分支 `feature/integration-reporting-data` 已推送；未创建 PR、未进行审查、未运行远端 Actions；不伪造五人记录 |
| 跨机器耗时 / 其他 OS / 其他硬件 | **未验证** | 耗时只代表验证机器（Windows 10 AMD64 + Python 3.11.9）；CI 仅 Ubuntu 且未实跑 |
| 新环境 / 另一台机器重装 | **未验证** | 本机新建 `.venv` 安装成功；未在第二台机器或其他 OS 重做 |
| UCI Adult、混合污染、云端/认证/多用户 | 第一版未实现 | 见 [范围与已知限制](#scope) |

<a id="contributing"></a>
## 12. 贡献与协作

五人按成员 A～E 角色分工、交叉审查，详细约定、分支/提交/PR/审查/Issue 流程、
测试与生成物更新规则、数据伦理见 [CONTRIBUTING.md](../CONTRIBUTING.md)。简要流程：

```text
Issue 明确验收 → 从最新 main 建 feature 分支 → 开发并运行相关测试
→ commit/push → 创建 PR（说明实现、验证、限制、关联 Issue）
→ 至少一名其他成员审查 → CI 通过 → 合并 main → 其他人同步 main
```

- 角色与主责：A 方案/敏感性；B 导入/类型/质量与真实数据准备；C 统计/分层；
  D 页面/图表；E 报告/序列化/演示与污染数据/评测/CI 文档。`models.py` 与
  [docs/接口约定.md](接口约定.md) 是共享契约，修改先提共享接口 PR 并同步
  下游；核心模块不导入 Streamlit，页面不重复实现统计。
- 提交前运行相关测试；合并前运行完整测试与覆盖率；生成物由脚本重新生成并一起
  提交，不手改数字；不提交 `.venv`、`.coverage`、密钥、真实个人隐私或未授权数据。
- **实际协作记录**：本地工作区只能确认仓库已有历史与本地产物，不能确认 GitHub
  远端的 Push/PR/Review 是否完成；因此本指南不声称“五人 PR/审查记录已齐全”。
  请以真实 GitHub Issue/PR/Actions 页面为准。

<a id="license"></a>
## 13. 许可与引用

- **项目代码**：MIT License，版权归 `xiaoxiang66966`（见 [LICENSE](../LICENSE)，
  年份 2026）。保留原版权人；第三方数据许可**不在** MIT 覆盖范围内。
- **Palmer Penguins（简化表）**：CC0-1.0；引用 Horst AM, Hill AP, Gorman KB
  (2020), doi:10.5281/zenodo.3960218；来源
  <https://allisonhorst.github.io/palmerpenguins/>。
- **UCI Student Performance（数学）**：CC-BY-4.0；引用 P. Cortez and A. Silva
  (2008)，Proceedings of 5th FUBUTEC 2008；来源
  <https://archive.ics.uci.edu/dataset/320/student+performance>。
- 再分发第三方数据时请保留相应署名与许可；许可以来源页面为准。完整来源、哈希、
  引用与转换记录见 [data/README.md](../data/README.md) 与
  [data/sources.json](../data/sources.json)。
- 课程项目成员（原始仓库 README 记录）：王睿祥、张丁鉴、王斯民、杨婧、吴琪。
  模块分工角色与交叉审查安排见 [CONTRIBUTING.md](../CONTRIBUTING.md)；具体贡献以
  真实 GitHub 历史为准。
