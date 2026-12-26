# DataPrism v0.1.0 阶段交付与最终验收记录

> 本文件由集成负责人（lead）在代码、数据、测试、评测和 Notebook 冻结后编写，
> 只记录**实际执行过**的命令与结果；未执行或依赖远端环境的项目在文末单列。
> 记录日期：2026-12-26（Asia/Shanghai）；工作分支：
> `feature/integration-reporting-data`（从 `main` 创建，未直接修改 `main`）。
> 实现决策与文档歧义的最小假设见 [docs/assumptions.md](assumptions.md)。

## 0. 最终环境与版本

- 解释器：CPython **3.11.9**（本机新安装的 Windows x64 解释器；仓库根新建 `.venv`）。
- 安装：`python -m pip install -e ".[dev]"` 成功；`pip check` → `No broken requirements found.`
- 实际安装/验证的关键依赖：pandas 2.3.3、numpy 2.4.6、Streamlit 1.69.0、Plotly 6.9.0、
  Jinja2 3.1.6、icontract 2.7.3、pytest 9.2.0、coverage 7.18.0、Jupyter 1.1.1 /
  nbclient 0.11.0 / nbformat 5.11.1 / ipykernel 7.4.0。
- `requirements-lock.txt` 由该环境 `pip freeze --exclude-editable` 生成（119 个包），
  文件头记录 CPython 3.11.9 / Windows；editable 项目本身不写入依赖锁。
- 使用 PyPI 镜像仅为了本机安装速度；docs/guide.md 中保留常规 `pip install -e ".[dev]"` 命令。
- 最终 wheel 构建（`pip wheel --no-deps --no-build-isolation`）成功：84,648 bytes，
  18 个条目，包含 `dataprism/templates/report.html.j2`（36,731 bytes），证明模板包数据
  可由非 editable 安装获得。

## 1. 阶段 A：工程与模型（完成）

### 变更文件

- 从原 `dataprism-interface/` 暂存目录整体迁入仓库根目录（`app.py`、`src/`、`tests/`、
  `configs/`、`data/`，`接口约定.md` 移到 `docs/接口约定.md`）；删除空暂存目录，
  不保留第二份可编辑副本。目录符合开发说明第 10、20 节。
- `pyproject.toml`：setuptools src 布局、Python `>=3.11`、依赖与 dev 依赖、模板包数据、
  pytest 与 coverage 配置、MIT 元数据。
- `.gitattributes`（CSV/ZIP 禁止换行重写，保证 SHA 稳定）、`.gitignore`、
  `requirements-lock.txt`。
- `src/dataprism/models.py`：共享 dataclass/类型别名/异常；`PRESET_SCENARIOS` 固定
  S0→S3，S1 展示名统一为“缺失处理”（不改变 ID 与行为）。
- `scripts/generate_demo_data.py`、`data/demo/{clean,injected,simpson,outlier_sensitive}.csv`、
  `data/demo/injected_truth.json`、`tests/test_demo_data.py`。
- `configs/datasets/demo_injected.json`（合成污染演示的显式 schema；见阶段 D 说明）。

### 实际命令与结果

| 检查 | 命令 | 实际结果 |
| --- | --- | --- |
| 安装 | `python -m pip install -e ".[dev]"`（在 Python 3.11.9 `.venv` 中） | 成功；`pip check` 无破损依赖 |
| 演示数据确定性 | `.\.venv\Scripts\python.exe scripts\generate_demo_data.py --check` | exit 0；`OK: 5 demo files match deterministic regeneration (seed=42)` |
| 固定演示数值 | 同上脚本实际输出 | clean 90 行（mean A=78、B=70，IQR 候选 0）；injected 92 行、9 个操作；simpson 200 行、总体 A=88/B=77、层内均差 −5；outlier 14 行、S0 A−B=127.142857→S2=−10、合并 IQR=10、候选仅 row 7 |
| 演示注入真值 | 实际质量模块核对 / `pytest tests/test_demo_data.py` | `missing:score=[4,22,38,51,70]`、`conversion_failure:score=[9,58]`、`duplicate_row=[91,92]`、`duplicate_key:record_id=[12,80,91,92]` 均与 truth 一致；9 个操作不重叠 |
| 模板打包 | wheel 构建并解包检查 | wheel 84,648 bytes；模板包含且可读 |

**A 剩余任务**：无内部阻塞。真实在线下载、远端 CI/PR 见第 5 节未验证项。

## 2. 阶段 B：核心功能（完成）

### 变更文件

- `src/dataprism/io.py`：编码自动顺序与手动编码、20 MiB/100,000 行/100 列上限、
  原始表头空/重名/保留 `row_id` 列校验、引号内逗号与换行、缺失归一化、稳定
  `row_id` 索引、原始字符串 `raw_df`、错误用 `DatasetValidationError`。
- `src/dataprism/schema.py`：`infer_schema` 保守建议、`apply_schema` 类型转换
  （numeric `Float64`、categorical/id 字符串、datetime ISO 字符串、ignore 原样）、
  仅返回 `conversion_failure`、`validate_config` 完整角色/标签/边界/参数校验。
- `src/dataprism/quality.py`：missing（每列含零缺失）、duplicate_row、duplicate_key
  （每个 `id` 列，或无 ID 的 skipped info）、iqr_candidate（线性分位、n<4 或 IQR=0
  的 skipped 原因）、category_distribution（完整类别 + 前 20 类/其他展示参数）、
  range_violation（闭区间、只对有界数值列）。
- `src/dataprism/scenarios.py`：四方案从同一 `typed_df` 独立执行，固定顺序与审计；
  S2 去重→删无效→合并 A/B IQR；S3 去重→合并中位数填补；输入不修改，IQR 不可用
  时 skipped；审计含边界/填补值/删除列表/修改清单；icontract 输出约束。
- `src/dataprism/statistics.py`：有效样本、均值/中位数/样本标准差、容忍度方向、
  不可计算/低样本；共享 `direction_from_difference` 的 icontract 约束。
- `src/dataprism/sensitivity.py`：可计算/不可计算/低样本独立列出、方向反转、
  相对 S0 反转、差值范围、覆盖已运行方案的中文提示。
- `src/dataprism/stratification.py`：总体（全部记录）、匹配总体（缺分层排除）、
  各层比较、A/B 有效样本层级占比、缺组/低样本/零差层/容差处理、严格完整反转；
  提示中明确列出不可比较层与低样本层。
- 测试：`tests/test_io.py`（37）、`test_schema.py`（36）、`test_quality.py`（37）、
  `test_scenarios.py`、`test_statistics.py`、`test_sensitivity.py`、
  `test_stratification.py`、`test_core_edge_cases.py`、`test_models.py`、
  `test_quality_contract.py`、`test_app_flow.py`、`test_charts.py` 等。

### 关键边界与独立核对

- 原始缺失与转换失败不重叠：缺失分母为总记录，转换失败分母为该列原始非缺失数；
  `unknown`/非法数值/±∞ 计入 conversion_failure；`NA` 通用默认保留，仅 Penguins
  专属配置声明为缺失。
- 完全重复按原始全部字段、忽略 `row_id`、保留首次；S2 的 IQR 在去重与删无效
  后、A/B 合并数据上计算；边界保留、n<4 或 IQR=0 时跳过并记录。
- 已知答案：`outlier_sensitive` S0 A 较高（差 127.142857）→ S2 B 较高（差 −10）；
  `simpson` 总体 A=88/B=77（差 +11）、两层均 −5，完整反转 True；缺组/低样本/
  零差层/容差内总体均不得触发完整反转。
- **75/75 污染 truth 独立复核**：lead 用真实 `load_csv → apply_schema →
  inspect_dataset` 对 75 个最终 CSV 计算的 5 个规则键集合与 `expected_rule_row_ids`
  完全一致（0 mismatch）；`source_sha256` 全部等于最终 reference SHA。
- 最终全量：**310 passed, 106 subtests, 0 failed, 0 skipped**（含 coverage 37.01 s）。

**B 剩余任务**：无。

## 3. 阶段 C：交互、图表与导出交付（完成）

### 变更文件

- `src/dataprism/charts.py`：缺失率、A/B 目标箱线图（标题含方案与 n）、方案均值差
  （零线、低样本/不可计算标记、无置信区间）、分层均值差/构成；新增可选类别分布图
  （前 20 类+其他）；分层差值图复用配置 `zero_tolerance`。
- `app.py`：五页签（数据与配置、数据体检、方案对比、分层分析、报告与导出）；
  上传/内置 8 个数据源及来源标签（真实/合成/人工污染/用户上传）；字段编辑与范围；
  规则筛选；类别分布图；方案表（含处理后行数/总行数/有效样本）；分层表/图；
  逐行审计 JSON 显式开关；HTML/JSON/CSV 下载；失败提示；旧结果失效。
- `src/dataprism/reporting.py`、`serialization.py`、`templates/report.html.j2`：
  离线自包含报告（Plotly.js 从已安装包内联一次、无外部资源引用）、Jinja 自动转义、
  图表 JSON 走 `tojson` + `JSON.parse`、缺失/坏图降级；严格 JSON（`allow_nan=False`、
  默认不含 row_ids/removed_row_ids/CellChange/processed_df，显式审计开关才包含）；
  CSV UTF-8 BOM、固定列、文本公式注入防护、数值列保持裸数值。
- 测试：`tests/test_reporting.py`、`test_serialization.py`、`test_charts.py`、
  `test_app_ui.py`、`test_app_flow.py` 等。

### 实际运行与检查

| 检查 | 实际结果 |
| --- | --- |
| AppTest 五页签流程 | `pytest tests/test_app_flow.py -q` → **5 passed in 5.50 s**（非浏览器 Streamlit AppTest；详见下） |
| 真实 Streamlit 服务 | headless 启动 8765 端口：`/_stcore/health` → 200 `ok`，首页 → 200 `text/html; charset=utf-8`（2943 bytes）；检查后停止进程 |
| 离线报告静态/浏览器 QA | 报告约 4.93–4.97 MB；Plotly JS 原样内联 1 次；无 `<script src>`/`<link>`/`@import`/iframe；可见文档无 http(s)；report-owner 用 headless Chrome 以 `file://` 打开 simpson 报告，5/5 图渲染、0 JS exception、0 console error、整页无横向溢出 |
| 严格 JSON / CSV | `test_serialization.py`、`test_reporting.py` 通过；JSON 用拒绝 NaN/Infinity 的 `parse_constant` 复核；默认审计键不出现；CSV BOM/固定 11 列/公式注入/低样本小写 true/false 均验证 |
| 状态失效 | AppTest 验证：改 `min_group_n` 后旧分析失效、下载消失、重跑出现新结果；改方案子集同理；替换上传文件后旧结果失效并重跑得到新均值（95/6≈15.8333）；纯函数 `compute_state_key` 另覆盖文件 SHA/CSV 选项/schema/config/方案/版本变化 |

AppTest 的 5 个场景：

1. Simpson：S0–S3 差值 11；运行分层得到 `complete_reversal=True`、两层 −5；配置变化失效并可重跑。
2. 异常值敏感：S0 A 较高（+127.142857）→ S2 B 较高（−10）；敏感性 `direction_reversed=True`、`reversed_vs_baseline_ids=['S2']`；改方案子集失效并重跑。
3. 真实数据/人工污染标签：Penguins 与 Student（真实数据）、合成演示、真实数据的 `random_missing` 副本、合成人工污染副本均显示对应标签并可运行。
4. `demo_injected` 与 `injected_truth.json` 对账：missing/conversion_failure/duplicate_row/duplicate_key 的 `row_id` 集合与 truth 完全一致（显式 schema 使 `record_id` 保持 ID）。
5. 上传路径：`file_uploader` 真实上传合法 CSV → 自动字段建议 → 执行分析 → 3 个下载按钮；替换文件触发旧结果失效并可重跑；重复表头 CSV 只显示可读错误、无 exception、无下载按钮。

**C 剩余任务**：无代码阻塞。未做真实浏览器逐页点击/视觉验收（仅 AppTest、服务健康检查与报告 headless Chrome）；真实断网抓包见未验证项。

## 4. 阶段 D：真实数据、污染评测、Notebook、CI 与文档（完成）

### 4.1 真实数据准备与血缘

实际产物（全部纯 UTF-8，CSV/ZIP 无 CRLF，LF 换行）：

| 文件 | 大小/规模 | SHA-256 |
| --- | --- | --- |
| `data/raw/penguins.csv` | 15,241 B / 344 行 × 8 源列 | `f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93` |
| `data/processed/penguins.csv` | 16,519 B / 344 行 × 9 列 | `2ab43189e0ea7dde681b2050881fa09c4963d4ac79f9d3d6fafb8a032d61d8e7` |
| `data/raw/student+performance.zip` | 40,735 B | `82ae9d66437b9808df42e8c89d2bb179c46e9cfbcf06f38abc1d20b3b747e177` |
| `data/raw/student-mat.csv` | 56,993 B / 395 行 × 33 源列 | `e47f9ee225e1ee6e69b7564e6dac7123e80b8486677fe111f351964cef5dec80` |
| `data/processed/student_mat.csv` | 43,465 B / 395 行 × 34 列 | `7863291d9db2166684630c5a0efefa2e6aa7c2f85e4bdfe40db207ff519db390` |

- 准备脚本：`scripts/prepare_penguins.py`、`scripts/prepare_students.py`、`scripts/_data_common.py`；
  本地原始路径/`--root`/`--raw`，可选 `--download`（未联网验证）；不覆盖未知哈希下载；
  `--received-date`；来源日期 `2026-12-26`、`download_verified=false`。
- `configs/datasets/penguins.json`、`student_mat.json`、`configs/datasets/demo_injected.json`；
  `data/sources.json`、`data/README.md` 记录来源 URL、版本/说明、许可（CC0-1.0 / CC-BY-4.0）、
  引用、哈希、大小、实际记录数、转换方法；Adult 明确列“可选未纳入/未验证”。
- 原值保留核对：Penguins 344×8、Student 395×33 逐字段等于原始（仅追加 `record_id`，
  首列 1..N）；`NA` 原样 19 个保留；Student G3 零分 38 条保留；分号转逗号、数学表单用，
  不拼接 `student-por.csv`；G3 配置范围 0–20；参考数据不提前清洗。
- 准备相关测试：`pytest tests/test_preparation.py -q` → **18 passed**（data-prep 实跑）；
  真实下载未验证。

### 4.2 污染数据与真值

- `scripts/inject_quality_issues.py` → `data/injected/` **75 CSV + 75 同名 truth.json**
  （5 类 × 3 比例 × 5 种子；无混合污染）；`--check` exit 0（75 对字节一致）；`--verify-quality`
  与真实质量模块 0 mismatch。
- 实验网格：`random_missing`、`duplicate_rows`、`type_error`、`range_error`、
  `selective_missing` × p∈{0.01, 0.05, 0.10} × seed∈{11, 22, 33, 44, 55}。
- 计数：eligible 395（前四类）/159（selective；GP 原始 G3 中位数 11.0，严格小于）；
  k=3/19/39（四类）/1/7/15（selective）；重复文件总行 398/414/434；
  actual proportion 按最终输出受影响行/总行（重复类 k/(395+k)，其余 k/395），
  另记 `sampling_fraction=k/eligible`。
- truth 固定 5 键：`missing:G3`、`conversion_failure:G3`、`range_violation:G3`、
  `duplicate_row`、`duplicate_key:record_id`；baseline 全空；`injected=expected−baseline`；
  `duplicate_row` 只列追加副本，`duplicate_key` 列全部参与者；IQR/category 不入 truth；
  `pre_contamination_statistics` 给出真实参考 S0 描述（n_a=349, n_b=46, mean
  10.489971/9.847826, diff 0.642145, a_higher；含 per_scenario S0–S3 与非因果说明）；
  操作清单含源 record_id、输出位置/row_id、字段、原值/新值；不写 wall-clock 时间。
- 最终 reference 未被修改；原始文件 SHA/大小与 `sources.json` 一致。

### 4.3 评测结果（实际运行）

最终运行：`scripts/run_evaluation.py`，`generated_at_utc=2026-12-26T15:43:14Z`，
`duration_seconds=11.552`（墙钟 11.83 s），stdout 保存于 `evaluation/run_evaluation.log`。

- 产物：`results.csv` **304 行 × 47 列**（参考 4 + 75 文件×4 方案）、
  `detection_metrics.csv` **380 行**、`iqr_candidates.csv` **76 行**、
  `timings.csv` **9 行**、`run_metadata.json`。
- Student 默认参考（S0，school GP vs MS，G3；address 分层）：n_a=349、n_b=46；
  mean_a=10.489971、mean_b=9.847826、difference=0.642145（a_higher）；参考四方案
  数值相同（参考无缺失/重复/IQR 候选）；参考不存在完整分层反转（R 层同向、U 层反向）。
- 全部 304 行 `status=ok`、`low_sample=True` 0 行；`direction_changed=True` **15** 行，
  全部为 `range_error` 的 S0/S1/S3（S2 经 IQR 过滤后无方向变化）；没有不可计算/
  低样本的真实组合；空值保留规则由单测覆盖。
- 检测（污染行 375 = 75×5 规则；参考行单独全 null）：`missing:G3` TP=420、
  `conversion_failure:G3` TP=305、`range_violation:G3` TP=305、`duplicate_row` TP=305、
  `duplicate_key:record_id` TP=610；FP=FN=0；有真值处 precision/recall=1.0；
  无预测/无真值的空分母为 `null`（未设为 100%）；基线全部为空，不计 FP；
  IQR 候选不参与任何指标。
- 关键实测解释（写入 Notebook）：`range_error` 的 S0/S1/S3 平均绝对偏移 4.1768
  （max 11.8576），S2 平均 0.1609、0 方向变化；S2 平均删 30.067 行，4 个 p=0.05
  文件中 IQR 下界被 200 抬高，额外删掉 **146 个合法 G3=0**。因此“检测出范围错误”
  不等于“偏差被范围规则修复”，S2 偏移变小不能解读为范围修复成功。
- IQR 候选信息单独记录在 `iqr_candidates.csv` 与 `results.csv` 的
  `iqr_candidate_count`；参考 G3 Q1=8、Q3=14、bounds [-1,23]；不被当作真值。
- 耗时（`time.perf_counter`，仅核心管线；CSV bytes/DataFrame 在计时外；3 次/规模，
  固定种子 42 的 4 列合成表；环境单独在 `run_metadata.json`）：
  **1,000 行中位 0.0173 s；10,000 行 0.0756 s；100,000 行 0.8123 s**
  （单次值、min/max、CSV bytes 与装载校验见 `timings.csv`；100k CSV 2,078,046 B）。
- 统计复现：参考与首个污染文件各独立重复 2 次，规范化摘要全部一致
  （reference `ad7e382ef05b…`、injected `bf6a8d68e3ea…`；`all_identical=True`）；
  Notebook 中再次实际运行两次，与记录摘要一致。
- Notebook：`notebooks/evaluation.ipynb` 已执行并保存输出（39 个 cell / 27 个代码
  cell / 95 个 outputs / 0 error；3 个 Plotly MIME；779,522 B）；最终重执行命令
  `python -m jupyter nbconvert --to notebook --execute --inplace notebooks/evaluation.ipynb`
  exit 0，耗时约 7.3 s。包含环境/配置、检测指标（含 null 与空分母）、S0–S3 相对
  参考偏移与方向变化、5 种子均值/std/单次表、范围错误实测、IQR 候选单列、已知答案
  案例精确断言、复现哈希、1000/10000/100000 行耗时、限制、复跑说明。

### 4.4 CI、文档、协作

- `.github/workflows/ci.yml`：Python 3.11 / ubuntu-latest，`pip install -e ".[dev]"`，
  `generate_demo_data.py` + `--check` + `git diff --exit-code -- data/demo`，
  `coverage run --source=dataprism -m pytest`，`coverage report --fail-under=80`；
  本地用 PyYAML 解析通过；**远端 Actions 尚未实际运行**。
- `README.md`（按用户要求恢复为 `main` 原样的项目简介）、`docs/guide.md`（完整使用与
  技术指南，原扩展版 README 迁入）、`CONTRIBUTING.md`、`docs/architecture.md`、
  `docs/methods.md`、`docs/testing.md`、`docs/assumptions.md`、本文件；MIT `LICENSE`
  保留；第三方数据许可/引用单独记录；指南链接/锚点本地检查 0 问题。
- 按用户要求删除了两个新增辅助 README：`evaluation/README.md` 与
  `tests/fixtures/data_prep/README.md`；`data/README.md` 保留来源记录。
- 最终全量：`coverage run --source=dataprism -m pytest -q` →
  **310 passed, 106 subtests, 0 failed, 0 skipped, exit 0；37.01 s**；
  `coverage report --fail-under=80` → **TOTAL 90%（1836 stmts，184 miss），exit 0**。
- 数据/生成物均已可入库：`data/demo` 5 文件、`data/injected` 150 文件、`evaluation/`
  产物、`notebooks/evaluation.ipynb`、`requirements-lock.txt`；CI 的 demo diff 检查
  依赖 `data/demo` 已跟踪（本分支提交包含）。

**D 剩余任务**：无本地代码/数据阻塞；未验证项见下。

## 5. 最终验收清单（逐条状态）

| 验收项 | 状态 | 实际证据 |
| --- | --- | --- |
| 新环境按 docs/guide.md 安装并启动成功 | **已验证（本机）** | 新建 CPython 3.11.9 `.venv`；`pip install -e ".[dev]"` 成功；`pip check` 通过；Streamlit headless health/首页 200；第二台机器/其他 OS 未验证 |
| 上传合法 CSV 完成配置、体检、方案对比、导出 | **已验证** | AppTest 上传合法 CSV→自动字段建议→执行→3 个下载按钮；upload 文件替换失效并可重跑；核心闭环与报告测试通过 |
| 失败输入产生友好提示，不显示无关堆栈 | **已验证** | AppTest 上传重复表头只显示侧栏错误、0 exception、无下载；io 测试覆盖空/仅表头/重名/畸形/非法字节/上限等 |
| 所有统计显示样本范围、有效样本数与参数 | **已验证** | 方案表/各层表/审计/报告/JSON；测试覆盖总行数、有效 n、低样本与不可计算原因 |
| 两个方向变化演示案例符合预期 | **已验证** | outlier S0 A 较高→S2 B 较高；Simpson 总体 A=88>B=77、层内均 −5 且完整反转 True；Notebook 重新实际调用断言 |
| 改变文件或配置后不残留旧结果 | **已验证** | AppTest：改 `min_group_n`、方案子集、替换上传文件均出现“旧分析结果已失效”且下载消失、重跑得新 state key；`compute_state_key` 单测覆盖 SHA/选项/schema/config/方案/版本 |
| HTML 报告断网可打开；JSON 可严格解析 | **已验证（静态/本地）** | 报告无外部资源、Plotly JS 内联一次；headless Chrome `file://` 5/5 图、0 error；JSON `allow_nan=False` + 严格解析测试；未做断网抓包/其他浏览器 |
| 自动化测试和覆盖率检查通过 | **已验证** | 310 passed, 106 subtests, 0 failed, 0 skipped；coverage 90%≥80，exit 0 |
| 五人均有核心代码、测试、PR 与审查记录 | **部分/未验证** | 仓库既有历史含 A–D 已有 PR/合并；功能分支已推送至 origin，但未创建新 PR/审查；不伪造记录；以真实 GitHub 页面为准 |
| 原始 README、指南、许可证、贡献指南、架构与已知限制齐全 | **已验证** | 根 README 保留 main 原样；完整内容在 docs/guide.md；CONTRIBUTING/LICENSE/docs architecture/methods/testing/assumptions/acceptance |
| 真实数据两数据集可准备、来源可追溯、参考不改 | **已验证（本地流程）** | 344/395 行、实际 SHA 与字节数；raw/processed 对应；sources/config/data README；`tests/test_preparation.py` 18 passed；在线下载未验证 |
| 污染真值精确、确定性与基线处理 | **已验证** | 75/75 truth 与真实质量模块 0 mismatch；`--check` 字节一致；检测指标基线与空分母单测；`pre_contamination_statistics` 与真实 pipeline 一致 |
| 评测/Notebook 来自实际运行、无手填 | **已验证** | 15:43:14Z 运行、304/380/76/9 行；Notebook 95 outputs、0 errors、复现断言通过；timings 与 15 个方向变化来自数据 |
| 不使用真实数据替代已知答案测试 | **已验证** | 合成 Simpson/outlier/injected 真值测试独立存在；真实数据只作演示/污染实验 |
| Adult 可选、混合污染等范围外 | **明确未实现** | docs/guide.md 限制、sources `optional_not_included`、docs/methods；不声称支持 |

## 6. 明确未验证或未完成（不得当作通过）

1. **在线 `--download`**：两个准备脚本默认只读本地文件；`--download` 的真实联网下载
   未运行（用本地 fake opener 测试了哈希不一致不覆盖/网络失败回退）。源 URL 与期望
   哈希已记录，`download_verified=false`。
2. **GitHub 远端**：功能分支 `feature/integration-reporting-data` 已推送到 `origin`；
   未创建 PR、未进行人工审查、未触发 GitHub Actions（`ubuntu-latest`）。仓库既有
   合并记录不能替代本次 E/集成工作的真实 PR/审查；不伪造五人贡献记录。
3. **CI 远端执行**：YAML 已本地解析；未在 GitHub Actions 实际运行；跨平台依赖安装
   未由本机验证（本机 Windows，CI 为 Ubuntu）。
4. **第二台机器全新安装/其他 OS/其他硬件**：未验证；耗时只代表本机与本次运行。
5. **真实浏览器逐页人工 E2E**：未做；已完成 Streamlit headless 服务健康/首页检查、
   AppTest（非浏览器）5 项流程、报告 headless Chrome 静态离线渲染 QA。像素级布局、
   浏览器兼容性、文件选择对话框等未验证。
6. **真正断网环境**：没有做操作系统级断网或抓包；离线结论来自静态无外部引用检查与
   `file://` 本地渲染。
7. **UCI Adult、混合污染、Penguins 污染实验**：第一版不纳入；未下载/未验证 Adult。
8. **100,000 行报告/大量图表性能**：未压测；耗时只覆盖约定核心分析管线，不是页面
   渲染或报告导出耗时。
9. **GitHub 五人 PR/审查完整证据**：当前工作区无法验证远端页面；既有本地历史以外
   的贡献记录请以 GitHub 为准。

## 7. 可重复的最终命令

```powershell
# 从仓库根、Python 3.11 虚拟环境
.\.venv\Scripts\python.exe scripts\generate_demo_data.py --check
.\.venv\Scripts\python.exe scripts\inject_quality_issues.py --check
.\.venv\Scripts\python.exe -m coverage run --source=dataprism -m pytest -q
.\.venv\Scripts\python.exe -m coverage report --fail-under=80
.\.venv\Scripts\python.exe scripts\run_evaluation.py
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\evaluation.ipynb
.\.venv\Scripts\python.exe -m streamlit run app.py
```

备注：重新运行 `run_evaluation.py` 会更新 `evaluation/` 的时间戳/耗时并可能使
Notebook 内的产物哈希输出过期，因此应随后重新执行 Notebook；本文件数字对应
2026-12-26 15:43:14Z 的最终运行与 23:44/23:45 的最终测试/覆盖率运行。
