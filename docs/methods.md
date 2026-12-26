# DataPrism 方法与统计口径

> 本文给出 v0.1.0 的数据处理、质量检查、四方案、统计、分层、导出、污染实验与
> 评测指标的精确定义。实现契约见 [接口约定](接口约定.md) 与
> [assumptions](assumptions.md)；模块边界见 [architecture](architecture.md)。
> 文中“页面”指 `app.py` 的 Streamlit 界面，“实现”指 `src/dataprism/` 与
> `scripts/` 中实际运行的代码。

## 1. 通用约定

- `raw_df`：CSV 原始字符串表（仅做缺失归一化），索引名为 `row_id`。
- `typed_df`：与 `raw_df` 行列一一对应的类型化表；不覆盖、不改写 `raw_df`。
- `row_id`：CSV 表头之后的数据记录序号，从 1 开始；是 DataFrame 索引，不是普通列，
  也不等于文本物理行号（空行忽略，引号内换行仍属于同一条记录）。处理后保留原编号，
  不重排。
- 有效目标值：可转换为有限数值的目标值（非缺失、非转换失败、非 ±∞）。
- 数值结果缺失统一为 `None`；JSON 中为 `null`。布尔、字符串与数值的呈现不改变
  其 JSON 类型。
- 所有公开分析函数不原地修改输入 DataFrame；方案各自从同一 `typed_df` 独立开始。
- 不在文档中写死测试通过数、耗时或覆盖率；这些只来自实际运行结果，见
  [testing](testing.md) 的“验证状态”。

## 2. CSV 导入与字段类型

### 2.1 导入检查

- 只接受逗号分隔 CSV、首行为字段名；支持引号内逗号与换行（Python `csv` 模块，
  `quotechar='"'`、双引号转义、`strict=True`）。
- 文件上限 20 MiB、100,000 行、100 列；超限拒绝并给出原因。0 字节、纯空白、只有
  表头没有数据记录、含 NUL 字节的文件也拒绝。
- 编码：自动顺序为 UTF-8 BOM（`utf-8-sig`）→ UTF-8 → GB18030；也允许在页面
  手动选择 UTF-8 BOM / UTF-8 / GB18030。自动检测失败时报告解析错误；UTF-16/32
  BOM 会被明确识别为不支持的编码。手动选择 UTF-8 时仍会去掉开头的 UTF-8 BOM。
- 原始表头在 pandas 自动改名之前检查：空列名、去掉首尾空白后重复的列名直接拒绝；
  `row_id` 是保留列名，作为普通列出现也会被拒绝。表头其余原样保留（只去掉 BOM），
  校验使用 `strip()` 后的文本；列数按表头计数。
- 数据行字段数与表头不一致、引号不成对等解析错误给出记录序号/物理行附近的说明，
  不返回半截表。多列文件中仅包含空白的物理行被忽略；单列文件中这样的行作为一条
  缺失数据记录（合理保留）。空行不消耗 `row_id`；带引号的换行仍属于同一条记录。
- 默认缺失：空字符串与仅空白字符串。`CsvOptions.missing_tokens` 中的标记按去掉
  首尾空白后精确匹配；通用导入器**不默认**把字符串 `NA` 当缺失（Penguins 专属
  配置显式声明 `NA`）。`raw_df` 中缺失归一为 `pd.NA`，其余原始字符串不被
  `strip()` 改写（保留用户原值）。
- `raw_df` 为 object 字符串表，索引为 `int64` 的 `row_id`（1 起）；`filename` 仅
  用于显示/追溯；`LoadedDataset.sha256` 是上传原文件字节的 SHA-256；`encoding`
  记录最终使用的编码。

### 2.2 字段角色

`ColumnKind = numeric | categorical | datetime | id | ignore`。`infer_schema` 只
给出保守建议，用户可在页面修改并“应用字段配置”；真实数据使用
`configs/datasets/*.json` 的显式配置（两个真实数据集；合成注入演示另有
`demo_injected.json`，显式把 `record_id` 标为 `id` 以展示主键重复检查）。

`infer_schema` 的建议规则（按顺序）：所有值都缺失 → `ignore`；列名像 ID
（如 `id`/`record_id`/`uuid`）且值唯一 → `id`，有重复 → `categorical`；出现带
前导零的值 → `categorical`；至少 80% 非缺失值为有限数值 → `numeric`（少数坏值
留给转换失败暴露）；所有非缺失值都是可解析的 ISO 风格日期 → `datetime`；其余
→ `categorical`。推断不修改 `raw_df`，也不替代用户确认。

| 角色 | 类型化行为 |
| --- | --- |
| `numeric` | pandas 可缺失 `Float64`；无法解析值与非有限值（±∞、`nan`/`inf` 等）转为 `pd.NA`，并另报 `conversion_failure`（`parameters` 区分无法解析与有限性失败） |
| `categorical` | object 字符串；仅去掉首尾空白，保留类别原义（包括数字代码，如 `school`、`address`） |
| `id` | 字符串；**保留前导零**；可用于主键重复检查，不参与数值比较 |
| `datetime` | 规范化为可序列化的 ISO 字符串（如 `2024-01-02T00:00:00`）；第一版不参与数值比较；无法解析或非有限日期记为转换失败 |
| `ignore` | 保留原始表示（复制 raw 列），不参与统计；例如 Penguins 的 `year` |

`apply_schema` 要求字段配置覆盖所有数据列；只为 `numeric` 与 `datetime` 列返回
`conversion_failure` 问题（即使失败数为 0 也返回一个 `info` 对象；失败数 >0 时
`severity="warning"`）。`count` 是原始非缺失但转换后不可用的值数，`denominator`
是该列原始非缺失值数；`parameters` 含 `failure_count`、`invalid_count`、
`non_finite_count`、`non_missing_count`、`total_rows`、`ratio` 等。后续
`inspect_dataset` 不再重复返回 `conversion_failure`。

### 2.3 配置校验（`validate_config`）

- 字段名存在于数据中且在 schema 中；字段角色必须匹配：`group_col` 与
  `stratum_col`（若设置）为 `categorical`，`value_col` 为 `numeric`；目标数值列
  不能是 ID、类别、日期或忽略列，分组与分层不得相同。
- `group_a != group_b`，且两者都是分组列**非缺失**标签中实际存在的字符串。
- `min_group_n` 为正整数；`iqr_multiplier` 为有限正数；`zero_tolerance` 为有限
  非负数。
- `ColumnSpec` 的 `minimum`/`maximum` 只能用于 `numeric` 列，必须为有限数值（或
  `None`），且 `minimum <= maximum`；只允许单边范围。
- 非法输入抛 `ConfigurationError`；样本不足是结果状态，不是异常。

<a id="quality-rules"></a>
## 3. 质量规则、分母与跳过

质量检查 `inspect_dataset(raw_df, typed_df, schema)` 针对**完整上传数据**执行；
`apply_schema` 返回的 `conversion_failure` 与其合并为最终问题列表。每项规则返回
`QualityIssue(rule_id, column, severity, count, denominator, row_ids, message,
parameters)`。页面只预览前 100 条 `row_id`，完整列表在导出的逐行审计/结果对象中。

| rule_id | 检查内容 | `count` 分子 | `denominator` 分母 | 跳过/空情况 |
| --- | --- | --- | --- | --- |
| `missing` | 原始缺失 | 该列缺失记录数 | 总记录数 | 每列都输出（含零缺失列）；总记录数不为 0（空数据被拒绝）；分母为 0 时比例 `None` |
| `duplicate_row` | 完全重复行 | `raw_df.duplicated(keep="first")` 的后继重复行数 | 总记录数 | 忽略 `row_id` 与其他索引；原始字段全部参与；保留首条 |
| `duplicate_key` | 主键重复 | 参与重复的全部记录数（含首条） | 该 ID 列非缺失记录数 | 对每个 `id` 列分别检查；未标记任何 `id` 列时输出 `skipped` info（`parameters.skipped=true`）；只对非缺失 ID 判断；全列无有效 ID 时也 `skipped` |
| `conversion_failure` | 类型转换失败 | 原始非缺失、类型化后不可用的值数 | 该列原始非缺失值数 | 由 `apply_schema` 返回；对每个 numeric/datetime 列输出（含零失败）；与原始缺失分开，不重叠计数；±∞ 也记为不可用并单独说明原因 |
| `iqr_candidate` | IQR 候选异常 | 严格低于 `Q1−k·IQR` 或严格高于 `Q3+k·IQR` 的有限数值数 | 该列有限有效数值数 | n<4、IQR=0、IQR 非有限或边界溢出时**不执行标记**，输出 `skipped` info，`parameters` 记录 `skipped=true`、原因、n/Q1/Q3/IQR/边界；边界值保留 |
| `range_violation` | 范围违反 | 落在闭区间 `[minimum, maximum]` 之外的有限数值数 | 该列有限有效数值数 | 仅对配置了边界的数值列检查；只报告、不自动修复、不在预设方案中自动删除 |
| `category_distribution` | 类别分布 | 非缺失类别记录数（`count` 不是问题数） | 总记录数 | 每列一个 `info`；完整类别计数与缺失数在 `parameters`；比例只陈述事实，不自动断言不公平或错误 |

`inspect_dataset` 的输出顺序固定为：`missing`（每个原始列）→ `duplicate_row`
（整表一条）→ `duplicate_key`（每个 `id` 列，或一条 skipped）→
`iqr_candidate`（每个 `numeric` 列）→ `category_distribution`（每个
`categorical` 列）→ `range_violation`（每个带边界的 `numeric` 列）。
`conversion_failure` 由 `apply_schema` 先返回，调用方合并为最终问题列表。

统一口径：

- 比例为 `count / denominator`；**分母为 0 时不可计算（`None`），页面显示“不可
  计算”，不写成 0% 或 100%**。每个问题 `parameters` 中也有 `ratio`。
- 质量检查中的 IQR **固定用 1.5 倍**（`quality.py` 的 `_IQR_MULTIPLIER=1.5`）；
  S2 过滤使用 `AnalysisConfig.iqr_multiplier`（默认 1.5，可在页面调整），因此
  用户调大/调小乘数只影响 S2，不改变体检里的候选列表。两处都使用 pandas 线性
  插值（`quantile(..., interpolation="linear")`）；只标记严格越界值，等于边界
  保留。
- `iqr_candidate` 是**候选**，不是人工错误真值：真实数据中的极端但合法值也会被
  标记；S2 会过滤这些候选，这是方案定义的一部分，不是对数据真假的断言。
- 范围违反只报告；S0～S3 没有“修复范围错误”的操作，因此污染实验中的范围错误
  仍会保留在统计里，偏移由方案实际结果如实体现。
- `category_distribution` 的 `row_ids` 为空（不是逐行错误）；`parameters` 含
  `categories`（完整 `{value, count}` 列表，按 count 降序、value 升序）、
  `total_categories`、`missing_count`、`displayed_categories=20`、`truncated` 与
  `chart_categories`（前 20 类 + “其他”）。类别分布图使用 `chart_categories`，
  完整计数不丢失。缺失率图使用每列 `missing` 对象，分母为总记录数。
- 类别、主键与重复检查只看字符串/原始值；除 `missing` 与 `conversion_failure`
  外，不把缺失当作类别取值；`row_ids` 不截断（页面预览才截断）。`duplicate_row`
  与 `duplicate_key` 的 `row_ids` 都含实际参与记录（前者只列后继重复，后者列
  全部参与者，包括首次出现）。
- 严重级别：命中问题的 `missing`、`duplicate_row`、`duplicate_key`、
  `iqr_candidate`、`range_violation` 与失败的 `conversion_failure` 为
  `warning`；零命中、被跳过的检查、`category_distribution` 恒为 `info`。
  `error` 级别保留在类型中，当前规则未使用。级别只用于展示分组，不代表统计
  置信度或综合可信度。

<a id="scenarios"></a>
## 4. 四个预设处理方案

方案 ID、名称与顺序固定为 `S0 → S1 → S2 → S3`（`PRESET_SCENARIOS`）：

| ID | 名称 | 从同一 `typed_df` 开始的顺序操作（先做共同准备） |
| --- | --- | --- |
| `S0` | 基准方案 | 保留 A/B 两组 → 不修改目标值 → 统计时跳过不可用目标值 |
| `S1` | 缺失处理 | 保留 A/B 两组 → 删除目标数值不可用的记录 → 统计 |
| `S2` | 去重与过滤 | 保留 A/B 两组 → 删除完全重复记录（按原始完整字段，保留首条）→ 删除目标数值不可用记录 → 在剩余 A/B 合并数据上计算 IQR 并过滤候选异常 |
| `S3` | 中位数填补 | 保留 A/B 两组 → 删除完全重复记录（按原始完整字段，保留首条）→ 用去重后 A/B 合并目标列的全局中位数填补不可用目标值 → 统计；不过滤异常值 |

共同准备与细节：

1. **保留 A/B 两组**（审计操作 `retain_groups`）：只保留 `group_col` 等于
   `group_a` 或 `group_b` 的记录；其他标签的记录被排除并记录 `removed_row_ids`。
   分组列缺失的记录自然被排除。体检仍针对完整数据，不受此步影响。
2. **去重**（`drop_duplicate_rows`，仅 S2/S3）：在保留下来的 A/B 记录中，用
   `raw_df` 的**完整原始字段**判断完全重复（忽略 `row_id`），`keep="first"`；
   只删除后继重复行。`record_id` 若作为输入字段参与判断；主键重复不自动删除。
3. **删除不可用目标**（`drop_invalid_target`，仅 S1/S2）：删除目标值为缺失、转换
   失败或非有限值的记录。
4. **IQR 过滤**（`filter_iqr`，仅 S2）：在去重并删除无效目标后的剩余数据上，
   对 A/B **合并**的目标列计算 Q1、Q3 与 IQR，计算 `lower = Q1 −
   iqr_multiplier × IQR`、`upper = Q3 + iqr_multiplier × IQR`。只保留闭区间内
   的值（`lower ≤ value ≤ upper`）。若有效样本 n<4、IQR 非有限或 IQR=0，则
   **跳过过滤**：审计 `status="skipped"`，`parameters` 记录 n/Q1/Q3/IQR，行数
   不变；不能把该方案当作“成功过滤过”。边界值保留。
5. **中位数填补**（`impute_median`，仅 S3）：在去重后的 A/B 合并目标列上计算
   全局中位数（不分组），填补目标不可用记录；每个被填补单元格记录
   `CellChange(row_id, column, before, after, reason)`，缺失的 `before` 在 JSON
   中为 `null`。审计 `parameters` 记录填补值 `value` 与 `count`。若去重后没有
   任何有效目标值，则 `status="skipped"`，不填造数值；该方案统计为
   `insufficient_data`。
6. **审计**：每步记录 `operation`、`status`（`applied` / `skipped`）、
   `rows_before`、`rows_after`、`removed_row_ids`、`changes`、`message` 与
   `parameters`。跳过步骤的 `rows_before == rows_after`，`removed_row_ids` 为空。
7. **独立性与输入不变**：每个方案都复制自己的处理表；不读取前一方案的结果；
   不修改传入的 `raw_df` / `typed_df`。`ScenarioResult.processed_df` 保留全部
   字段与原 `row_id` 索引，供分层使用，但不会导出完整表。

常见疑问：**S0 与 S1 的有效目标均值通常相同**，这是正确结果。S0 在统计时跳过
不可用目标，S1 先删除这些记录再统计；二者行数与有效样本数的差别正是演示重点，
不人为制造均值差。

## 5. 两组描述性统计与方向

`compare_groups(df, config)`（可接收完整表，但只统计配置的 A、B 两组）：

对每组 `g ∈ {group_a, group_b}`：

- `total_rows` = 该组在传入表中的记录数（包括目标无效行）；
- `valid_n` = 该组中有限数值目标值的个数；
- `mean` = 有效值算术平均，无有效值为 `None`；
- `median` = 有效值中位数，无有效值为 `None`；
- `std` = 样本标准差（`ddof=1`），`valid_n < 2` 时为 `None`。

`difference = mean(A) − mean(B)`（两组都有有效值时）：

| 条件 | `direction` | 含义 |
| --- | --- | --- |
| `difference > zero_tolerance` | `a_higher` | A 较高 |
| `difference < −zero_tolerance` | `b_higher` | B 较高 |
| 其余（含恰好等于容差） | `approximately_equal` | 近似相同 |

- 任一组 `valid_n == 0`，或均值差非有限：`status="insufficient_data"`，
  `reason` 说明原因，`difference=None`、`direction=None`；仍返回两组描述统计。
- `low_sample = (A.valid_n < min_group_n) or (B.valid_n < min_group_n)`。低样本
  只是提示，**仍可计算并显示描述性统计**；低样本不等于不可计算。
- 不计算 p 值、置信区间、效应量或显著性；不输出“显著”“不显著”等结论。
- 容差在方案敏感性、相对基准反转与分层完全反转中复用同一 `zero_tolerance`，
  不另设阈值。

## 6. 跨方案敏感性

`summarize_sensitivity(results, tolerance)` 只使用实际已运行的方案：

- `calculable_ids`：`comparison.status == "ok"` 且 `difference` 为有限值的方案
  ID，按输入顺序；`incalculable_ids`：其余方案 ID（不可计算、差值缺失/非有限），
  不静默删除；`low_sample_ids`：所有被标记低样本的方案 ID，独立于可计算性，
  可与 `incalculable_ids` 重叠。
- 定义（仅对可计算方案）：
  - **方向反转** `direction_reversed`：可计算方案中同时存在严格正差
    （`difference > tolerance`）与严格负差（`difference < −tolerance`）。
  - **相对基准反转** `reversed_vs_baseline_ids`：仅当 S0 可计算且 S0 差值严格
    大于容差时，列出所有严格负差的方案；S0 严格小于负容差时列出严格正差方案；
    S0 可计算但近似相等（在容差内）时不产生相对反转；S0 不可计算时也不产生。
  - **差值范围** `difference_min` / `difference_max`：所有可计算方案
    `difference` 的最小/最大值；无可计算方案时为 `None`。
- `message` 明确说明可计算方案数或仅有一个可计算方案等状态；页面额外提示
  “该提示仅覆盖已运行方案”。
- 不使用百分比变化作为默认指标（基准接近零时会误导）。
- 方向反转是描述性提示：只说明当前方案集合下均值差符号发生变化，不表示因果、
  不表示统计显著，也不自动选出一个“最佳”方案。

## 7. 分层分析与完整方向反转

`analyze_strata(df, config, scenario_id)` 接收**某个已选方案**的
`processed_df`，且要求 `config.stratum_col` 非空。它输出三类比较：

| 名称 | 数据范围 | 用途 |
| --- | --- | --- |
| `overall` | 该方案全部 A/B 记录（含分层字段缺失者） | 透明展示总体差异 |
| `matched_overall` | 同一数据中分层字段**非缺失**的 A/B 记录 | 反转判定的总体基准 |
| `strata` | 匹配范围内按分层标签分组的记录 | 各层比较与构成 |

- 分层字段缺失包括 `NaN`、空字符串与纯空白字符串；这些记录的 `row_id` 进入
  `excluded_missing_row_ids`，其数量在页面显示。各层标签按字符串排序（去首尾
  空白）保证输出稳定；空标签不成为层。
- 每个层保留，即使缺一组；缺组层 `comparison.status="insufficient_data"`，
  仍计入观察到的层。
- 各层 `a_share` = 该层 A 有效目标样本数 ÷ 匹配总体 A 有效目标样本数；`b_share`
  同理。分母为 0 → `None`；分母非 0 时各组自身占比之和为 1（与均值计算的有效
  样本一致）。图表“构成百分比堆叠图”使用这两个占比。
- 没有用于分层比较的层时，`strata=[]`，不触发完整反转。

**完整方向反转** `complete_reversal=True` 当且仅当以下条件全部成立：

1. `matched_overall.status == "ok"`、差值有限且**严格超出容差**（即存在
   `a_higher` 或 `b_higher` 方向，不可是 `approximately_equal`）；
2. 至少存在一个观察层（`strata` 非空）；
3. **每一个**观察层都可比较（`status == "ok"`、差值有限）、达到最小样本量
   （`low_sample == False`，即两组 `valid_n ≥ min_group_n`），且差值方向严格与
   匹配总体相反（总体 `a_higher` → 每层必须 `b_higher`；总体 `b_higher` → 每层
   必须 `a_higher`）。

任一观察层缺组、低样本、差值近似相等（在容差内）或与总体同向，均不触发完整
反转。此时 `message` 描述可比较层的方向、缺组/低样本层或未严格反向的层，并说明
未满足条件；`complete_reversal=False`。任何反转提示只描述当前方案与分层下的数据
现象，**不作因果解释**，也不声称辛普森悖论在现实中普遍存在。

<a id="reporting"></a>
## 8. 图表、报告与导出

### 8.1 图表（`build_charts(bundle)`）

键与内容：

| 键 | 图 |
| --- | --- |
| `missing_rate` | 每列缺失率水平条形图（分母为总记录数；不可计算标灰） |
| `scenario_difference` | 各方案均值差点图，含零参考线、方向着色、低样本空心标记、不可计算灰色叉号；**不画置信区间** |
| `target_distribution`（可用时） | A/B 目标箱线图，标题标注所选方案与样本量；基于处理后的数据，不冒充原始分布 |
| `strata_difference`（有分层时） | 各层均值差柱图，标出不可比较层与匹配总体差值参考线 |
| `strata_composition`（有分层时） | A/B 层级构成百分比堆叠图（使用 `a_share` / `b_share`） |
| `category_distribution__<列名>`（可选，有类别分布时） | 前 20 类 + “其他”的类别分布图，完整计数保留在质量对象 |

页面“方案对比”页允许用户选择方案查看对应 `target_distribution`；导出的
`build_charts` 在存在 S0 时默认以 S0 的处理后数据绘制该图，并在标题标明方案。

### 8.2 HTML 报告（`render_html(bundle, charts)`）

- Jinja2 自动转义上传的字段名、文本与消息；只有可信库（Plotly）生成的图表片段可
  作为安全 HTML，上传内容不会作为模板或脚本注入。
- 报告含：项目版本、生成时间（UTC）、文件名与 SHA-256、行/列数、CSV 选项、字段
  配置、全部质量问题摘要、各方案操作与统计、敏感性汇总、分层结果（若有）、方法
  与限制说明。
- Plotly JS 在报告内联一次，不引用 CDN 或其他外部资源；断网可打开并交互。
- 默认**不**输出逐行审计（`row_ids`、`removed_row_ids`、`CellChange` 明细）；
  页面报告导出区明确说明逐行审计仅在 JSON 显式勾选时导出。
- 不包含完整原始数据或 `processed_df`。

### 8.3 JSON 分析记录（`export_json(bundle, include_row_audit=False)`）

- 严格 JSON：`allow_nan=False`；numpy 标量、pandas `NA`/`NaT`、时间均转为合法
  JSON 值；缺失为 `null`；时间为带 UTC 时区 ISO 字符串。极少数非有限浮点数在
  转换时显式为 `null`，并在 `serialization.nonfinite_values_to_null` 记录数量，
  不静默消失；顶层 `serialization.row_audit_included` 明确本次是否包含逐行审计。
- 始终包含：`format_version`、项目版本、`generated_at`、输入指纹（SHA-256）、
  数据维度、`csv_options`、字段配置、`AnalysisConfig`、`source`（来源标签的
  说明，不根据文件名猜测）、质量问题、所有方案结果、敏感性汇总、可选分层结果、
  `methods`、`limitations` 与 `serialization` 元信息。
- 质量问题对象始终含 `count`、`denominator`、`ratio`（可计算时）、`message`、
  `parameters` 与 `row_id_count`；方案审计步骤始终含 `operation`、`status`、
  `rows_before`、`rows_after`、`removed_count`、`change_count`、`message`、
  `parameters` 与统计比较；分层结果始终含 `excluded_missing_count`、
  `incomparable_strata`、`low_sample_strata` 与各层结果。
- **默认模式**不输出 `processed_df`、完整原始表、`QualityIssue.row_ids`、
  `AuditStep.removed_row_ids`、`AuditStep.changes`、`StratifiedResult.excluded_missing_row_ids`；
  只保留数量等聚合信息。默认模式仍保留处理方式、参数与聚合计数，足以解释方案，
  但不含逐行原始单元格或逐行定位列表。
- `include_row_audit=True`（页面“JSON 中导出逐行审计明细”复选框，默认未勾选）
  时额外输出质量问题 `row_ids`、每步 `removed_row_ids` 与 `changes`（`row_id`、
  `column`、`before`、`after`、`reason`，缺失值为 `null`）以及分层被排除的
  `excluded_missing_row_ids`。这些明细**可能包含原始内容**；页面已提示。任何
  模式都不导出完整原始表或 `processed_df`。
- 页面文件名：`<输入文件名主干>_dataprism_analysis.json`。

### 8.4 统计 CSV（`export_statistics_csv(bundle)`）

- 返回 UTF-8 BOM 字节（`utf-8-sig`），行结束为 CRLF；列固定为：`scenario_id`、
  `scenario_name`、`status`、`reason`、`n_a`、`n_b`、`mean_a`、`mean_b`、
  `difference`、`direction`、`low_sample`。
- `n_a` / `n_b` 为有效样本数；`mean_a` / `mean_b` / `difference` 为数值或空
  （`None`/非有限值写为空单元格）；不可计算方案保留状态行，不被静默删除。
  `low_sample` 写为 `true`/`false`。
- 电子表格公式注入防护：外部文本单元格若以 `=`、`+`、`-`、`@` 开头（含前面
  有空白、BOM 或控制字符的情况），前面加单引号（例如 `'=1+1`）；数值字段保持
  数值类型。该防护只影响 CSV 的文本表示，不改变 JSON 或 HTML 的原始文本转义
  方式；场景 ID/名称、状态、原因、方向等文本列均经过该处理。
- 页面文件名：`<输入文件名主干>_dataprism_statistics.csv`。

## 9. 真实数据与污染实验

### 9.1 真实数据

| 数据集 | 使用范围 | 许可 | 默认配置 |
| --- | --- | --- | --- |
| Palmer Penguins（简化表，344 条） | 真实缺失演示与页面联调 | CC0-1.0 | `sex`：`male` vs `female`；目标 `body_mass_g`；按 `species` 分层；`NA` 显式作为缺失 |
| UCI Student Performance（数学 `student-mat.csv`，395 条） | 真实数据演示与污染实验基础 | CC-BY-4.0 | `school`：`GP` vs `MS`；目标 `G3`（范围 0～20）；按 `address` 分层；原始无缺失 |

- 来源、引用、SHA-256、接收日期与转换步骤以 [data/README.md](../data/README.md)
  和 [data/sources.json](../data/sources.json) 为准。原始文件保存在 `data/raw/`；
  `data/processed/` 是准备脚本生成的可上传 UTF-8 逗号 CSV。
- 两个准备脚本给数据追加唯一 `record_id` 列（仅用于追溯，不代表官方身份编号），
  保留原始记录顺序与原始值，不提前清洗。Penguins 的 `NA` 由该数据集专属
  `csv_options.missing_tokens` 声明；通用导入器默认行为不变。
- Student Performance 只使用数学文件；不与葡萄牙语表拼接，避免同一学生跨表被
  误当作重复记录。零分是合法成绩，不自动删除或视为缺失。`school`、`address`
  等代码字段是类别，不是连续数值。
- “参考数据”只表示未注入人工错误的版本，不代表现实世界中绝对准确无偏；真实
  数据**不保证出现方向反转或任何特定方向**，结果以实际运行输出为准。
- UCI Adult 为可选扩展，第一版**未**纳入数据准备、页面入口或评测；不声称已验证。

### 9.2 污染类型与生成规则

正式实验以 Student Performance 数学处理后的参考文件为源，固定 `school`/`G3`/
`address` 配置，使用比例 `p ∈ {0.01, 0.05, 0.10}` 与随机种子
`{11, 22, 33, 44, 55}`；每种污染**单独**生成副本，**不做混合污染**。每个组合的
实际样本数：

```text
sampled_count = max(1, floor(p × N_eligible))
```

`N_eligible` 是该操作的候选记录集合大小，候选为空时标记跳过并记录。实际比例
按最终输出记录数记录（例如完全重复为“追加副本数 ÷ 最终总记录数”），不只写
名义比例。

| 类型 | 生成规则 | 对应检查 | 说明 |
| --- | --- | --- | --- |
| 随机缺失 | 从目标列原始有效记录中无放回抽取，将 `G3` 置空 | `missing` | 与类型错误分开 |
| 完全重复 | 从全部原始记录无放回抽取，复制包括 `record_id` 在内的所有输入字段并追加 | `duplicate_row`、`duplicate_key` | 业务 `record_id` 随行复制；导入器为追加副本分配新的 `row_id`；`duplicate_row` 真值只列后继重复行，`duplicate_key` 列全部参与者 |
| 类型错误 | 从原始有效目标单元格抽取，将 `G3` 替换为 `unknown` | `conversion_failure` | 原始值非缺失，因此不重复计为原始缺失 |
| 范围错误 | 从原始有效目标单元格抽取，将 `G3` 替换为 `200`（超出 0～20） | `range_violation` | 现有四方案只检查、不自动修复，统计偏移应如实保留 |
| 选择性缺失 | 仅从 GP 组中原始 `G3` 严格低于 GP 原始中位数的记录抽取并置空 | `missing` | 模拟“某些记录更容易缺失”的机制；不代表真实采集机制 |

其他约定：

- 原数据已有的问题不算新注入：真值分别保存基线 `baseline_rule_row_ids`、注入增量
  `injected_rule_row_ids` 与最终 `expected_rule_row_ids`。评测以**注入增量**为
  真值；基线检出不计为 FP。
- 每个污染文件配套同名 `.truth.json`（如 `data/injected/<name>.csv` 与
  `<name>.truth.json`），至少含：`experiment_id`、源文件 SHA-256、源配置、污染
  类型、名义比例、实际比例、随机种子、每次操作（源 `record_id`、输出位置、字段、
  原值、新值）、各规则期望 `row_id` 集合、污染前统计、生成器版本。
- 真值中的 `row_id` 按**最终输出顺序**生成，不错误沿用原始编号；`duplicate_row`
  （后继重复）与 `duplicate_key`（所有参与者）分开给出。
- 生成器、输入、种子固定，同一输入与种子应产生相同内容；后续评测只读取生成的
  CSV 与 truth，不重新随机。

### 9.3 问题检测指标

对每个污染文件，按规则（必要时含列）把“系统在最终文件上报出的 `row_id` 集合”
与“该规则注入增量真值集合”比较：

| 指标 | 定义 | 空分母契约 |
| --- | --- | --- |
| TP | 预测集合 ∩ 真值集合 | — |
| FP | 预测集合 − 真值集合（不含基线已有问题） | — |
| FN | 真值集合 − 预测集合 | — |
| precision | TP / (TP + FP) | 无任何预测（TP+FP=0）→ `null` |
| recall | TP / (TP + FN) | 无真值（TP+FN=0）→ `null` |

- 空分母返回 `null` 并在结果/文档中解释，**不设为 100%**，也不视为“全部通过”。
- 基线问题不计 FP；IQR 候选不是人工错误真值，**不参与** precision/recall，单独
  报告计数（`evaluation/iqr_candidates.csv`）。
- 类型错误只计为 `conversion_failure`，不作为原始缺失重复计数；重复注入同时
  检验 `duplicate_row` 与 `duplicate_key`，二者真值不同。
- 检出好不等于分析偏差被恢复：检测指标与处理后的结果偏移分开报告。

### 9.4 处理结果偏移

对每个污染文件运行 S0～S3，并与**同一方案**的未污染参考结果比较（不能跨方案
比较）：

- 有效样本量（A/B）、组均值、均值差、`low_sample` / 状态；
- `absolute_deviation = abs(difference_processed − difference_reference)`；
- 方向是否改变（按同一 `zero_tolerance` 比较方向类别，包含 `approximately_equal`
  时如实记录；任一侧不可计算则为 `null`）；
- 删除/填补数量（来自审计）；不可计算/低样本状态保留，不静默删除；
- 任一侧不可计算时，偏移与方向变化为 `null`，对应状态行仍保留；
- 范围错误、IQR 过滤（可能删掉合法极值）、中位数填补（改变分布）等影响都从实际
  方案结果读取，不预设“处理后更好”或“已恢复”。
- 结果写入 `evaluation/results.csv`（每行一项“污染类型＋比例＋种子＋方案”，含
  参考行）、`evaluation/detection_metrics.csv`、`evaluation/iqr_candidates.csv`、
  `evaluation/timings.csv`、`evaluation/run_metadata.json`；全部由真实运行生成，
  不手填。

### 9.5 耗时测量

- 只测约定的端到端核心步骤（导入/类型应用/体检/四方案/敏感性/分层或等价流水线，
  精确步骤与环境记载在评测脚本、`evaluation/run_metadata.json` 与 Notebook 中）；
  不把 Streamlit 页面渲染时间混入核心耗时。
- 对 1,000 / 10,000 / 100,000 行输入运行；每个规模记录至少 3 次重复，报告中位数
  并保留单次值。环境（Python、依赖版本、设备）与输入规模一并记录。
- 不设跨机器硬性耗时阈值；不同电脑不要求一致。实际耗时与版本以
  `evaluation/timings.csv` 与 `evaluation/run_metadata.json` 为准；未在本机之外
  验证，其他 OS/硬件的性能属未验证项。

## 10. 分母与空分母契约汇总

| 场景 | 分子 | 分母 | 分母为 0 / 无数据时 |
| --- | --- | --- | --- |
| `missing` 比例 | 该列缺失记录数 | 总记录数 | 比例 `None`（“不可计算”） |
| `duplicate_row` 比例 | 后继重复行数 | 总记录数 | 比例 `None` |
| `duplicate_key` 比例 | 参与重复的全部记录数 | 非缺失 ID 数 | 比例 `None`；无 ID 列 → `skipped` info |
| `conversion_failure` 比例 | 原始非缺失但转换失败数 | 原始非缺失值数 | 比例 `None` |
| `iqr_candidate` 比例 | 严格越界候选数 | 有限有效数值数 | n<4 或 IQR=0 → 跳过标记；比例 `None` |
| `range_violation` 比例 | 闭区间外数值数 | 有限有效数值数 | 比例 `None` |
| `category_distribution` | 非缺失类别记录数（`count`） | 总记录数 | 比例 `None`；完整类别计数在参数中 |
| 层构成 `a_share` / `b_share` | 该层某组有效目标样本数 | 匹配总体该组有效目标样本数 | `None` |
| 统计 `valid_n` | 有限目标值 | 不适用（计数） | 0 → 该组均值/中位数 `None`；`n<2` → 标准差 `None` |
| 可计算性 | — | 两组各至少 1 个有效值 | 否则 `insufficient_data`，差值/方向 `None` |
| 敏感性差值范围 | — | 可计算方案集合 | 空 → min/max `None`、反转 `False` |
| 检测 precision | TP | TP+FP | 0 → `null` |
| 检测 recall | TP | TP+FN | 0 → `null` |
| 评测偏移 / 方向变化 | — | 同方案参考结果与处理结果均可计算 | 否则 `null`，保留状态行 |

**总原则**：不可计算就返回 `None`/`null` 并说明原因；不以 0 或 100% 代替空分母，
不静默删除不可计算或低样本行，不把“未发现问题”解释为“数据完全可靠”。

<a id="limitations"></a>
## 11. 方法局限

1. **只描述、不推断**：没有假设检验、p 值、置信区间、多重比较校正、效应量或
   因果识别；方向变化不等于因果或统计显著。
2. **没有综合可信度评分**：质量问题数量、IQR 候选数、反转情况不能被压缩成一个
   “数据可信度”分数；报告只逐项陈述。
3. **IQR 候选不是错误**：真实但极端的数值也会被标记；S2 过滤它们可能损失有效
   信息。范围违反只报告、不自动修复。
4. **方案集合有限**：仅 S0～S3 四个预设；不自动选择“最佳”方案；没有自定义
   表达式或任意代码执行。
5. **分层范围有限**：最多一个分类分层字段；分层缺失与目标缺失分别处理；完整
   反转依赖所有观察层可比较且达到最小样本量，低样本/缺组时只描述而不能断言。
6. **单一比较设计**：一次只比较一个分类字段中的两组与一个数值目标；不做多组
   检验、多指标校正、加权统计或重复测量模型。
7. **真实数据不外推**：Palmer Penguins 与 Student Performance 是特定公开数据集
   的简化/数学子集；真实数据的结果不保证出现反转；“参考数据”不是绝对真值；
   外部效度未验证。
8. **污染实验范围有限**：只做单一污染类型，不做混合污染；只覆盖一个真实数据集；
   生成机制不等于真实采集/缺失机制；检测指标为按规则的行集合匹配，不是对现实
   错误的全面评估。
9. **性能与平台**：耗时只代表验证机器；CI 为 `ubuntu-latest`，本机为 Windows；
   其他 OS/硬件未验证。在线下载路径未实际验证（见 [testing](testing.md)）。
10. **第一版非目标**：无登录/多用户/云数据库、无外部模型 API、无 Excel/多表
    连接、无机器学习训练、无自动因果推断；UCI Adult 未纳入。

完整未验证项、实际运行结果与测试覆盖见 [testing](testing.md)。
