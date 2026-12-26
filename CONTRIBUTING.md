# 贡献指南（Contributing to DataPrism）

感谢你参与 DataPrism。本项目是五人协作的 Python 开源课程项目：所有分析必须在
本地可复现，所有结论必须有可核对的样本范围与处理审计，所有实验数字只能来自实际
运行。本文约定开发环境、分支与 PR 流程、模块边界、测试要求、数据伦理与分工。
GitHub 网页界面与权限可能随账号/套餐变化，以当前页面和官方文档为准。

## 1. 开发环境

要求 **Python 3.11**（`pyproject.toml` 指定 `>=3.11,<3.12`）、Git 与 PowerShell
（Windows）或常见 shell（macOS/Linux）。不要用项目代码之外的方式修改系统 Python
或把虚拟环境提交进仓库。

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

若 PowerShell 执行策略阻止激活脚本，无需修改系统策略，直接使用虚拟环境解释器：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

镜像源属于个人网络环境，不写入仓库配置或 docs/guide.md 的通用命令；如确需使用，请在
本地临时指定，并确认实际安装的版本。安装后可运行
`python -m pip show dataprism` 与 `python -c "import dataprism; print(dataprism.__version__)"`
确认可编辑安装生效。不要手工修改 `sys.path` 作为长期方案。

`.[dev]` 包含 pytest、coverage、Jupyter/nbclient/nbformat/ipykernel 等开发与
Notebook 依赖；运行时只依赖 pandas、numpy、Streamlit、Plotly、Jinja2、icontract。
依赖版本以 `pyproject.toml` 的区间与实际成功安装环境生成的锁定文件为准，不编造
未测试的版本。

## 2. 开始开发：Issue → 分支 → 提交

### 2.1 先建 Issue，写清验收

每个任务对应一个真实 Issue，至少写清目标、范围（文件/模块）、验收条件、负责人
与依赖。模板：

```markdown
标题：实现 CSV 导入与字段确认

目标：
读取 CSV，保留原始字符串和稳定 row_id。

范围：
src/dataprism/io.py、schema.py 及相关测试。

验收：
- 支持约定编码和大小限制。
- 重复列名被拒绝。
- ID 前导零保留。

负责人：成员 B
依赖：统一 models.py 已合并
```

不要把多个互不相关的功能塞进一个 Issue/PR；也不为凑数量拆分无意义提交。

### 2.2 同步 main 并创建功能分支

```powershell
git status
git switch main
git pull --ff-only origin main
git switch -c feature/data-quality
```

使用 `--ff-only` 避免产生意外合并；若 `git status` 有未提交改动，先提交到当前
功能分支或按第 7 节用 stash 暂存，不要带着不清楚的改动切分支。一个任务一个分支，
分支名示例：`feature/csv-import`、`feature/scenarios`、`feature/stratification`、
`feature/ui`、`feature/reporting`、`fix/missing-value-count`、`docs/setup-guide`。

### 2.3 提交前检查

```powershell
git status
git diff
```

只暂存自己确认过的文件（不要用 `git add -A` 把别人或生成物一起带入）：

```powershell
git add src/dataprism/quality.py tests/test_quality.py
git diff --staged
git commit -m "feat: 实现缺失值与重复行检测"
git push -u origin feature/data-quality
```

提交说明描述实际变化，例如 `feat:`、`fix:`、`test:`、`docs:`；避免只写
`update` 或“修改文件”。提交前运行与改动相关的测试：

```powershell
python -m pytest tests/test_quality.py -q
```

本仓库已有真实历史与合并记录；后续继续沿用 Issue/分支/PR，不重写历史、不强制
推送、不用 `git reset --hard` / `git clean -fd` 处理共享分支。

## 3. 模块边界与分工

公开对象与函数签名以 `src/dataprism/models.py` 和
[docs/接口约定.md](docs/接口约定.md) 为准；实现取舍见
[docs/assumptions.md](docs/assumptions.md)。五名成员按 A～E 角色分工：

| 成员 | 主责代码 | 主要任务 | 建议交叉审查 |
| --- | --- | --- | --- |
| A | `scenarios.py`、`sensitivity.py` | 四方案独立执行、逐步审计、方向反转与差值范围 | C 的统计接口 |
| B | `io.py`、`schema.py`、`quality.py`，真实数据准备脚本 | CSV 解析、类型/配置校验、质量检查与范围检查 | E 的数据准备与来源记录 |
| C | `statistics.py`、`stratification.py` | 两组统计、匹配范围分层、完整反转判定 | A 的方案指标 |
| D | `app.py`、`charts.py` | 五页签、配置校验、会话失效、交互图 | E 的报告展示 |
| E | `reporting.py`、`serialization.py`、模板、演示数据/污染生成、评测 Notebook、CI/文档 | 离线 HTML、严格 JSON、演示与评测、集成发布 | D 的集成流程 |

边界规则：

- `models.py` 与 `docs/接口约定.md` 是统一契约，由 A/E 协调维护。修改公开字段或
  函数签名必须先提共享接口 PR，说明影响与迁移，再同步下游模块与测试；不能自行
  改名或用任意字典替代结果对象。
- 核心分析模块（`src/dataprism/`，除 `app.py`）不得导入 Streamlit；页面不重复
  实现质量规则或统计，只调用公开接口并展示结果。
- 不改其他成员负责的模块或其测试；发现跨模块问题先提 Issue/PR 说明，并与 owner
  确认。共享配置（依赖、`pyproject.toml`、CI）变更须在 PR 中明确说明。
- 模板 `src/dataprism/templates/report.html.j2` 由报告 owner 维护；图表只从结果
  对象生成。数据脚本只写约定的 `data/`、`evaluation/`、`notebooks/` 产物。
- 公开接口不原地修改输入 DataFrame；不引入未经评估的重型依赖、网络下载作为
  启动/测试前置条件或未要求的云/认证/大模型服务。

## 4. Pull Request 与审查

### 4.1 创建 PR

1. 推送分支后，在 GitHub 打开仓库，点击 **Compare & pull request**（或
   Pull requests → New pull request）。
2. 确认 base 为 `main`、compare 为自己的功能分支。
3. 查看 Files changed，确认无无关文件、生成物差异或凭据。
4. 按模板填写标题、实现内容、验证方式、已知限制与关联 Issue。
5. 指定至少一位**其他**成员审查；未完成可先建 Draft PR 并列出剩余工作。

PR 描述模板：

```markdown
实现内容：
- 增加缺失值统计和稳定 row_id 定位。
- 区分原始缺失与转换失败。

验证：
- python -m pytest tests/test_quality.py -q
- 手动加载演示数据检查结果。

已知限制：
- 如有尚未支持的边界，在此说明。

关联任务：
Closes #12
```

只有 PR 真正完成该 Issue 时才写 `Closes #12`，并替换为真实编号。

### 4.2 审查与合并

- 审查人重点检查：接口是否一致、统计是否可核对、是否越界修改他人模块、错误
  处理是否完整、测试是否有意义、文档与实际行为是否一致。
- 在 **Files changed → Review changes** 中评论、Approve 或 Request changes；
  作者继续向同一分支提交并 push，PR 自动更新，不必重开 PR。
- 合并条件：至少一位其他成员完成审查；CI 通过（或明确记录实际运行的验证）；
  无未解决冲突与阻塞问题；未完成项与限制写清楚。
- 可采用 Create a merge commit 保留详细轨迹；若用 Squash and merge 需理解它把
  PR 提交整合为一个。贡献证据应同时保留 Issue、PR、审查与测试记录，不能只按
  提交数量判断工作量。
- 合并后按页面提示删除已合并的远程功能分支；其他人同步：

```powershell
git switch main
git pull --ff-only origin main
```

### 4.3 开发中同步 main 与处理冲突

先提交当前分支改动，再合入 `origin/main`：

```powershell
git fetch origin
git merge origin/main
```

冲突时以 `git status` 定位，与对方作者确认最终内容后手工编辑、删除冲突标记，
运行相关测试再 `git add` / `git commit` / `git push`；不要机械只保留一边，不要
用强制推送或删除别人代码绕过冲突。若决定暂不继续：`git merge --abort`。

### 4.4 当前仓库的协作状态

以下流程是团队约定；**是否已发生、由谁审查、CI 是否在 GitHub 远端通过，以
GitHub 仓库实际 Issue/PR/Actions 页面为准**。当前交付工作区无法创建或验证真实
远端 PR/审查记录，因此不在指南或文档中声称“五人 PR/审查已完成”。本地分支、
提交与测试记录也不能替代远端审查；不要把计划写成已完成。

## 5. 测试与覆盖率

测试不依赖网络、不依赖真实个人数据，使用仓库内小样例或临时 fixture。新增行为
须有有意义的断言（边界、异常、不变量），而不是重复刷覆盖率。

```powershell
# 运行全部测试
python -m pytest

# 只跑相关测试
python -m pytest tests/test_scenarios.py -q

# 覆盖率（CI 使用同一命令）
python -m coverage run --source=dataprism -m pytest
python -m coverage report --fail-under=80
```

- 覆盖率目标为 `dataprism` 包行覆盖率 ≥ 80%（`coverage report --fail-under=80`
  不达标即失败）。不要把与覆盖目标无关的脚本、Notebook 计入包覆盖率。
- 提交前运行与改动相关的测试；合并前运行完整测试与覆盖率命令。若环境无法运行
  某项检查，在 PR/交付说明中写“未运行”，并说明原因，不能写成通过。
- 测试矩阵、已有测试文件与未验证项见 [docs/testing.md](docs/testing.md)。新增
  测试文件请同步更新该文档的矩阵。
- CI workflow 见 `.github/workflows/ci.yml`：Python 3.11、Ubuntu、重新生成演示
  数据并校验可复现、运行同一覆盖率命令。CI **不会**下载真实数据，也不会重跑
  完整评测/Notebook（耗时项在本地验证，见 docs/testing.md）。

## 6. 不要提交隐私、密钥与未授权数据

- 不提交：`.venv/`、缓存、`.coverage`、`htmlcov/`、`.env`、访问令牌、账号凭据、
  个人账单、真实学生隐私数据、来源或许可不明的数据、含敏感内容的 Notebook 输出。
- 上传到 Streamlit 的数据只在当前会话内存中处理，不写回原始文件、不提交到仓库；
  用户上传文件应与仓库示例分开。
- `.env.example` 只能包含变量名与占位值；真实密钥永远不进入 Git 历史、URL 或
  截图。若误提交密钥，立即在 PR 中说明并轮换，不能只删文件。
- 外部数据先核对来源、许可与引用，按 `data/README.md` 记录；不得把真实个人数据
  伪装成合成数据。`data/raw` 与 `data/processed` 中的公开课程数据也要保留
  来源、许可与 SHA-256，不能静默覆盖成不同版本。
- Notebook 提交前清理无关敏感输出；数据与评测产物可能很大时先确认 `.gitignore`
  与团队约定。

## 7. 生成产物与文档更新规则

以下文件原则上由脚本生成，**不要手改结果数字**；修改输入、生成器或方法后重跑并
一起提交，在 PR 中写明生成命令：

| 产物 | 生成命令（以 `--help` 为准） | 约定 |
| --- | --- | --- |
| `data/demo/*.csv`、`data/demo/injected_truth.json` | `python scripts/generate_demo_data.py` | 固定种子 42；重复运行应字节稳定；与手工编辑结果不应混用 |
| `data/processed/*.csv`、`data/sources.json`、`data/README.md`、`configs/datasets/{penguins,student_mat}.json` | `python scripts/prepare_penguins.py`、`python scripts/prepare_students.py` | 保留原始值，追加 `record_id`；记录真实来源/接收日期/SHA-256；不覆盖不同版本源文件 |
| `configs/datasets/demo_injected.json` | 随演示数据理解维护（非准备脚本生成） | 合成 `injected.csv` 的显式配置：`record_id` 标为 `id`，以展示 `duplicate_key` 真值；改动需与 `injected_truth.json` / AppTest 同步 |
| `data/injected/*.csv`、`*.truth.json` | `python scripts/inject_quality_issues.py` | 固定比例/种子；truth 与 CSV 成对更新；不手改真值集合 |
| `evaluation/*.csv`、`*.json` | `python scripts/run_evaluation.py` | 数字只能来自真实运行；空分母、不可计算行保留 |
| `notebooks/evaluation.ipynb` | 重新执行 Notebook 并保存输出 | 不手写“实验已通过”的数字；见 docs/guide.md 的 Notebook 重执行命令 |
| `requirements-lock.txt` | 在实际安装成功的 Python 3.11 环境生成 | 注明 Python 版本与平台；不编造未经安装验证的版本 |

注意：CI 的 `git diff --exit-code -- data/demo` 依赖演示数据已被 Git 跟踪。生成或
更新 `data/demo/` 后要 `git add data/demo` 并提交（`git ls-files data/demo` 应能
列出 5 个文件）；未跟踪文件不会被 `git diff` 检查，`generate_demo_data.py --check`
则独立校验磁盘文件。提交前同时确认 `evaluation/` 等生成物是否按团队约定入库，
不要把只应本地保留的临时/缓存文件一起提交。

文档（`docs/`、根目录说明）中的命令、选项、路径和验证结论必须与最终实现一致；修改
脚本参数或测试命令时同步更新 `docs/guide.md`、`docs/methods.md`、`docs/testing.md` 与
本文件。验证状态分为“已实际运行”与“未验证”；未运行或环境不允许的检查明确
标注，不改写成通过。

## 8. 真实数据与污染实验伦理

1. **只使用公开、可再分发的数据**：项目使用 Palmer Penguins（CC0-1.0）与 UCI
   Student Performance（CC-BY-4.0，数学子集），引用与许可见
   [data/README.md](data/README.md)。代码的 MIT 许可证不覆盖第三方数据；再分发
   时保留署名与许可。不得提交真实学生个人身份信息或来源不明的数据。
2. **如实标注数据来源**：页面与文档区分“真实数据”“合成数据”“人工污染副本”。
   人工污染文件只是模拟质量问题的实验副本，不冒充自然发现、真实采集错误或
   现实数据质量问题；`injected` 与 `truth.json` 必须成对出现。
3. **保留原始与参考数据**：`data/raw/` 保存原始文件字节；`data/processed/` 是
   未注入人工错误的参考版本，只做格式转换、追加 `record_id`，不提前清洗以制造
   “干净真值”。所谓“参考”不等于绝对正确。
4. **不预设结果**：真实数据不保证方向反转；不为了得到反转提示而调整配置、删除
   层或选择性报告。IQR 候选不是错误真值；范围错误在当前方案中只检查、不自动
   修复，必须在评测中如实展示。
5. **真值与基线分开**：每个污染实验保存操作清单、基线/注入增量/最终期望
   `row_id` 集合、实际比例与种子；原数据已有问题不算新注入，基线检出不算 FP；
   空分母返回 `null` 并解释，不设置为 100%。
6. **可复现与可审计**：固定种子与比例；同一输入与种子生成相同内容；评测只读
   已生成文件并记录环境与耗时；Notebook 输出由实际执行生成，不手填。
7. **不作因果/污名化解读**：选择性缺失只模拟“某些记录更容易丢失”的机制，不
   代表真实采集机制；任何分层/反转/污染结果都只描述当前数据与方案，不能用于
   推断因果、评价真实群体或生成综合可信度评分。
8. **不联网依赖**：自动化测试与启动不依赖网络；可选 `--download` 仅作为用户
   显式操作，下载后核对校验值，已验证/未验证状态写入 docs/testing.md。

## 9. 五人交叉审查与提交清单

课程要求每人至少提交一个核心功能 PR 和一个修复或测试 PR，并保留真实 Issue、
PR 与审查记录；不为凑数量拆分无意义提交。推荐交叉审查关系见第 3 节表格：
A 审 C 的统计接口、B 审 E 的数据准备、C 审 A 的方案指标、D 审 E 的报告展示、
E 审 D 的集成流程；共享接口与依赖变更由提出者在 PR 中明确说明。

每次提交前自查：

- [ ] 在正确功能分支，任务范围明确，对应真实 Issue。
- [ ] `git status` / `git diff` 中没有无关文件、凭据、隐私数据或意外生成物。
- [ ] 公开接口与 `models.py`、`docs/接口约定.md` 一致；没有修改他人模块。
- [ ] 核心行为有相应测试，测试是实际运行过的；记录命令与真实结果。
- [ ] 推送分支并创建 PR，关联真实 Issue，指定其他成员审查。
- [ ] 审查意见已处理；CI 通过（或记录实际替代验证）；未完成项与限制写清。
- [ ] 合并后同步最新 `main`，下一任务重新建分支；生成物与文档同步更新。

## 10. 参考

- 课程随附《DataPrism 项目开发说明》与《GitHub 五人协作使用指南》（未随仓库归档，
  以课程资料为准）
- [接口约定](docs/接口约定.md)、[实现假设](docs/assumptions.md)、
  [架构](docs/architecture.md)、[方法](docs/methods.md)、[测试](docs/testing.md)
- [完整指南](docs/guide.md) 的安装、数据准备、运行与验证状态章节（根 `README.md`
  按用户要求保留原项目简介）
- GitHub 官方文档：邀请协作者、身份认证、创建 Pull Request；Git 下载
  <https://git-scm.com/downloads>。网页操作以实际页面为准。
