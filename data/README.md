# data/ 目录说明

本目录保存 DataPrism 的真实数据准备产物（`raw/`、`processed/`、`sources.json`、本文件），
以及分开维护的合成演示数据（`demo/`）与人工污染副本（`injected/`）。真实数据均为公开发布的
研究/课程数据集，不包含真实个人隐私数据；合成演示数据由 `scripts/generate_demo_data.py`
使用固定种子 42 生成，人工污染副本由 `scripts/inject_quality_issues.py` 生成，
二者均不代表真实采集过程。

## 来源与下载声明

- 本交付中已准备数据集的原始文件均由**用户在本地提供**（接收日期：2026-12-26）。
  `retrieved_date` 是本地接收日期，**不是在线下载日期**；准备脚本在本次交付中没有联网下载。
- 原始来源文件已按字节保存在 `data/raw/`；如需从外部原件重建，可用 `--raw PATH`
  指定本地原始文件（Penguins CSV，或内含 `student.zip` → `student-mat.csv` 的
  Student Performance 压缩包/分号 CSV）。准备脚本只读取输入文件，不修改它们。
- 准备脚本的 `--download` 是**显式可选**操作，默认关闭，应用启动与测试都不访问网络。
  官方下载 URL 与期望 SHA-256 记录在 `data/sources.json` 与本文档；
  **本交付未联网验证在线下载路径**，本地来源记录的 `download_verified` 为 `false`。

## 目录结构

- `raw/`：第三方原始来源文件，逐字节保留（不修改、不清洗、不转换）。
- `processed/`：由 `scripts/prepare_penguins.py`、`scripts/prepare_students.py`
  从 `raw/` 重新生成的标准 UTF-8 逗号 CSV（LF 换行），可供 DataPrism 加载/上传。
- `sources.json`：机器可读的来源、版本、接收日期、许可、引用与 SHA-256 记录。
- `demo/`、`injected/`：合成演示数据与人工污染副本（由其他脚本生成），不属于本准备流程。
- `README.md`：本文件，由准备脚本根据实际生成的文件哈希重新渲染。

## 当前已准备的数据集

| 数据集 | 记录数 | 列数 | 许可 | 原始文件 SHA-256 | 处理后文件 SHA-256 |
| --- | ---: | ---: | --- | --- | --- |
| Palmer Penguins（简化表） | 344 | 9 | CC0-1.0 | `f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93` | `2ab43189e0ea7dde681b2050881fa09c4963d4ac79f9d3d6fafb8a032d61d8e7` |
| UCI Student Performance（数学） | 395 | 34 | CC-BY-4.0 | `e47f9ee225e1ee6e69b7564e6dac7123e80b8486677fe111f351964cef5dec80` | `7863291d9db2166684630c5a0efefa2e6aa7c2f85e4bdfe40db207ff519db390` |

列数包含追加的 `record_id` 列（即源列数 + 1）。

## 数据集详情

### Palmer Penguins（简化表）

- 数据集 ID：`palmer_penguins_simplified`
- 来源页面：<https://allisonhorst.github.io/palmerpenguins/>
- 许可：CC0-1.0。项目代码的 MIT 许可**不覆盖**第三方数据；
  再分发时请保留引用与许可说明，具体以来源页面为准。
- 版本说明：palmerpenguins simplified penguins table: 344 records, 8 source columns; supplied as local CSV, no explicit release/version label in the file
- 接收日期：2026-12-26；`retrieval_method = local_user_supplied_file`；`download_verified = false`
- 获取说明：原始文件由用户在本地提供；脚本只读并原样复制到 data/raw/penguins.csv，未修改用户输入文件，本次准备未联网下载。
- 引用：Horst AM, Hill AP, Gorman KB (2020). palmerpenguins: Palmer Archipelago (Antarctica) penguin data. R package. doi:10.5281/zenodo.3960218
- 原始文件：`data/raw/penguins.csv`（15,241 bytes，SHA-256 `f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93`）
- 处理后文件：`data/processed/penguins.csv`（16,519 bytes，SHA-256 `2ab43189e0ea7dde681b2050881fa09c4963d4ac79f9d3d6fafb8a032d61d8e7`）
- 字段配置：`configs/datasets/penguins.json`
- 转换说明：读取原始 UTF-8 逗号 CSV；保持记录顺序与全部字段值（包括字符串 NA）不变，在首列追加从 1 开始的唯一 record_id；以 UTF-8、逗号分隔、LF 换行的 CSV 输出。不清洗、不填补、不去重；NA 仅由 configs/datasets/penguins.json 的 csv_options.missing_tokens 显式声明。

### UCI Student Performance（数学）

- 数据集 ID：`uci_student_mat`
- 来源页面：<https://archive.ics.uci.edu/dataset/320/student+performance>
- 许可：CC-BY-4.0。项目代码的 MIT 许可**不覆盖**第三方数据；
  再分发时请保留引用与许可说明，具体以来源页面为准。
- 版本说明：UCI Student Performance (student+performance.zip -> student.zip -> student-mat.csv): 395 records, 33 source columns; no explicit release/version label in the supplied files
- 接收日期：2026-12-26；`retrieval_method = local_user_supplied_file`；`download_verified = false`
- 获取说明：原始文件由用户在本地提供（student+performance.zip 或 zip 原件，内含 student.zip → student-mat.csv）；脚本只读并在内存中解压，将原始压缩包与原始 CSV 成员字节原样保存到 data/raw/，未修改用户输入文件，本次准备未联网下载。
- 引用：P. Cortez and A. Silva. Using Data Mining to Predict Secondary School Student Performance. Proceedings of 5th FUBUTEC 2008, pp. 5-12, Porto, Portugal, April 2008.
- 原始文件：`data/raw/student-mat.csv`（56,993 bytes，SHA-256 `e47f9ee225e1ee6e69b7564e6dac7123e80b8486677fe111f351964cef5dec80`）
- 原始压缩包：`data/raw/student+performance.zip`（40,735 bytes，SHA-256 `82ae9d66437b9808df42e8c89d2bb179c46e9cfbcf06f38abc1d20b3b747e177`）
  - 内存中解压的原始成员链（中间压缩包不另落盘）：
    - `student.zip`：20,478 bytes，SHA-256 `4f671ae4598c20bb4e64de0f65931c98a609a52e383604e2601bd8f7e3822427`
    - `student.zip!/student-mat.csv`：56,993 bytes，SHA-256 `e47f9ee225e1ee6e69b7564e6dac7123e80b8486677fe111f351964cef5dec80`
- 处理后文件：`data/processed/student_mat.csv`（43,465 bytes，SHA-256 `7863291d9db2166684630c5a0efefa2e6aa7c2f85e4bdfe40db207ff519db390`）
- 字段配置：`configs/datasets/student_mat.json`
- 转换说明：从原始 student+performance.zip（或 zip 原件）在内存中解压 student.zip 并取出 student-mat.csv；按分号分隔、双引号转义的标准 CSV 语法解析后，保持记录顺序与全部字段值不变，在首列追加从 1 开始的唯一 record_id；以 UTF-8、逗号分隔、LF 换行的 CSV 输出。不清洗、不填补、不去重；G3 零分保留；不拼接 student-por.csv。

## 转换与不提前清洗的约定

1. **原样保留**：两个准备脚本只读原始文件；`data/raw/` 中的文件是用户所给源文件的原字节
   （Student 的 `student-mat.csv` 是从 `student+performance.zip` → `student.zip` 在内存中
   原样取出的成员字节）。不修改用户输入文件，不对缺失、异常值、重复记录或零分做任何清洗。
2. **record_id**：处理后在首列追加从 1 开始、按原始记录顺序递增的唯一 `record_id`；
   其余字段名、顺序和值保持原样。`record_id` 仅用于追溯及污染实验中的整行复制，
   不是官方学生编号，也不等同于通用导入器按最终输入记录重新分配的 `row_id`。
3. **Penguins 的 `NA`**：`data/processed/penguins.csv` 中的 `NA` 仍是字符串，不提前转空或删除；
   `configs/datasets/penguins.json` 的 `csv_options.missing_tokens` 显式声明 `["NA"]`，
   由导入器在体检阶段按缺失处理，不改变通用导入器的默认行为。`year` 为 `ignore`；
   `sex`/`species`/`island` 为类别；四项体型测量为数值。
4. **Student 的分号转逗号**：原始 `student-mat.csv` 以分号分隔并大量使用双引号；
   脚本按标准 CSV 语法（分号分隔、双引号转义）解析后重写为 UTF-8 逗号 CSV，
   解析后的字段值不变（例如 `"GP"` 写成 `GP`，带引号的数字写成数字）。只使用
   `student-mat.csv`，不拼接 `student-por.csv`；`G3` 的零分是合法成绩，全部保留。
   `school`、`address` 等代码字段为类别；`G1`/`G2`/`G3` 为数值且范围 0–20；
   其他有序量表字段按数值类型，并附 UCI 数据说明中的取值范围；范围仅用于质量检查提示，
   不在准备阶段删除或改写任何数值。
5. **输出格式**：`data/processed/` 均为 UTF-8（无 BOM）、逗号分隔、LF 换行、首行表头，
   不含索引列，可由 `pandas.read_csv` 读取。
6. **确定性**：相同原始字节与接收日期下重复运行，脚本输出（raw/processed/config/
   sources/README）字节一致；脚本先校验并构造全部内容，再用临时文件 + `os.replace` 原子写入。

## 复现方法

在仓库根目录、已按 README 安装 Python 3.11 依赖后运行：

```powershell
.\.venv\Scripts\python.exe scripts\prepare_penguins.py
.\.venv\Scripts\python.exe scripts\prepare_students.py
```

- 默认只使用本地文件，**不访问网络**。默认来源优先使用 `data/raw/` 中 SHA-256 与已知
  期望一致的原始文件；若 `data/raw/` 缺失，请用 `--raw PATH` 指定本地原始文件。若 `data/raw/`
  已有文件哈希与期望不一致，脚本不会静默沿用，而会要求用 `--raw` 提供真实原件。
- `--raw PATH`：指定本地原始文件。Penguins 为逗号 CSV；Student 可为分号 CSV，也可为
  压缩包（`student+performance.zip`、其中的 `student.zip`，或直接含 `student-mat.csv` 的 zip）。
  脚本只读该文件，不修改输入文件。
- `--root ROOT`：把输出根目录改到指定位置，用于临时目录中的小型 fixture 测试
  （默认是仓库根）；不会改动 `--raw` 指向的输入文件。
- 重复运行是幂等的：相同原始字节与接收日期得到相同输出；脚本会打印实际 SHA-256、
  记录数与列数。
- 自动化测试（不依赖网络；使用临时小型 fixture 与仓库现有原始文件校验）：

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_preparation.py -q
```

## 显式可选的在线下载（本交付未验证）

`--download` 是唯一会访问网络的入口，默认关闭，应用启动与测试都不依赖网络：

- 下载前若目标 `data/raw/` 文件已存在且 SHA-256 与已知期望不同，立即拒绝覆盖（不发送网络请求）；
- 下载内容先校验 SHA-256，一致后才原子写入；不一致则不写入任何文件；
- 网络失败不影响本地流程：若仍有可用的本地原始文件（含 `--raw`），脚本打印警告后继续；
  没有可用本地文件时以非零状态明确失败。

| 数据集 | 下载 URL | 期望 SHA-256 |
| --- | --- | --- |
| Palmer Penguins（简化表） | <https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv> | `f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93` |
| UCI Student Performance（数学） | <https://archive.ics.uci.edu/static/public/320/student+performance.zip> | `82ae9d66437b9808df42e8c89d2bb179c46e9cfbcf06f38abc1d20b3b747e177` |

上表的期望值来自已知官方来源信息及本地接收文件的实测 SHA-256；
**本次交付没有运行真实联网下载**，因此这些下载 URL 与 `--download` 路径未经验证。
离线测试只以注入的假 opener 验证哈希校验与不覆盖未知哈希等逻辑。

## 许可与引用

- 项目代码采用 MIT 许可证；该许可证**不覆盖** `data/raw/` 与 `data/processed/` 中的第三方数据。
- **Palmer Penguins（简化表）**：CC0-1.0。Horst AM, Hill AP, Gorman KB (2020). palmerpenguins: Palmer Archipelago (Antarctica) penguin data. R package. doi:10.5281/zenodo.3960218
  来源：<https://allisonhorst.github.io/palmerpenguins/>
- **UCI Student Performance（数学）**：CC-BY-4.0。P. Cortez and A. Silva. Using Data Mining to Predict Secondary School Student Performance. Proceedings of 5th FUBUTEC 2008, pp. 5-12, Porto, Portugal, April 2008.
  来源：<https://archive.ics.uci.edu/dataset/320/student+performance>
- 许可以来源页面为准；再分发时请保留相应署名与许可说明。`data/sources.json` 保存机器可读版本。

## 未纳入、未验证与使用限制

- **Adult**：UCI Adult 为可选扩展，第一版**未纳入**数据准备、UI 或评测；本交付**未下载、未验证**，
  仅作为可选条目列在 `data/sources.json` 的 `optional_not_included` 中。
- **在线下载路径未验证**：本交付的原始文件来自用户本地提供；
  未运行真实联网的 `--download`，下载 URL 与期望 SHA-256 已记录，但不声称已联网验证。
- **不保证方向反转**：真实数据用于真实缺失值演示与污染实验；是否出现方向变化只由实际运行结果决定。
- **“参考数据”不是绝对真值**：`data/processed/student_mat.csv` 只是未注入人工错误的版本，
  不代表现实世界绝对准确无偏。
- **不做提前清洗**：原始缺失、异常值、重复行、类型错误等留给通用导入器与方案阶段识别处理；
  本目录不把 `NA` 置空，不删除零分，不去重，不填补。

## 相关文件

- `scripts/prepare_penguins.py`、`scripts/prepare_students.py`、`scripts/_data_common.py`
- `configs/datasets/penguins.json`、`configs/datasets/student_mat.json`
- `data/sources.json`、`data/README.md`
- `tests/test_preparation.py`（不联网；临时小型 fixture + 仓库文件校验）
