# data/ 目录说明

本目录存放 DataPrism 的演示数据与第三方真实数据。合成演示数据（`demo/`）由
`scripts/generate_demo_data.py` 使用固定种子 42 生成（成员 E 负责）；真实数据
只使用公开发布的课程数据集，不包含任何真实个人隐私数据。

## 目录结构

```text
data/
├── README.md            # 本文件：来源、许可、转换方法与校验值
├── sources.json         # 机器可读的来源记录
├── raw/                 # 第三方原始来源文件（未修改）
│   ├── penguins.csv
│   └── student-mat.csv
├── processed/           # 可上传的标准逗号 CSV（UTF-8）
│   ├── penguins.csv
│   └── student_mat.csv
└── demo/                # 合成演示数据（由 scripts/generate_demo_data.py 生成，暂未入库）
    ├── clean.csv
    ├── injected.csv
    ├── simpson.csv
    └── outlier_sensitive.csv
```

## 数据集与许可

| 数据集 | 用途 | 许可 | 来源 |
| --- | --- | --- | --- |
| Palmer Penguins（简化表） | 真实缺失值演示、页面联调 | CC0-1.0 | <https://allisonhorst.github.io/palmerpenguins/> |
| UCI Student Performance（student-mat） | 真实数据演示与污染实验基础 | CC-BY-4.0 | <https://archive.ics.uci.edu/dataset/320/student+performance> |

引用方式：

- Horst AM, Hill AP, Gorman KB (2020). palmerpenguins: Palmer Archipelago
  (Antarctica) penguin data. R package. doi:10.5281/zenodo.3960218
- P. Cortez and A. Silva. Using Data Mining to Predict Secondary School Student
  Performance. Proceedings of 5th FUBUTEC 2008, pp. 5-12, Porto, Portugal, 2008.

项目代码的 MIT 许可证不覆盖第三方数据，数据再分发遵循上表许可。

## 转换方法（processed 文件如何得到）

当前 `processed/` 中的文件由成员 D 为页面演示预先转换，规则如下；成员 B 的
`scripts/prepare_penguins.py`、`scripts/prepare_students.py` 落地后应能复现相同输出。

1. `penguins.csv`
   - 原始简化表按 UTF-8 字符串读取（`NA` 保持原样，不提前清洗）。
   - 追加唯一 `record_id` 列（1 起始，保持原始行顺序），标记为 ID 字段。
   - 输出 UTF-8 逗号 CSV。缺失标记 `NA` 由 `configs/datasets/penguins.json`
     中的 `csv_options.missing_tokens` 显式声明，不修改通用导入器默认行为。
2. `student_mat.csv`
   - 原始文件为分号分隔（`student-mat.csv`），先按 `sep=";"` 读取。
   - 追加唯一 `record_id` 列（仅用于追溯，不代表官方学号）。
   - 输出 UTF-8 逗号 CSV，数值原样保留；`G3` 等成绩零分是合法值。
   - `school`、`address` 等代码字段按类别处理，不当作连续数值。

原始文件与转换文件的 SHA-256 记录在 `sources.json` 与
`configs/datasets/*.json` 中，重新下载时先核对校验值，不得静默覆盖不同版本。

## 其他说明

- UCI Adult 数据集为可选项，第一版未纳入演示入口，暂不入库。
- 合成演示数据（`demo/`）与真实数据分离：`simpson.csv`、
  `outlier_sensitive.csv` 携带已知答案，用于验证方向反转判定；真实数据
  不保证出现方向反转，结果以实际运行为准。
- 页面会对数据源显示标签：真实数据 / 合成数据 / 人工污染副本。
  人工污染副本（如 `data/demo/injected.csv`、后续 `data/injected/`）
  模拟质量问题，不代表真实采集过程。
