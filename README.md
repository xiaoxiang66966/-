# -开源软件大作业
开源软件大作业

大连理工大学24级开源软件基础   
组员：  
项目介绍：暂无  

## 本地运行与页面说明（成员 D）

页面与图表由成员 D 负责：`dataprism-interface/app.py`、`src/dataprism/charts.py`。

```powershell
cd dataprism-interface
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"   # pyproject.toml（成员 E）合并前，可先手动安装：
# pandas numpy plotly streamlit jinja2 icontract pytest coverage
$env:PYTHONPATH = "src"
python -m streamlit run app.py
```

页面测试（状态键与图表，不依赖其他成员未合并的模块实现）：

```powershell
cd dataprism-interface
$env:PYTHONPATH = "src"
python -m pytest tests/test_charts.py tests/test_app_ui.py
```

页面提供五个页签：数据与配置、数据体检、方案对比、分层分析、报告与导出。
数据源入口带来源标签：

- 真实数据：Palmer Penguins、UCI Student Performance（数学），文件与来源记录见 `data/README.md`、`data/sources.json`、`configs/datasets/`；
- 合成数据：`data/demo/*.csv`，由成员 E 的 `scripts/generate_demo_data.py` 生成（文件缺失时页面给出提示，不影响真实数据演示）；
- 人工污染副本：`data/demo/injected.csv`，标签与真实/合成数据区分显示。

说明：页面调用共享接口（`接口约定.md`）。在成员 B（`io/schema/quality`）、
成员 C（`statistics/stratification`）、成员 E（`reporting/serialization`）的模块合并前，
对应步骤会显示“模块尚未实现”的友好提示，不会崩溃；合并后即可完成全流程。
任何文件或配置变化都会使旧分析结果失效，页面提示重新执行。
