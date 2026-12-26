"""DataPrism Streamlit application (member D: pages, session state, charts glue).

The page only collects inputs, renders results and manages session state; all
analysis logic is delegated to the shared ``dataprism`` interface modules.  Pages
never re-implement statistics.  Results are keyed by a normalized fingerprint of
file + CSV options + schema + analysis config + scenario ids, so any input change
invalidates previous results.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

import dataprism
from dataprism.charts import (
    DIRECTION_LABELS,
    build_charts,
    category_distribution_figure,
    missing_rate_figure,
    scenario_difference_figure,
    strata_composition_figure,
    strata_difference_figure,
    target_distribution_figure,
)
from dataprism.io import load_csv
from dataprism.models import (
    AnalysisBundle,
    AnalysisConfig,
    ColumnKind,
    ColumnSpec,
    ConfigurationError,
    CsvOptions,
    DatasetValidationError,
    LoadedDataset,
    PRESET_SCENARIOS,
    QualityIssue,
    ScenarioResult,
    ScenarioSpec,
    SensitivitySummary,
    StratifiedResult,
)
from dataprism.quality import inspect_dataset
from dataprism.reporting import render_html
from dataprism.scenarios import run_scenario
from dataprism.schema import apply_schema, infer_schema, validate_config
from dataprism.sensitivity import summarize_sensitivity
from dataprism.serialization import export_json, export_statistics_csv
from dataprism.stratification import analyze_strata

APP_ROOT = Path(__file__).resolve().parent

TAB_LABELS = ("数据与配置", "数据体检", "方案对比", "分层分析", "报告与导出")

KIND_LABELS: dict[ColumnKind, str] = {
    "numeric": "数值",
    "categorical": "类别",
    "datetime": "日期",
    "id": "ID",
    "ignore": "忽略",
}
LABEL_TO_KIND = {label: kind for kind, label in KIND_LABELS.items()}

RULE_LABELS: dict[str, str] = {
    "missing": "原始缺失",
    "duplicate_row": "完全重复行",
    "duplicate_key": "主键重复",
    "conversion_failure": "类型转换失败",
    "iqr_candidate": "IQR 候选异常值",
    "category_distribution": "类别分布",
    "range_violation": "范围违反",
}

SOURCE_KIND_LABELS: dict[str, str] = {
    "upload": "用户上传",
    "real": "真实数据",
    "synthetic": "合成数据",
    "injected": "人工污染副本",
}

SOURCE_KIND_STYLE: dict[str, str] = {
    "upload": "gray",
    "real": "blue",
    "synthetic": "green",
    "injected": "orange",
}

ENCODING_OPTIONS: dict[str, str | None] = {
    "自动检测（BOM → UTF-8 → GB18030）": None,
    "UTF-8 BOM": "utf-8-sig",
    "UTF-8": "utf-8",
    "GB18030": "gb18030",
}


@dataclass(frozen=True)
class DataSourceSpec:
    key: str
    label: str
    kind: str
    path: str | None
    config_path: str | None = None
    notes: str = ""


DATA_SOURCES: tuple[DataSourceSpec, ...] = (
    DataSourceSpec(
        "upload",
        "上传 CSV（用户数据）",
        "upload",
        None,
        None,
        "从本机选择文件，仅在当前会话内存中处理。",
    ),
    DataSourceSpec(
        "penguins",
        "Palmer Penguins（真实数据）",
        "real",
        "data/processed/penguins.csv",
        "configs/datasets/penguins.json",
        "344 条企鹅记录，含真实缺失值；默认比较雌雄体重并按物种分层。",
    ),
    DataSourceSpec(
        "student_mat",
        "UCI Student Performance 数学（真实数据）",
        "real",
        "data/processed/student_mat.csv",
        "configs/datasets/student_mat.json",
        "葡萄牙两所学校数学成绩，默认比较 GP/MS 两校 G3 并按住址分层。",
    ),
    DataSourceSpec(
        "student_mat_injected",
        "UCI Student 数学（人工污染副本：5% 随机缺失，seed 11）",
        "injected",
        "data/injected/student_mat__random_missing__p0.05__seed11.csv",
        "configs/datasets/student_mat.json",
        "由真实参考数据人工注入 5% 随机缺失的演示副本；用于展示“人工污染副本”"
        "标签及其实际体检/方案结果，不代表自然发现或真实采集机制。",
    ),
    DataSourceSpec(
        "demo_clean",
        "演示：干净数据（合成）",
        "synthetic",
        "data/demo/clean.csv",
        None,
        "由 scripts/generate_demo_data.py 以固定种子生成。",
    ),
    DataSourceSpec(
        "demo_simpson",
        "演示：辛普森案例（合成）",
        "synthetic",
        "data/demo/simpson.csv",
        None,
        "总体与分层方向不一致的教学案例。",
    ),
    DataSourceSpec(
        "demo_outlier",
        "演示：异常值敏感案例（合成）",
        "synthetic",
        "data/demo/outlier_sensitive.csv",
        None,
        "S0 与 S2 方向反转的已知答案案例。",
    ),
    DataSourceSpec(
        "demo_injected",
        "演示：人工污染副本（注入缺失/重复/类型错误）",
        "injected",
        "data/demo/injected.csv",
        "configs/datasets/demo_injected.json",
        "人工注入质量问题的副本，不代表真实采集过程。",
    ),
)


@dataclass
class AnalysisRun:
    state_key: str
    issues: list[QualityIssue]
    results: list[ScenarioResult]
    sensitivity: SensitivitySummary
    stratified: StratifiedResult | None
    generated_at: str


@dataclass
class AppContext:
    spec: DataSourceSpec
    dataset_cfg: dict | None
    loaded: LoadedDataset | None
    csv_options: CsvOptions | None
    schema: list[ColumnSpec] | None
    config: AnalysisConfig | None
    scenarios: list[ScenarioSpec]
    state_key: str | None


# --------------------------------------------------------------------------- #
# Pure helpers (unit-tested without a Streamlit runtime)
# --------------------------------------------------------------------------- #

def compute_state_key(
    file_sha256: str,
    csv_options: CsvOptions,
    schema: list[ColumnSpec],
    config: AnalysisConfig,
    scenario_ids: list[str],
    app_version: str | None = None,
) -> str:
    """Deterministic fingerprint of every input that affects analysis results."""
    payload = {
        "app_version": dataprism.__version__ if app_version is None else app_version,
        "file_sha256": file_sha256,
        "csv_options": {
            "encoding": csv_options.encoding,
            "missing_tokens": sorted(csv_options.missing_tokens),
        },
        "schema": [
            {"name": item.name, "kind": item.kind, "minimum": item.minimum, "maximum": item.maximum}
            for item in schema
        ],
        "config": {
            "group_col": config.group_col,
            "value_col": config.value_col,
            "group_a": config.group_a,
            "group_b": config.group_b,
            "stratum_col": config.stratum_col,
            "iqr_multiplier": config.iqr_multiplier,
            "min_group_n": config.min_group_n,
            "zero_tolerance": config.zero_tolerance,
        },
        "scenario_ids": list(scenario_ids),
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def group_label_options(raw_df: pd.DataFrame, group_col: str) -> list[str]:
    """Distinct non-missing labels of a group column, sorted as strings."""
    series = raw_df[group_col].dropna().astype(str).str.strip()
    series = series[series.ne("")]
    return sorted(set(series.tolist()))


def suggest_config(raw_df: pd.DataFrame, schema: list[ColumnSpec]) -> AnalysisConfig | None:
    """Reasonable default analysis config for datasets without a preset."""
    categoricals = [item.name for item in schema if item.kind == "categorical"]
    numerics = [item.name for item in schema if item.kind == "numeric"]
    if not categoricals or not numerics:
        return None

    group_candidates: list[tuple[str, int, pd.Series]] = []
    for column in categoricals:
        values = raw_df[column].dropna().astype(str).str.strip()
        values = values[values.ne("")]
        counts = values.value_counts()
        if len(counts) >= 2:
            group_candidates.append((column, len(counts), counts))
    if not group_candidates:
        return None

    def group_score(item: tuple[str, int, pd.Series]) -> tuple[int, int, int]:
        column, unique_n, _ = item
        lowered = column.lower()
        preferred = any(word in lowered for word in ("group", "sex", "gender", "school"))
        return (0 if preferred else 1, 0 if unique_n == 2 else 1, unique_n)

    group_col, _, counts = min(group_candidates, key=group_score)
    labels = sorted(counts.index.tolist())[:2]
    if len(labels) < 2:
        return None

    def value_score(column: str) -> tuple[int, int]:
        lowered = column.lower()
        if lowered in {"score", "value", "g3", "mean"}:
            return (0, numerics.index(column))
        if any(word in lowered for word in ("score", "mass", "height", "weight", "grade")):
            return (1, numerics.index(column))
        return (2, numerics.index(column))

    value_col = min(numerics, key=value_score)

    stratum_candidates = [
        column
        for column, unique_n, _ in group_candidates
        if column != group_col and 2 <= unique_n <= 12
    ]
    stratum_col: str | None = None
    if stratum_candidates:
        def stratum_score(column: str) -> tuple[int, int]:
            lowered = column.lower()
            preferred = any(word in lowered for word in ("species", "address", "class", "site"))
            return (0 if preferred else 1, stratum_candidates.index(column))

        stratum_col = min(stratum_candidates, key=stratum_score)

    return AnalysisConfig(
        group_col=group_col,
        value_col=value_col,
        group_a=labels[0],
        group_b=labels[1],
        stratum_col=stratum_col,
    )


def schema_to_rows(schema: list[ColumnSpec]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "字段": item.name,
                "类型": KIND_LABELS.get(item.kind, item.kind),
                "最小值": item.minimum,
                "最大值": item.maximum,
            }
            for item in schema
        ],
        columns=["字段", "类型", "最小值", "最大值"],
    )


def rows_to_schema(rows: pd.DataFrame) -> list[ColumnSpec]:
    schema: list[ColumnSpec] = []
    for record in rows.to_dict("records"):
        name = str(record["字段"])
        kind = LABEL_TO_KIND.get(str(record["类型"]), "ignore")
        minimum = record["最小值"]
        maximum = record["最大值"]
        schema.append(
            ColumnSpec(
                name=name,
                kind=kind,  # type: ignore[arg-type]
                minimum=None if minimum is None or pd.isna(minimum) else float(minimum),
                maximum=None if maximum is None or pd.isna(maximum) else float(maximum),
            )
        )
    return schema


def schema_from_config(columns: list[str], dataset_cfg: dict | None) -> list[ColumnSpec] | None:
    """Preset schema from a dataset config JSON, only if it matches the file."""
    items = (dataset_cfg or {}).get("schema")
    if not items:
        return None
    names = {str(item.get("name")) for item in items}
    if not names or set(columns) != names:
        return None
    schema: list[ColumnSpec] = []
    for item in items:
        kind = str(item.get("kind"))
        if kind not in KIND_LABELS:
            return None
        minimum = item.get("minimum")
        maximum = item.get("maximum")
        schema.append(
            ColumnSpec(
                str(item["name"]),
                kind,  # type: ignore[arg-type]
                None if minimum is None else float(minimum),
                None if maximum is None else float(maximum),
            )
        )
    return schema


def direction_text(direction: str | None) -> str:
    if direction is None:
        return "—"
    return DIRECTION_LABELS.get(direction, direction)


def comparison_rows(results: list[ScenarioResult]) -> list[dict]:
    rows: list[dict] = []
    for item in results:
        comparison = item.comparison
        rows.append(
            {
                "方案": f"{item.scenario.id} {item.scenario.name}",
                "状态": "可计算" if comparison.status == "ok" else "不可计算",
                "原因": comparison.reason or "",
                "处理后行数": len(item.processed_df),
                "A 总行数": comparison.a.total_rows,
                "B 总行数": comparison.b.total_rows,
                "A 有效样本": comparison.a.valid_n,
                "B 有效样本": comparison.b.valid_n,
                "A 均值": comparison.a.mean,
                "B 均值": comparison.b.mean,
                "A 中位数": comparison.a.median,
                "B 中位数": comparison.b.median,
                "A 标准差": comparison.a.std,
                "B 标准差": comparison.b.std,
                "均值差（A−B）": comparison.difference,
                "方向": direction_text(comparison.direction),
                "低样本": "是" if comparison.low_sample else "否",
            }
        )
    return rows


def execute_analysis(
    loaded: LoadedDataset,
    csv_options: CsvOptions,
    schema: list[ColumnSpec],
    config: AnalysisConfig,
    scenarios: list[ScenarioSpec],
    state_key: str,
) -> AnalysisRun:
    """Run schema application, quality checks, scenarios and sensitivity."""
    typed_df, conversion_issues = apply_schema(loaded.raw_df, schema)
    validate_config(typed_df, schema, config)
    issues = list(conversion_issues) + list(
        inspect_dataset(loaded.raw_df, typed_df, schema)
    )
    results = [
        run_scenario(loaded.raw_df, typed_df, config, scenario)
        for scenario in scenarios
    ]
    sensitivity = summarize_sensitivity(results, config.zero_tolerance)
    return AnalysisRun(
        state_key=state_key,
        issues=issues,
        results=results,
        sensitivity=sensitivity,
        stratified=None,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Data source helpers
# --------------------------------------------------------------------------- #

def read_config_json(config_path: str | None) -> dict | None:
    if not config_path:
        return None
    path = APP_ROOT / config_path
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def csv_options_from_config(dataset_cfg: dict | None) -> CsvOptions:
    raw = (dataset_cfg or {}).get("csv_options", {})
    tokens = raw.get("missing_tokens") or []
    return CsvOptions(
        encoding=raw.get("encoding"),
        missing_tokens=tuple(str(token) for token in tokens),
    )


def source_signature(content: bytes, options: CsvOptions) -> str:
    digest = hashlib.sha256(content).hexdigest()
    option_part = json.dumps(
        {"encoding": options.encoding, "missing_tokens": sorted(options.missing_tokens)},
        sort_keys=True,
    )
    return f"{digest}|{option_part}"


# --------------------------------------------------------------------------- #
# Widget helpers
# --------------------------------------------------------------------------- #

def _reset_if_invalid(key: str, options: list) -> None:
    if key not in st.session_state:
        return
    current = st.session_state[key]
    if isinstance(current, (list, tuple)):
        # Multiselect state is a list of selected option values.  The previous
        # scalar check treated every list as invalid and reset the user's
        # selection on the next rerun.
        if any(value not in options for value in current):
            del st.session_state[key]
    elif current not in options:
        del st.session_state[key]


def _selectbox(container, label: str, options: list, key: str, default=None, format_func=str):
    _reset_if_invalid(key, options)
    if key in st.session_state:
        return container.selectbox(label, options, key=key, format_func=format_func)
    index = options.index(default) if default in options else 0
    return container.selectbox(
        label, options, index=index, key=key, format_func=format_func
    )


def _multiselect(container, label: str, options: list, key: str, default: list, format_func=str):
    _reset_if_invalid(key, options)
    if key in st.session_state:
        return container.multiselect(label, options, key=key, format_func=format_func)
    return container.multiselect(
        label, options, default=default, key=key, format_func=format_func
    )


def _sig_token() -> str:
    return str(st.session_state.get("dataset_sig", "none"))[:10]


# --------------------------------------------------------------------------- #
# Sidebar: steps, data source, global configuration
# --------------------------------------------------------------------------- #

def _render_step_status(run_fresh: bool) -> None:
    run = st.session_state.get("analysis") if run_fresh else None
    loaded = st.session_state.get("dataset")
    steps = [
        ("1 数据与配置", loaded is not None),
        ("2 数据体检", run is not None),
        ("3 方案对比", run is not None),
        ("4 分层分析", run is not None and run.stratified is not None),
        ("5 报告与导出", run is not None),
    ]
    lines = [
        f"- {name}：{'已完成' if done else '未完成'}" for name, done in steps
    ]
    st.markdown("**流程状态**\n" + "\n".join(lines))


def _select_source() -> DataSourceSpec:
    spec_map = {item.key: item for item in DATA_SOURCES}
    options = [item.key for item in DATA_SOURCES]
    choice = _selectbox(
        st.sidebar,
        "数据源",
        options,
        "source_key",
        default="upload",
        format_func=lambda key: spec_map[key].label,
    )
    return spec_map[choice]


def _load_source(
    spec: DataSourceSpec,
) -> tuple[LoadedDataset | None, CsvOptions | None, dict | None]:
    dataset_cfg = read_config_json(spec.config_path)

    if spec.kind == "upload":
        uploaded = st.sidebar.file_uploader("选择 CSV 文件", type=["csv"], key="uploader")
        encoding_label = _selectbox(
            st.sidebar,
            "文件编码",
            list(ENCODING_OPTIONS.keys()),
            "encoding_choice",
            default=list(ENCODING_OPTIONS.keys())[0],
        )
        missing_text = st.sidebar.text_input(
            "额外缺失标记（逗号分隔，留空表示仅空字符串）",
            key="missing_tokens_input",
        )
        if uploaded is None:
            return None, None, dataset_cfg
        content = uploaded.getvalue()
        filename = uploaded.name
        tokens = tuple(
            token.strip()
            for token in missing_text.replace("，", ",").split(",")
            if token.strip()
        )
        options = CsvOptions(encoding=ENCODING_OPTIONS[encoding_label], missing_tokens=tokens)
    else:
        if not spec.path:
            st.sidebar.error("数据源配置缺少文件路径。")
            return None, None, dataset_cfg
        path = APP_ROOT / spec.path
        if not path.exists():
            preparation_hint = ""
            if spec.kind == "synthetic":
                preparation_hint = "请先运行 scripts/generate_demo_data.py。"
            elif spec.kind == "injected":
                preparation_hint = "请先运行 scripts/generate_demo_data.py。"
            elif spec.kind == "real":
                preparation_hint = (
                    "请先按 data/README.md 运行对应准备脚本"
                    "（scripts/prepare_penguins.py 或 scripts/prepare_students.py）。"
                )
            st.sidebar.warning(
                f"文件尚未生成：{spec.path}。{preparation_hint}"
            )
            return None, None, dataset_cfg
        content = path.read_bytes()
        filename = path.name
        options = csv_options_from_config(dataset_cfg)
        cfg_bits = []
        if options.encoding:
            cfg_bits.append(f"编码 {options.encoding}")
        if options.missing_tokens:
            cfg_bits.append("缺失标记 " + "、".join(options.missing_tokens))
        st.sidebar.caption(
            f"文件：{spec.path}" + (f"；{'; '.join(cfg_bits)}" if cfg_bits else "")
        )

    signature = source_signature(content, options)
    st.session_state["csv_options"] = options
    if st.session_state.get("dataset_sig") == signature:
        return st.session_state.get("dataset"), options, dataset_cfg

    st.session_state["dataset_sig"] = None
    st.session_state["dataset"] = None
    st.session_state["schema_applied"] = None
    try:
        loaded = load_csv(content, filename, options)
    except DatasetValidationError as exc:
        st.sidebar.error(f"数据无法加载：{exc}")
        return None, options, dataset_cfg
    except Exception as exc:  # noqa: BLE001 - malformed input must not dump a stack
        st.sidebar.error(f"数据无法加载：{exc}")
        return None, options, dataset_cfg

    st.session_state["dataset"] = loaded
    st.session_state["dataset_sig"] = signature

    preset_schema = schema_from_config(list(loaded.raw_df.columns), dataset_cfg)
    if preset_schema is not None:
        st.session_state["schema_applied"] = preset_schema
    else:
        try:
            st.session_state["schema_applied"] = infer_schema(loaded.raw_df)
        except Exception as exc:  # noqa: BLE001 - keep the page usable
            st.sidebar.error(
                f"字段类型推断失败：{exc}。当前数据源也没有可用的预设字段配置。"
            )
            st.session_state["schema_applied"] = None
    return loaded, options, dataset_cfg


def _applied_schema() -> list[ColumnSpec] | None:
    if st.session_state.get("dataset_sig") is None:
        return None
    schema = st.session_state.get("schema_applied")
    if not schema:
        return None
    return schema


def _render_analysis_config(
    loaded: LoadedDataset | None,
    schema: list[ColumnSpec] | None,
    dataset_cfg: dict | None,
) -> AnalysisConfig | None:
    st.sidebar.markdown("**全局分析配置**")
    if loaded is None or schema is None:
        st.sidebar.caption("加载数据并确认字段后才能配置分析。")
        return None

    categoricals = [item.name for item in schema if item.kind == "categorical"]
    numerics = [item.name for item in schema if item.kind == "numeric"]
    if not categoricals or not numerics:
        st.sidebar.warning("字段配置中至少需要一个类别列和一个数值列。")
        return None

    preset = (dataset_cfg or {}).get("analysis") or {}
    suggestion = suggest_config(loaded.raw_df, schema)
    token = _sig_token()

    group_default = preset.get("group_col")
    if group_default not in categoricals:
        group_default = suggestion.group_col if suggestion else categoricals[0]
    if group_default not in categoricals:
        group_default = categoricals[0]
    group_col = _selectbox(
        st.sidebar,
        "分组字段",
        categoricals,
        f"cfg_group_{token}",
        default=group_default,
    )

    labels = group_label_options(loaded.raw_df, group_col)
    if len(labels) < 2:
        st.sidebar.warning(f"分组字段「{group_col}」至少需要两个不同取值。")
        return None

    a_default = preset.get("group_a")
    b_default = preset.get("group_b")
    if suggestion and suggestion.group_col == group_col:
        if a_default not in labels:
            a_default = suggestion.group_a
        if b_default not in labels:
            b_default = suggestion.group_b
    if a_default not in labels:
        a_default = labels[0]
    if b_default not in labels:
        b_default = labels[1] if labels[1] != a_default else labels[0]
    group_a = _selectbox(st.sidebar, "A 组标签", labels, f"cfg_group_a_{token}", default=a_default)
    group_b = _selectbox(st.sidebar, "B 组标签", labels, f"cfg_group_b_{token}", default=b_default)

    value_default = preset.get("value_col")
    if value_default not in numerics:
        value_default = suggestion.value_col if suggestion else numerics[0]
    if value_default not in numerics:
        value_default = numerics[0]
    value_col = _selectbox(st.sidebar, "目标数值字段", numerics, f"cfg_value_{token}", default=value_default)

    stratum_options = ["（不使用分层）"] + [col for col in categoricals if col != group_col]
    stratum_default = preset.get("stratum_col")
    if stratum_default not in stratum_options:
        stratum_default = suggestion.stratum_col if suggestion else None
    stratum_choice = _selectbox(
        st.sidebar,
        "分层字段",
        stratum_options,
        f"cfg_stratum_{token}",
        default=stratum_default if stratum_default in stratum_options else stratum_options[0],
    )
    stratum_col = None if stratum_choice == "（不使用分层）" else stratum_choice

    iqr_multiplier = st.sidebar.number_input(
        "IQR 倍数",
        min_value=0.1,
        max_value=10.0,
        value=float(preset.get("iqr_multiplier", 1.5)),
        step=0.1,
        format="%.1f",
        key=f"cfg_iqr_{token}",
    )
    min_group_n = st.sidebar.number_input(
        "最小样本数（低样本提示阈值）",
        min_value=1,
        max_value=100000,
        value=int(preset.get("min_group_n", 5)),
        step=1,
        key=f"cfg_min_n_{token}",
    )
    zero_tolerance = st.sidebar.number_input(
        "方向判定容差",
        min_value=0.0,
        max_value=1.0,
        value=float(preset.get("zero_tolerance", 1e-9)),
        format="%.2e",
        key=f"cfg_tol_{token}",
    )

    return AnalysisConfig(
        group_col=group_col,
        value_col=value_col,
        group_a=group_a,
        group_b=group_b,
        stratum_col=stratum_col,
        iqr_multiplier=float(iqr_multiplier),
        min_group_n=int(min_group_n),
        zero_tolerance=float(zero_tolerance),
    )


def _render_scenario_selector() -> list[ScenarioSpec]:
    names = {item.id: f"{item.id} {item.name}" for item in PRESET_SCENARIOS}
    ids = [item.id for item in PRESET_SCENARIOS]
    selected = _multiselect(
        st.sidebar,
        "参与比较的方案",
        ids,
        "scenario_ids",
        default=ids,
        format_func=lambda sid: names[sid],
    )
    if not selected:
        st.sidebar.warning("至少选择一个方案。")
        return []
    return [item for item in PRESET_SCENARIOS if item.id in selected]


def _build_context() -> tuple[AppContext, bool]:
    with st.sidebar:
        st.title("DataPrism")
        st.caption(f"数据集体检与偏差实验室 · v{dataprism.__version__}")
        st.divider()
        spec = _select_source()
        loaded, csv_options, dataset_cfg = _load_source(spec)
        schema = _applied_schema()
        config = _render_analysis_config(loaded, schema, dataset_cfg)
        scenarios = _render_scenario_selector()

        state_key: str | None = None
        if loaded and csv_options and schema and config and scenarios:
            state_key = compute_state_key(
                loaded.sha256,
                csv_options,
                schema,
                config,
                [item.id for item in scenarios],
            )

        st.divider()
        clicked = st.button(
            "执行体检与方案分析",
            type="primary",
            width="stretch",
            key="run_analysis",
            disabled=state_key is None,
        )

        run = st.session_state.get("analysis")
        run_fresh = (
            run is not None
            and state_key is not None
            and run.state_key == state_key
        )
        if run is not None and state_key is not None and not run_fresh:
            st.warning("数据或配置已变化，旧分析结果已失效，请重新执行分析。")
        st.divider()
        _render_step_status(run_fresh)

    context = AppContext(
        spec=spec,
        dataset_cfg=dataset_cfg,
        loaded=loaded,
        csv_options=csv_options,
        schema=schema,
        config=config,
        scenarios=scenarios,
        state_key=state_key,
    )
    return context, clicked


def _effective_run(context: AppContext) -> AnalysisRun | None:
    run = st.session_state.get("analysis")
    if run is None or context.state_key is None:
        return None
    if run.state_key != context.state_key:
        return None
    return run


def _run_analysis(context: AppContext) -> None:
    if not (context.loaded and context.csv_options and context.schema and context.config and context.state_key):
        st.error("请先完成数据加载和字段配置。")
        return
    try:
        run = execute_analysis(
            context.loaded,
            context.csv_options,
            context.schema,
            context.config,
            context.scenarios,
            context.state_key,
        )
    except (ConfigurationError, DatasetValidationError) as exc:
        st.error(f"数据或配置不合法：{exc}")
        return
    except Exception as exc:  # noqa: BLE001 - surface unexpected failures without a stack dump
        st.error(f"分析执行失败：{exc}")
        return
    st.session_state["analysis"] = run


# --------------------------------------------------------------------------- #
# Tab 1: data & configuration
# --------------------------------------------------------------------------- #

def _render_welcome() -> None:
    st.subheader("欢迎使用 DataPrism")
    st.markdown(
        "上传 CSV 或选择演示数据后，确认字段类型与比较配置，即可完成"
        "数据体检、四方案对比、分层分析和报告导出。"
    )
    quick = [item for item in DATA_SOURCES if item.key != "upload"]
    columns = st.columns(3)

    def choose_source(source_key: str) -> None:
        # Callbacks run before widgets are instantiated on the rerun, which is
        # the supported way to change another widget's session key.
        st.session_state["source_key"] = source_key

    for index, spec in enumerate(quick):
        with columns[index % 3]:
            exists = bool(spec.path) and (APP_ROOT / spec.path).exists()
            st.button(
                spec.label,
                key=f"welcome_{spec.key}",
                width="stretch",
                on_click=choose_source,
                args=(spec.key,),
            )
            st.caption(
                ("可用。 " if exists else "文件尚未生成。 ") + SOURCE_KIND_LABELS[spec.kind]
            )
            if spec.notes:
                st.caption(spec.notes)


def _source_label_banner(context: AppContext) -> None:
    if context.loaded is None:
        return
    kind_label = SOURCE_KIND_LABELS[context.spec.kind]
    style = SOURCE_KIND_STYLE[context.spec.kind]
    st.markdown(f"数据来源标签：:{style}[**{kind_label}**]（{context.spec.label}）")
    if context.spec.notes:
        st.caption(context.spec.notes)


def _render_schema_editor(context: AppContext) -> None:
    st.markdown("**字段配置（类型确认）**")
    schema = context.schema
    if schema is None:
        st.error("字段配置不可用：请检查数据加载或字段类型推断是否完成。")
        return
    edited = st.data_editor(
        schema_to_rows(schema),
        column_config={
            "字段": st.column_config.TextColumn("字段", disabled=True, required=True),
            "类型": st.column_config.SelectboxColumn(
                "类型", options=list(KIND_LABELS.values()), required=True
            ),
            "最小值": st.column_config.NumberColumn("最小值（数值列可选）"),
            "最大值": st.column_config.NumberColumn("最大值（数值列可选）"),
        },
        hide_index=True,
        num_rows="fixed",
        width="stretch",
        key=f"schema_editor_{_sig_token()}",
    )
    if st.button("应用字段配置", key="apply_schema", help="修改类型或范围后点击应用，使分析配置生效"):
        st.session_state["schema_applied"] = rows_to_schema(edited)
        st.rerun()


def _render_validation(context: AppContext) -> None:
    st.markdown("**配置校验**")
    if context.config is None:
        st.warning("尚未形成完整的分析配置，请先在上方和侧栏完成字段与比较设置。")
        return
    if context.loaded is None or context.schema is None:
        return
    try:
        typed_df, _ = apply_schema(context.loaded.raw_df, context.schema)
        validate_config(typed_df, context.schema, context.config)
    except (ConfigurationError, DatasetValidationError) as exc:
        st.error(f"配置不合法：{exc}")
        return
    st.success("当前配置通过校验。")


def render_tab_data(context: AppContext) -> None:
    if context.loaded is None:
        _render_welcome()
        return

    _source_label_banner(context)
    loaded = context.loaded
    info_cols = st.columns(5)
    info_cols[0].metric("文件", loaded.filename)
    info_cols[1].metric("记录数", f"{len(loaded.raw_df):,}")
    info_cols[2].metric("字段数", len(loaded.raw_df.columns))
    info_cols[3].metric("编码", loaded.encoding)
    info_cols[4].metric("SHA-256", loaded.sha256[:12] + "…")
    st.caption(f"完整 SHA-256：{loaded.sha256}")

    st.markdown("**数据预览（原始字符串，前 100 行）**")
    preview = loaded.raw_df.head(100).rename_axis("row_id").reset_index()
    st.dataframe(preview, width="stretch", height=300)

    _render_schema_editor(context)
    _render_validation(context)


# --------------------------------------------------------------------------- #
# Tab 2: quality inspection
# --------------------------------------------------------------------------- #

def _issue_title(issue: QualityIssue) -> str:
    rule = RULE_LABELS.get(issue.rule_id, issue.rule_id)
    column = issue.column or "整表"
    return f"{rule} · {column} · {issue.count}/{issue.denominator}"


def render_tab_quality(context: AppContext, run: AnalysisRun | None) -> None:
    st.markdown("数据体检针对完整上传数据执行；问题记录仅预览前 100 条 row_id。")
    if st.button("重新执行体检与方案分析", key="rerun_quality", disabled=context.state_key is None):
        _run_analysis(context)
        run = _effective_run(context)
    if run is None:
        st.info("尚未生成体检结果：请在左侧点击「执行体检与方案分析」。")
        return

    severities = {"error": 0, "warning": 0, "info": 0}
    for issue in run.issues:
        severities[issue.severity] = severities.get(issue.severity, 0) + 1
    metric_cols = st.columns(4)
    metric_cols[0].metric("问题对象数", len(run.issues))
    metric_cols[1].metric("错误级", severities.get("error", 0))
    metric_cols[2].metric("警告级", severities.get("warning", 0))
    metric_cols[3].metric("提示级", severities.get("info", 0))

    st.plotly_chart(
        missing_rate_figure(run.issues), width="stretch", key="chart_missing_rate"
    )

    category_issues = [
        issue
        for issue in run.issues
        if issue.rule_id == "category_distribution" and issue.column is not None
    ]
    if category_issues:
        category_labels = {
            issue.column: (
                f"{issue.column}（非缺失 {issue.count} / {issue.denominator}，"
                f"缺失 {issue.denominator - issue.count}）"
            )
            for issue in category_issues
            if issue.column is not None
        }
        category_options = [issue.column for issue in category_issues if issue.column is not None]
        category_column = _selectbox(
            st,
            "类别分布（超过 20 类时图上仅显示前 20 类，其余合并为“其他”；完整计数见问题参数）",
            category_options,
            "quality_category_column",
            default=category_options[0],
            format_func=lambda column: category_labels[column],
        )
        category_issue = next(
            issue
            for issue in category_issues
            if issue.column == category_column
        )
        st.plotly_chart(
            category_distribution_figure(category_issue),
            width="stretch",
            key="chart_category_distribution",
        )

    present_rules = sorted({issue.rule_id for issue in run.issues})
    filter_labels = {rule: RULE_LABELS.get(rule, rule) for rule in present_rules}
    selected_rules = _multiselect(
        st,
        "按规则筛选",
        present_rules,
        "rule_filter",
        default=present_rules,
        format_func=lambda rule: filter_labels[rule],
    )
    for issue in run.issues:
        if issue.rule_id not in selected_rules:
            continue
        with st.expander(_issue_title(issue)):
            st.markdown(issue.message)
            if issue.parameters:
                st.json(issue.parameters)
            if issue.row_ids:
                shown = issue.row_ids[:100]
                st.caption(
                    f"涉及 row_id 预览（前 {len(shown)} 条，共 {len(issue.row_ids)} 条）"
                )
                st.dataframe(pd.DataFrame({"row_id": shown}), width="stretch")
            else:
                st.caption("该规则不产生逐行定位列表。")


# --------------------------------------------------------------------------- #
# Tab 3: scenario comparison
# --------------------------------------------------------------------------- #

def render_tab_scenarios(context: AppContext, run: AnalysisRun | None) -> None:
    if run is None:
        st.info("尚无方案结果：请先在左侧点击「执行体检与方案分析」。")
        return

    st.markdown("**方案统计结果**")
    st.dataframe(
        pd.DataFrame(comparison_rows(run.results)),
        width="stretch",
        hide_index=True,
        column_config={
            "A 均值": st.column_config.NumberColumn(format="%.4f"),
            "B 均值": st.column_config.NumberColumn(format="%.4f"),
            "A 中位数": st.column_config.NumberColumn(format="%.4f"),
            "B 中位数": st.column_config.NumberColumn(format="%.4f"),
            "A 标准差": st.column_config.NumberColumn(format="%.4f"),
            "B 标准差": st.column_config.NumberColumn(format="%.4f"),
            "均值差（A−B）": st.column_config.NumberColumn(format="%.4f"),
        },
    )
    st.caption(
        "S0 与 S1 的有效目标均值通常相同，这是正确结果；二者的区别在于行数与有效样本数。"
    )

    sensitivity = run.sensitivity
    st.info(sensitivity.message)
    sens_cols = st.columns(4)
    sens_cols[0].metric("可计算方案", "、".join(sensitivity.calculable_ids) or "无")
    sens_cols[1].metric("不可计算方案", "、".join(sensitivity.incalculable_ids) or "无")
    sens_cols[2].metric("低样本方案", "、".join(sensitivity.low_sample_ids) or "无")
    if sensitivity.difference_min is None or sensitivity.difference_max is None:
        sens_cols[3].metric("差值范围", "不可计算")
    else:
        sens_cols[3].metric(
            "差值范围",
            f"{sensitivity.difference_min:.4f} ~ {sensitivity.difference_max:.4f}",
        )
    if sensitivity.direction_reversed:
        st.warning("可计算方案中同时出现严格正差和严格负差：结果对处理方案敏感。")
    if sensitivity.reversed_vs_baseline_ids:
        st.warning(
            "相对基准方案 S0 方向相反的方案："
            + "、".join(sensitivity.reversed_vs_baseline_ids)
        )

    st.plotly_chart(
        scenario_difference_figure(run.results, run_tolerance(context)),
        width="stretch",
        key="chart_scenario_difference",
    )

    st.markdown("**A/B 目标分布箱线图**")
    ids = [item.scenario.id for item in run.results]
    display = {item.scenario.id: f"{item.scenario.id} {item.scenario.name}" for item in run.results}
    scenario_id = _selectbox(
        st, "选择方案查看分布", ids, "distribution_scenario", default="S0", format_func=lambda sid: display[sid]
    )
    chosen = next(item for item in run.results if item.scenario.id == scenario_id)
    if context.config is not None:
        st.plotly_chart(
            target_distribution_figure(
                chosen.processed_df,
                context.config,
                chosen.scenario.id,
                chosen.scenario.name,
            ),
            width="stretch",
            key="chart_target_distribution",
        )
        st.caption("箱线图基于所选方案处理后的数据绘制，标题已标注方案；不表示原始分布。")

    st.markdown("**处理审计记录**")
    audit_id = _selectbox(
        st, "选择方案查看审计", ids, "audit_scenario", default="S0", format_func=lambda sid: display[sid]
    )
    audit_result = next(item for item in run.results if item.scenario.id == audit_id)
    for step in audit_result.audit:
        title = (
            f"{step.operation} · {'已执行' if step.status == 'applied' else '跳过'} · "
            f"{step.rows_before} → {step.rows_after} 行"
        )
        with st.expander(title):
            st.markdown(step.message)
            if step.parameters:
                st.json(step.parameters)
            if step.removed_row_ids:
                shown = step.removed_row_ids[:100]
                st.caption(f"删除 row_id 预览（前 {len(shown)} 条，共 {len(step.removed_row_ids)} 条）")
                st.dataframe(pd.DataFrame({"row_id": shown}), width="stretch")
            if step.changes:
                shown_changes = step.changes[:100]
                st.caption(f"修改单元格预览（前 {len(shown_changes)} 条，共 {len(step.changes)} 条）")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "row_id": change.row_id,
                                "列": change.column,
                                "修改前": "null" if change.before is None else str(change.before),
                                "修改后": "null" if change.after is None else str(change.after),
                                "原因": change.reason,
                            }
                            for change in shown_changes
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )


def run_tolerance(context: AppContext) -> float:
    return context.config.zero_tolerance if context.config else 1e-9


# --------------------------------------------------------------------------- #
# Tab 4: stratified analysis
# --------------------------------------------------------------------------- #

def render_tab_strata(context: AppContext, run: AnalysisRun | None) -> None:
    if run is None:
        st.info("尚无分析结果：请先在左侧点击「执行体检与方案分析」。")
        return
    config = context.config
    if config is None or config.stratum_col is None:
        st.info("尚未配置分层字段：请在左侧「全局分析配置」中选择一个分层字段。")
        return

    ids = [item.scenario.id for item in run.results]
    display = {item.scenario.id: f"{item.scenario.id} {item.scenario.name}" for item in run.results}
    scenario_id = _selectbox(
        st, "选择要分层分析的方案", ids, "strata_scenario", default="S0", format_func=lambda sid: display[sid]
    )
    if st.button("运行分层分析", key="run_strata"):
        chosen = next(item for item in run.results if item.scenario.id == scenario_id)
        try:
            run.stratified = analyze_strata(chosen.processed_df, config, chosen.scenario.id)
        except ConfigurationError as exc:
            st.error(f"分层配置不合法：{exc}")
            return
        st.session_state["analysis"] = run

    stratified = run.stratified
    if stratified is None:
        st.caption("点击「运行分层分析」生成结果。默认建议选择 S0 基准方案。")
        return
    if stratified.scenario_id != scenario_id:
        st.warning(
            f"当前展示的是方案 {stratified.scenario_id} 的分层结果；已切换的方案需重新运行分层分析。"
        )

    st.markdown("**总体与匹配范围总体**")
    cols = st.columns(2)
    with cols[0]:
        st.markdown(f"该方案全部记录（方案 {stratified.scenario_id}）")
        overall = stratified.overall
        st.write(
            f"状态：{'可计算' if overall.status == 'ok' else '不可计算'}；"
            f"有效样本 A={overall.a.valid_n}，B={overall.b.valid_n}；"
            f"均值差：{'—' if overall.difference is None else f'{overall.difference:.4f}'}；"
            f"方向：{direction_text(overall.direction)}"
        )
    with cols[1]:
        st.markdown("匹配样本范围总体（分层字段非缺失）")
        matched = stratified.matched_overall
        st.write(
            f"状态：{'可计算' if matched.status == 'ok' else '不可计算'}；"
            f"有效样本 A={matched.a.valid_n}，B={matched.b.valid_n}；"
            f"均值差：{'—' if matched.difference is None else f'{matched.difference:.4f}'}；"
            f"方向：{direction_text(matched.direction)}"
        )
        st.caption(f"因分层字段缺失被排除的记录数：{len(stratified.excluded_missing_row_ids)}")

    if stratified.complete_reversal:
        st.warning("完整方向反转：匹配样本范围内各层差值均与总体严格相反。该提示不作因果解释。")
    else:
        st.info(stratified.message)

    st.markdown("**各层结果**")
    rows = []
    for stratum in stratified.strata:
        comparison = stratum.comparison
        rows.append(
            {
                "层": stratum.label,
                "状态": "可比较" if comparison.status == "ok" else "不可比较",
                "A 有效样本": comparison.a.valid_n,
                "B 有效样本": comparison.b.valid_n,
                "A 均值": comparison.a.mean,
                "B 均值": comparison.b.mean,
                "均值差（A−B）": comparison.difference,
                "方向": direction_text(comparison.direction),
                "A 构成%": None if stratum.a_share is None else stratum.a_share * 100,
                "B 构成%": None if stratum.b_share is None else stratum.b_share * 100,
                "低样本": "是" if comparison.low_sample else "否",
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        width="stretch",
        hide_index=True,
        column_config={
            "A 均值": st.column_config.NumberColumn(format="%.4f"),
            "B 均值": st.column_config.NumberColumn(format="%.4f"),
            "均值差（A−B）": st.column_config.NumberColumn(format="%.4f"),
            "A 构成%": st.column_config.NumberColumn(format="%.1f"),
            "B 构成%": st.column_config.NumberColumn(format="%.1f"),
        },
    )

    chart_cols = st.columns(2)
    with chart_cols[0]:
        st.plotly_chart(
            strata_difference_figure(
                stratified,
                config.zero_tolerance if config is not None else 1e-9,
            ),
            width="stretch",
            key="chart_strata_difference",
        )
    with chart_cols[1]:
        st.plotly_chart(
            strata_composition_figure(stratified),
            width="stretch",
            key="chart_strata_composition",
        )


# --------------------------------------------------------------------------- #
# Tab 5: report & export
# --------------------------------------------------------------------------- #

def build_bundle(context: AppContext, run: AnalysisRun) -> AnalysisBundle | None:
    if not (context.loaded and context.csv_options and context.schema and context.config):
        return None
    return AnalysisBundle(
        project_version=dataprism.__version__,
        generated_at=run.generated_at,
        filename=context.loaded.filename,
        file_sha256=context.loaded.sha256,
        raw_row_count=len(context.loaded.raw_df),
        raw_column_count=len(context.loaded.raw_df.columns),
        csv_options=context.csv_options,
        schema=list(context.schema),
        config=context.config,
        issues=list(run.issues),
        scenarios=list(run.results),
        sensitivity=run.sensitivity,
        stratified=run.stratified,
    )


def _try_generate(func, *args, **kwargs) -> tuple[str | bytes | None, str | None]:
    try:
        return func(*args, **kwargs), None
    except Exception as exc:  # noqa: BLE001 - keep page usable when export fails
        return None, f"生成失败：{exc}"


def render_tab_report(context: AppContext, run: AnalysisRun | None) -> None:
    if run is None:
        st.info("尚无分析结果：请先执行体检与方案分析，再导出报告。")
        return
    bundle = build_bundle(context, run)
    if bundle is None:
        st.error("会话中缺少数据或配置快照，无法创建报告包。")
        return

    _source_label_banner(context)

    with st.expander("配置摘要（报告将包含以下信息）"):
        st.write(
            {
                "文件": bundle.filename,
                "SHA-256": bundle.file_sha256,
                "记录数 / 字段数": f"{bundle.raw_row_count} / {bundle.raw_column_count}",
                "编码": bundle.csv_options.encoding or "自动检测",
                "缺失标记": list(bundle.csv_options.missing_tokens),
                "生成时间（UTC）": bundle.generated_at,
                "项目版本": bundle.project_version,
            }
        )
        st.write("分析配置")
        st.json(
            {
                "group_col": bundle.config.group_col,
                "value_col": bundle.config.value_col,
                "group_a": bundle.config.group_a,
                "group_b": bundle.config.group_b,
                "stratum_col": bundle.config.stratum_col,
                "iqr_multiplier": bundle.config.iqr_multiplier,
                "min_group_n": bundle.config.min_group_n,
                "zero_tolerance": bundle.config.zero_tolerance,
            }
        )
        st.write("字段配置")
        st.dataframe(schema_to_rows(bundle.schema), hide_index=True, width="stretch")
        st.write("已运行方案：", "、".join(item.scenario.id for item in bundle.scenarios))
        if bundle.stratified is not None:
            st.write(
                f"分层结果：方案 {bundle.stratified.scenario_id}，分层字段 {bundle.stratified.stratum_col}"
            )
        else:
            st.write("分层结果：未生成")

    include_row_audit = st.checkbox(
        "JSON 中导出逐行审计明细（removed_row_ids / 单元格修改；可能包含原始内容）",
        value=False,
        key="include_row_audit",
    )

    charts, chart_error = _try_generate(build_charts, bundle)
    if chart_error:
        st.warning(f"图表构建失败：{chart_error}")
        charts = {}

    html_text, html_error = _try_generate(render_html, bundle, charts)
    json_text, json_error = _try_generate(export_json, bundle, include_row_audit)
    csv_bytes, csv_error = _try_generate(export_statistics_csv, bundle)

    stem = Path(bundle.filename).stem or "dataprism"
    download_cols = st.columns(3)
    with download_cols[0]:
        st.markdown("**HTML 报告（离线可用）**")
        if html_text is None:
            st.caption(html_error)
        else:
            st.download_button(
                "下载 HTML 报告",
                data=html_text,
                file_name=f"{stem}_dataprism_report.html",
                mime="text/html",
                key="download_html",
                width="stretch",
            )
    with download_cols[1]:
        st.markdown("**JSON 分析记录**")
        if json_text is None:
            st.caption(json_error)
        else:
            st.download_button(
                "下载 JSON",
                data=json_text,
                file_name=f"{stem}_dataprism_analysis.json",
                mime="application/json",
                key="download_json",
                width="stretch",
            )
    with download_cols[2]:
        st.markdown("**各方案统计 CSV**")
        if csv_bytes is None:
            st.caption(csv_error)
        else:
            st.download_button(
                "下载 CSV",
                data=csv_bytes,
                file_name=f"{stem}_dataprism_statistics.csv",
                mime="text/csv",
                width="stretch",
                key="download_csv",
            )

    st.caption(
        "HTML 报告内嵌图表脚本，可断网打开；JSON 不包含完整原始表。"
        "逐行审计需显式勾选后才写入 JSON。"
    )


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def main() -> None:
    st.set_page_config(page_title="DataPrism 数据集体检与偏差实验室", layout="wide")
    context, run_clicked = _build_context()

    if run_clicked:
        _run_analysis(context)

    run = _effective_run(context)

    tabs = st.tabs(list(TAB_LABELS))
    with tabs[0]:
        render_tab_data(context)
    with tabs[1]:
        render_tab_quality(context, run)
    with tabs[2]:
        render_tab_scenarios(context, run)
    with tabs[3]:
        render_tab_strata(context, run)
    with tabs[4]:
        render_tab_report(context, run)

    st.divider()
    st.caption(
        "DataPrism 提供描述性统计，不自动推断因果关系；"
        "「未发现问题」不等于数据完全可靠。"
    )


if __name__ == "__main__":
    main()
