"""Strict JSON and CSV export for DataPrism analysis bundles (member E).

Public contract (``docs/接口约定.md``)::

    export_json(bundle: AnalysisBundle, include_row_audit: bool = False) -> str
    export_statistics_csv(bundle: AnalysisBundle) -> bytes

Design notes
------------
* ``ScenarioResult.processed_df`` and the raw input table are never serialized.
* Row-level audit data -- ``QualityIssue.row_ids``, ``AuditStep.removed_row_ids``,
  ``AuditStep.changes`` and ``StratifiedResult.excluded_missing_row_ids`` -- is
  omitted by default.  ``include_row_audit=True`` adds those details only; the
  aggregate counts stay available in both modes.
* JSON is produced with ``json.dumps(..., allow_nan=False)`` after an explicit
  recursive conversion of numpy / pandas / datetime values.  Non-finite floats
  (NaN, +Inf, -Inf) are *explicitly* normalised to ``null``; their number is
  reported in ``serialization.nonfinite_values_to_null`` so the conversion is
  visible rather than silent and the output always parses with ``json.loads``.
* Text cells in the statistics CSV are guarded against spreadsheet formula
  injection (``= + - @`` after optional leading whitespace get a leading
  apostrophe); numeric cells are written as plain numbers.
"""
from __future__ import annotations

import csv
import io
import json
import math
import unicodedata
from collections.abc import Mapping
from datetime import date, datetime, timedelta
from decimal import Decimal
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from .models import AnalysisBundle, JsonValue

#: Fixed column order of the per-scenario statistics CSV export.
STATISTICS_CSV_COLUMNS: tuple[str, ...] = (
    "scenario_id",
    "scenario_name",
    "status",
    "reason",
    "n_a",
    "n_b",
    "mean_a",
    "mean_b",
    "difference",
    "direction",
    "low_sample",
)

#: Version of the JSON document layout (independent of the project version).
FORMAT_VERSION = "1.0"

#: Shared method notes, also shown in the HTML report.
METHODS: tuple[str, ...] = (
    "统计口径：均值差 = mean(A) − mean(B)；方向以 zero_tolerance 判定："
    "差值严格大于容差为 A 较高，严格小于负容差为 B 较高，否则为近似相同。",
    "标准差为样本标准差（ddof=1）；有效样本数 n<2 时为 null。",
    "任一组没有有效目标值时方案状态为 insufficient_data，差值、方向与均值差为 null；"
    "任一组有效样本数小于 min_group_n 时标记 low_sample，但仍展示描述性统计。",
    "四个预设方案均从同一 typed_df 独立执行：S0 基准（不处理目标值）；"
    "S1 删除目标无效记录；S2 完全重复 → 删除目标无效 → 合并 A/B 的 IQR 候选过滤；"
    "S3 完全重复 → 合并 A/B 中位数填补。",
    "IQR 边界使用 pandas 线性插值分位数，在去重并删除无效目标后的 A/B 合并数据上计算；"
    "有效样本少于 4 或 IQR=0 时跳过过滤，并在审计中标记 skipped。",
    "敏感性汇总仅基于实际运行的方案：direction_reversed 表示可计算方案中同时存在严格正差"
    "与严格负差；reversed_vs_baseline_ids 仅在 S0 可计算且差值不接近零时列出。",
    "分层比较同时给出方案全部记录的总体、排除分层缺失后的匹配总体与各层结果；"
    "完整方向反转只以匹配总体为基准，要求所有观察到的层都可比较、达到最小样本量且差值"
    "严格与匹配总体相反。",
    "质量比例 = count / denominator；分母为 0 时比例不可计算，记为 null，"
    "不写成 0% 或 100%。",
    "row_id 是 CSV 表头之后的第几条数据记录（从 1 开始），不是文本物理行号；"
    "CSV 默认仅将空字符串与仅空白字符串视为缺失，其余缺失标记由 missing_tokens 配置。",
    "分类列超过 20 类时，类别分布图只显示前 20 类（其余合并为“其他”）；"
    "完整类别计数保留在质量问题的 parameters 中。",
)

#: Shared limitation notes, also shown in the HTML report.
LIMITATIONS: tuple[str, ...] = (
    "仅提供描述性统计与探索性对比，不进行显著性检验、不绘制置信区间、不作因果推断、"
    "不自动选择“最佳”方案，也不输出综合可信度评分。",
    "未发现质量规则命中不等于数据完全可靠；IQR 候选异常可能包含真实极端值，"
    "不能当作人工错误真值。",
    "敏感性提示只覆盖本次已运行的方案；改变字段配置、分组、分层、缺失标记或方案集合后"
    "结论可能变化。",
    "分层结论仅适用于观察到的层；不可比较层与低样本层不触发完整反转，"
    "所有反转提示均不作因果解释。",
    "分组之外与分层字段缺失的记录不参与相应比较，其数量记录在审计或分层排除计数中；"
    "请结合样本范围解读结果。",
    "默认报告与 JSON 不包含完整原始表或处理后表，默认也不含逐行 row_id；"
    "仅显式开启 include_row_audit=True 的 JSON 才包含逐行审计明细，"
    "其中可能含原始单元格内容，请谨慎分享。",
    "范围违反只检查、不自动修复；预设方案不会自动删除所有候选异常，也不会自动修复类型"
    "错误；类别分布只陈述比例，不自动断言公平或错误。",
    "日期时间字段不参与第一版数值比较；ID 字段不参与数值统计；未使用抽样权重，"
    "结果为当前样本的未加权描述。",
    "分析包不直接保存来源标签；来源类型、版本、许可与引用请以应用页面、data/sources.json "
    "及上传者说明为准。真实数据不保证出现方向反转。",
    "HTML 报告中的数值为便于阅读的格式化显示；完整精度以 JSON 分析记录为准。",
)


# --------------------------------------------------------------------------- #
# Recursive JSON conversion
# --------------------------------------------------------------------------- #
class _ConversionStats:
    """Counts values that needed an explicit non-finite -> null conversion."""

    __slots__ = ("nonfinite",)

    def __init__(self) -> None:
        self.nonfinite = 0


def _convert(value: Any, stats: _ConversionStats) -> JsonValue:
    """Recursively convert *value* into strict-JSON-compatible Python values.

    numpy / pandas scalars become Python scalars, timestamps become ISO 8601
    strings, missing values become ``None`` and non-finite floats become
    ``None`` (and are counted in *stats*).  Unknown objects fall back to
    ``str(value)`` so export never emits a non-serializable object.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return None

    # NumPy temporal scalars must come before int/float: np.timedelta64 is a
    # subclass of np.signedinteger (and NaT is a valid timedelta64 value).
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            return None
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.timedelta64):
        if np.isnat(value):
            return None
        return pd.Timedelta(value).isoformat()

    # bool must be checked before int (bool is a subclass of int).
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            stats.nonfinite += 1
            return None
        return number
    if isinstance(value, Decimal):
        if not value.is_finite():
            stats.nonfinite += 1
            return None
        return float(value)
    if isinstance(value, str):
        return value
    if isinstance(value, Enum):
        return _convert(value.value, stats)

    # Datetime-like values: missing -> null, otherwise ISO 8601 text.
    if isinstance(value, (pd.Timestamp, datetime, date)):
        try:
            is_missing = bool(pd.isna(value))
        except (TypeError, ValueError):
            is_missing = False
        if is_missing:
            return None
        return value.isoformat()
    if isinstance(value, (pd.Timedelta, timedelta)):
        try:
            iso = value.isoformat()  # pandas Timedelta has isoformat
        except AttributeError:
            return str(value)
        return iso

    # Array-like pandas / numpy containers.
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _convert(value.item(), stats)
        return [_convert(item, stats) for item in value.tolist()]
    if isinstance(value, (pd.Series, pd.Index)):
        return [_convert(item, stats) for item in value.tolist()]

    if isinstance(value, Mapping):
        return {
            str(key): _convert(item, stats) for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_convert(item, stats) for item in value]
    if isinstance(value, (set, frozenset)):
        ordered = sorted(value, key=lambda item: repr(item))
        return [_convert(item, stats) for item in ordered]

    if isinstance(value, np.generic):
        # Remaining numpy scalar kinds (void, str_, bytes_, ...).
        try:
            return _convert(value.item(), stats)
        except (TypeError, ValueError):
            return str(value)

    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")

    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat):
        try:
            return str(isoformat())
        except (TypeError, ValueError):
            return str(value)

    return str(value)


def to_jsonable(value: Any) -> JsonValue:
    """Return a strict-JSON-compatible copy of *value* (non-finite -> null)."""
    return _convert(value, _ConversionStats())


# --------------------------------------------------------------------------- #
# Payload construction (explicit mapping -- never dataclasses.asdict)
# --------------------------------------------------------------------------- #
def _issue_payload(issue: Any, include_row_audit: bool) -> dict[str, Any]:
    row_ids = list(issue.row_ids) if issue.row_ids is not None else []
    denominator = issue.denominator
    ratio: float | None = None
    try:
        if denominator is not None and float(denominator) > 0:
            ratio = float(issue.count) / float(denominator)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        ratio = None
    parameters = issue.parameters if issue.parameters is not None else {}
    item: dict[str, Any] = {
        "rule_id": issue.rule_id,
        "column": issue.column,
        "severity": issue.severity,
        "count": issue.count,
        "denominator": denominator,
        "ratio": ratio,
        "message": issue.message,
        "parameters": parameters,
        "row_id_count": len(row_ids),
    }
    if include_row_audit:
        item["row_ids"] = row_ids
    return item


def _group_payload(group: Any) -> dict[str, Any]:
    return {
        "label": group.label,
        "total_rows": group.total_rows,
        "valid_n": group.valid_n,
        "mean": group.mean,
        "median": group.median,
        "std": group.std,
    }


def _comparison_payload(comparison: Any) -> dict[str, Any]:
    return {
        "status": comparison.status,
        "reason": comparison.reason,
        "a": _group_payload(comparison.a),
        "b": _group_payload(comparison.b),
        "difference": comparison.difference,
        "direction": comparison.direction,
        "low_sample": bool(comparison.low_sample),
    }


def _change_payload(change: Any) -> dict[str, Any]:
    return {
        "row_id": change.row_id,
        "column": change.column,
        "before": change.before,
        "after": change.after,
        "reason": change.reason,
    }


def _audit_payload(step: Any, include_row_audit: bool) -> dict[str, Any]:
    removed = list(step.removed_row_ids) if step.removed_row_ids is not None else []
    changes = list(step.changes) if step.changes is not None else []
    parameters = step.parameters if step.parameters is not None else {}
    item: dict[str, Any] = {
        "operation": step.operation,
        "status": step.status,
        "rows_before": step.rows_before,
        "rows_after": step.rows_after,
        "removed_count": len(removed),
        "change_count": len(changes),
        "message": step.message,
        "parameters": parameters,
    }
    if include_row_audit:
        item["removed_row_ids"] = removed
        item["changes"] = [_change_payload(change) for change in changes]
    return item


def _scenario_payload(result: Any, include_row_audit: bool) -> dict[str, Any]:
    # processed_df is deliberately never read or serialized.
    return {
        "scenario": {
            "id": result.scenario.id,
            "name": result.scenario.name,
        },
        # Flattened duplicates keep simple consumers convenient.
        "id": result.scenario.id,
        "name": result.scenario.name,
        "comparison": _comparison_payload(result.comparison),
        "audit": [_audit_payload(step, include_row_audit) for step in result.audit],
    }


def _comparison_is_comparable(comparison: Any) -> bool:
    """Mirror the reporting/stratification notion of a comparable layer."""
    if comparison.status != "ok" or comparison.difference is None:
        return False
    try:
        return math.isfinite(float(comparison.difference))
    except (TypeError, ValueError, OverflowError):
        return False


def _sensitivity_payload(sensitivity: Any) -> dict[str, Any]:
    return {
        "calculable_ids": list(sensitivity.calculable_ids),
        "incalculable_ids": list(sensitivity.incalculable_ids),
        "low_sample_ids": list(sensitivity.low_sample_ids),
        "direction_reversed": bool(sensitivity.direction_reversed),
        "reversed_vs_baseline_ids": list(sensitivity.reversed_vs_baseline_ids),
        "difference_min": sensitivity.difference_min,
        "difference_max": sensitivity.difference_max,
        "message": sensitivity.message,
    }


def _stratified_payload(stratified: Any, include_row_audit: bool) -> dict[str, Any]:
    excluded = (
        list(stratified.excluded_missing_row_ids)
        if stratified.excluded_missing_row_ids is not None
        else []
    )
    strata = [
        {
            "label": stratum.label,
            "comparison": _comparison_payload(stratum.comparison),
            "a_share": stratum.a_share,
            "b_share": stratum.b_share,
        }
        for stratum in stratified.strata
    ]
    incomparable = [
        stratum.label
        for stratum in stratified.strata
        if not _comparison_is_comparable(stratum.comparison)
    ]
    low_sample = [
        stratum.label for stratum in stratified.strata if stratum.comparison.low_sample
    ]
    item: dict[str, Any] = {
        "scenario_id": stratified.scenario_id,
        "stratum_col": stratified.stratum_col,
        "overall": _comparison_payload(stratified.overall),
        "matched_overall": _comparison_payload(stratified.matched_overall),
        "excluded_missing_count": len(excluded),
        "strata": strata,
        "incomparable_strata": incomparable,
        "low_sample_strata": low_sample,
        "complete_reversal": bool(stratified.complete_reversal),
        "message": stratified.message,
    }
    if include_row_audit:
        item["excluded_missing_row_ids"] = excluded
    return item


def _schema_payload(schema: Any) -> list[dict[str, Any]]:
    return [
        {
            "name": column.name,
            "kind": column.kind,
            "minimum": column.minimum,
            "maximum": column.maximum,
        }
        for column in schema
    ]


def _config_payload(config: Any) -> dict[str, Any]:
    return {
        "group_col": config.group_col,
        "value_col": config.value_col,
        "group_a": config.group_a,
        "group_b": config.group_b,
        "stratum_col": config.stratum_col,
        "iqr_multiplier": config.iqr_multiplier,
        "min_group_n": config.min_group_n,
        "zero_tolerance": config.zero_tolerance,
    }


def _csv_options_payload(options: Any) -> dict[str, Any]:
    return {
        "encoding": options.encoding,
        "missing_tokens": list(options.missing_tokens),
        "max_bytes": options.max_bytes,
        "max_rows": options.max_rows,
        "max_columns": options.max_columns,
    }


def _source_payload(bundle: AnalysisBundle) -> dict[str, Any]:
    """Source metadata available in the bundle.

    ``AnalysisBundle`` does not carry a source kind/label, so this block only
    repeats the filename and explicitly says where the real label lives.  The
    exporter must not infer "real" / "synthetic" / "injected" from filenames.
    """
    return {
        "filename": bundle.filename,
        "note": (
            "分析包不直接保存来源标签（真实数据 / 合成数据 / 人工污染副本 / 用户上传）；"
            "请以应用页面的数据来源标签、data/sources.json 与上传者说明为准。"
        ),
    }


def _build_payload(bundle: AnalysisBundle, include_row_audit: bool) -> dict[str, Any]:
    stratified = (
        _stratified_payload(bundle.stratified, include_row_audit)
        if bundle.stratified is not None
        else None
    )
    return {
        "format_version": FORMAT_VERSION,
        "project_version": bundle.project_version,
        "generated_at": bundle.generated_at,
        "filename": bundle.filename,
        "file_sha256": bundle.file_sha256,
        "raw_row_count": bundle.raw_row_count,
        "raw_column_count": bundle.raw_column_count,
        "csv_options": _csv_options_payload(bundle.csv_options),
        "schema": _schema_payload(bundle.schema),
        "config": _config_payload(bundle.config),
        "source": _source_payload(bundle),
        "issues": [
            _issue_payload(issue, include_row_audit) for issue in bundle.issues
        ],
        "scenarios": [
            _scenario_payload(result, include_row_audit)
            for result in bundle.scenarios
        ],
        "sensitivity": _sensitivity_payload(bundle.sensitivity),
        "stratified": stratified,
        "methods": list(METHODS),
        "limitations": list(LIMITATIONS),
        "row_audit_included": bool(include_row_audit),
    }


def export_json(bundle: AnalysisBundle, include_row_audit: bool = False) -> str:
    """Export the analysis bundle as a strictly valid JSON document.

    The full table (``processed_df`` / raw data) is never included.  Row-level
    audit details are only included when ``include_row_audit`` is true and
    missing cell values are written as JSON ``null``.  Non-finite floats are
    normalised to ``null`` and counted in ``serialization`` so the output never
    contains NaN / Infinity tokens and always round-trips through
    ``json.loads``.
    """
    audit_enabled = bool(include_row_audit)
    payload = _build_payload(bundle, audit_enabled)
    stats = _ConversionStats()
    converted = _convert(payload, stats)
    if not isinstance(converted, dict):  # pragma: no cover - defensive
        raise TypeError("分析包序列化结果必须是 JSON 对象")
    converted["serialization"] = {
        "nonfinite_values_to_null": stats.nonfinite,
        "row_audit_included": audit_enabled,
    }
    try:
        return (
            json.dumps(
                converted,
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
            )
            + "\n"
        )
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise ValueError(f"无法生成严格 JSON：{exc}") from exc


# --------------------------------------------------------------------------- #
# Statistics CSV
# --------------------------------------------------------------------------- #
_FORMULA_TRIGGERS = ("=", "+", "-", "@")
_CONTROL_TRIGGERS = ("\t", "\r", "\n")


def _safe_text_cell(value: Any) -> str:
    """Return a CSV text cell protected against spreadsheet formula injection.

    Text starting with ``=``, ``+``, ``-`` or ``@`` -- also when preceded by
    whitespace, BOM or control/format characters (which spreadsheet tools may
    strip before evaluating a formula) -- is prefixed with a single apostrophe.
    Leading tab/CR/LF are treated the same way.
    """
    if value is None:
        return ""
    text = str(value)
    if not text:
        return ""
    position = 0
    while position < len(text):
        char = text[position]
        if (
            char.isspace()
            or char == "\ufeff"
            or unicodedata.category(char) in ("Cc", "Cf")
        ):
            position += 1
        else:
            break
    probe = text[position:]
    if text[:1] in _CONTROL_TRIGGERS or probe[:1] in _FORMULA_TRIGGERS:
        return "'" + text
    return text


def _numeric_cell(value: Any) -> str:
    """Render a numeric CSV cell; missing or non-finite values become ``""``."""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "1" if bool(value) else "0"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return ""
    if not math.isfinite(number):
        return ""
    return repr(number)


def _bool_cell(value: Any) -> str:
    return "true" if bool(value) else "false"


def export_statistics_csv(bundle: AnalysisBundle) -> bytes:
    """Export one fixed-column row per scenario as UTF-8-with-BOM CSV bytes.

    Columns (fixed order): ``scenario_id, scenario_name, status, reason, n_a,
    n_b, mean_a, mean_b, difference, direction, low_sample``.  ``None`` (or
    non-finite numeric) cells are written as empty strings; numeric columns
    stay numeric and text cells are protected against formula injection.
    """
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\r\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(STATISTICS_CSV_COLUMNS)
    for result in bundle.scenarios:
        comparison = result.comparison
        writer.writerow(
            [
                _safe_text_cell(result.scenario.id),
                _safe_text_cell(result.scenario.name),
                _safe_text_cell(comparison.status),
                _safe_text_cell(comparison.reason),
                _numeric_cell(comparison.a.valid_n),
                _numeric_cell(comparison.b.valid_n),
                _numeric_cell(comparison.a.mean),
                _numeric_cell(comparison.b.mean),
                _numeric_cell(comparison.difference),
                _safe_text_cell(comparison.direction),
                _bool_cell(comparison.low_sample),
            ]
        )
    return buffer.getvalue().encode("utf-8-sig")
