"""Dataset quality inspection over the raw and typed tables.

``inspect_dataset`` covers the six quality rules that do not come from type
conversion:

* ``missing``                 -- one issue per raw column, zero-missing included
* ``duplicate_row``           -- exact duplicate rows on all raw fields, first kept
* ``duplicate_key``           -- per ``id`` column; skipped info when none marked
* ``iqr_candidate``           -- per numeric column; skipped info when n<4 or IQR=0
* ``category_distribution``   -- one neutral info per categorical column
* ``range_violation``         -- only numeric columns with at least one bound

``conversion_failure`` is deliberately NOT produced here: ``apply_schema``
returns those issues and callers merge the two lists.  All ``row_ids`` lists are
complete (never truncated).  Parameters contain JSON-safe aggregates only --
never raw cell contents.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from .models import ColumnSpec, ConfigurationError, QualityIssue
from .schema import _is_missing_value, _require_frame, _validate_schema_map

__all__ = ["inspect_dataset"]

_DISPLAYED_CATEGORIES = 20
_IQR_MULTIPLIER = 1.5
_OTHER_LABEL = "其他"


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _finite_numeric(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Return (float64 values, finite mask) for a typed numeric column."""
    try:
        numeric = pd.to_numeric(series, errors="coerce")
        numeric = pd.to_numeric(numeric, errors="coerce").astype("float64")
        values = numeric.to_numpy(dtype="float64", na_value=np.nan)
    except (TypeError, ValueError, OverflowError):
        values = np.array(
            [
                float(value)
                if not _is_missing_value(value)
                and _is_finite_number(value)
                else np.nan
                for value in series.tolist()
            ],
            dtype="float64",
        )
    return values, np.isfinite(values)


def _is_finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _ratio(count: int, denominator: int) -> float | None:
    """count / denominator; denominator 0 means not computable -> None."""
    if denominator <= 0:
        return None
    return float(count / denominator)


def _format_number(value: float | None) -> str:
    if value is None:
        return "未设置"
    return f"{value:.6g}"


def _format_rate(ratio: float | None) -> str:
    if ratio is None:
        return "比例不可计算（分母为 0）"
    return f"占 {ratio:.2%}"


def _index_row_ids(index: pd.Index, mask: np.ndarray) -> list[int]:
    """Row ids selected by a boolean mask, in original order, never truncated."""
    selected = index[mask].tolist()
    return [
        int(value) if isinstance(value, (int, np.integer)) and not isinstance(value, bool) else value
        for value in selected
    ]


def _raw_missing_mask(series: pd.Series) -> np.ndarray:
    """Raw missing: NA-like cells plus empty / whitespace-only text.

    ``load_csv`` has already normalised configured missing tokens to pd.NA, so
    this is the authoritative raw missing view for a loaded dataset.  The
    whitespace branch also keeps manually built test frames consistent with
    the documented default missing definition.
    """
    return series.map(_is_missing_value).astype(bool).to_numpy(dtype=bool)


# --------------------------------------------------------------------------- #
# Rule: missing
# --------------------------------------------------------------------------- #


def _missing_issues(raw_df: pd.DataFrame) -> list[QualityIssue]:
    total = int(len(raw_df))
    issues: list[QualityIssue] = []
    for column in raw_df.columns:
        mask = _raw_missing_mask(raw_df[column])
        row_ids = _index_row_ids(raw_df.index, mask)
        count = int(mask.sum())
        ratio = _ratio(count, total)
        if count:
            message = (
                f"列「{column}」存在 {count} 条原始缺失记录，{_format_rate(ratio)}"
                f"（{count}/{total}）。"
            )
        elif total == 0:
            message = f"列「{column}」没有记录；缺失数为 0，分母为 0，{_format_rate(ratio)}。"
        else:
            message = f"列「{column}」未发现原始缺失记录（0/{total}）。"
        issues.append(
            QualityIssue(
                rule_id="missing",
                column=column,
                severity="warning" if count else "info",
                count=count,
                denominator=total,
                row_ids=row_ids,
                message=message,
                parameters={
                    "missing_count": count,
                    "total_rows": total,
                    "ratio": ratio,
                },
            )
        )
    return issues


# --------------------------------------------------------------------------- #
# Rule: duplicate_row
# --------------------------------------------------------------------------- #


def _duplicate_row_issue(raw_df: pd.DataFrame) -> QualityIssue:
    total = int(len(raw_df))
    # The index (row_id) is ignored by DataFrame.duplicated: only the original
    # fields participate.  keep="first" preserves the first occurrence, so
    # row_ids lists exactly the later duplicates that could be removed.
    duplicate_mask = raw_df.duplicated(keep="first").to_numpy(dtype=bool)
    row_ids = _index_row_ids(raw_df.index, duplicate_mask)
    count = int(duplicate_mask.sum())
    ratio = _ratio(count, total)
    if count:
        message = (
            f"发现 {count} 条完全重复行（对原始全部字段比较，忽略 row_id，保留首次出现），"
            f"{_format_rate(ratio)}（{count}/{total}）；这些后继重复记录可被删除。"
        )
    elif total == 0:
        message = "没有记录；完全重复行数为 0，分母为 0，比例不可计算。"
    else:
        message = "未发现完全重复行（对原始全部字段比较，忽略 row_id）。"
    return QualityIssue(
        rule_id="duplicate_row",
        column=None,
        severity="warning" if count else "info",
        count=count,
        denominator=total,
        row_ids=row_ids,
        message=message,
        parameters={
            "total_rows": total,
            "duplicate_count": count,
            "deletable_count": count,
            "keep": "first",
            "ratio": ratio,
        },
    )


# --------------------------------------------------------------------------- #
# Rule: duplicate_key
# --------------------------------------------------------------------------- #


def _duplicate_key_issues(
    raw_df: pd.DataFrame,
    typed_df: pd.DataFrame,
    schema_map: dict[str, ColumnSpec],
) -> list[QualityIssue]:
    id_columns = [
        column
        for column in raw_df.columns
        if schema_map.get(column) is not None and schema_map[column].kind == "id"
    ]
    if not id_columns:
        return [
            QualityIssue(
                rule_id="duplicate_key",
                column=None,
                severity="info",
                count=0,
                denominator=0,
                row_ids=[],
                message="字段配置中没有标记任何 ID 列，已跳过主键重复检查。",
                parameters={
                    "skipped": True,
                    "reason": "未标记任何 ID 列",
                    "ratio": None,
                    "id_columns": [],
                },
            )
        ]

    total = int(len(raw_df))
    issues: list[QualityIssue] = []
    for column in id_columns:
        # ID canonical values live in typed_df (trimmed strings, leading zeros
        # preserved, missing -> pd.NA).  Missing IDs never participate in keys.
        values = typed_df[column]
        keep_values: list[str] = []
        keep_row_ids: list[int] = []
        for row_id, value in zip(typed_df.index.tolist(), values.tolist()):
            if _is_missing_value(value):
                continue
            text = value if isinstance(value, str) else str(value)
            text = text.strip()
            if text == "":
                continue
            keep_values.append(text)
            keep_row_ids.append(row_id)

        denominator = len(keep_values)
        if denominator == 0:
            issues.append(
                QualityIssue(
                    rule_id="duplicate_key",
                    column=column,
                    severity="info",
                    count=0,
                    denominator=0,
                    row_ids=[],
                    message=(
                        f"ID 列「{column}」没有非缺失 ID，无法判断主键重复；"
                        "分母为 0，比例不可计算。"
                    ),
                    parameters={
                        "skipped": False,
                        "reason": None,
                        "non_missing_count": 0,
                        "duplicate_groups": 0,
                        "duplicate_record_count": 0,
                        "total_rows": total,
                        "ratio": None,
                    },
                )
            )
            continue

        key_series = pd.Series(keep_values, dtype=object)
        duplicate_mask = key_series.duplicated(keep=False).to_numpy(dtype=bool)
        row_ids = _index_row_ids(pd.Index(keep_row_ids), duplicate_mask)
        count = len(row_ids)
        groups = int(key_series[duplicate_mask].nunique()) if count else 0
        ratio = _ratio(count, denominator)
        if count:
            message = (
                f"ID 列「{column}」存在重复主键：{groups} 个重复键值共涉及 {count} 条记录"
                f"（含首次出现的记录），{_format_rate(ratio)}（{count}/{denominator} 个非缺失 ID）。"
            )
        else:
            message = (
                f"ID 列「{column}」未发现重复主键（{denominator} 个非缺失 ID，"
                f"共 {total} 条记录）。"
            )
        issues.append(
            QualityIssue(
                rule_id="duplicate_key",
                column=column,
                severity="warning" if count else "info",
                count=count,
                denominator=denominator,
                row_ids=row_ids,
                message=message,
                parameters={
                    "skipped": False,
                    "reason": None,
                    "non_missing_count": denominator,
                    "duplicate_groups": groups,
                    "duplicate_record_count": count,
                    "total_rows": total,
                    "ratio": ratio,
                },
            )
        )
    return issues


# --------------------------------------------------------------------------- #
# Rule: iqr_candidate
# --------------------------------------------------------------------------- #


def _skipped_iqr_issue(
    column: str,
    *,
    denominator: int,
    reason: str,
    q1: float | None = None,
    q3: float | None = None,
    iqr: float | None = None,
    lower: float | None = None,
    upper: float | None = None,
) -> QualityIssue:
    parameters: dict[str, Any] = {
        "skipped": True,
        "reason": reason,
        "n": denominator,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower": lower,
        "upper": upper,
        "multiplier": _IQR_MULTIPLIER,
        "candidate_count": 0,
        "ratio": _ratio(0, denominator),
    }
    return QualityIssue(
        rule_id="iqr_candidate",
        column=column,
        severity="info",
        count=0,
        denominator=denominator,
        row_ids=[],
        message=f"列「{column}」跳过 IQR 候选异常标记：{reason}。",
        parameters=parameters,
    )


def _iqr_issue(typed_df: pd.DataFrame, column: str) -> QualityIssue:
    values, finite_mask = _finite_numeric(typed_df[column])
    finite_values = values[finite_mask]
    denominator = int(finite_values.size)
    finite_row_ids = typed_df.index[finite_mask]

    if denominator < 4:
        return _skipped_iqr_issue(
            column,
            denominator=denominator,
            reason=f"有效样本数 {denominator} 少于 4，不执行 IQR 标记",
        )

    finite_series = pd.Series(finite_values, dtype="float64")
    q1 = float(finite_series.quantile(0.25, interpolation="linear"))
    q3 = float(finite_series.quantile(0.75, interpolation="linear"))
    iqr = q3 - q1

    if not math.isfinite(q1) or not math.isfinite(q3) or not math.isfinite(iqr):
        return _skipped_iqr_issue(
            column,
            denominator=denominator,
            reason="Q1/Q3/IQR 不是有限值，无法计算稳定的 IQR 边界",
        )
    if iqr == 0:
        return _skipped_iqr_issue(
            column,
            denominator=denominator,
            reason="四分位距 IQR 为 0，无法区分候选异常值",
            q1=q1,
            q3=q3,
            iqr=0.0,
            lower=q1,
            upper=q3,
        )

    lower = q1 - _IQR_MULTIPLIER * iqr
    upper = q3 + _IQR_MULTIPLIER * iqr
    if not math.isfinite(lower) or not math.isfinite(upper):
        return _skipped_iqr_issue(
            column,
            denominator=denominator,
            reason="IQR 边界超出可表示的有限数值范围，无法可靠标记",
            q1=q1,
            q3=q3,
            iqr=iqr,
        )

    candidate_mask = finite_mask & ((values < lower) | (values > upper))
    row_ids = _index_row_ids(typed_df.index, candidate_mask)
    count = len(row_ids)
    ratio = _ratio(count, denominator)
    if count:
        message = (
            f"列「{column}」发现 {count} 个 IQR 候选异常值（Q1={q1:.6g}，Q3={q3:.6g}，"
            f"IQR={iqr:.6g}，边界=[{lower:.6g}, {upper:.6g}]，乘数 {_IQR_MULTIPLIER:g}）；"
            "仅标记为候选，不代表确认的数据错误。"
        )
    else:
        message = (
            f"列「{column}」未发现超出 IQR 边界的候选异常值（Q1={q1:.6g}，Q3={q3:.6g}，"
            f"IQR={iqr:.6g}，边界=[{lower:.6g}, {upper:.6g}]）。"
        )
    parameters = {
        "skipped": False,
        "reason": None,
        "n": denominator,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower": lower,
        "upper": upper,
        "multiplier": _IQR_MULTIPLIER,
        "candidate_count": count,
        "ratio": ratio,
    }
    return QualityIssue(
        rule_id="iqr_candidate",
        column=column,
        severity="warning" if count else "info",
        count=count,
        denominator=denominator,
        row_ids=row_ids,
        message=message,
        parameters=parameters,
    )


# --------------------------------------------------------------------------- #
# Rule: category_distribution
# --------------------------------------------------------------------------- #


def _category_distribution_issue(
    typed_df: pd.DataFrame, column: str
) -> QualityIssue:
    total = int(len(typed_df))
    labels: list[str] = []
    for value in typed_df[column].tolist():
        if _is_missing_value(value):
            continue
        text = value if isinstance(value, str) else str(value)
        text = text.strip()
        if text == "":
            continue
        labels.append(text)

    count = len(labels)
    missing_count = total - count
    counter = Counter(labels)
    # count descending, label ascending as the stable tie-breaker.
    ordered = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    categories = [
        {"value": value, "count": int(occurrences)} for value, occurrences in ordered
    ]
    total_categories = len(categories)
    truncated = total_categories > _DISPLAYED_CATEGORIES

    if truncated:
        chart_categories = [dict(item) for item in categories[:_DISPLAYED_CATEGORIES]]
        remainder = sum(
            int(item["count"]) for item in categories[_DISPLAYED_CATEGORIES:]
        )
        chart_categories.append({"value": _OTHER_LABEL, "count": int(remainder)})
    else:
        chart_categories = [dict(item) for item in categories]

    # Fixed parameter contract for charts/report; the complete category counts
    # are always preserved in "categories".
    parameters = {
        "categories": categories,
        "total_categories": total_categories,
        "missing_count": missing_count,
        "displayed_categories": _DISPLAYED_CATEGORIES,
        "truncated": truncated,
        "chart_categories": chart_categories,
    }

    if total == 0:
        message = f"列「{column}」没有记录，类别分布为空，比例不可计算。"
    else:
        message = (
            f"列「{column}」非缺失记录 {count}/{total} 条，共 {total_categories} 个类别，"
            f"缺失 {missing_count} 条；此处仅陈述类别分布事实，不判断其是否公平或错误。"
        )

    return QualityIssue(
        rule_id="category_distribution",
        column=column,
        severity="info",
        count=count,
        denominator=total,
        row_ids=[],
        message=message,
        parameters=parameters,
    )


# --------------------------------------------------------------------------- #
# Rule: range_violation
# --------------------------------------------------------------------------- #


def _range_violation_issue(
    typed_df: pd.DataFrame, column: str, spec: ColumnSpec
) -> QualityIssue:
    minimum = float(spec.minimum) if spec.minimum is not None else None
    maximum = float(spec.maximum) if spec.maximum is not None else None
    values, finite_mask = _finite_numeric(typed_df[column])
    denominator = int(finite_mask.sum())

    below_mask = (
        finite_mask & (values < minimum) if minimum is not None else np.zeros(len(values), dtype=bool)
    )
    above_mask = (
        finite_mask & (values > maximum) if maximum is not None else np.zeros(len(values), dtype=bool)
    )
    violation_mask = below_mask | above_mask
    row_ids = _index_row_ids(typed_df.index, violation_mask)
    count = len(row_ids)
    below_count = int(below_mask.sum())
    above_count = int(above_mask.sum())
    ratio = _ratio(count, denominator)

    range_text = f"[{_format_number(minimum)}, {_format_number(maximum)}]"
    if denominator == 0:
        message = (
            f"列「{column}」没有有限有效数值，无法检查闭区间 {range_text} 的范围违反；"
            "分母为 0，比例不可计算。仅报告，不回填、不自动删除。"
        )
    elif count:
        message = (
            f"列「{column}」有 {count} 个有限有效数值超出闭区间 {range_text}"
            f"（低于下限 {below_count} 个、高于上限 {above_count} 个），{_format_rate(ratio)}；"
            "仅报告范围违反，不自动回填或在预设方案中删除。"
        )
    else:
        message = (
            f"列「{column}」的 {denominator} 个有限有效数值均在闭区间 {range_text} 内，"
            "未发现范围违反。"
        )

    parameters = {
        "minimum": minimum,
        "maximum": maximum,
        "n": denominator,
        "violation_count": count,
        "below_minimum_count": below_count,
        "above_maximum_count": above_count,
        "closed_interval": True,
        "ratio": ratio,
    }
    return QualityIssue(
        rule_id="range_violation",
        column=column,
        severity="warning" if count else "info",
        count=count,
        denominator=denominator,
        row_ids=row_ids,
        message=message,
        parameters=parameters,
    )


# --------------------------------------------------------------------------- #
# Public: inspect_dataset
# --------------------------------------------------------------------------- #


def inspect_dataset(
    raw_df: pd.DataFrame,
    typed_df: pd.DataFrame,
    schema: list[ColumnSpec],
) -> list[QualityIssue]:
    """Run the six non-conversion quality rules on the full uploaded dataset.

    The result order follows the documented rule table: missing (each raw
    column), duplicate_row, duplicate_key (each id column or one skipped
    info), iqr_candidate (each numeric column), category_distribution (each
    categorical column), range_violation (each bounded numeric column).
    Neither input frame nor ``schema`` is modified.
    """
    _require_frame(raw_df, "raw_df")
    _require_frame(typed_df, "typed_df")
    if not raw_df.columns.equals(typed_df.columns):
        raise ConfigurationError("raw_df 与 typed_df 的列必须完全一致（名称与顺序）。")
    if not raw_df.index.equals(typed_df.index):
        raise ConfigurationError("raw_df 与 typed_df 的 row_id 索引必须一致。")

    schema_map = _validate_schema_map(schema, raw_df.columns, require_all=False)

    issues: list[QualityIssue] = []

    # 1. missing -- every raw column, including zero-missing columns.
    issues.extend(_missing_issues(raw_df))

    # 2. duplicate_row -- whole table, raw fields only.
    issues.append(_duplicate_row_issue(raw_df))

    # 3. duplicate_key -- every id column, or a single skipped info.
    issues.extend(_duplicate_key_issues(raw_df, typed_df, schema_map))

    # 4. iqr_candidate -- every numeric column (skipped info included).
    for column in raw_df.columns:
        spec = schema_map.get(column)
        if spec is not None and spec.kind == "numeric":
            issues.append(_iqr_issue(typed_df, column))

    # 5. category_distribution -- every categorical column, neutral info.
    for column in raw_df.columns:
        spec = schema_map.get(column)
        if spec is not None and spec.kind == "categorical":
            issues.append(_category_distribution_issue(typed_df, column))

    # 6. range_violation -- only numeric columns with at least one bound.
    for column in raw_df.columns:
        spec = schema_map.get(column)
        if (
            spec is not None
            and spec.kind == "numeric"
            and (spec.minimum is not None or spec.maximum is not None)
        ):
            issues.append(_range_violation_issue(typed_df, column, spec))

    return issues
