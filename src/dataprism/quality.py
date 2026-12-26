"""Quality inspection rules over the raw and typed tables.

Only ``inspect_dataset`` is public.  This module is deliberately self-contained:
it validates its inputs and the schema itself and only depends on the shared
models plus pandas/numpy, so it does not rely on private helpers of sibling
modules.
"""
from __future__ import annotations

import math
import numbers
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from .models import ColumnSpec, ConfigurationError, QualityIssue

__all__ = ["inspect_dataset"]

_VALID_KINDS = frozenset({"numeric", "categorical", "datetime", "id", "ignore"})
_DISPLAYED_CATEGORIES = 20
_IQR_MULTIPLIER = 1.5
_OTHER_CATEGORY = "其他"


# --------------------------------------------------------------------------- #
# Input validation helpers
# --------------------------------------------------------------------------- #


def _ensure_frame(frame: Any, label: str) -> pd.DataFrame:
    """Require a DataFrame with unique columns and a unique, non-missing index."""
    if not isinstance(frame, pd.DataFrame):
        raise ConfigurationError(f"{label} 必须是 pandas DataFrame。")
    if not frame.columns.is_unique:
        raise ConfigurationError(f"{label} 的列名必须唯一。")
    if not frame.index.is_unique:
        raise ConfigurationError(f"{label} 的 row_id 索引必须唯一。")
    if frame.index.hasnans:
        raise ConfigurationError(f"{label} 的 row_id 索引不能包含缺失值。")
    return frame


def _is_missing_cell(value: Any) -> bool:
    """Raw/typed missing test: NA-like values or empty/whitespace text."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if isinstance(result, (bool, np.bool_)):
        return bool(result)
    return False


def _checked_bound(value: Any, column: str, label: str) -> float | None:
    """Validate one schema bound; return its float value (or None)."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ConfigurationError(
            f"列「{column}」的 {label} 必须是有限数值或 None，当前为 {value!r}。"
        )
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ConfigurationError(
            f"列「{column}」的 {label} 必须是有限数值或 None，当前为 {value!r}。"
        ) from None
    if not math.isfinite(numeric):
        raise ConfigurationError(
            f"列「{column}」的 {label} 必须是有限数值，不能是 NaN 或无穷大。"
        )
    return numeric


def _schema_lookup(schema: Any, columns: pd.Index) -> dict[str, ColumnSpec]:
    """Validate the schema and return ``{column name: ColumnSpec}``.

    The schema may cover only a subset of the data columns.  Every entry is
    still validated: type, non-empty unique name, known kind, finite non-bool
    bounds allowed only on numeric columns, minimum <= maximum, and the name
    must exist in the data.
    """
    if not isinstance(schema, (list, tuple)):
        raise ConfigurationError("schema 必须是 ColumnSpec 的列表或元组。")
    column_names = list(columns)
    if not all(isinstance(name, str) for name in column_names):
        raise ConfigurationError("数据列名必须全部为字符串。")
    if len(set(column_names)) != len(column_names):
        raise ConfigurationError("数据列名必须唯一。")
    available = set(column_names)

    lookup: dict[str, ColumnSpec] = {}
    for item in schema:
        if not isinstance(item, ColumnSpec):
            raise ConfigurationError("schema 的每个元素都必须是 ColumnSpec。")
        name = item.name
        if not isinstance(name, str) or name == "":
            raise ConfigurationError("ColumnSpec.name 必须是非空字符串。")
        if name in lookup:
            raise ConfigurationError(f"schema 中列名「{name}」重复出现。")
        kind = item.kind
        if not isinstance(kind, str) or kind not in _VALID_KINDS:
            raise ConfigurationError(
                f"列「{name}」的 kind {kind!r} 不合法；必须是 numeric、categorical、"
                "datetime、id 或 ignore 之一。"
            )
        minimum = _checked_bound(item.minimum, name, "minimum")
        maximum = _checked_bound(item.maximum, name, "maximum")
        if (minimum is not None or maximum is not None) and kind != "numeric":
            raise ConfigurationError(
                f"列「{name}」的 kind 为 {kind}，只有 numeric 列可以设置 minimum/maximum。"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ConfigurationError(
                f"列「{name}」的范围不合法：minimum={minimum} 大于 maximum={maximum}。"
            )
        lookup[name] = item

    unknown = [name for name in lookup if name not in available]
    if unknown:
        raise ConfigurationError(
            "schema 包含数据中不存在的列：" + "、".join(f"「{name}」" for name in unknown) + "。"
        )
    return lookup


# --------------------------------------------------------------------------- #
# Shared small utilities
# --------------------------------------------------------------------------- #


def _ratio(count: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return float(count) / float(denominator)


def _rate_text(ratio: float | None) -> str:
    if ratio is None:
        return "比例不可计算（分母为 0）"
    return f"占 {ratio:.2%}"


def _convert_row_id(value: Any) -> Any:
    if isinstance(value, (bool, np.bool_)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    return value


def _row_ids(index: pd.Index, mask: np.ndarray) -> list[Any]:
    """Return selected row ids in original order, without truncation."""
    return [_convert_row_id(value) for value in index[mask].tolist()]


def _finite_values(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Return (float64 values, finite mask) for a typed numeric column."""
    try:
        numeric = pd.to_numeric(series, errors="coerce")
        values = numeric.astype("float64").to_numpy(dtype="float64", na_value=np.nan)
    except (TypeError, ValueError, OverflowError):
        fallback: list[float] = []
        for value in series.tolist():
            if _is_missing_cell(value):
                fallback.append(np.nan)
                continue
            try:
                fallback.append(float(value))
            except (TypeError, ValueError, OverflowError):
                fallback.append(np.nan)
        values = np.asarray(fallback, dtype="float64")
    return values, np.isfinite(values)


# --------------------------------------------------------------------------- #
# Rule implementations
# --------------------------------------------------------------------------- #


def _missing_issues(raw_df: pd.DataFrame) -> list[QualityIssue]:
    total = int(len(raw_df))
    issues: list[QualityIssue] = []
    for column in raw_df.columns:
        flags = np.asarray(
            [_is_missing_cell(value) for value in raw_df[column].tolist()],
            dtype=bool,
        )
        count = int(flags.sum())
        row_ids = _row_ids(raw_df.index, flags)
        ratio = _ratio(count, total)
        if count:
            message = (
                f"列「{column}」存在 {count} 条原始缺失记录"
                f"（{count}/{total}），{_rate_text(ratio)}。"
            )
            severity = "warning"
        elif total == 0:
            message = f"列「{column}」没有记录；缺失数为 0，分母为 0，比例不可计算。"
            severity = "info"
        else:
            message = f"列「{column}」未发现原始缺失记录（0/{total}）。"
            severity = "info"
        issues.append(
            QualityIssue(
                rule_id="missing",
                column=column,
                severity=severity,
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


def _duplicate_row_issue(raw_df: pd.DataFrame) -> QualityIssue:
    total = int(len(raw_df))
    flags = raw_df.duplicated(keep="first").to_numpy(dtype=bool)
    count = int(flags.sum())
    row_ids = _row_ids(raw_df.index, flags)
    ratio = _ratio(count, total)
    if count:
        message = (
            f"发现 {count} 条完全重复行（比较原始全部字段，忽略 row_id，保留首次出现），"
            f"（{count}/{total}），{_rate_text(ratio)}；这些后继重复记录可被删除。"
        )
        severity = "warning"
    elif total == 0:
        message = "没有记录；完全重复行数为 0，分母为 0，比例不可计算。"
        severity = "info"
    else:
        message = "未发现完全重复行（比较原始全部字段，忽略 row_id）。"
        severity = "info"
    return QualityIssue(
        rule_id="duplicate_row",
        column=None,
        severity=severity,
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


def _duplicate_key_issues(
    raw_df: pd.DataFrame,
    typed_df: pd.DataFrame,
    schema_map: dict[str, ColumnSpec],
) -> list[QualityIssue]:
    id_columns = [
        column
        for column in raw_df.columns
        if column in schema_map and schema_map[column].kind == "id"
    ]
    if not id_columns:
        reason = "未标记任何 ID 列"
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
                    "reason": reason,
                    "ratio": None,
                    "id_columns": [],
                },
            )
        ]

    total = int(len(raw_df))
    issues: list[QualityIssue] = []
    for column in id_columns:
        entries: list[tuple[Any, str]] = []
        for row_id, value in zip(typed_df.index.tolist(), typed_df[column].tolist()):
            if _is_missing_cell(value):
                continue
            text = str(value).strip()
            if text == "":
                continue
            entries.append((row_id, text))

        denominator = len(entries)
        counts = Counter(text for _, text in entries)
        duplicate_keys = {text for text, occurrences in counts.items() if occurrences > 1}
        groups = len(duplicate_keys)
        participants = [
            (row_id, text) for row_id, text in entries if text in duplicate_keys
        ]
        row_ids = [_convert_row_id(row_id) for row_id, _ in participants]
        count = len(row_ids)
        ratio = _ratio(count, denominator)

        if denominator == 0:
            message = (
                f"ID 列「{column}」没有非缺失 ID，无法判断主键重复；"
                "分母为 0，比例不可计算。"
            )
            severity = "info"
        elif count:
            message = (
                f"ID 列「{column}」存在重复主键：{groups} 个重复键值共涉及 {count} 条记录"
                f"（含首次出现的记录），{_rate_text(ratio)}"
                f"（{count}/{denominator} 个非缺失 ID）。"
            )
            severity = "warning"
        else:
            message = (
                f"ID 列「{column}」未发现重复主键"
                f"（{denominator} 个非缺失 ID，共 {total} 条记录）。"
            )
            severity = "info"

        issues.append(
            QualityIssue(
                rule_id="duplicate_key",
                column=column,
                severity=severity,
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


def _skipped_iqr_issue(
    column: str,
    *,
    n: int,
    reason: str,
    q1: float | None = None,
    q3: float | None = None,
    iqr: float | None = None,
    lower: float | None = None,
    upper: float | None = None,
) -> QualityIssue:
    return QualityIssue(
        rule_id="iqr_candidate",
        column=column,
        severity="info",
        count=0,
        denominator=n,
        row_ids=[],
        message=f"列「{column}」跳过 IQR 候选异常标记：{reason}。",
        parameters={
            "skipped": True,
            "reason": reason,
            "n": n,
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower": lower,
            "upper": upper,
            "multiplier": _IQR_MULTIPLIER,
            "candidate_count": 0,
            "ratio": _ratio(0, n),
        },
    )


def _iqr_issue(typed_df: pd.DataFrame, column: str) -> QualityIssue:
    values, finite = _finite_values(typed_df[column])
    finite_values = values[finite]
    n = int(finite_values.size)

    if n < 4:
        return _skipped_iqr_issue(
            column,
            n=n,
            reason=f"有效样本数 {n} 少于 4，不执行 IQR 标记",
        )

    quantiles = pd.Series(finite_values, dtype="float64").quantile(
        [0.25, 0.75], interpolation="linear"
    )
    q1 = float(quantiles.iloc[0])
    q3 = float(quantiles.iloc[1])
    iqr = q3 - q1
    if not (math.isfinite(q1) and math.isfinite(q3) and math.isfinite(iqr)):
        return _skipped_iqr_issue(
            column,
            n=n,
            reason="Q1/Q3/IQR 不是有限数值，无法计算稳定边界",
        )
    if iqr == 0:
        return _skipped_iqr_issue(
            column,
            n=n,
            reason="四分位距 IQR 为 0，无法区分候选异常值",
            q1=q1,
            q3=q3,
            iqr=0.0,
            lower=q1,
            upper=q3,
        )

    lower = q1 - _IQR_MULTIPLIER * iqr
    upper = q3 + _IQR_MULTIPLIER * iqr
    if not (math.isfinite(lower) and math.isfinite(upper)):
        return _skipped_iqr_issue(
            column,
            n=n,
            reason="IQR 边界不是有限数值，无法可靠标记",
            q1=q1,
            q3=q3,
            iqr=iqr,
        )

    flags = finite & ((values < lower) | (values > upper))
    row_ids = _row_ids(typed_df.index, flags)
    count = len(row_ids)
    ratio = _ratio(count, n)
    if count:
        message = (
            f"列「{column}」发现 {count} 个 IQR 候选异常值"
            f"（Q1={q1:.6g}，Q3={q3:.6g}，IQR={iqr:.6g}，"
            f"边界=[{lower:.6g}, {upper:.6g}]，乘数 {_IQR_MULTIPLIER:g}）；"
            "仅标记为候选，不代表确认的数据错误。"
        )
        severity = "warning"
    else:
        message = (
            f"列「{column}」未发现超出 IQR 边界的候选异常值"
            f"（Q1={q1:.6g}，Q3={q3:.6g}，IQR={iqr:.6g}，"
            f"边界=[{lower:.6g}, {upper:.6g}]）。"
        )
        severity = "info"
    return QualityIssue(
        rule_id="iqr_candidate",
        column=column,
        severity=severity,
        count=count,
        denominator=n,
        row_ids=row_ids,
        message=message,
        parameters={
            "skipped": False,
            "reason": None,
            "n": n,
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower": lower,
            "upper": upper,
            "multiplier": _IQR_MULTIPLIER,
            "candidate_count": count,
            "ratio": ratio,
        },
    )


def _category_distribution_issue(
    typed_df: pd.DataFrame, column: str
) -> QualityIssue:
    total = int(len(typed_df))
    labels: list[str] = []
    for value in typed_df[column].tolist():
        if _is_missing_cell(value):
            continue
        text = str(value).strip()
        if text == "":
            continue
        labels.append(text)

    count = len(labels)
    missing_count = total - count
    ordered = sorted(
        Counter(labels).items(),
        key=lambda item: (-item[1], item[0]),
    )
    categories = [
        {"value": label, "count": int(occurrences)}
        for label, occurrences in ordered
    ]
    total_categories = len(categories)
    truncated = total_categories > _DISPLAYED_CATEGORIES
    if truncated:
        chart_categories = [dict(item) for item in categories[:_DISPLAYED_CATEGORIES]]
        remainder = sum(
            int(item["count"]) for item in categories[_DISPLAYED_CATEGORIES:]
        )
        chart_categories.append({"value": _OTHER_CATEGORY, "count": int(remainder)})
    else:
        chart_categories = [dict(item) for item in categories]

    if total == 0:
        message = f"列「{column}」没有记录，类别分布为空。"
    else:
        message = (
            f"列「{column}」非缺失记录 {count}/{total} 条，"
            f"共 {total_categories} 个类别，缺失 {missing_count} 条；"
            "仅陈述类别分布事实，不判断其是否公平或错误。"
        )

    return QualityIssue(
        rule_id="category_distribution",
        column=column,
        severity="info",
        count=count,
        denominator=total,
        row_ids=[],
        message=message,
        parameters={
            "categories": categories,
            "total_categories": total_categories,
            "missing_count": missing_count,
            "displayed_categories": _DISPLAYED_CATEGORIES,
            "truncated": truncated,
            "chart_categories": chart_categories,
        },
    )


def _bound_text(value: float | None) -> str:
    if value is None:
        return "未设置"
    return f"{value:.6g}"


def _range_violation_issue(
    typed_df: pd.DataFrame,
    column: str,
    spec: ColumnSpec,
) -> QualityIssue:
    minimum = float(spec.minimum) if spec.minimum is not None else None
    maximum = float(spec.maximum) if spec.maximum is not None else None
    values, finite = _finite_values(typed_df[column])
    n = int(finite.sum())

    if minimum is not None:
        below = finite & (values < minimum)
    else:
        below = np.zeros(values.shape, dtype=bool)
    if maximum is not None:
        above = finite & (values > maximum)
    else:
        above = np.zeros(values.shape, dtype=bool)
    violated = below | above

    row_ids = _row_ids(typed_df.index, violated)
    count = len(row_ids)
    below_count = int(below.sum())
    above_count = int(above.sum())
    ratio = _ratio(count, n)
    range_text = f"[{_bound_text(minimum)}, {_bound_text(maximum)}]"

    if n == 0:
        message = (
            f"列「{column}」没有有限有效数值，无法检查闭区间 {range_text} 的范围违反；"
            "分母为 0，比例不可计算。"
        )
        severity = "info"
    elif count:
        message = (
            f"列「{column}」有 {count} 个有限有效数值超出闭区间 {range_text}"
            f"（低于下限 {below_count} 个、高于上限 {above_count} 个），"
            f"{_rate_text(ratio)}。"
        )
        severity = "warning"
    else:
        message = (
            f"列「{column}」的 {n} 个有限有效数值均在闭区间 {range_text} 内，"
            "未发现范围违反。"
        )
        severity = "info"

    return QualityIssue(
        rule_id="range_violation",
        column=column,
        severity=severity,
        count=count,
        denominator=n,
        row_ids=row_ids,
        message=message,
        parameters={
            "minimum": minimum,
            "maximum": maximum,
            "n": n,
            "violation_count": count,
            "below_minimum_count": below_count,
            "above_maximum_count": above_count,
            "closed_interval": True,
            "ratio": ratio,
        },
    )


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def inspect_dataset(
    raw_df: pd.DataFrame,
    typed_df: pd.DataFrame,
    schema: list[ColumnSpec],
) -> list[QualityIssue]:
    """Run the six non-conversion quality rules on the full dataset.

    The output order is fixed: ``missing`` for every raw column,
    ``duplicate_row`` once, ``duplicate_key`` for every id column (or one
    skipped info), ``iqr_candidate`` for every numeric column,
    ``category_distribution`` for every categorical column, and
    ``range_violation`` for every numeric column with at least one bound.
    Neither input frame nor the schema is modified.
    """
    raw = _ensure_frame(raw_df, "raw_df")
    typed = _ensure_frame(typed_df, "typed_df")
    if not raw.columns.equals(typed.columns):
        raise ConfigurationError("raw_df 与 typed_df 的列名及顺序必须完全一致。")
    if not raw.index.equals(typed.index):
        raise ConfigurationError("raw_df 与 typed_df 的 row_id 索引必须完全一致。")

    schema_map = _schema_lookup(schema, raw.columns)

    issues: list[QualityIssue] = []
    issues.extend(_missing_issues(raw))
    issues.append(_duplicate_row_issue(raw))
    issues.extend(_duplicate_key_issues(raw, typed, schema_map))

    for column in raw.columns:
        spec = schema_map.get(column)
        if spec is not None and spec.kind == "numeric":
            issues.append(_iqr_issue(typed, column))

    for column in raw.columns:
        spec = schema_map.get(column)
        if spec is not None and spec.kind == "categorical":
            issues.append(_category_distribution_issue(typed, column))

    for column in raw.columns:
        spec = schema_map.get(column)
        if (
            spec is not None
            and spec.kind == "numeric"
            and (spec.minimum is not None or spec.maximum is not None)
        ):
            issues.append(_range_violation_issue(typed, column, spec))

    return issues
