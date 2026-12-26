"""Field-role inference, strict schema application and analysis-config validation.

Public contract
---------------
``infer_schema(raw_df) -> list[ColumnSpec]``
    Conservative suggestions only; never modifies ``raw_df``.
``apply_schema(raw_df, schema) -> (typed_df, conversion_issues)``
    Strict schema validation and independent typed conversion.  The only
    quality issues returned here are per-column ``conversion_failure`` objects
    for every ``numeric`` / ``datetime`` column (even when the count is zero).
``validate_config(typed_df, schema, config) -> None``
    Validates field existence/roles, group labels, stratum relation and
    numeric parameters; raises :class:`ConfigurationError` on any violation.

Typed representation
--------------------
* numeric: pandas nullable ``Float64`` (missing / unparseable / non-finite -> pd.NA)
* categorical / id: object strings with only leading/trailing whitespace
  stripped; leading zeros are preserved; missing -> pd.NA
* datetime: normalised ISO strings via ``Timestamp.isoformat()``
  (e.g. ``2024-01-02T00:00:00``); missing -> pd.NA
* ignore: raw column copied unchanged
"""
from __future__ import annotations

import math
import numbers
import re
import warnings
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .models import (
    AnalysisConfig,
    ColumnSpec,
    ConfigurationError,
    DatasetValidationError,
    QualityIssue,
)

__all__ = ["infer_schema", "apply_schema", "validate_config"]

_VALID_KINDS: frozenset[str] = frozenset(
    {"numeric", "categorical", "datetime", "id", "ignore"}
)

# Tokens which pandas/numpy parse as non-finite floats; classify them as
# "non-finite" rather than "unparseable" for conversion_failure parameters.
_NONFINITE_TOKENS: frozenset[str] = frozenset(
    {
        "nan",
        "+nan",
        "-nan",
        "inf",
        "+inf",
        "-inf",
        "infinity",
        "+infinity",
        "-infinity",
    }
)

_NUMERIC_TOKEN_RE = re.compile(
    r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$"
)
_BASIC_DATE_RE = re.compile(r"^\d{8}$")
_LEADING_ZERO_RE = re.compile(r"^[+-]?0\d")
# ISO-like date/time shapes accepted by infer_schema (conservative).
_ISO_DATETIME_RE = re.compile(
    r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}"
    r"(?:[Tt ]\d{1,2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?"
    r"(?:[Zz]|[+-]\d{2}:?\d{2})?)?$"
)
_DATETIME_SENTINEL = "__dataprism_invalid_datetime__"
# pandas may resolve relative words to the current clock; CSV conversion must
# stay deterministic, so these are conversion failures rather than real dates.
_RELATIVE_DATETIME_TOKENS: frozenset[str] = frozenset(
    {"now", "today", "tomorrow", "yesterday"}
)

_ID_EXACT_NAMES: frozenset[str] = frozenset(
    {"id", "identifier", "uuid", "recordid", "record_id", "rowid", "row_id"}
)


# --------------------------------------------------------------------------- #
# Small validation helpers
# --------------------------------------------------------------------------- #


def _is_finite_real(value: Any) -> bool:
    """True for a real, non-bool, finite number (numpy scalars included)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _require_frame(frame: Any, label: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise ConfigurationError(f"{label} 必须是 pandas DataFrame。")
    if not frame.columns.is_unique:
        raise ConfigurationError(f"{label} 的列名必须唯一。")
    if not frame.index.is_unique:
        raise ConfigurationError(f"{label} 的 row_id 索引必须唯一。")
    if frame.index.hasnans:
        raise ConfigurationError(f"{label} 的 row_id 索引不能包含缺失值。")
    return frame


def _check_bound_value(value: Any, column: str, label: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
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


def _validate_schema_map(
    schema: Any,
    columns: Iterable[Any],
    *,
    require_all: bool,
) -> dict[str, ColumnSpec]:
    """Validate schema definitions and return ``{name: ColumnSpec}``.

    Every schema entry is checked: ColumnSpec instance, non-empty unique name,
    known role, finite bounds allowed only for numeric columns and
    minimum <= maximum.  Schema names must exist in ``columns``.  ``require_all``
    additionally requires every data column to be covered (used by
    ``apply_schema``).
    """
    if not isinstance(schema, (list, tuple)):
        raise ConfigurationError("schema 必须是 ColumnSpec 列表。")
    column_list = list(columns)
    if not all(isinstance(column, str) for column in column_list):
        raise ConfigurationError("数据列名必须全部为字符串。")
    if len(set(column_list)) != len(column_list):
        raise ConfigurationError("数据列名必须唯一。")
    column_set = set(column_list)

    by_name: dict[str, ColumnSpec] = {}
    for item in schema:
        if not isinstance(item, ColumnSpec):
            raise ConfigurationError("schema 的每个元素都必须是 ColumnSpec。")
        name = item.name
        if not isinstance(name, str) or name == "":
            raise ConfigurationError("ColumnSpec.name 必须是非空字符串。")
        if name in by_name:
            raise ConfigurationError(f"schema 中列名「{name}」重复出现。")
        kind = item.kind
        if not isinstance(kind, str) or kind not in _VALID_KINDS:
            raise ConfigurationError(
                f"列「{name}」的类型 {kind!r} 不合法；必须是 numeric、categorical、"
                "datetime、id 或 ignore 之一。"
            )
        _check_bound_value(item.minimum, name, "minimum")
        _check_bound_value(item.maximum, name, "maximum")
        has_min = item.minimum is not None
        has_max = item.maximum is not None
        if (has_min or has_max) and kind != "numeric":
            raise ConfigurationError(
                f"列「{name}」的类型为 {kind}，只有 numeric 列可以设置 minimum/maximum 范围。"
            )
        if has_min and has_max and float(item.minimum) > float(item.maximum):
            raise ConfigurationError(
                f"列「{name}」的范围不合法：minimum={item.minimum} 大于 "
                f"maximum={item.maximum}。"
            )
        by_name[name] = item

    unknown = [name for name in by_name if name not in column_set]
    if unknown:
        raise ConfigurationError(
            "schema 包含数据中不存在的列："
            + "、".join(f"「{name}」" for name in unknown)
            + "。"
        )
    if require_all:
        missing = [name for name in column_list if name not in by_name]
        if missing:
            raise ConfigurationError(
                "schema 缺少数据列："
                + "、".join(f"「{name}」" for name in missing)
                + "。请为每一列提供 ColumnSpec。"
            )
    return by_name


def _is_missing_value(value: Any) -> bool:
    """Missing cells in raw data: NA-like, or empty / whitespace-only text."""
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


# --------------------------------------------------------------------------- #
# Typed conversion helpers
# --------------------------------------------------------------------------- #


def _prepare_numeric(cleaned: pd.Series) -> pd.Series:
    """Return a float64 Series with NaN for unparseable / non-finite values."""
    try:
        parsed = pd.to_numeric(cleaned, errors="coerce")
        return pd.to_numeric(parsed, errors="coerce").astype("float64")
    except (TypeError, ValueError, OverflowError):
        # Defensive per-cell fallback for exotic raw objects.
        values: list[float] = []
        for value in cleaned.tolist():
            try:
                if _is_missing_value(value):
                    values.append(math.nan)
                else:
                    values.append(float(value))
            except (TypeError, ValueError, OverflowError):
                values.append(math.nan)
        return pd.Series(values, index=cleaned.index, dtype="float64")


def _convert_numeric(
    raw_series: pd.Series, column: str
) -> tuple[pd.Series, QualityIssue]:
    index = raw_series.index
    total = int(len(raw_series))
    missing_mask = raw_series.map(_is_missing_value).astype(bool)
    non_missing = ~missing_mask
    denominator = int(non_missing.sum())

    cleaned = raw_series.map(
        lambda value: value.strip() if isinstance(value, str) else value
    )
    numeric = _prepare_numeric(cleaned)
    values = numeric.to_numpy(dtype="float64", na_value=np.nan)
    finite_mask = np.isfinite(values)
    non_missing_arr = non_missing.to_numpy(dtype=bool)
    failed_mask = non_missing_arr & ~finite_mask

    tokens_lower = [
        value.strip().lower() if isinstance(value, str) else ""
        for value in cleaned.tolist()
    ]
    nonfinite_token_mask = np.array(
        [
            non_missing_arr[position] and token in _NONFINITE_TOKENS
            for position, token in enumerate(tokens_lower)
        ],
        dtype=bool,
    )
    parsed_inf_mask = non_missing_arr & ~np.isnan(values) & np.isinf(values)
    non_finite_mask = nonfinite_token_mask | parsed_inf_mask
    invalid_mask = failed_mask & ~non_finite_mask

    failure_count = int(failed_mask.sum())
    invalid_count = int(invalid_mask.sum())
    non_finite_count = int(non_finite_mask.sum())
    ratio = float(failure_count / denominator) if denominator > 0 else None

    safe_values = np.where(finite_mask, values, np.nan)
    typed = pd.Series(safe_values, index=index, name=column).astype("Float64")

    row_ids = index[failed_mask].tolist()
    parameters = {
        "kind": "numeric",
        "skipped": False,
        "reason": None,
        "failure_count": failure_count,
        "invalid_count": invalid_count,
        "non_finite_count": non_finite_count,
        "non_missing_count": denominator,
        "total_rows": total,
        "ratio": ratio,
    }
    if failure_count:
        message = (
            f"列「{column}」有 {failure_count} 个原始非缺失值无法转换为有限数值"
            f"（无法解析 {invalid_count} 个、非有限值 {non_finite_count} 个），"
            "已作为不可用数值（缺失）处理，不计入原始缺失。"
        )
    elif denominator == 0:
        message = (
            f"列「{column}」没有原始非缺失值，转换失败数为 0、分母为 0，比例不可计算。"
        )
    else:
        message = (
            f"列「{column}」的 {denominator} 个原始非缺失值均可转换为有限数值，"
            "未发现转换失败。"
        )

    issue = QualityIssue(
        rule_id="conversion_failure",
        column=column,
        severity="warning" if failure_count else "info",
        count=failure_count,
        denominator=denominator,
        row_ids=row_ids,
        message=message,
        parameters=parameters,
    )
    return typed, issue


def _datetime_inputs(values: pd.Series) -> pd.Series:
    """Normalise raw datetime tokens before handing them to pandas.

    Pure short numeric tokens ("1", "1.5") must not silently become nanosecond
    timestamps; they are replaced by an unparseable sentinel and therefore
    reported as conversion failures.  Eight-digit basic ISO dates (YYYYMMDD)
    are still accepted.
    """
    prepared: list[object] = []
    for value in values.tolist():
        if _is_missing_value(value):
            prepared.append(pd.NA)
        elif isinstance(value, str):
            token = value.strip()
            if token == "":
                prepared.append(pd.NA)
            elif _NUMERIC_TOKEN_RE.match(token) and not _BASIC_DATE_RE.match(token):
                prepared.append(_DATETIME_SENTINEL)
            elif token.lower() in _RELATIVE_DATETIME_TOKENS:
                prepared.append(_DATETIME_SENTINEL)
            else:
                prepared.append(token)
        else:
            prepared.append(str(value))
    return pd.Series(prepared, index=values.index, dtype=object)


def _parse_datetimes(values: pd.Series) -> pd.Series:
    """Parse raw datetime tokens; invalid values become NaT.

    ``format="mixed"`` lets each element use its own common date format.  Any
    pandas warning (e.g. its future mixed-time-zone notice) is kept out of the
    application logs; failures are still reported explicitly through
    ``conversion_failure``.
    """
    prepared = _datetime_inputs(values)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            parsed = pd.to_datetime(prepared, errors="coerce", format="mixed")
        except (TypeError, ValueError, OverflowError):
            parsed = pd.to_datetime(prepared, errors="coerce")
    return parsed


def _convert_datetime(
    raw_series: pd.Series, column: str
) -> tuple[pd.Series, QualityIssue]:
    index = raw_series.index
    total = int(len(raw_series))
    missing_mask = raw_series.map(_is_missing_value).astype(bool)
    non_missing = ~missing_mask
    denominator = int(non_missing.sum())

    parsed = _parse_datetimes(raw_series.where(non_missing, pd.NA))
    failed_series = (non_missing & parsed.isna()).astype(bool)
    failed_mask = failed_series.to_numpy(dtype=bool)
    failure_count = int(failed_mask.sum())

    iso_values: list[object] = []
    for timestamp in parsed.tolist():
        if pd.isna(timestamp):
            iso_values.append(pd.NA)
        else:
            iso_values.append(timestamp.isoformat())
    typed = pd.Series(iso_values, index=index, name=column, dtype=object)

    row_ids = index[failed_mask].tolist()
    ratio = float(failure_count / denominator) if denominator > 0 else None
    parameters = {
        "kind": "datetime",
        "skipped": False,
        "reason": None,
        "failure_count": failure_count,
        "invalid_count": failure_count,
        "non_missing_count": denominator,
        "total_rows": total,
        "ratio": ratio,
    }
    if failure_count:
        message = (
            f"列「{column}」有 {failure_count} 个原始非缺失值无法解析为日期时间，"
            "已作为不可用值（缺失）处理，不计入原始缺失。"
        )
    elif denominator == 0:
        message = (
            f"列「{column}」没有原始非缺失值，转换失败数为 0、分母为 0，比例不可计算。"
        )
    else:
        message = (
            f"列「{column}」的 {denominator} 个原始非缺失值均可解析为日期时间，"
            "未发现转换失败。"
        )

    issue = QualityIssue(
        rule_id="conversion_failure",
        column=column,
        severity="warning" if failure_count else "info",
        count=failure_count,
        denominator=denominator,
        row_ids=row_ids,
        message=message,
        parameters=parameters,
    )
    return typed, issue


def _clean_text_series(raw_series: pd.Series) -> pd.Series:
    """Categorical / id representation: trimmed strings, pd.NA for missing."""
    cleaned: list[object] = []
    for value in raw_series.tolist():
        if _is_missing_value(value):
            cleaned.append(pd.NA)
            continue
        text = value if isinstance(value, str) else str(value)
        text = text.strip()
        cleaned.append(text if text != "" else pd.NA)
    return pd.Series(cleaned, index=raw_series.index, dtype=object)


# --------------------------------------------------------------------------- #
# Public: infer_schema
# --------------------------------------------------------------------------- #


def _looks_like_id_name(name: str) -> bool:
    text = str(name).strip()
    lowered = text.lower()
    compact = re.sub(r"[\s\-]+", "_", lowered)
    compact = re.sub(r"_+", "_", compact)
    if compact in _ID_EXACT_NAMES:
        return True
    if compact.endswith("_id") or compact.startswith("id_"):
        return True
    # camelCase / uppercase suffix such as studentID, RecordID.
    if re.search(r"[a-z]ID$", text):
        return True
    # Common Chinese identifier column names (编号 / 序号 / 学号 / 工号 / 身份证号).
    if re.search(r"(?:编号|序号|学号|工号|身份证号?)$", text):
        return True
    return False


def _has_leading_zero(token: str) -> bool:
    return bool(_LEADING_ZERO_RE.match(token))


def _is_finite_numeric_token(token: str) -> bool:
    """Conservative numeric token test used for inference only.

    Leading-zero tokens ("001") are never considered numeric so codes and IDs
    keep their zeros.  Non-finite tokens ("nan", "inf", "1e999") are not
    counted as valid numeric values.
    """
    if _has_leading_zero(token):
        return False
    # pandas' numeric parser only understands ASCII numeric literals; do not
    # let Python's float() (full-width digits, underscores) disagree with it.
    if not token.isascii() or "_" in token:
        return False
    try:
        value = float(token)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(value)


def _infer_column_spec(name: str, series: pd.Series) -> ColumnSpec:
    values: list[str] = []
    for value in series.tolist():
        if _is_missing_value(value):
            continue
        token = value.strip() if isinstance(value, str) else str(value).strip()
        if token != "":
            values.append(token)

    count = len(values)
    if count == 0:
        # No evidence at all: do not claim numeric/datetime; exclude from checks.
        return ColumnSpec(name=name, kind="ignore")

    id_like_name = _looks_like_id_name(name)
    if id_like_name:
        if len(set(values)) == count:
            return ColumnSpec(name=name, kind="id")
        # An ID-looking column with duplicates is still an identifier, not a
        # numeric measure; keep it as text so leading zeros are preserved and
        # the user can mark it as ID explicitly.
        return ColumnSpec(name=name, kind="categorical")

    # Any leading-zero token makes the whole column textual (codes, IDs, ZIPs).
    if any(_has_leading_zero(token) for token in values):
        return ColumnSpec(name=name, kind="categorical")

    numeric_count = sum(1 for token in values if _is_finite_numeric_token(token))
    # >= 80% finite numeric values: still suggest numeric so a few bad cells
    # surface as conversion_failure rather than hiding the numeric column.
    if numeric_count * 5 >= count * 4:
        return ColumnSpec(name=name, kind="numeric")

    if all(_ISO_DATETIME_RE.match(token) for token in values):
        parsed = _parse_datetimes(pd.Series(values, dtype=object))
        if bool(parsed.notna().all()):
            return ColumnSpec(name=name, kind="datetime")

    return ColumnSpec(name=name, kind="categorical")


def infer_schema(raw_df: pd.DataFrame) -> list[ColumnSpec]:
    """Suggest a conservative ColumnSpec list for ``raw_df``.

    Suggestions (never applied automatically, never mutate the input):
    unique ID-looking names -> id; leading-zero codes -> categorical;
    >= 80% finite numeric tokens -> numeric; all ISO-like valid dates ->
    datetime; all-missing columns -> ignore; everything else -> categorical.
    """
    if not isinstance(raw_df, pd.DataFrame):
        raise DatasetValidationError("raw_df 必须是 pandas DataFrame。")
    if not raw_df.columns.is_unique:
        raise DatasetValidationError("raw_df 的列名必须唯一，无法推断字段类型。")
    return [
        _infer_column_spec(str(column), raw_df[column]) for column in raw_df.columns
    ]


# --------------------------------------------------------------------------- #
# Public: apply_schema
# --------------------------------------------------------------------------- #


def apply_schema(
    raw_df: pd.DataFrame,
    schema: list[ColumnSpec],
) -> tuple[pd.DataFrame, list[QualityIssue]]:
    """Convert ``raw_df`` into an independent typed table plus conversion issues.

    ``raw_df`` is never modified.  Empty / whitespace-only raw cells are treated
    as original missing values (never as conversion failures); non-missing raw
    values that cannot be parsed, plus non-finite numeric values, become
    missing in the typed column and are reported once as ``conversion_failure``.
    One issue is returned for every numeric/datetime column, including columns
    with zero failures.  Other quality rules are produced by ``inspect_dataset``.
    """
    _require_frame(raw_df, "raw_df")
    schema_map = _validate_schema_map(schema, raw_df.columns, require_all=True)

    typed_columns: dict[str, pd.Series] = {}
    conversion_issues: list[QualityIssue] = []

    for column in raw_df.columns:
        spec = schema_map[column]
        raw_series = raw_df[column]
        if spec.kind == "numeric":
            typed_series, issue = _convert_numeric(raw_series, column)
            typed_columns[column] = typed_series
            conversion_issues.append(issue)
        elif spec.kind == "datetime":
            typed_series, issue = _convert_datetime(raw_series, column)
            typed_columns[column] = typed_series
            conversion_issues.append(issue)
        elif spec.kind in ("categorical", "id"):
            typed_columns[column] = _clean_text_series(raw_series)
        else:  # ignore: keep the raw representation untouched
            typed_columns[column] = raw_series.copy(deep=True)

    typed_df = pd.DataFrame(
        typed_columns,
        index=raw_df.index.copy(),
        columns=list(raw_df.columns),
        copy=True,
    )
    typed_df.index = raw_df.index.copy()
    typed_df.columns.name = raw_df.columns.name
    return typed_df, conversion_issues


# --------------------------------------------------------------------------- #
# Public: validate_config
# --------------------------------------------------------------------------- #


def validate_config(
    typed_df: pd.DataFrame,
    schema: list[ColumnSpec],
    config: AnalysisConfig,
) -> None:
    """Validate field roles, group labels, stratum relation and parameters.

    Returns ``None`` on success; raises :class:`ConfigurationError` with a
    user-actionable message otherwise.  Sample-size conditions are result
    states (handled by statistics), never configuration errors.
    """
    _require_frame(typed_df, "typed_df")
    schema_map = _validate_schema_map(schema, typed_df.columns, require_all=False)
    if not isinstance(config, AnalysisConfig):
        raise ConfigurationError("config 必须是 AnalysisConfig 实例。")

    group_col = config.group_col
    value_col = config.value_col
    stratum_col = config.stratum_col

    if not isinstance(group_col, str) or group_col == "":
        raise ConfigurationError("config.group_col 必须是非空字符串。")
    if not isinstance(value_col, str) or value_col == "":
        raise ConfigurationError("config.value_col 必须是非空字符串。")

    for label, column in (("分组字段", group_col), ("目标数值字段", value_col)):
        if column not in typed_df.columns:
            raise ConfigurationError(f"{label}「{column}」不存在于数据列中。")
        if column not in schema_map:
            raise ConfigurationError(f"{label}「{column}」不在字段配置 schema 中。")

    if group_col == value_col:
        raise ConfigurationError("分组字段与目标数值字段不能相同。")

    group_kind = schema_map[group_col].kind
    value_kind = schema_map[value_col].kind
    if group_kind != "categorical":
        raise ConfigurationError(
            f"分组字段「{group_col}」必须是 categorical 类型（当前为 {group_kind}）；"
            "第一版只支持按类别字段分组。"
        )
    if value_kind != "numeric":
        raise ConfigurationError(
            f"目标数值字段「{value_col}」必须是 numeric 类型（当前为 {value_kind}）；"
            "目标列不能是 ID、类别、日期或忽略列。"
        )

    if stratum_col is not None:
        if not isinstance(stratum_col, str) or stratum_col == "":
            raise ConfigurationError("config.stratum_col 必须是非空字符串或 None。")
        if stratum_col not in typed_df.columns:
            raise ConfigurationError(f"分层字段「{stratum_col}」不存在于数据列中。")
        if stratum_col not in schema_map:
            raise ConfigurationError(f"分层字段「{stratum_col}」不在字段配置 schema 中。")
        if stratum_col == group_col:
            raise ConfigurationError("分组字段与分层字段不能相同。")
        if stratum_col == value_col:
            raise ConfigurationError("目标数值字段与分层字段不能相同。")
        stratum_kind = schema_map[stratum_col].kind
        if stratum_kind != "categorical":
            raise ConfigurationError(
                f"分层字段「{stratum_col}」必须是 categorical 类型（当前为 {stratum_kind}）。"
            )

    if not isinstance(config.group_a, str) or not isinstance(config.group_b, str):
        raise ConfigurationError("A/B 组标签必须是字符串。")
    if config.group_a == config.group_b:
        raise ConfigurationError("A/B 组标签必须不同（group_a != group_b）。")

    available_labels = {
        value
        for value in typed_df[group_col].dropna().tolist()
        if isinstance(value, str)
    }
    missing_labels: list[str] = []
    if config.group_a not in available_labels:
        missing_labels.append(f"A 组标签「{config.group_a}」")
    if config.group_b not in available_labels:
        missing_labels.append(f"B 组标签「{config.group_b}」")
    if missing_labels:
        raise ConfigurationError(
            "；".join(missing_labels)
            + f" 不存在于分组字段「{group_col}」的非缺失标签中。"
        )

    if not _is_finite_real(config.iqr_multiplier) or float(config.iqr_multiplier) <= 0:
        raise ConfigurationError(
            f"iqr_multiplier 必须是有限正数，当前为 {config.iqr_multiplier!r}。"
        )
    if (
        isinstance(config.min_group_n, bool)
        or not isinstance(config.min_group_n, numbers.Integral)
        or int(config.min_group_n) <= 0
    ):
        raise ConfigurationError(
            f"min_group_n 必须是正整数，当前为 {config.min_group_n!r}。"
        )
    if not _is_finite_real(config.zero_tolerance) or float(config.zero_tolerance) < 0:
        raise ConfigurationError(
            f"zero_tolerance 必须是有限的非负数，当前为 {config.zero_tolerance!r}。"
        )

    return None
