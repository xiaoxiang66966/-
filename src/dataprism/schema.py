"""字段类型推断、严格类型转换与分析配置校验。

公开契约
--------
``infer_schema(raw_df) -> list[ColumnSpec]``
    仅给出保守建议，不修改输入。
``apply_schema(raw_df, schema) -> (typed_df, conversion_issues)``
    严格校验 schema，并把原始表转换成独立的类型化表；只返回每个
    ``numeric`` / ``datetime`` 列的 ``conversion_failure`` 问题（含 0 失败）。
``validate_config(typed_df, schema, config) -> None``
    校验字段存在性、字段角色、分组标签、分层字段关系与数值参数，
    失败抛出 :class:`ConfigurationError`。

类型化表示
----------
* numeric: pandas 可缺失 ``Float64``；缺失、不可解析与非有限值 -> ``pd.NA``
* categorical / id: object 字符串，仅去掉首尾空白；缺失 -> ``pd.NA``，前导零保留
* datetime: 规范化 ISO 字符串（``Timestamp.isoformat()``）；缺失 -> ``pd.NA``
* ignore: 原始列原样深拷贝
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

# 仅按名称精确识别的标识符列名；*_id / id_* 等模式另行判断。
_ID_EXACT_NAMES: frozenset[str] = frozenset(
    {"id", "record_id", "recordid", "uuid", "rowid"}
)
_ID_CHINESE_SUFFIX_RE = re.compile(r"(?:编号|序号|学号|工号|身份证号)$")
# studentID / studentId 等 camelCase 末尾 ID；paid / valid 这类小写结尾不应命中。
_ID_CAMEL_SUFFIX_RE = re.compile(r"[a-z](?:ID|Id)$")

# 前导零 token：001、-01、00.5 等。0.5 / 0 不算。
_LEADING_ZERO_RE = re.compile(r"^[+-]?0[0-9]")
# ASCII 数值字面量；inf / nan / 非 ASCII 数字 / 下划线由有限性检查排除。
_NUMERIC_TOKEN_RE = re.compile(
    r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$"
)
_BASIC_DATE_RE = re.compile(r"^[0-9]{8}$")
_ISO_DATETIME_RE = re.compile(
    r"^[0-9]{4}[-/][0-9]{1,2}[-/][0-9]{1,2}"
    r"(?:[Tt ](?:[0-9]{1,2}):[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,9})?)?"
    r"(?:[Zz]|[+-][0-9]{2}:?[0-9]{2})?)?$"
)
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
_RELATIVE_DATETIME_TOKENS: frozenset[str] = frozenset(
    {"now", "today", "tomorrow", "yesterday"}
)
_DATETIME_SENTINEL = "__dataprism_invalid_datetime__"


# --------------------------------------------------------------------------- #
# 基础校验与缺失判定
# --------------------------------------------------------------------------- #


def _is_finite_real(value: Any) -> bool:
    """是有限的实数（排除 bool、字符串、NaN 与无穷）。"""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _index_has_missing(index: pd.Index) -> bool:
    """索引是否含缺失值；兼容 MultiIndex 不支持 ``isna`` 的情况。"""
    try:
        return bool(index.hasnans)
    except (AttributeError, NotImplementedError):
        pass
    if isinstance(index, pd.MultiIndex):
        try:
            frame = index.to_frame(index=False)
            return bool(frame.isna().to_numpy().any())
        except (TypeError, ValueError, AttributeError):
            return any(bool(level.hasnans) for level in index.levels)
    try:
        result = index.isna()
    except (TypeError, ValueError, AttributeError):
        return False
    return bool(np.asarray(result, dtype=bool).any())


def _require_frame(frame: Any, label: str) -> pd.DataFrame:
    """要求 ``frame`` 是列名唯一、索引唯一且索引无缺失的 DataFrame。"""
    if not isinstance(frame, pd.DataFrame):
        raise ConfigurationError(f"{label} 必须是 pandas DataFrame。")
    if not frame.columns.is_unique:
        raise ConfigurationError(f"{label} 的列名必须唯一。")
    if not frame.index.is_unique:
        raise ConfigurationError(f"{label} 的 row_id 索引必须唯一。")
    if _index_has_missing(frame.index):
        raise ConfigurationError(f"{label} 的 row_id 索引不能包含缺失值。")
    return frame


def _check_bound(value: Any, column: str, label: str) -> None:
    if value is None:
        return
    if not _is_finite_real(value):
        raise ConfigurationError(
            f"列「{column}」的 {label} 必须是有限数值或 None，当前为 {value!r}。"
        )


def _validate_schema_map(
    schema: Any,
    columns: Iterable[Any],
    require_all: bool = False,
) -> dict[str, ColumnSpec]:
    """完整校验 schema，返回 ``{name: ColumnSpec}``。

    校验项：schema 为 list/tuple、元素为 ColumnSpec、name 非空且唯一、kind
    合法、边界为有限非 bool 数值且只有 numeric 可设置、minimum <= maximum、
    schema 名称必须存在于数据列中；``require_all=True`` 时还要求覆盖每一列。
    """
    if not isinstance(schema, (list, tuple)):
        raise ConfigurationError("schema 必须是 ColumnSpec 的 list 或 tuple。")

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
        if not isinstance(name, str) or name.strip() == "":
            raise ConfigurationError("ColumnSpec.name 必须是非空字符串。")
        if name in by_name:
            raise ConfigurationError(f"schema 中列名「{name}」重复出现。")

        kind = item.kind
        if not isinstance(kind, str) or kind not in _VALID_KINDS:
            raise ConfigurationError(
                f"列「{name}」的类型 {kind!r} 不合法；必须是 numeric、categorical、"
                "datetime、id 或 ignore 之一。"
            )

        _check_bound(item.minimum, name, "minimum")
        _check_bound(item.maximum, name, "maximum")
        has_min = item.minimum is not None
        has_max = item.maximum is not None
        if (has_min or has_max) and kind != "numeric":
            raise ConfigurationError(
                f"列「{name}」的类型为 {kind}，只有 numeric 列可以设置 "
                "minimum/maximum 范围。"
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
    """原始缺失判定：None / pd.NA / NaT、空或纯空白字符串、其它单值 NA。"""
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
# 行号与公共小工具
# --------------------------------------------------------------------------- #


def _row_ids(index: pd.Index, mask: np.ndarray) -> list[Any]:
    """按原顺序取掩码选中的行号；numpy 整数规范化为 Python int。"""
    selected = index[mask].tolist()
    row_ids: list[Any] = []
    for value in selected:
        if isinstance(value, np.integer) and not isinstance(value, (bool, np.bool_)):
            row_ids.append(int(value))
        else:
            row_ids.append(value)
    return row_ids


def _strip_outer(value: Any) -> Any:
    return value.strip() if isinstance(value, str) else value


def _as_bool_array(series: pd.Series) -> np.ndarray:
    return series.astype(bool).to_numpy(dtype=bool)


# --------------------------------------------------------------------------- #
# numeric 转换
# --------------------------------------------------------------------------- #


def _numeric_values(cleaned: pd.Series) -> np.ndarray:
    """把已去首尾空白的原始列解析为 float64 数组（不可解析/缺失 -> NaN）。"""
    try:
        parsed = pd.to_numeric(cleaned, errors="coerce")
        parsed = pd.to_numeric(parsed, errors="coerce")
        return parsed.astype("float64").to_numpy(dtype="float64", na_value=np.nan)
    except (TypeError, ValueError, OverflowError):
        values: list[float] = []
        for value in cleaned.tolist():
            if _is_missing_value(value):
                values.append(np.nan)
                continue
            if isinstance(value, str):
                token = value.strip()
                if token == "" or not token.isascii() or "_" in token:
                    values.append(np.nan)
                    continue
                try:
                    values.append(float(token))
                except (TypeError, ValueError, OverflowError):
                    values.append(np.nan)
            elif isinstance(value, bool):
                values.append(float(value))
            elif isinstance(value, numbers.Real):
                try:
                    values.append(float(value))
                except (TypeError, ValueError, OverflowError):
                    values.append(np.nan)
            else:
                values.append(np.nan)
        return np.array(values, dtype="float64")


def _convert_numeric(
    raw_series: pd.Series, column: str
) -> tuple[pd.Series, QualityIssue]:
    index = raw_series.index
    total = int(len(raw_series))
    missing_mask = raw_series.map(_is_missing_value)
    present = ~_as_bool_array(missing_mask)
    denominator = int(present.sum())

    cleaned = raw_series.map(_strip_outer)
    values = _numeric_values(cleaned)
    finite_mask = np.isfinite(values)
    failed_mask = present & ~finite_mask

    tokens = [
        value.strip().lower() if isinstance(value, str) else ""
        for value in cleaned.tolist()
    ]
    token_nonfinite = np.array(
        [
            bool(present[position]) and token in _NONFINITE_TOKENS
            for position, token in enumerate(tokens)
        ],
        dtype=bool,
    )
    parsed_infinite = present & ~np.isnan(values) & np.isinf(values)
    non_finite_mask = token_nonfinite | parsed_infinite
    invalid_mask = failed_mask & ~non_finite_mask

    failure_count = int(failed_mask.sum())
    invalid_count = int(invalid_mask.sum())
    non_finite_count = int(non_finite_mask.sum())
    ratio = float(failure_count / denominator) if denominator > 0 else None

    safe_values = np.where(finite_mask, values, np.nan)
    typed = pd.Series(
        safe_values, index=index, name=column, dtype="float64"
    ).astype("Float64")

    if failure_count:
        message = (
            f"列「{column}」有 {failure_count} 个原始非缺失值无法转换为有限数值"
            f"（无法解析 {invalid_count} 个、非有限值 {non_finite_count} 个），"
            "已作为不可用数值（缺失）处理，不计入原始缺失。"
        )
    elif denominator == 0:
        message = (
            f"列「{column}」没有原始非缺失值，转换失败数为 0、分母为 0，"
            "比例不可计算。"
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
        row_ids=_row_ids(index, failed_mask),
        message=message,
        parameters={
            "kind": "numeric",
            "skipped": False,
            "reason": None,
            "failure_count": failure_count,
            "invalid_count": invalid_count,
            "non_finite_count": non_finite_count,
            "non_missing_count": denominator,
            "total_rows": total,
            "ratio": ratio,
        },
    )
    return typed, issue


# --------------------------------------------------------------------------- #
# datetime 转换
# --------------------------------------------------------------------------- #


def _prepare_datetime_values(
    raw_series: pd.Series, present: np.ndarray
) -> pd.Series:
    """把原始日期 token 预处理为 pandas 可解析的字符串序列。

    原始缺失 -> pd.NA；纯数字 token（除 8 位 YYYYMMDD）与相对词
    now/today/tomorrow/yesterday 用不可解析哨兵替代，确保它们成为转换失败。
    """
    prepared: list[object] = []
    for value, is_present in zip(raw_series.tolist(), present.tolist()):
        if not is_present:
            prepared.append(pd.NA)
            continue
        text = value.strip() if isinstance(value, str) else str(value).strip()
        if text == "":
            prepared.append(pd.NA)
            continue
        if _BASIC_DATE_RE.fullmatch(text):
            prepared.append(text)
            continue
        if (
            _NUMERIC_TOKEN_RE.fullmatch(text)
            or text.lower() in _RELATIVE_DATETIME_TOKENS
        ):
            prepared.append(_DATETIME_SENTINEL)
            continue
        prepared.append(text)
    return pd.Series(prepared, index=raw_series.index, dtype=object)


def _parse_datetime_values(prepared: pd.Series) -> pd.Series:
    """解析预处理后的日期 token；无效值 -> NaT，内部警告不外泄。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return pd.to_datetime(prepared, errors="coerce", format="mixed")
        except (TypeError, ValueError, OverflowError):
            try:
                return pd.to_datetime(prepared, errors="coerce")
            except (TypeError, ValueError, OverflowError):
                return pd.Series(
                    [pd.NaT] * len(prepared), index=prepared.index, dtype="object"
                )


def _convert_datetime(
    raw_series: pd.Series, column: str
) -> tuple[pd.Series, QualityIssue]:
    index = raw_series.index
    total = int(len(raw_series))
    present_series = ~raw_series.map(_is_missing_value).astype(bool)
    present = present_series.to_numpy(dtype=bool)
    denominator = int(present.sum())

    prepared = _prepare_datetime_values(raw_series, present)
    parsed = _parse_datetime_values(prepared)
    failed_mask = (present_series & parsed.isna()).to_numpy(dtype=bool)
    failure_count = int(failed_mask.sum())

    iso_values: list[object] = []
    for timestamp in parsed.tolist():
        if timestamp is None or timestamp is pd.NA or timestamp is pd.NaT:
            iso_values.append(pd.NA)
            continue
        try:
            is_missing = pd.isna(timestamp)
        except (TypeError, ValueError):
            is_missing = False
        if isinstance(is_missing, (bool, np.bool_)) and is_missing:
            iso_values.append(pd.NA)
        else:
            iso_values.append(timestamp.isoformat())
    typed = pd.Series(iso_values, index=index, name=column, dtype=object)

    ratio = float(failure_count / denominator) if denominator > 0 else None
    if failure_count:
        message = (
            f"列「{column}」有 {failure_count} 个原始非缺失值无法解析为日期时间，"
            "已作为不可用值（缺失）处理，不计入原始缺失。"
        )
    elif denominator == 0:
        message = (
            f"列「{column}」没有原始非缺失值，转换失败数为 0、分母为 0，"
            "比例不可计算。"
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
        row_ids=_row_ids(index, failed_mask),
        message=message,
        parameters={
            "kind": "datetime",
            "skipped": False,
            "reason": None,
            "failure_count": failure_count,
            "invalid_count": failure_count,
            "non_missing_count": denominator,
            "total_rows": total,
            "ratio": ratio,
        },
    )
    return typed, issue


# --------------------------------------------------------------------------- #
# categorical / id 转换
# --------------------------------------------------------------------------- #


def _convert_text(raw_series: pd.Series, column: str) -> pd.Series:
    values: list[object] = []
    for value in raw_series.tolist():
        if _is_missing_value(value):
            values.append(pd.NA)
            continue
        text = value if isinstance(value, str) else str(value)
        text = text.strip()
        values.append(text if text != "" else pd.NA)
    return pd.Series(values, index=raw_series.index, name=column, dtype=object)


# --------------------------------------------------------------------------- #
# infer_schema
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
    if _ID_CAMEL_SUFFIX_RE.search(text):
        return True
    if _ID_CHINESE_SUFFIX_RE.search(text):
        return True
    return False


def _has_leading_zero(token: str) -> bool:
    return bool(_LEADING_ZERO_RE.match(token))


def _is_finite_numeric_token(token: str) -> bool:
    """推断用：ASCII 数值字面量且可解析为有限 float。"""
    if _has_leading_zero(token):
        return False
    if not token.isascii() or "_" in token:
        return False
    if not _NUMERIC_TOKEN_RE.fullmatch(token):
        return False
    try:
        value = float(token)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(value)


def _parse_iso_tokens(tokens: list[str]) -> pd.Series:
    """推断用：解析 ISO 风格 token，不向调用方泄露 pandas 警告。"""
    prepared = pd.Series(tokens, dtype=object)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return pd.to_datetime(prepared, errors="coerce", format="mixed")
        except (TypeError, ValueError, OverflowError):
            try:
                return pd.to_datetime(prepared, errors="coerce")
            except (TypeError, ValueError, OverflowError):
                return pd.Series([pd.NaT] * len(prepared), dtype="object")


def _infer_column(name: str, series: pd.Series) -> ColumnSpec:
    tokens: list[str] = []
    for value in series.tolist():
        if _is_missing_value(value):
            continue
        text = value.strip() if isinstance(value, str) else str(value).strip()
        if text != "":
            tokens.append(text)

    if not tokens:
        return ColumnSpec(name=name, kind="ignore")

    if _looks_like_id_name(name):
        # ID 类名称：非缺失值唯一才作为 id；重复时保守退回 categorical。
        return ColumnSpec(
            name=name,
            kind="id" if len(set(tokens)) == len(tokens) else "categorical",
        )

    # 只要出现一个前导零 token，整列按文本保留（编码、编号、邮编等）。
    if any(_has_leading_zero(token) for token in tokens):
        return ColumnSpec(name=name, kind="categorical")

    numeric_count = sum(
        1 for token in tokens if _is_finite_numeric_token(token)
    )
    # >= 80% 有限数值 token -> numeric；少量坏值留给 conversion_failure 暴露。
    if numeric_count * 5 >= len(tokens) * 4:
        return ColumnSpec(name=name, kind="numeric")

    if all(_ISO_DATETIME_RE.fullmatch(token) for token in tokens):
        parsed = _parse_iso_tokens(tokens)
        if bool(parsed.notna().all()):
            return ColumnSpec(name=name, kind="datetime")

    return ColumnSpec(name=name, kind="categorical")


def infer_schema(raw_df: pd.DataFrame) -> list[ColumnSpec]:
    """为 ``raw_df`` 给出保守的字段类型建议，不修改输入。"""
    if not isinstance(raw_df, pd.DataFrame):
        raise DatasetValidationError("raw_df 必须是 pandas DataFrame。")
    if not raw_df.columns.is_unique:
        raise DatasetValidationError("raw_df 的列名必须唯一，无法推断字段类型。")
    return [
        _infer_column(str(column), raw_df[column]) for column in raw_df.columns
    ]


# --------------------------------------------------------------------------- #
# apply_schema
# --------------------------------------------------------------------------- #


def apply_schema(
    raw_df: pd.DataFrame,
    schema: list[ColumnSpec] | tuple[ColumnSpec, ...],
) -> tuple[pd.DataFrame, list[QualityIssue]]:
    """把 ``raw_df`` 转成独立的类型化表，并返回转换失败问题。"""
    _require_frame(raw_df, "raw_df")
    schema_map = _validate_schema_map(schema, raw_df.columns, require_all=True)

    typed_columns: dict[Any, pd.Series] = {}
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
            typed_columns[column] = _convert_text(raw_series, column)
        else:  # ignore：原样深拷贝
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
# validate_config
# --------------------------------------------------------------------------- #


def validate_config(
    typed_df: pd.DataFrame,
    schema: list[ColumnSpec] | tuple[ColumnSpec, ...],
    config: AnalysisConfig,
) -> None:
    """校验字段角色、分组标签、分层关系与数值参数；成功返回 None。"""
    _require_frame(typed_df, "typed_df")
    schema_map = _validate_schema_map(schema, typed_df.columns, require_all=False)
    if not isinstance(config, AnalysisConfig):
        raise ConfigurationError("config 必须是 AnalysisConfig 实例。")

    group_col = config.group_col
    value_col = config.value_col
    stratum_col = config.stratum_col

    if not isinstance(group_col, str) or group_col.strip() == "":
        raise ConfigurationError("config.group_col 必须是非空字符串。")
    if not isinstance(value_col, str) or value_col.strip() == "":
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
        if not isinstance(stratum_col, str) or stratum_col.strip() == "":
            raise ConfigurationError("config.stratum_col 必须是非空字符串或 None。")
        if stratum_col not in typed_df.columns:
            raise ConfigurationError(f"分层字段「{stratum_col}」不存在于数据列中。")
        if stratum_col not in schema_map:
            raise ConfigurationError(
                f"分层字段「{stratum_col}」不在字段配置 schema 中。"
            )
        if stratum_col == group_col:
            raise ConfigurationError("分组字段与分层字段不能相同。")
        if stratum_col == value_col:
            raise ConfigurationError("目标数值字段与分层字段不能相同。")
        stratum_kind = schema_map[stratum_col].kind
        if stratum_kind != "categorical":
            raise ConfigurationError(
                f"分层字段「{stratum_col}」必须是 categorical 类型"
                f"（当前为 {stratum_kind}）。"
            )

    if not isinstance(config.group_a, str) or not isinstance(config.group_b, str):
        raise ConfigurationError("A/B 组标签必须是字符串。")
    if config.group_a == config.group_b:
        raise ConfigurationError("A/B 组标签必须不同（group_a != group_b）。")

    available_labels = {
        value
        for value in typed_df[group_col].dropna().tolist()
        if isinstance(value, str) and value.strip() != ""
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
