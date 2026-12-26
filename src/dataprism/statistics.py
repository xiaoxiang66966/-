"""Two-group descriptive statistics (no significance or causal inference)."""
from __future__ import annotations

import math
from numbers import Real

import icontract
import numpy as np
import pandas as pd

from .models import (
    AnalysisConfig,
    ConfigurationError,
    Direction,
    GroupComparison,
    GroupSummary,
)


def _as_finite_float(value: object, name: str) -> float:
    """Convert user-supplied numeric configuration to a finite float."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ConfigurationError(f"{name}必须是有限数值")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigurationError(f"{name}必须是有限数值") from exc
    if not math.isfinite(number):
        raise ConfigurationError(f"{name}必须是有限数值")
    return number


def validate_statistics_config(config: AnalysisConfig) -> None:
    """Validate the subset of AnalysisConfig used for descriptive comparison."""
    if not isinstance(config, AnalysisConfig):
        raise ConfigurationError("分析配置必须是 AnalysisConfig")
    if not config.group_col or not config.value_col:
        raise ConfigurationError("分组列和目标列不能为空")
    if config.group_col == config.value_col:
        raise ConfigurationError("分组列和目标列不能相同")
    if not isinstance(config.group_a, str) or not isinstance(config.group_b, str):
        raise ConfigurationError("A/B 组标签必须是字符串")
    if not config.group_a or not config.group_b:
        raise ConfigurationError("A/B 组标签不能为空")
    if config.group_a == config.group_b:
        raise ConfigurationError("A/B 分组必须不同")
    if isinstance(config.min_group_n, bool) or not isinstance(config.min_group_n, int):
        raise ConfigurationError("最小样本数必须为正整数")
    if config.min_group_n <= 0:
        raise ConfigurationError("最小样本数必须为正整数")
    if _as_finite_float(config.zero_tolerance, "方向容差") < 0:
        raise ConfigurationError("方向容差必须是有限的非负数")
    if _as_finite_float(config.iqr_multiplier, "IQR 倍数") <= 0:
        raise ConfigurationError("IQR 倍数必须是有限正数")


def _finite_float_array(values: pd.Series) -> np.ndarray:
    """Return only finite numeric values as a float64 array.

    Raw tables may contain strings, nullable pandas scalars, NaN, or +/-inf.
    Every unavailable value is ignored for descriptive statistics.
    """
    numeric = pd.to_numeric(values, errors="coerce")
    array = numeric.to_numpy(dtype="float64", na_value=np.nan)
    return array[np.isfinite(array)]


def _summary(df: pd.DataFrame, config: AnalysisConfig, label: str) -> GroupSummary:
    group_rows = df.loc[df[config.group_col].eq(label)]
    array = _finite_float_array(group_rows[config.value_col])
    valid_n = int(array.size)
    return GroupSummary(
        label=label,
        total_rows=int(len(group_rows)),
        valid_n=valid_n,
        mean=float(np.mean(array)) if valid_n else None,
        median=float(np.median(array)) if valid_n else None,
        std=float(np.std(array, ddof=1)) if valid_n >= 2 else None,
    )


@icontract.require(
    lambda difference, tolerance: math.isfinite(difference),
    "difference must be finite",
)
@icontract.require(
    lambda tolerance: math.isfinite(tolerance) and tolerance >= 0,
    "tolerance must be finite and non-negative",
)
@icontract.ensure(
    lambda result: result
    in ("a_higher", "b_higher", "approximately_equal"),
    "direction must be one of the three declared values",
)
def direction_from_difference(difference: float, tolerance: float) -> Direction:
    """Classify A-B difference with the shared strict tolerance rule.

    Contracted helper; callers validate user input and raise ConfigurationError
    before entering.  It exists so statistics, sensitivity and stratification
    cannot drift to different direction thresholds.
    """
    if difference > tolerance:
        return "a_higher"
    if difference < -tolerance:
        return "b_higher"
    return "approximately_equal"


def compare_groups(df: pd.DataFrame, config: AnalysisConfig) -> GroupComparison:
    """Compare one numeric target between the configured A and B groups."""
    if not isinstance(df, pd.DataFrame):
        raise ConfigurationError("df 必须是 pandas DataFrame")
    validate_statistics_config(config)
    if config.group_col not in df.columns:
        raise ConfigurationError(f"分组列不存在: {config.group_col}")
    if config.value_col not in df.columns:
        raise ConfigurationError(f"目标列不存在: {config.value_col}")

    a = _summary(df, config, config.group_a)
    b = _summary(df, config, config.group_b)
    low_sample = (
        a.valid_n < config.min_group_n or b.valid_n < config.min_group_n
    )

    if a.valid_n == 0 or b.valid_n == 0:
        return GroupComparison(
            status="insufficient_data",
            reason="任一组没有有效目标值",
            a=a,
            b=b,
            difference=None,
            direction=None,
            low_sample=low_sample,
        )

    assert a.mean is not None and b.mean is not None  # guaranteed by valid_n > 0
    difference = float(a.mean - b.mean)
    if not math.isfinite(difference):
        return GroupComparison(
            status="insufficient_data",
            reason="均值差不是有限值",
            a=a,
            b=b,
            difference=None,
            direction=None,
            low_sample=low_sample,
        )

    tolerance = _as_finite_float(config.zero_tolerance, "方向容差")
    direction = direction_from_difference(difference, tolerance)
    return GroupComparison(
        status="ok",
        reason=None,
        a=a,
        b=b,
        difference=difference,
        direction=direction,
        low_sample=low_sample,
    )
