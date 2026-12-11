"""Two-group descriptive statistics."""
from __future__ import annotations

import math

import pandas as pd

from .models import (
    AnalysisConfig,
    ConfigurationError,
    GroupComparison,
    GroupSummary,
)


def _finite_values(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    finite_mask = numeric.map(
        lambda value: pd.notna(value)
        and math.isfinite(float(value))
    )
    return numeric.loc[finite_mask]


def _summary(
    df: pd.DataFrame,
    config: AnalysisConfig,
    label: str,
) -> GroupSummary:
    group_rows = df[df[config.group_col].eq(label)]
    values = _finite_values(group_rows[config.value_col])
    valid_n = int(len(values))
    mean = float(values.mean()) if valid_n else None
    median = float(values.median()) if valid_n else None
    std = float(values.std(ddof=1)) if valid_n >= 2 else None
    return GroupSummary(
        label=label,
        total_rows=int(len(group_rows)),
        valid_n=valid_n,
        mean=mean,
        median=median,
        std=std,
    )


def compare_groups(
    df: pd.DataFrame,
    config: AnalysisConfig,
) -> GroupComparison:
    if config.group_col not in df.columns:
        raise ConfigurationError("分组列不存在")
    if config.value_col not in df.columns:
        raise ConfigurationError("目标列不存在")
    if config.group_col == config.value_col:
        raise ConfigurationError("分组列和目标列不能相同")
    if config.group_a == config.group_b:
        raise ConfigurationError("A/B 分组必须不同")
    if isinstance(config.min_group_n, bool) or not isinstance(config.min_group_n, int):
        raise ConfigurationError("最小样本数必须为正整数")
    if config.min_group_n <= 0:
        raise ConfigurationError("最小样本数必须为正整数")
    if not math.isfinite(float(config.zero_tolerance)) or config.zero_tolerance < 0:
        raise ConfigurationError("方向容差必须是有限的非负数")

    a = _summary(df, config, config.group_a)
    b = _summary(df, config, config.group_b)
    low_sample = (
        a.valid_n < config.min_group_n
        or b.valid_n < config.min_group_n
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

    if difference > config.zero_tolerance:
        direction = "a_higher"
    elif difference < -config.zero_tolerance:
        direction = "b_higher"
    else:
        direction = "approximately_equal"

    return GroupComparison(
        status="ok",
        reason=None,
        a=a,
        b=b,
        difference=difference,
        direction=direction,
        low_sample=low_sample,
    )
