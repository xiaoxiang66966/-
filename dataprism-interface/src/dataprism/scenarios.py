"""Execute preset data-processing scenarios with a complete audit trail."""
from __future__ import annotations

import math
from numbers import Real

import numpy as np

import pandas as pd

from .models import (
    AnalysisConfig,
    AuditStep,
    CellChange,
    ConfigurationError,
    PRESET_SCENARIOS,
    ScenarioResult,
    ScenarioSpec,
)
from .statistics import compare_groups


def _json_value(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if pd.isna(value):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _numeric_target(series: pd.Series) -> pd.Series:
    """Normalize unavailable targets without changing the caller's table."""
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.where(np.isfinite(numeric))


def _finite_parameter(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _validate_scenario_config(
    raw_df: pd.DataFrame,
    typed_df: pd.DataFrame,
    config: AnalysisConfig,
    scenario: ScenarioSpec,
) -> None:
    if scenario.id not in {preset.id for preset in PRESET_SCENARIOS}:
        raise ConfigurationError(f"未知方案 ID: {scenario.id}")
    if not raw_df.index.equals(typed_df.index):
        raise ConfigurationError("raw_df 与 typed_df 的索引必须一致")
    if not raw_df.columns.equals(typed_df.columns):
        raise ConfigurationError("raw_df 与 typed_df 的列必须一致")
    if not typed_df.index.is_unique or typed_df.index.hasnans:
        raise ConfigurationError("row_id 必须唯一且非空")
    if not typed_df.columns.is_unique or config.group_col == config.value_col:
        raise ConfigurationError("列名必须唯一，分组列与目标列必须不同")
    if config.group_col not in typed_df or config.value_col not in typed_df:
        raise ConfigurationError("分组列或目标列不存在")
    if config.group_a == config.group_b:
        raise ConfigurationError("A/B 分组必须不同")
    if not _finite_parameter(config.iqr_multiplier) or config.iqr_multiplier <= 0:
        raise ConfigurationError("IQR 倍数必须是有限正数")
    if isinstance(config.min_group_n, bool) or not isinstance(config.min_group_n, int):
        raise ConfigurationError("最小样本数必须为正整数")
    if config.min_group_n <= 0:
        raise ConfigurationError("最小样本数必须为正整数")
    if not _finite_parameter(config.zero_tolerance) or config.zero_tolerance < 0:
        raise ConfigurationError("方向容差必须是有限的非负数")


def run_scenario(
    raw_df: pd.DataFrame,
    typed_df: pd.DataFrame,
    config: AnalysisConfig,
    scenario: ScenarioSpec,
) -> ScenarioResult:
    _validate_scenario_config(raw_df, typed_df, config, scenario)

    df = typed_df
    audit: list[AuditStep] = []

    retained = df[config.group_col].isin([config.group_a, config.group_b])
    excluded = df.index[~retained].tolist()
    before = len(df)
    df = df.loc[retained].copy()
    audit.append(
        AuditStep(
            "retain_groups",
            "applied",
            before,
            len(df),
            excluded,
            [],
            "仅保留 A/B 两组记录",
            {"group_a": config.group_a, "group_b": config.group_b},
        )
    )

    scenario_id = scenario.id
    if scenario_id in ("S2", "S3"):
        before = len(df)
        duplicate = raw_df.loc[retained].duplicated(keep="first")
        removed = df.index[duplicate].tolist()
        df = df.loc[~duplicate].copy()
        audit.append(
            AuditStep(
                "drop_duplicate_rows",
                "applied",
                before,
                len(df),
                removed,
                [],
                "按完整原始字段去重，保留首条",
                {"count": len(removed)},
            )
        )

    if scenario_id in ("S1", "S2"):
        before = len(df)
        valid = _numeric_target(df[config.value_col]).notna()
        removed = df.index[~valid].tolist()
        df = df.loc[valid].copy()
        audit.append(
            AuditStep(
                "drop_invalid_target",
                "applied",
                before,
                len(df),
                removed,
                [],
                "删除目标列缺失、转换失败或非有限值",
                {"count": len(removed)},
            )
        )

    if scenario_id == "S2":
        values = pd.to_numeric(df[config.value_col], errors="coerce")
        if len(values) >= 4:
            q1, q3 = values.quantile([0.25, 0.75], interpolation="linear")
            iqr = q3 - q1
        else:
            q1 = q3 = iqr = None

        if (
            len(values) < 4
            or iqr is None
            or not math.isfinite(float(iqr))
            or iqr == 0
        ):
            audit.append(
                AuditStep(
                    "filter_iqr",
                    "skipped",
                    len(df),
                    len(df),
                    [],
                    [],
                    "有效样本少于 4 或 IQR 为零，跳过过滤",
                    {
                        "n": len(values),
                        "q1": _json_value(q1),
                        "q3": _json_value(q3),
                        "iqr": _json_value(iqr),
                    },
                )
            )
        else:
            lower = q1 - config.iqr_multiplier * iqr
            upper = q3 + config.iqr_multiplier * iqr
            keep = values.between(lower, upper, inclusive="both")
            before = len(df)
            removed = df.index[~keep].tolist()
            df = df.loc[keep].copy()
            audit.append(
                AuditStep(
                    "filter_iqr",
                    "applied",
                    before,
                    len(df),
                    removed,
                    [],
                    "过滤合并 A/B 目标列的 IQR 候选异常",
                    {
                        "q1": float(q1),
                        "q3": float(q3),
                        "lower": _json_value(lower),
                        "upper": _json_value(upper),
                        "multiplier": float(config.iqr_multiplier),
                    },
                )
            )

    elif scenario_id == "S3":
        values = _numeric_target(df[config.value_col])
        valid = values.notna()
        if values.notna().any():
            fill_value = float(values.median())
            if not math.isfinite(fill_value):
                ordered = values.dropna().sort_values()
                mid = len(ordered) // 2
                fill_value = float(ordered.iloc[mid - 1]) / 2 + float(ordered.iloc[mid]) / 2
            missing = ~valid
            changes = [
                CellChange(
                    int(row_id),
                    config.value_col,
                    _json_value(df.at[row_id, config.value_col]),
                    fill_value,
                    "以去重后 A/B 合并中位数填补无效目标",
                )
                for row_id in df.index[missing]
            ]
            before = len(df)
            if changes:
                # Nullable integer columns cannot store a fractional median.
                if not fill_value.is_integer() or not pd.api.types.is_integer_dtype(values):
                    values = values.astype("Float64")
                df[config.value_col] = values.fillna(fill_value)
            audit.append(
                AuditStep(
                    "impute_median",
                    "applied",
                    before,
                    len(df),
                    [],
                    changes,
                    "使用去重后 A/B 合并目标中位数填补",
                    {"value": fill_value, "count": len(changes)},
                )
            )
        else:
            audit.append(
                AuditStep(
                    "impute_median",
                    "skipped",
                    len(df),
                    len(df),
                    [],
                    [],
                    "目标列无有效数值，无法计算中位数",
                    {"count": 0},
                )
            )

    return ScenarioResult(
        scenario,
        df,
        audit,
        compare_groups(df, config),
    )
