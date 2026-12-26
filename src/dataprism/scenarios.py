"""Execute the four preset data-processing scenarios with a full audit trail.

Each scenario starts from the same ``typed_df``.  A scenario never receives
another scenario's output and never mutates either input DataFrame.
"""
from __future__ import annotations

import math
from numbers import Real

import icontract
import numpy as np
import pandas as pd

from .models import (
    AnalysisConfig,
    AuditStep,
    CellChange,
    ConfigurationError,
    JsonValue,
    PRESET_SCENARIOS,
    ScenarioResult,
    ScenarioSpec,
)
from .statistics import compare_groups, validate_statistics_config


def _json_value(value: object) -> JsonValue:
    """Convert one cell to a strict-JSON-compatible scalar (missing -> None)."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if hasattr(value, "item"):
        try:
            converted = value.item()
        except (ValueError, AttributeError):
            converted = value
        value = converted
    if isinstance(value, float) and not math.isfinite(value):
        return None
    try:
        missing = bool(pd.isna(value))
    except (TypeError, ValueError):
        missing = False
    if missing:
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
    except (OverflowError, TypeError, ValueError):
        return False


def _validate_scenario_config(
    raw_df: pd.DataFrame,
    typed_df: pd.DataFrame,
    config: AnalysisConfig,
    scenario: ScenarioSpec,
) -> None:
    if not isinstance(raw_df, pd.DataFrame) or not isinstance(typed_df, pd.DataFrame):
        raise ConfigurationError("raw_df 与 typed_df 必须是 pandas DataFrame")
    if not isinstance(scenario, ScenarioSpec) or scenario.id not in {
        preset.id for preset in PRESET_SCENARIOS
    }:
        raise ConfigurationError(f"未知方案 ID: {getattr(scenario, 'id', scenario)}")
    if not raw_df.index.equals(typed_df.index):
        raise ConfigurationError("raw_df 与 typed_df 的索引必须一致")
    if not raw_df.columns.equals(typed_df.columns):
        raise ConfigurationError("raw_df 与 typed_df 的列必须一致")
    if not typed_df.index.is_unique or typed_df.index.hasnans:
        raise ConfigurationError("row_id 必须唯一且非空")
    if not typed_df.columns.is_unique:
        raise ConfigurationError("列名必须唯一")
    validate_statistics_config(config)
    if config.group_col not in typed_df or config.value_col not in typed_df:
        raise ConfigurationError("分组列或目标列不存在")
    if config.stratum_col is not None and config.stratum_col == config.group_col:
        raise ConfigurationError("分组列和分层列不能相同")


@icontract.ensure(
    lambda result, typed_df: result.processed_df.index.is_unique
    and bool(result.processed_df.index.isin(typed_df.index).all()),
    "processed_df must keep a unique subset of the input row_id index",
)
def run_scenario(
    raw_df: pd.DataFrame,
    typed_df: pd.DataFrame,
    config: AnalysisConfig,
    scenario: ScenarioSpec,
) -> ScenarioResult:
    """Run one preset scenario from the shared typed table."""
    _validate_scenario_config(raw_df, typed_df, config, scenario)

    df = typed_df
    audit: list[AuditStep] = []

    # Shared preparation: keep configured A/B rows only.  The audit retains all
    # excluded row_ids so the sample scope can be reconstructed.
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
            "仅保留 A/B 两组记录；其他组与分组缺失记录不参与比较",
            {"group_a": config.group_a, "group_b": config.group_b},
        )
    )

    scenario_id = scenario.id
    if scenario_id in ("S2", "S3"):
        before = len(df)
        # Duplicates are determined from the original input columns (all input
        # fields, excluding the DataFrame index / row_id), after retaining A/B.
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
                "按原始全部输入字段判完全重复，保留首次出现的记录",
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
                "删除目标列缺失、转换失败或非有限值的记录",
                {"count": len(removed)},
            )
        )

    if scenario_id == "S2":
        values = pd.to_numeric(df[config.value_col], errors="coerce")
        q1: float | None
        q3: float | None
        iqr: float | None
        skip_reason: str | None = None
        if len(values) < 4:
            q1 = q3 = iqr = None
            skip_reason = "有效样本少于 4，不执行 IQR 标记"
        else:
            q1_raw, q3_raw = values.quantile([0.25, 0.75], interpolation="linear")
            q1, q3 = float(q1_raw), float(q3_raw)
            iqr = q3 - q1
            if not math.isfinite(iqr):
                iqr = None
                skip_reason = "IQR 不是有限值，跳过过滤"
            elif iqr == 0:
                skip_reason = "IQR 为零，跳过过滤"

        if skip_reason is not None:
            audit.append(
                AuditStep(
                    "filter_iqr",
                    "skipped",
                    len(df),
                    len(df),
                    [],
                    [],
                    skip_reason,
                    {
                        "n": int(len(values)),
                        "q1": None if q1 is None else float(q1),
                        "q3": None if q3 is None else float(q3),
                        "iqr": None if iqr is None else float(iqr),
                        "multiplier": float(config.iqr_multiplier),
                        "reason": "insufficient_n"
                        if len(values) < 4
                        else "non_finite_iqr"
                        if iqr is None
                        else "zero_iqr",
                    },
                )
            )
        else:
            assert q1 is not None and q3 is not None and iqr is not None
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
                    "过滤合并 A/B 目标列的 IQR 候选异常（闭区间内保留）",
                    {
                        "n": int(len(values)),
                        "q1": float(q1),
                        "q3": float(q3),
                        "iqr": float(iqr),
                        "lower": float(lower),
                        "upper": float(upper),
                        "multiplier": float(config.iqr_multiplier),
                        "reason": "applied",
                    },
                )
            )

    elif scenario_id == "S3":
        values = _numeric_target(df[config.value_col])
        valid = values.notna()
        before = len(df)
        if bool(valid.any()):
            fill_value = float(values.median())
            if not math.isfinite(fill_value):
                ordered = values.dropna().sort_values()
                mid = len(ordered) // 2
                fill_value = float(ordered.iloc[mid - 1]) / 2.0 + float(
                    ordered.iloc[mid]
                ) / 2.0
            missing = ~valid
            changes = [
                CellChange(
                    int(row_id),
                    config.value_col,
                    _json_value(df.at[row_id, config.value_col]),
                    fill_value,
                    "以去重后 A/B 合并目标中位数填补无效目标",
                )
                for row_id in df.index[missing]
            ]
            if changes:
                # Nullable integer columns cannot store a fractional median.
                if not fill_value.is_integer() or not pd.api.types.is_integer_dtype(
                    values
                ):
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
                    "使用去重后 A/B 合并目标中位数填补无效目标值",
                    {"value": fill_value, "count": len(changes)},
                )
            )
        else:
            audit.append(
                AuditStep(
                    "impute_median",
                    "skipped",
                    before,
                    before,
                    [],
                    [],
                    "目标列无有效数值，无法计算中位数，方案不可计算",
                    {"count": 0, "value": None, "reason": "no_valid_targets"},
                )
            )

    return ScenarioResult(
        scenario=scenario,
        processed_df=df,
        audit=audit,
        comparison=compare_groups(df, config),
    )
