"""Stratified two-group comparisons and reversal detection."""
from __future__ import annotations

import math

import pandas as pd

from .models import (
    AnalysisConfig,
    ConfigurationError,
    PRESET_SCENARIOS,
    ScenarioId,
    StratifiedResult,
    StratumResult,
)
from .statistics import compare_groups


def analyze_strata(
    df: pd.DataFrame,
    config: AnalysisConfig,
    scenario_id: ScenarioId,
) -> StratifiedResult:
    if config.stratum_col is None:
        raise ConfigurationError("分层列不能为空")
    if config.stratum_col not in df.columns:
        raise ConfigurationError("分层列不存在")
    if config.stratum_col == config.group_col:
        raise ConfigurationError("分组列和分层列不能相同")
    if config.stratum_col == config.value_col:
        raise ConfigurationError("目标列和分层列不能相同")
    if scenario_id not in {scenario.id for scenario in PRESET_SCENARIOS}:
        raise ConfigurationError(f"未知方案 ID: {scenario_id}")

    overall = compare_groups(df, config)

    stratum_missing = df[config.stratum_col].isna()
    if stratum_missing.any():
        stratum_text_missing = df.loc[stratum_missing, config.stratum_col].map(
            lambda value: isinstance(value, str) and value.strip() == ""
        )
        stratum_missing = stratum_missing | stratum_text_missing
    excluded_missing_row_ids = df.index[stratum_missing].tolist()
    matched_df = df.loc[~stratum_missing].copy()
    matched_overall = compare_groups(matched_df, config)

    strata: list[StratumResult] = []
    labels = [
        str(value)
        for value in matched_df[config.stratum_col].dropna().unique()
    ]
    for label in sorted(set(labels)):
        stratum_df = matched_df[
            matched_df[config.stratum_col].map(str).eq(label)
        ].copy()
        comparison = compare_groups(stratum_df, config)

        a_valid = comparison.a.valid_n
        b_valid = comparison.b.valid_n
        a_share = (
            float(a_valid / matched_overall.a.valid_n)
            if matched_overall.a.valid_n > 0
            else None
        )
        b_share = (
            float(b_valid / matched_overall.b.valid_n)
            if matched_overall.b.valid_n > 0
            else None
        )
        strata.append(
            StratumResult(
                label=label,
                comparison=comparison,
                a_share=a_share,
                b_share=b_share,
            )
        )

    matched_difference = matched_overall.difference
    complete_reversal = False
    if (
        matched_overall.status == "ok"
        and matched_difference is not None
        and math.isfinite(float(matched_difference))
        and matched_difference != 0
    ):
        overall_positive = matched_difference > config.zero_tolerance
        overall_negative = matched_difference < -config.zero_tolerance
        if overall_positive or overall_negative:
            all_valid_and_reversed = bool(strata)
            for stratum in strata:
                comparison = stratum.comparison
                difference = comparison.difference
                if (
                    comparison.status != "ok"
                    or difference is None
                    or not math.isfinite(float(difference))
                    or comparison.low_sample
                ):
                    all_valid_and_reversed = False
                    break
                if overall_positive and not difference < -config.zero_tolerance:
                    all_valid_and_reversed = False
                    break
                if overall_negative and not difference > config.zero_tolerance:
                    all_valid_and_reversed = False
                    break
            complete_reversal = all_valid_and_reversed

    if complete_reversal:
        message = "匹配样本范围下所有可比较分层均与总体严格反转"
    elif strata:
        message = "未满足完整方向反转条件；请查看缺组、低样本和可比较分层"
    else:
        message = "没有可用于分层比较的有效类别"

    return StratifiedResult(
        scenario_id=scenario_id,
        stratum_col=config.stratum_col,
        overall=overall,
        matched_overall=matched_overall,
        excluded_missing_row_ids=excluded_missing_row_ids,
        strata=strata,
        complete_reversal=complete_reversal,
        message=message,
    )
