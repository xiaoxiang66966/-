"""Stratified two-group comparisons and strict reversal detection.

Reversal is judged only on the matched sample scope: rows whose stratum is
non-missing.  The unmatched overall comparison is shown for transparency but is
never mixed with stratum comparisons in the reversal rule.
"""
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
from .statistics import (
    compare_groups,
    direction_from_difference,
    validate_statistics_config,
)

_DIRECTION_LABELS = {
    "a_higher": "A 较高",
    "b_higher": "B 较高",
    "approximately_equal": "近似相同",
}


def _is_missing_stratum(series: pd.Series) -> pd.Series:
    """Missing values plus empty/whitespace-only stratum text."""
    missing = series.isna()
    text_missing = series.map(
        lambda value: isinstance(value, str) and value.strip() == ""
    )
    return (missing | text_missing).astype(bool)


def _direction_labels(strata: list[StratumResult]) -> str:
    comparable = [
        item
        for item in strata
        if item.comparison.status == "ok" and item.comparison.direction is not None
    ]
    if not comparable:
        return "无可比较层"
    grouped: dict[str, list[str]] = {
        "a_higher": [],
        "b_higher": [],
        "approximately_equal": [],
    }
    for item in comparable:
        grouped[str(item.comparison.direction)].append(item.label)
    parts = [
        f"{_DIRECTION_LABELS[key]}（{'、'.join(labels)}）"
        for key, labels in grouped.items()
        if labels
    ]
    return "；".join(parts)


def analyze_strata(
    df: pd.DataFrame,
    config: AnalysisConfig,
    scenario_id: ScenarioId,
) -> StratifiedResult:
    """Compare groups overall, on matched strata, and within each stratum."""
    if not isinstance(df, pd.DataFrame):
        raise ConfigurationError("df 必须是 pandas DataFrame")
    if scenario_id not in {scenario.id for scenario in PRESET_SCENARIOS}:
        raise ConfigurationError(f"未知方案 ID: {scenario_id}")
    validate_statistics_config(config)
    if config.stratum_col is None:
        raise ConfigurationError("分层列不能为空")
    if config.stratum_col not in df.columns:
        raise ConfigurationError(f"分层列不存在: {config.stratum_col}")
    if config.stratum_col == config.group_col:
        raise ConfigurationError("分组列和分层列不能相同")
    if config.stratum_col == config.value_col:
        raise ConfigurationError("目标列和分层列不能相同")
    if config.group_col not in df.columns or config.value_col not in df.columns:
        raise ConfigurationError("分组列或目标列不存在")

    tolerance = float(config.zero_tolerance)
    overall = compare_groups(df, config)

    stratum_missing = _is_missing_stratum(df[config.stratum_col])
    excluded_missing_row_ids = df.index[stratum_missing].tolist()
    matched_df = df.loc[~stratum_missing].copy()
    labels_series = matched_df[config.stratum_col].map(
        lambda value: str(value).strip()
    )
    matched_overall = compare_groups(matched_df, config)

    strata: list[StratumResult] = []
    for label in sorted(set(labels_series.tolist())):
        stratum_df = matched_df.loc[labels_series.eq(label)].copy()
        comparison = compare_groups(stratum_df, config)
        a_share = (
            float(comparison.a.valid_n / matched_overall.a.valid_n)
            if matched_overall.a.valid_n > 0
            else None
        )
        b_share = (
            float(comparison.b.valid_n / matched_overall.b.valid_n)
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
    overall_direction = None
    if (
        matched_overall.status == "ok"
        and matched_difference is not None
        and math.isfinite(float(matched_difference))
    ):
        candidate_direction = direction_from_difference(
            float(matched_difference), tolerance
        )
        if candidate_direction != "approximately_equal":
            overall_direction = candidate_direction
            if strata:
                all_layers_reversed = True
                for stratum in strata:
                    comparison = stratum.comparison
                    if (
                        comparison.status != "ok"
                        or comparison.difference is None
                        or not math.isfinite(float(comparison.difference))
                        or comparison.low_sample
                        or comparison.direction is None
                    ):
                        all_layers_reversed = False
                        break
                    opposite = (
                        "b_higher"
                        if overall_direction == "a_higher"
                        else "a_higher"
                    )
                    if comparison.direction != opposite:
                        all_layers_reversed = False
                        break
                complete_reversal = all_layers_reversed

    incomparable_labels = [
        item.label
        for item in strata
        if item.comparison.status != "ok"
        or item.comparison.difference is None
        or not math.isfinite(float(item.comparison.difference))
    ]
    low_sample_labels = [
        item.label for item in strata if item.comparison.low_sample
    ]

    if complete_reversal:
        message = (
            f"完整方向反转：匹配样本范围总体差值为 "
            f"{float(matched_difference):.6g}（{_DIRECTION_LABELS[overall_direction]}），"
            f"全部 {len(strata)} 个观察层均达到最小样本量，且各层方向均与匹配总体严格相反。"
            "该提示仅描述当前方案与分层，不作因果解释。"
        )
    else:
        parts = ["未满足完整方向反转条件。"]
        if matched_overall.status != "ok":
            parts.append(
                "匹配样本范围的总体比较不可计算（"
                + (matched_overall.reason or "有效样本不足")
                + "）。"
            )
        elif overall_direction is None:
            parts.append("匹配样本范围总体差值落在零容差范围内，无严格方向。")
        if strata and incomparable_labels:
            parts.append(
                "存在不可比较层："
                + "、".join(incomparable_labels)
                + "。"
            )
        if strata and low_sample_labels:
            parts.append("存在低样本层：" + "、".join(low_sample_labels) + "。")
        if overall_direction is not None and strata:
            non_reversed = [
                item.label
                for item in strata
                if item.comparison.status == "ok"
                and item.comparison.direction is not None
                and item.comparison.direction != "approximately_equal"
                and item.comparison.direction == overall_direction
            ]
            if non_reversed:
                parts.append(
                    "未严格反向的层：" + "、".join(non_reversed) + "。"
                )
        if strata:
            parts.append("各层方向：" + _direction_labels(strata) + "。")
        else:
            parts.append("没有可用于分层比较的观察层。")
        parts.append(
            "完整反转需匹配总体差值严格偏离 0（超出容差），且所有观察层均可比较、"
            "达到最小样本量并严格与总体方向相反。"
        )
        message = "".join(parts)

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
