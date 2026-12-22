"""Summarize how group differences change across scenarios."""
from __future__ import annotations

import math

from .models import (
    ConfigurationError,
    ScenarioId,
    ScenarioResult,
    SensitivitySummary,
)


def summarize_sensitivity(
    results: list[ScenarioResult],
    tolerance: float,
) -> SensitivitySummary:
    try:
        tolerance_value = float(tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigurationError("tolerance 必须是有限的非负数") from exc
    if isinstance(tolerance, bool) or not math.isfinite(tolerance_value) or tolerance_value < 0:
        raise ConfigurationError("tolerance 必须是有限的非负数")

    seen: set[ScenarioId] = set()
    differences: dict[ScenarioId, float] = {}
    invalid: list[ScenarioId] = []
    low_sample_ids: list[ScenarioId] = []
    for result in results:
        sid = result.scenario.id
        if sid in seen:
            raise ConfigurationError("方案 ID 不得重复")
        seen.add(sid)
        comparison = result.comparison
        try:
            value = float(comparison.difference)
        except (TypeError, ValueError, OverflowError):
            invalid.append(sid)
            continue
        if comparison.status != "ok" or not math.isfinite(value):
            invalid.append(sid)
            continue
        differences[sid] = value
        if comparison.low_sample:
            low_sample_ids.append(sid)

    positive = [sid for sid, value in differences.items() if value > tolerance_value]
    negative = [sid for sid, value in differences.items() if value < -tolerance_value]
    direction_reversed = bool(positive and negative)
    reversed_ids: list[ScenarioId] = []
    if "S0" in positive:
        reversed_ids = negative
    elif "S0" in negative:
        reversed_ids = positive

    if not differences:
        message = "没有可计算的方案，无法判断方向反转"
    elif len(differences) == 1:
        message = "仅有一个可计算方案，无法比较方案间的方向"
    elif direction_reversed:
        message = "可计算方案的组间差异同时出现严格正负方向"
    else:
        message = "未观察到严格方向反转"

    return SensitivitySummary(
        calculable_ids=list(differences),
        incalculable_ids=invalid,
        low_sample_ids=low_sample_ids,
        direction_reversed=direction_reversed,
        reversed_vs_baseline_ids=reversed_ids,
        difference_min=min(differences.values(), default=None),
        difference_max=max(differences.values(), default=None),
        message=message,
    )
