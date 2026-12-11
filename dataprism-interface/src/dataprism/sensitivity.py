"""Summarize how group differences change across scenarios."""
from __future__ import annotations

import math

from .models import (
    ConfigurationError,
    ScenarioResult,
    SensitivitySummary,
)


def summarize_sensitivity(
    results: list[ScenarioResult],
    tolerance: float,
) -> SensitivitySummary:
    try:
        tolerance_value = float(tolerance)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError("tolerance 必须是有限的非负数") from exc
    if not math.isfinite(tolerance_value) or tolerance_value < 0:
        raise ConfigurationError("tolerance 必须是有限的非负数")

    ids = [result.scenario.id for result in results]
    if len(ids) != len(set(ids)):
        raise ConfigurationError("方案 ID 不得重复")

    valid: list[ScenarioResult] = []
    invalid: list[ScenarioResult] = []
    for result in results:
        difference = result.comparison.difference
        try:
            is_finite = (
                difference is not None
                and math.isfinite(float(difference))
            )
        except (TypeError, ValueError):
            is_finite = False
        if result.comparison.status == "ok" and is_finite:
            valid.append(result)
        else:
            invalid.append(result)

    differences = [
        float(result.comparison.difference)
        for result in valid
    ]
    positive = any(value > tolerance_value for value in differences)
    negative = any(value < -tolerance_value for value in differences)

    baseline = next(
        (result for result in valid if result.scenario.id == "S0"),
        None,
    )
    reversed_ids: list[str] = []
    if (
        baseline is not None
        and abs(float(baseline.comparison.difference)) > tolerance_value
    ):
        baseline_difference = float(baseline.comparison.difference)
        for result in valid:
            if result.scenario.id == "S0":
                continue
            difference = float(result.comparison.difference)
            if (
                baseline_difference > tolerance_value
                and difference < -tolerance_value
            ) or (
                baseline_difference < -tolerance_value
                and difference > tolerance_value
            ):
                reversed_ids.append(result.scenario.id)

    low_sample_ids = [
        result.scenario.id
        for result in valid
        if result.comparison.low_sample
    ]
    direction_reversed = positive and negative
    message = (
        "可计算方案的组间差异同时出现严格正负方向"
        if direction_reversed
        else "未观察到严格方向反转"
    )

    return SensitivitySummary(
        calculable_ids=[result.scenario.id for result in valid],
        incalculable_ids=[result.scenario.id for result in invalid],
        low_sample_ids=low_sample_ids,
        direction_reversed=direction_reversed,
        reversed_vs_baseline_ids=reversed_ids,
        difference_min=min(differences) if differences else None,
        difference_max=max(differences) if differences else None,
        message=message,
    )
