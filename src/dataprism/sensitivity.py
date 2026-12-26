"""Summarize how A-B differences change across processing scenarios."""
from __future__ import annotations

import math
from numbers import Real

from .models import (
    ConfigurationError,
    ScenarioId,
    ScenarioResult,
    SensitivitySummary,
)
from .statistics import direction_from_difference


def _validated_tolerance(tolerance: object) -> float:
    if isinstance(tolerance, bool) or not isinstance(tolerance, Real):
        raise ConfigurationError("tolerance 必须是有限的非负数")
    try:
        value = float(tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigurationError("tolerance 必须是有限的非负数") from exc
    if not math.isfinite(value) or value < 0:
        raise ConfigurationError("tolerance 必须是有限的非负数")
    return value


def summarize_sensitivity(
    results: list[ScenarioResult],
    tolerance: float,
) -> SensitivitySummary:
    """Compare descriptive A-B differences across the scenarios actually run.

    There is deliberately no significance, causal claim, percentage change or
    composite confidence score here.  All strict directions use the supplied
    tolerance through :func:`direction_from_difference`.
    """
    tolerance_value = _validated_tolerance(tolerance)

    seen: set[ScenarioId] = set()
    differences: dict[ScenarioId, float] = {}
    directions: dict[ScenarioId, str] = {}
    invalid: list[ScenarioId] = []
    low_sample_ids: list[ScenarioId] = []
    for result in results:
        if not isinstance(result, ScenarioResult):
            raise ConfigurationError("results 的元素必须是 ScenarioResult")
        sid = result.scenario.id
        if sid in seen:
            raise ConfigurationError("方案 ID 不得重复")
        seen.add(sid)
        comparison = result.comparison
        if comparison.low_sample:
            # Low sample is an independent flag: a scheme remains listed even
            # when it is also incalculable, and is never silently dropped.
            low_sample_ids.append(sid)
        try:
            value = float(comparison.difference)
        except (TypeError, ValueError, OverflowError):
            value = math.nan
        if comparison.status != "ok" or not math.isfinite(value):
            invalid.append(sid)
            continue
        differences[sid] = value
        directions[sid] = direction_from_difference(value, tolerance_value)

    a_higher_ids = [sid for sid in differences if directions[sid] == "a_higher"]
    b_higher_ids = [sid for sid in differences if directions[sid] == "b_higher"]
    direction_reversed = bool(a_higher_ids and b_higher_ids)

    reversed_ids: list[ScenarioId] = []
    baseline_direction = directions.get("S0")
    if baseline_direction == "a_higher":
        reversed_ids = list(b_higher_ids)
    elif baseline_direction == "b_higher":
        reversed_ids = list(a_higher_ids)

    total = len(results)
    calculable_count = len(differences)
    if total == 0:
        message = "没有运行任何方案，无法判断方向变化。该提示仅覆盖已运行方案。"
    elif calculable_count == 0:
        message = (
            f"{total} 个方案中，0 个可计算；无法判断方向反转。"
            f"低样本方案 {len(low_sample_ids)} 个，不可计算方案 {len(invalid)} 个。"
            "该提示仅覆盖已运行方案。"
        )
    else:
        counts = (
            f"低样本方案 {len(low_sample_ids)} 个，"
            f"不可计算方案 {len(invalid)} 个。"
        )
        if direction_reversed:
            detail = (
                "可计算方案的均值差同时出现严格正差和严格负差，"
                "结果对当前处理方案敏感。"
            )
            if reversed_ids:
                detail += (
                    "相对 S0 方向相反的方案："
                    + "、".join(reversed_ids)
                    + "。"
                )
        elif calculable_count == 1:
            detail = "仅有一个可计算方案，无法比较方案间的方向。"
        else:
            detail = "未观察到严格方向反转。"
        message = (
            f"{total} 个方案中，{calculable_count} 个可计算；{detail}"
            f"{counts}该提示仅覆盖已运行方案。"
        )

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
