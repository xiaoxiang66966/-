"""Summarize how group differences change across scenarios."""
from __future__ import annotations
import math
from .models import ScenarioResult, SensitivitySummary, ConfigurationError

def summarize_sensitivity(results: list[ScenarioResult], tolerance: float) -> SensitivitySummary:
    if not math.isfinite(float(tolerance)) or tolerance < 0:
        raise ConfigurationError("tolerance 必须是有限的非负数")
    ids=[r.scenario.id for r in results]
    if len(ids)!=len(set(ids)):
        raise ConfigurationError("方案 ID 不得重复")
    valid=[r for r in results if r.comparison.status=="ok" and r.comparison.difference is not None and math.isfinite(float(r.comparison.difference))]
    invalid=[r for r in results if r not in valid]
    vals=[float(r.comparison.difference) for r in valid]
    positive=any(x>tolerance for x in vals); negative=any(x < -tolerance for x in vals)
    baseline=next((r for r in valid if r.scenario.id=="S0"),None)
    reversed_ids=[]
    if baseline and abs(float(baseline.comparison.difference))>tolerance:
        b=float(baseline.comparison.difference)
        reversed_ids=[r.scenario.id for r in valid if r.scenario.id!="S0" and ((b>tolerance and float(r.comparison.difference)<-tolerance) or (b < -tolerance and float(r.comparison.difference)>tolerance))]
    low=[r.scenario.id for r in valid if r.comparison.low_sample]
    return SensitivitySummary([r.scenario.id for r in valid],[r.scenario.id for r in invalid],low,positive and negative,reversed_ids,min(vals) if vals else None,max(vals) if vals else None,"可计算方案的组间差异同时出现严格正负方向" if positive and negative else "未观察到严格方向反转")
