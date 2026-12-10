"""Execute the preset data-cleaning scenarios with a complete audit trail."""
from __future__ import annotations

import math
import pandas as pd
from .models import (AnalysisConfig, AuditStep, CellChange, ConfigurationError,
                     PRESET_SCENARIOS, ScenarioResult, ScenarioSpec)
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


def run_scenario(raw_df: pd.DataFrame, typed_df: pd.DataFrame, config: AnalysisConfig, scenario: ScenarioSpec) -> ScenarioResult:
    if scenario.id not in {s.id for s in PRESET_SCENARIOS}:
        raise ConfigurationError(f"未知方案 ID: {scenario.id}")
    if not raw_df.index.equals(typed_df.index) or not raw_df.columns.equals(typed_df.columns):
        raise ConfigurationError("raw_df 与 typed_df 的索引和列必须一致")
    if config.group_col not in typed_df or config.value_col not in typed_df:
        raise ConfigurationError("分组列或目标列不存在")
    df = typed_df.copy(deep=True)
    raw = raw_df.copy(deep=True)
    audit = []
    mask = df[config.group_col].isin([config.group_a, config.group_b])
    excluded = df.index[~mask].tolist()
    before = len(df); df = df.loc[mask].copy(); raw = raw.loc[mask].copy()
    audit.append(AuditStep("retain_groups", "applied", before, len(df), excluded, [], "仅保留 A/B 两组记录", {"group_a": config.group_a, "group_b": config.group_b}))
    sid = scenario.id
    if sid in ("S2", "S3"):
        before = len(df); dup = raw.duplicated(keep="first"); removed = df.index[dup].tolist()
        df = df.loc[~dup].copy(); raw = raw.loc[~dup].copy()
        audit.append(AuditStep("drop_duplicate_rows", "applied", before, len(df), removed, [], "按完整原始字段去重，保留首条", {"count": len(removed)}))
    if sid in ("S1", "S2"):
        before = len(df); valid = pd.to_numeric(df[config.value_col], errors="coerce").map(lambda x: pd.notna(x) and math.isfinite(float(x)))
        removed = df.index[~valid].tolist(); df = df.loc[valid].copy()
        audit.append(AuditStep("drop_invalid_target", "applied", before, len(df), removed, [], "删除目标列缺失、转换失败或非有限值", {"count": len(removed)}))
    if sid == "S2":
        vals = pd.to_numeric(df[config.value_col], errors="coerce"); q1, q3 = vals.quantile([.25,.75], interpolation="linear"); iqr=q3-q1
        if len(vals)<4 or iqr==0 or not math.isfinite(float(iqr)):
            audit.append(AuditStep("filter_iqr", "skipped", len(df), len(df), [], [], "有效样本少于 4 或 IQR 为零，跳过过滤", {"n":len(vals),"q1":_json_value(q1),"q3":_json_value(q3),"iqr":_json_value(iqr)}))
        else:
            lo=q1-config.iqr_multiplier*iqr; hi=q3+config.iqr_multiplier*iqr; keep=vals.between(lo,hi,inclusive="both"); removed=df.index[~keep].tolist(); before=len(df); df=df.loc[keep].copy()
            audit.append(AuditStep("filter_iqr", "applied", before, len(df), removed, [], "过滤合并 A/B 目标列的 IQR 候选异常", {"q1":float(q1),"q3":float(q3),"lower":float(lo),"upper":float(hi),"multiplier":config.iqr_multiplier}))
    elif sid == "S3":
        vals=pd.to_numeric(df[config.value_col],errors="coerce"); vals=vals.where(vals.map(lambda x: pd.notna(x) and math.isfinite(float(x))))
        if vals.notna().any():
            fill=float(vals.median()); bad=vals.isna(); changes=[CellChange(int(i),config.value_col,_json_value(df.at[i,config.value_col]),fill,"以去重后 A/B 合并中位数填补无效目标") for i in df.index[bad]]; before=len(df); df.loc[bad,config.value_col]=fill
            audit.append(AuditStep("impute_median","applied",before,len(df),[],changes,"使用去重后 A/B 合并目标中位数填补",{"value":fill,"count":len(changes)}))
        else:
            audit.append(AuditStep("impute_median","skipped",len(df),len(df),[],[],"目标列无有效数值，无法计算中位数",{"count":0}))
    return ScenarioResult(scenario, df, audit, compare_groups(df, config))
