"""Tests for DataPrism strict JSON and statistics CSV export (member E)."""
from __future__ import annotations

import codecs
import csv
import dataclasses
import io
import json
from datetime import date, datetime, timedelta
from decimal import Decimal
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from dataprism.models import (
    AnalysisBundle,
    AnalysisConfig,
    AuditStep,
    CellChange,
    ColumnSpec,
    CsvOptions,
    GroupComparison,
    GroupSummary,
    QualityIssue,
    ScenarioResult,
    ScenarioSpec,
    SensitivitySummary,
    StratifiedResult,
    StratumResult,
)
from dataprism.serialization import (
    STATISTICS_CSV_COLUMNS,
    export_json,
    export_statistics_csv,
    to_jsonable,
)

RAW_TABLE_SENTINEL = "RAW_TABLE_SENTINEL_DO_NOT_EXPORT_7f3a"
EXPECTED_CSV_COLUMNS = [
    "scenario_id",
    "scenario_name",
    "status",
    "reason",
    "n_a",
    "n_b",
    "mean_a",
    "mean_b",
    "difference",
    "direction",
    "low_sample",
]


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def _summary(
    label: str,
    valid_n: Any,
    mean: Any,
    median: Any,
    std: Any,
    total_rows: Any | None = None,
) -> GroupSummary:
    return GroupSummary(
        label=label,
        total_rows=valid_n if total_rows is None else total_rows,
        valid_n=valid_n,
        mean=mean,
        median=median,
        std=std,
    )


def _comparison(
    *,
    a: GroupSummary | None = None,
    b: GroupSummary | None = None,
    difference: Any = -5.0,
    direction: Any = "b_higher",
    low_sample: Any = False,
    status: str = "ok",
    reason: str | None = None,
) -> GroupComparison:
    if a is None:
        a = _summary("甲组", 6, 70.0, 70.5, 2.0)
    if b is None:
        b = _summary("乙组", 4, 75.0, 75.5, 1.5)
    return GroupComparison(
        status=status,  # type: ignore[arg-type]
        reason=reason,
        a=a,
        b=b,
        difference=difference,
        direction=direction,
        low_sample=low_sample,
    )


def _processed_df() -> pd.DataFrame:
    """A fake processed table containing a sentinel that must never be exported."""
    return pd.DataFrame(
        {
            "组别": ["甲组", "乙组"],
            "成绩": [70.0, 75.0],
            "备注": [RAW_TABLE_SENTINEL, RAW_TABLE_SENTINEL],
        },
        index=pd.Index([900101, 900102], name="row_id"),
    )


def _scenario(
    sid: str,
    name: str,
    comparison: GroupComparison,
    audit: list[AuditStep] | None = None,
) -> ScenarioResult:
    return ScenarioResult(
        scenario=ScenarioSpec(sid, name),  # type: ignore[arg-type]
        processed_df=_processed_df(),
        audit=list(audit or []),
        comparison=comparison,
    )


def make_bundle() -> AnalysisBundle:
    """A rich bundle with all audit layers and unique sentinel row ids."""
    s0_cmp = _comparison()
    s0_audit = [
        AuditStep(
            operation="retain_groups",
            status="applied",
            rows_before=12,
            rows_after=10,
            removed_row_ids=[920001, 920002],
            changes=[],
            message="仅保留 A/B 两组记录",
            parameters={"group_a": "甲组", "group_b": "乙组"},
        )
    ]

    s1_cmp = _comparison(
        a=_summary("甲组", 6, 70.0, 70.5, 2.0),
        b=_summary("乙组", 3, 76.0, 76.0, 1.0),
        difference=-6.0,
        direction="b_higher",
        low_sample=True,
    )
    s1_audit = [
        AuditStep(
            "retain_groups",
            "applied",
            12,
            10,
            [920001, 920002],
            [],
            "仅保留 A/B 两组记录",
            {"group_a": "甲组", "group_b": "乙组"},
        ),
        AuditStep(
            "drop_invalid_target",
            "applied",
            10,
            9,
            [930001],
            [],
            "删除目标列缺失、转换失败或非有限值的记录",
            {"count": 1},
        ),
    ]

    s2_cmp = _comparison(
        a=_summary("甲组", 5, 72.0, 72.0, 2.5),
        b=_summary("乙组", 3, 71.0, 71.0, 0.5),
        difference=1.0,
        direction="a_higher",
        low_sample=True,
    )
    s2_audit = [
        AuditStep(
            "drop_duplicate_rows",
            "applied",
            10,
            9,
            [940001],
            [],
            "按原始全部输入字段判完全重复，保留首次出现的记录",
            {"count": 1},
        ),
        AuditStep(
            "drop_invalid_target",
            "applied",
            9,
            8,
            [940002],
            [],
            "删除目标列缺失、转换失败或非有限值的记录",
            {"count": 1},
        ),
        AuditStep(
            "filter_iqr",
            "skipped",
            8,
            8,
            [],
            [],
            "IQR 为零，跳过过滤",
            {"n": 8, "q1": None, "q3": None, "iqr": None, "reason": "zero_iqr"},
        ),
    ]

    s3_cmp = _comparison(
        a=_summary("甲组", 0, None, None, None),
        b=_summary("乙组", 0, None, None, None),
        difference=None,
        direction=None,
        low_sample=False,
        status="insufficient_data",
        reason="任一组没有有效目标值",
    )
    s3_changes = [
        CellChange(950001, "成绩", None, 72.5, "以去重后 A/B 合并目标中位数填补无效目标"),
        CellChange(950002, "成绩", pd.NA, 72.5, "以去重后 A/B 合并目标中位数填补无效目标"),
        CellChange(
            950003,
            "日期",
            pd.Timestamp("2024-03-04T05:06:07"),
            pd.NaT,
            "示例：时间戳转为 ISO / 缺失转为 null",
        ),
    ]
    s3_audit = [
        AuditStep(
            "drop_duplicate_rows",
            "applied",
            10,
            9,
            [945001],
            [],
            "按原始全部输入字段判完全重复，保留首次出现的记录",
            {"count": 1},
        ),
        AuditStep(
            "impute_median",
            "applied",
            9,
            9,
            [],
            s3_changes,
            "使用去重后 A/B 合并目标中位数填补无效目标值",
            {"value": 72.5, "count": 3},
        ),
    ]

    issues = [
        QualityIssue(
            rule_id="missing",
            column="成绩",
            severity="warning",
            count=2,
            denominator=12,
            row_ids=[910001, 910002],
            message="成绩存在 2 条原始缺失",
            parameters={"tokens": ["NA"], "count": 2},
        ),
        QualityIssue(
            rule_id="iqr_candidate",
            column="成绩",
            severity="info",
            count=0,
            denominator=0,
            row_ids=[],
            message="有效样本少于 4，跳过 IQR",
            parameters={"skipped": True, "reason": "insufficient_n"},
        ),
        QualityIssue(
            rule_id="range_violation",
            column="成绩",
            severity="error",
            count=1,
            denominator=10,
            row_ids=[910003],
            message="1 个值超出闭区间 [0, 100]",
            parameters={"minimum": 0, "maximum": 100},
        ),
    ]

    sensitivity = SensitivitySummary(
        calculable_ids=["S0", "S1", "S2"],  # type: ignore[list-item]
        incalculable_ids=["S3"],  # type: ignore[list-item]
        low_sample_ids=["S1", "S2"],  # type: ignore[list-item]
        direction_reversed=True,
        reversed_vs_baseline_ids=["S2"],  # type: ignore[list-item]
        difference_min=-6.0,
        difference_max=1.0,
        message="4 个方案中，3 个可计算；可计算方案的均值差同时出现严格正差和严格负差。",
    )

    stratified = StratifiedResult(
        scenario_id="S0",  # type: ignore[arg-type]
        stratum_col="地区",
        overall=_comparison(difference=-5.0, direction="b_higher"),
        matched_overall=_comparison(difference=-4.0, direction="b_higher"),
        excluded_missing_row_ids=[960001, 960002],
        strata=[
            StratumResult(
                label="东区",
                comparison=_comparison(
                    a=_summary("甲组", 5, 74.0, 74.0, 2.0),
                    b=_summary("乙组", 2, 77.0, 77.0, 1.0),
                    difference=-3.0,
                    direction="b_higher",
                    low_sample=True,
                ),
                a_share=0.6,
                b_share=0.4,
            ),
            StratumResult(
                label="西区",
                comparison=_comparison(
                    a=_summary("甲组", 4, 68.0, 68.0, 1.0),
                    b=_summary("乙组", 2, 67.0, 67.0, 1.0),
                    difference=1.0,
                    direction="a_higher",
                ),
                a_share=0.4,
                b_share=0.6,
            ),
        ],
        complete_reversal=False,
        message="未满足完整方向反转条件。",
    )

    return AnalysisBundle(
        project_version="0.1.0",
        generated_at="2026-12-26T15:30:00+00:00",
        filename="监测数据.csv",
        file_sha256="0123456789abcdef" * 4,
        raw_row_count=12,
        raw_column_count=5,
        csv_options=CsvOptions(
            encoding="utf-8",
            missing_tokens=("NA", "N/A"),
            max_bytes=20 * 1024 * 1024,
            max_rows=100_000,
            max_columns=100,
        ),
        schema=[
            ColumnSpec("学号", "id"),
            ColumnSpec("组别", "categorical"),
            ColumnSpec("成绩", "numeric", 0.0, 100.0),
            ColumnSpec("地区", "categorical"),
            ColumnSpec("日期", "datetime"),
        ],
        config=AnalysisConfig(
            group_col="组别",
            value_col="成绩",
            group_a="甲组",
            group_b="乙组",
            stratum_col="地区",
            iqr_multiplier=1.5,
            min_group_n=5,
            zero_tolerance=1e-9,
        ),
        issues=issues,
        scenarios=[
            _scenario("S0", "基准方案", s0_cmp, s0_audit),
            _scenario("S1", "缺失处理", s1_cmp, s1_audit),
            _scenario("S2", "去重与过滤", s2_cmp, s2_audit),
            _scenario("S3", "中位数填补", s3_cmp, s3_audit),
        ],
        sensitivity=sensitivity,
        stratified=stratified,
    )


def _reject_constant(token: str) -> Any:
    raise AssertionError(f"non-strict JSON constant emitted: {token!r}")


def strict_loads(text: str) -> Any:
    """Parse JSON rejecting NaN / Infinity / -Infinity tokens."""
    return json.loads(text, parse_constant=_reject_constant)


def _walk_keys(node: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            keys.append(key)
            keys.extend(_walk_keys(value))
    elif isinstance(node, list):
        for item in node:
            keys.extend(_walk_keys(item))
    return keys


def _find_values(node: Any, key: str) -> list[Any]:
    found: list[Any] = []
    if isinstance(node, dict):
        for item_key, value in node.items():
            if item_key == key:
                found.append(value)
            found.extend(_find_values(value, key))
    elif isinstance(node, list):
        for item in node:
            found.extend(_find_values(item, key))
    return found


# --------------------------------------------------------------------------- #
# export_json -- default mode
# --------------------------------------------------------------------------- #
def test_default_json_is_strict_and_has_required_fields() -> None:
    bundle = make_bundle()
    text = export_json(bundle)
    payload = strict_loads(text)

    assert isinstance(text, str)
    assert text.endswith("\n")
    assert "NaN" not in text
    assert "Infinity" not in text
    assert "NaN" not in text.replace("nonfinite", "")

    required = {
        "project_version",
        "generated_at",
        "filename",
        "file_sha256",
        "raw_row_count",
        "raw_column_count",
        "csv_options",
        "schema",
        "config",
        "issues",
        "scenarios",
        "sensitivity",
        "stratified",
        "methods",
        "limitations",
    }
    assert required <= set(payload)

    assert payload["project_version"] == "0.1.0"
    assert payload["generated_at"] == "2026-12-26T15:30:00+00:00"
    assert payload["filename"] == "监测数据.csv"
    assert payload["file_sha256"] == "0123456789abcdef" * 4
    assert payload["raw_row_count"] == 12
    assert payload["raw_column_count"] == 5
    assert payload["row_audit_included"] is False

    assert payload["csv_options"] == {
        "encoding": "utf-8",
        "missing_tokens": ["NA", "N/A"],
        "max_bytes": 20 * 1024 * 1024,
        "max_rows": 100_000,
        "max_columns": 100,
    }
    assert [item["name"] for item in payload["schema"]] == [
        "学号",
        "组别",
        "成绩",
        "地区",
        "日期",
    ]
    assert payload["schema"][2] == {
        "name": "成绩",
        "kind": "numeric",
        "minimum": 0.0,
        "maximum": 100.0,
    }
    assert payload["schema"][0]["minimum"] is None
    assert payload["config"] == {
        "group_col": "组别",
        "value_col": "成绩",
        "group_a": "甲组",
        "group_b": "乙组",
        "stratum_col": "地区",
        "iqr_multiplier": 1.5,
        "min_group_n": 5,
        "zero_tolerance": 1e-9,
    }

    source = payload["source"]
    assert source["filename"] == "监测数据.csv"
    assert "来源标签" in source["note"]
    # The bundle has no source kind: the exporter must not invent one from the name.
    assert "kind" not in source
    assert "label" not in source
    assert not {"real", "synthetic", "injected", "upload"} & set(source)

    assert isinstance(payload["methods"], list) and payload["methods"]
    assert isinstance(payload["limitations"], list) and payload["limitations"]
    assert all(isinstance(item, str) and item for item in payload["methods"])
    assert all(isinstance(item, str) and item for item in payload["limitations"])
    assert any("描述性统计" in item for item in payload["methods"])
    assert any("因果" in item for item in payload["limitations"])

    assert payload["serialization"] == {
        "nonfinite_values_to_null": 0,
        "row_audit_included": False,
    }


def test_default_json_keeps_aggregates_but_no_row_level_or_raw_table() -> None:
    bundle = make_bundle()
    text = export_json(bundle)
    payload = strict_loads(text)

    # ---- issues: aggregate info + ratio; no row_ids list -------------------
    assert len(payload["issues"]) == 3
    missing = payload["issues"][0]
    assert missing["rule_id"] == "missing"
    assert missing["column"] == "成绩"
    assert missing["count"] == 2
    assert missing["denominator"] == 12
    assert missing["ratio"] == 2 / 12
    assert missing["row_id_count"] == 2
    assert missing["message"] == "成绩存在 2 条原始缺失"
    assert missing["parameters"] == {"tokens": ["NA"], "count": 2}
    assert "row_ids" not in missing

    skipped = payload["issues"][1]
    assert skipped["denominator"] == 0
    assert skipped["ratio"] is None  # not 0% / 100%
    assert skipped["parameters"] == {"skipped": True, "reason": "insufficient_n"}
    assert skipped["row_id_count"] == 0
    assert "row_ids" not in skipped

    assert payload["issues"][2]["ratio"] == 1 / 10
    assert payload["issues"][2]["row_id_count"] == 1

    # ---- scenarios: metadata + comparison + audit counts only --------------
    assert [item["id"] for item in payload["scenarios"]] == ["S0", "S1", "S2", "S3"]
    s0 = payload["scenarios"][0]
    assert s0["scenario"] == {"id": "S0", "name": "基准方案"}
    assert s0["name"] == "基准方案"
    comparison = s0["comparison"]
    assert comparison["status"] == "ok"
    assert comparison["reason"] is None
    assert comparison["a"] == {
        "label": "甲组",
        "total_rows": 6,
        "valid_n": 6,
        "mean": 70.0,
        "median": 70.5,
        "std": 2.0,
    }
    assert comparison["b"]["label"] == "乙组"
    assert comparison["difference"] == -5.0
    assert comparison["direction"] == "b_higher"
    assert comparison["low_sample"] is False

    audit0 = s0["audit"][0]
    assert audit0["operation"] == "retain_groups"
    assert audit0["status"] == "applied"
    assert audit0["rows_before"] == 12
    assert audit0["rows_after"] == 10
    assert audit0["removed_count"] == 2
    assert audit0["change_count"] == 0
    assert audit0["message"] == "仅保留 A/B 两组记录"
    assert audit0["parameters"] == {"group_a": "甲组", "group_b": "乙组"}

    s1 = payload["scenarios"][1]
    assert s1["comparison"]["low_sample"] is True
    assert s1["comparison"]["b"]["valid_n"] == 3
    assert [step["operation"] for step in s1["audit"]] == [
        "retain_groups",
        "drop_invalid_target",
    ]
    assert s1["audit"][1]["removed_count"] == 1

    s2 = payload["scenarios"][2]
    assert s2["audit"][2]["status"] == "skipped"
    assert s2["audit"][2]["parameters"]["reason"] == "zero_iqr"
    assert s2["audit"][2]["removed_count"] == 0

    s3 = payload["scenarios"][3]
    assert s3["comparison"]["status"] == "insufficient_data"
    assert s3["comparison"]["difference"] is None
    assert s3["comparison"]["direction"] is None
    assert s3["comparison"]["reason"] == "任一组没有有效目标值"
    assert s3["comparison"]["a"]["mean"] is None
    assert s3["comparison"]["a"]["std"] is None
    s3_impute = next(step for step in s3["audit"] if step["operation"] == "impute_median")
    assert s3_impute["change_count"] == 3
    assert s3_impute["removed_count"] == 0
    assert "changes" not in s3_impute
    assert s3_impute["parameters"] == {"value": 72.5, "count": 3}

    # ---- sensitivity -------------------------------------------------------
    assert payload["sensitivity"] == {
        "calculable_ids": ["S0", "S1", "S2"],
        "incalculable_ids": ["S3"],
        "low_sample_ids": ["S1", "S2"],
        "direction_reversed": True,
        "reversed_vs_baseline_ids": ["S2"],
        "difference_min": -6.0,
        "difference_max": 1.0,
        "message": "4 个方案中，3 个可计算；可计算方案的均值差同时出现严格正差和严格负差。",
    }

    # ---- stratified: counts only, no excluded row id list ------------------
    stratified = payload["stratified"]
    assert stratified["scenario_id"] == "S0"
    assert stratified["stratum_col"] == "地区"
    assert stratified["excluded_missing_count"] == 2
    assert stratified["complete_reversal"] is False
    assert stratified["message"] == "未满足完整方向反转条件。"
    assert stratified["incomparable_strata"] == []
    assert stratified["low_sample_strata"] == ["东区"]
    assert [item["label"] for item in stratified["strata"]] == ["东区", "西区"]
    assert stratified["strata"][0]["a_share"] == 0.6
    assert stratified["strata"][0]["comparison"]["difference"] == -3.0
    assert stratified["strata"][0]["comparison"]["low_sample"] is True
    assert stratified["strata"][1]["comparison"]["direction"] == "a_higher"
    assert stratified["overall"]["difference"] == -5.0
    assert stratified["matched_overall"]["difference"] == -4.0

    # ---- forbidden keys / row-level values / full table --------------------
    forbidden_keys = {
        "processed_df",
        "raw_df",
        "typed_df",
        "row_ids",
        "removed_row_ids",
        "changes",
        "excluded_missing_row_ids",
    }
    all_keys = set(_walk_keys(payload))
    assert forbidden_keys.isdisjoint(all_keys)
    assert "processed_df" not in text
    assert "raw_df" not in text
    assert RAW_TABLE_SENTINEL not in text

    sentinel_row_ids = [
        910001,
        910002,
        910003,
        920001,
        920002,
        930001,
        940001,
        940002,
        945001,
        950001,
        950002,
        950003,
        960001,
        960002,
        900101,
        900102,
    ]
    for row_id in sentinel_row_ids:
        assert str(row_id) not in text, f"row id {row_id} leaked into default JSON"


def test_audit_json_includes_row_level_details_only_in_audit_mode() -> None:
    bundle = make_bundle()
    default_text = export_json(bundle)
    audit_text = export_json(bundle, include_row_audit=True)
    default_payload = strict_loads(default_text)
    audit_payload = strict_loads(audit_text)

    # Counts and aggregate structure are identical between the two modes.
    assert default_payload["issues"][0]["row_id_count"] == audit_payload["issues"][0]["row_id_count"]
    assert default_payload["scenarios"][0]["audit"][0]["removed_count"] == 2
    assert audit_payload["scenarios"][0]["audit"][0]["removed_count"] == 2
    assert default_payload["stratified"]["excluded_missing_count"] == 2
    assert audit_payload["stratified"]["excluded_missing_count"] == 2

    assert audit_payload["row_audit_included"] is True
    assert audit_payload["serialization"]["row_audit_included"] is True

    # Quality row ids appear only in audit mode.
    assert audit_payload["issues"][0]["row_ids"] == [910001, 910002]
    assert audit_payload["issues"][1]["row_ids"] == []
    assert audit_payload["issues"][2]["row_ids"] == [910003]
    assert "row_ids" not in default_payload["issues"][0]

    # Audit removed row ids appear only in audit mode.
    audit0 = audit_payload["scenarios"][0]["audit"][0]
    assert audit0["removed_row_ids"] == [920001, 920002]
    assert audit0["changes"] == []
    audit1 = audit_payload["scenarios"][1]["audit"][1]
    assert audit1["removed_row_ids"] == [930001]
    assert "removed_row_ids" not in default_payload["scenarios"][0]["audit"][0]

    # Cell changes: missing values are explicit JSON null.
    s3_audit = audit_payload["scenarios"][3]["audit"]
    impute = next(step for step in s3_audit if step["operation"] == "impute_median")
    assert "removed_row_ids" in impute and impute["removed_row_ids"] == []
    changes = impute["changes"]
    assert [change["row_id"] for change in changes] == [950001, 950002, 950003]
    assert [change["column"] for change in changes] == ["成绩", "成绩", "日期"]
    assert all("reason" in change for change in changes)
    assert changes[0]["before"] is None
    assert changes[0]["after"] == 72.5
    assert changes[1]["before"] is None
    assert changes[1]["after"] == 72.5
    assert changes[2]["before"] == "2024-03-04T05:06:07"
    assert changes[2]["after"] is None
    assert "changes" not in default_payload["scenarios"][3]["audit"][1]

    # Stratified excluded row ids appear only in audit mode.
    assert audit_payload["stratified"]["excluded_missing_row_ids"] == [960001, 960002]
    assert "excluded_missing_row_ids" not in default_payload["stratified"]

    # Audit mode still never exports the processed table.
    for text in (default_text, audit_text):
        assert "processed_df" not in text
        assert "raw_df" not in text
        assert RAW_TABLE_SENTINEL not in text
        assert "900101" not in text
        assert "900102" not in text
    # ... while the explicitly requested row-level ids are present in audit mode.
    for row_id in (910001, 920001, 930001, 950001, 960001):
        assert str(row_id) in audit_text
        assert str(row_id) not in default_text


def test_numpy_pandas_nan_inf_and_timestamps_are_converted_explicitly() -> None:
    comparison = GroupComparison(
        status="ok",
        reason=None,
        a=GroupSummary(
            label="A",
            total_rows=np.int64(7),
            valid_n=np.int64(7),
            mean=np.float64(1.5),
            median=float("nan"),
            std=np.float64("-inf"),
        ),
        b=GroupSummary(
            label="B",
            total_rows=7,
            valid_n=np.int64(7),
            mean=np.float64(2.5),
            median=float("inf"),
            std=None,
        ),
        difference=np.float64("nan"),
        direction=None,
        low_sample=np.bool_(True),
    )
    changes = [
        CellChange(np.int64(111), "成绩", np.float64("nan"), 3.5, "nan -> 3.5"),
        CellChange(112, "成绩", float("inf"), float("-inf"), "inf -> -inf"),
        CellChange(113, "日期", pd.NA, pd.NaT, "missing"),
        CellChange(
            114,
            "日期",
            pd.Timestamp("2024-03-04T05:06:07"),
            pd.Timestamp("2024-03-05T06:07:08+00:00"),
            "timestamp",
        ),
    ]
    parameters = {
        "np_int": np.int64(3),
        "np_float": np.float64(1.25),
        "nan": float("nan"),
        "inf": float("inf"),
        "neg_inf": float("-inf"),
        "np_nan": np.float64("nan"),
        "np_inf": np.float64("inf"),
        "timestamp": pd.Timestamp("2024-03-04T05:06:07"),
        "nat": pd.NaT,
        "na": pd.NA,
        "array": np.array([1, 2, 3]),
        "date": pd.Timestamp("2024-03-04").date(),
        "nested": {"values": [np.float64(2.0), float("nan")]},
    }
    audit = [
        AuditStep(
            "impute_median",
            "applied",
            10,
            10,
            [np.int64(121), 122],
            changes,
            "转换测试",
            parameters,
        )
    ]
    issue = QualityIssue(
        "missing",
        "成绩",
        "warning",
        np.int64(2),
        np.int64(10),
        [np.int64(131)],
        "缺失",
        {"p": float("nan"), "ok": np.float64(1.5)},
    )
    scenario = ScenarioResult(
        ScenarioSpec("S0", "基准方案"),  # type: ignore[arg-type]
        pd.DataFrame({"a": [1]}),
        audit,
        comparison,
    )
    sensitivity = SensitivitySummary(
        calculable_ids=[],
        incalculable_ids=[],
        low_sample_ids=[],
        direction_reversed=False,
        reversed_vs_baseline_ids=[],
        difference_min=np.float64("nan"),
        difference_max=np.float64("inf"),
        message="无",
    )
    bundle = AnalysisBundle(
        project_version="0.1.0",
        generated_at="2026-12-26T15:30:00+00:00",
        filename="conversion.csv",
        file_sha256="b" * 64,
        raw_row_count=10,
        raw_column_count=2,
        csv_options=CsvOptions(),
        schema=[ColumnSpec("成绩", "numeric")],
        config=AnalysisConfig("g", "v", "A", "B"),
        issues=[issue],
        scenarios=[scenario],
        sensitivity=sensitivity,
        stratified=None,
    )

    default_text = export_json(bundle)
    default_payload = strict_loads(default_text)
    assert "NaN" not in default_text
    assert "Infinity" not in default_text

    # numpy scalars / non-finite values become plain Python JSON values.
    comp = default_payload["scenarios"][0]["comparison"]
    assert comp["a"]["total_rows"] == 7 and type(comp["a"]["total_rows"]) is int
    assert comp["a"]["valid_n"] == 7 and type(comp["a"]["valid_n"]) is int
    assert comp["a"]["mean"] == 1.5 and type(comp["a"]["mean"]) is float
    assert comp["a"]["median"] is None
    assert comp["a"]["std"] is None
    assert comp["b"]["median"] is None
    assert comp["a"]["std"] is None
    assert comp["difference"] is None
    assert comp["low_sample"] is True

    issue_out = default_payload["issues"][0]
    assert issue_out["count"] == 2 and type(issue_out["count"]) is int
    assert issue_out["denominator"] == 10
    assert issue_out["ratio"] == 0.2
    assert issue_out["parameters"]["p"] is None
    assert issue_out["parameters"]["ok"] == 1.5

    params = default_payload["scenarios"][0]["audit"][0]["parameters"]
    assert params["np_int"] == 3 and type(params["np_int"]) is int
    assert params["np_float"] == 1.25 and type(params["np_float"]) is float
    for key in ("nan", "inf", "neg_inf", "np_nan", "np_inf"):
        assert params[key] is None
    assert params["timestamp"] == "2024-03-04T05:06:07"
    assert params["nat"] is None
    assert params["na"] is None
    assert params["array"] == [1, 2, 3]
    assert params["date"] == "2024-03-04"
    assert params["nested"] == {"values": [2.0, None]}
    assert default_payload["sensitivity"]["difference_min"] is None
    assert default_payload["sensitivity"]["difference_max"] is None

    # Explicit count makes the non-finite -> null conversion auditable.
    default_count = default_payload["serialization"]["nonfinite_values_to_null"]
    assert default_count > 0
    assert default_count == 13

    audit_text = export_json(bundle, include_row_audit=True)
    audit_payload = strict_loads(audit_text)
    assert "NaN" not in audit_text
    assert "Infinity" not in audit_text
    audit_step = audit_payload["scenarios"][0]["audit"][0]
    assert audit_step["removed_row_ids"] == [121, 122]
    assert audit_payload["issues"][0]["row_ids"] == [131]
    out_changes = audit_step["changes"]
    assert out_changes[0]["row_id"] == 111 and type(out_changes[0]["row_id"]) is int
    assert out_changes[0]["before"] is None
    assert out_changes[0]["after"] == 3.5
    assert out_changes[1]["before"] is None
    assert out_changes[1]["after"] is None
    assert out_changes[2]["before"] is None
    assert out_changes[2]["after"] is None
    assert out_changes[3]["before"] == "2024-03-04T05:06:07"
    assert out_changes[3]["after"] == "2024-03-05T06:07:08+00:00"
    # The three non-finite change cells are counted only in audit mode.
    assert (
        audit_payload["serialization"]["nonfinite_values_to_null"]
        == default_count + 3
    )


def test_exotic_numpy_pandas_and_time_values_are_json_safe() -> None:
    """The recursive converter handles array-like / temporal / odd scalar types."""

    class Color(Enum):
        RED = "red"

    values: dict[str, Any] = {
        "np_bool": np.bool_(False),
        "np_int": np.int64(5),
        "np_float": np.float32(1.5),
        "np_dt": np.datetime64("2024-05-06T07:08:09"),
        "np_dt_nat": np.datetime64("NaT"),
        "pd_dt": pd.Timestamp("2024-05-06T07:08:09+00:00"),
        "dt": datetime(2024, 5, 6, 7, 8, 9),
        "date": date(2024, 5, 6),
        "timedelta": timedelta(seconds=90),
        "np_timedelta": np.timedelta64(2, "D"),
        "np_td_nat": np.timedelta64("NaT"),
        "series": pd.Series([1, pd.NA, float("nan")]),
        "index": pd.Index([10, 20]),
        "array0": np.array(3),
        "array2": np.array([[1, 2], [3, 4]]),
        "tuple": (1, np.int64(2), None),
        "set": {2, 1},
        "bytes": b"abc",
        "decimal": Decimal("1.25"),
        "decimal_nan": Decimal("NaN"),
        "enum": Color.RED,
        "int_keyed": {1: "one"},
    }

    converted = to_jsonable(values)
    encoded = json.dumps(converted, ensure_ascii=False, allow_nan=False)
    decoded = strict_loads(encoded)

    assert decoded["np_bool"] is False
    assert decoded["np_int"] == 5 and type(decoded["np_int"]) is int
    assert decoded["np_float"] == 1.5 and type(decoded["np_float"]) is float
    assert decoded["np_dt"] == "2024-05-06T07:08:09"
    assert decoded["np_dt_nat"] is None
    assert decoded["pd_dt"] == "2024-05-06T07:08:09+00:00"
    assert decoded["dt"] == "2024-05-06T07:08:09"
    assert decoded["date"] == "2024-05-06"
    assert decoded["timedelta"] == "0:01:30"
    assert decoded["np_timedelta"].startswith("P2D")
    assert decoded["np_td_nat"] is None
    assert decoded["series"] == [1, None, None]
    assert decoded["index"] == [10, 20]
    assert decoded["array0"] == 3
    assert decoded["array2"] == [[1, 2], [3, 4]]
    assert decoded["tuple"] == [1, 2, None]
    assert decoded["set"] == [1, 2]
    assert decoded["bytes"] == "abc"
    assert decoded["decimal"] == 1.25
    assert decoded["decimal_nan"] is None
    assert decoded["enum"] == "red"
    assert decoded["int_keyed"] == {"1": "one"}

    # The same values also survive a full export through audit parameters.
    bundle = make_bundle()
    bundle.scenarios[0].audit[0].parameters = {"exotic": values, "plain": "x"}
    text = export_json(bundle)
    payload = strict_loads(text)
    assert "NaN" not in text and "Infinity" not in text
    assert payload["scenarios"][0]["audit"][0]["parameters"]["exotic"] == decoded
    # Only true non-finite floats (NaN in the Series and Decimal('NaN')) are counted.
    assert payload["serialization"]["nonfinite_values_to_null"] == 2


def test_empty_bundle_is_still_valid_json_and_csv() -> None:
    empty_sensitivity = SensitivitySummary(
        calculable_ids=[],
        incalculable_ids=[],
        low_sample_ids=[],
        direction_reversed=False,
        reversed_vs_baseline_ids=[],
        difference_min=None,
        difference_max=None,
        message="没有运行任何方案，无法判断方向变化。",
    )
    bundle = dataclasses.replace(
        make_bundle(),
        issues=[],
        scenarios=[],
        sensitivity=empty_sensitivity,
        stratified=None,
    )
    payload = strict_loads(export_json(bundle))
    assert payload["issues"] == []
    assert payload["scenarios"] == []
    assert payload["stratified"] is None
    assert payload["sensitivity"]["difference_min"] is None
    assert payload["sensitivity"]["calculable_ids"] == []

    raw = export_statistics_csv(bundle)
    assert raw.startswith(codecs.BOM_UTF8)
    text = raw.decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    assert rows == [EXPECTED_CSV_COLUMNS]
    assert text == ",".join(EXPECTED_CSV_COLUMNS) + "\r\n"


# --------------------------------------------------------------------------- #
# export_statistics_csv
# --------------------------------------------------------------------------- #
def test_statistics_csv_has_bom_fixed_columns_and_numeric_values() -> None:
    bundle = make_bundle()
    raw = export_statistics_csv(bundle)
    assert isinstance(raw, bytes)
    assert raw.startswith(codecs.BOM_UTF8)
    assert raw.count(codecs.BOM_UTF8) == 1
    assert raw.endswith(b"\r\n")

    text = raw.decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    assert rows[0] == EXPECTED_CSV_COLUMNS
    assert STATISTICS_CSV_COLUMNS == tuple(EXPECTED_CSV_COLUMNS)
    assert len(rows) == 5  # header + four scenarios
    assert all(len(row) == 11 for row in rows)

    by_id = {row[0]: row for row in rows[1:]}
    s0 = by_id["S0"]
    assert s0[1] == "基准方案"
    assert s0[2] == "ok"
    assert s0[3] == ""
    assert s0[4] == "6"
    assert s0[5] == "4"
    assert float(s0[6]) == 70.0
    assert float(s0[7]) == 75.0
    assert float(s0[8]) == -5.0
    assert s0[9] == "b_higher"
    assert s0[10] == "false"

    s1 = by_id["S1"]
    assert s1[2] == "ok"
    assert s1[10] == "true"

    s3 = by_id["S3"]
    assert s3[2] == "insufficient_data"
    assert s3[3] == "任一组没有有效目标值"
    assert s3[4:7] == ["0", "0", ""]
    assert s3[8] == ""
    assert s3[9] == ""
    assert s3[10] == "false"

    # Numeric columns stay parseable numbers (no apostrophe prefixes).
    for row in rows[1:]:
        for index in (4, 5, 6, 7, 8):
            cell = row[index]
            if cell != "":
                float(cell)
                assert not cell.startswith("'")


def _injection_bundle() -> AnalysisBundle:
    """Scenarios whose text fields try spreadsheet formula injection."""
    cases = [
        {
            "id": "S0",
            "name": '=HYPERLINK("https://evil.example","x")',
            "reason": "=1+1",
            "direction": "=evil",
            "status": "ok",
            "low_sample": False,
            "n_a": 10,
            "n_b": 10,
            "mean_a": 10.0,
            "mean_b": 20.0,
            "difference": -10.0,
        },
        {
            "id": "S1",
            "name": "-2+3",
            "reason": '@SUM(1,2), "quoted"\n第二行',
            "direction": "@evil",
            "status": "ok",
            "low_sample": True,
            "n_a": 10,
            "n_b": 10,
            "mean_a": 10.0,
            "mean_b": 6.5,
            "difference": 3.5,
        },
        {
            "id": "S2",
            "name": " =1+1",
            "reason": "\t=2+2",
            "direction": " =3",
            "status": "ok",
            "low_sample": False,
            "n_a": 2,
            "n_b": 2,
            "mean_a": 1.0,
            "mean_b": 2.0,
            "difference": -1.0,
        },
        {
            "id": "S3",
            "name": "正常方案",
            "reason": '正常，含逗号, 与"引号"\n第二行',
            "direction": "a_higher",
            "status": "ok",
            "low_sample": False,
            "n_a": 8,
            "n_b": 8,
            "mean_a": 50.0,
            "mean_b": 54.25,
            "difference": -4.25,
        },
        {
            "id": "S4",
            "name": "+cmd|' /C calc'!A0",
            "reason": '=DDE("cmd";"calc")',
            "direction": "b_higher",
            "status": "ok",
            "low_sample": False,
            "n_a": 0,
            "n_b": 0,
            "mean_a": None,
            "mean_b": None,
            "difference": None,
        },
        {
            "id": "S5",
            "name": "@SUM(1,2)",
            "reason": None,
            "direction": None,
            "status": "insufficient_data",
            "low_sample": False,
            "n_a": 0,
            "n_b": 0,
            "mean_a": None,
            "mean_b": None,
            "difference": None,
        },
        {
            # BOM, control chars and zero-width format chars before a formula
            # trigger are stripped by spreadsheet tools, so they must be guarded.
            "id": "S6",
            "name": "\ufeff=1+1",
            "reason": "\x01@cmd",
            "direction": "\u200b+evil",
            "status": "ok",
            "low_sample": False,
            "n_a": 1,
            "n_b": 1,
            "mean_a": 1.0,
            "mean_b": 2.0,
            "difference": -1.0,
        },
    ]
    scenarios: list[ScenarioResult] = []
    for case in cases:
        comparison = GroupComparison(
            status=case["status"],  # type: ignore[arg-type]
            reason=case["reason"],
            a=_summary("A", case["n_a"], case["mean_a"], case["mean_a"], None),
            b=_summary("B", case["n_b"], case["mean_b"], case["mean_b"], None),
            difference=case["difference"],
            direction=case["direction"],
            low_sample=case["low_sample"],
        )
        scenarios.append(
            ScenarioResult(
                ScenarioSpec(case["id"], case["name"]),  # type: ignore[arg-type]
                pd.DataFrame({"x": [1]}),
                [],
                comparison,
            )
        )
    bundle = make_bundle()
    return dataclasses.replace(bundle, scenarios=scenarios, stratified=None)


def test_statistics_csv_protects_text_formulas_and_keeps_numerics_numeric() -> None:
    bundle = _injection_bundle()
    raw = export_statistics_csv(bundle)
    text = raw.decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    assert rows[0] == EXPECTED_CSV_COLUMNS
    data = rows[1:]
    assert len(data) == 7

    # Columns: 0 id, 1 name, 2 status, 3 reason, 4-8 numeric, 9 direction,
    # 10 low_sample.  = + - @ prefixes (and leading whitespace before them)
    # get one apostrophe in text cells only.
    assert data[0][1] == '\'=HYPERLINK("https://evil.example","x")'
    assert data[0][2] == "ok"
    assert data[0][3] == "'=1+1"
    assert data[0][9] == "'=evil"
    assert data[0][8] == "-10.0"
    assert float(data[0][8]) == -10.0
    assert not data[0][8].startswith("'")
    assert data[0][10] == "false"

    assert data[1][1] == "'-2+3"
    assert data[1][3] == "'@SUM(1,2), \"quoted\"\n第二行"
    assert data[1][9] == "'@evil"
    assert data[1][8] == "3.5" and float(data[1][8]) == 3.5
    assert data[1][10] == "true"

    assert data[2][1] == "' =1+1"
    assert data[2][3] == "'\t=2+2"
    assert data[2][9] == "' =3"
    assert data[2][8] == "-1.0" and float(data[2][8]) == -1.0

    # Safe text, commas, quotes and embedded newlines survive unchanged.
    assert data[3][1] == "正常方案"
    assert data[3][3] == '正常，含逗号, 与"引号"\n第二行'
    assert data[3][9] == "a_higher"
    assert data[3][8] == "-4.25"

    assert data[4][1] == "'+cmd|' /C calc'!A0"
    assert data[4][3] == "'=DDE(\"cmd\";\"calc\")"
    assert data[4][4:9] == ["0", "0", "", "", ""]
    assert data[4][10] == "false"

    assert data[5][1] == "'@SUM(1,2)"
    assert data[5][3] == ""
    assert data[5][9] == ""
    assert data[5][10] == "false"

    # BOM / control / zero-width characters before a trigger are also covered.
    assert data[6][1] == "'\ufeff=1+1"
    assert data[6][3] == "'\x01@cmd"
    assert data[6][9] == "'\u200b+evil"
    assert data[6][8] == "-1.0" and float(data[6][8]) == -1.0

    # Sanity: every text cell that would be a formula is guarded, and numeric
    # cells are never quoted/apostrophe-prefixed.
    dangerous = ("=", "+", "-", "@")
    for row in data:
        for index in (0, 1, 2, 3, 9):
            cell = row[index]
            if cell.lstrip().startswith(dangerous):
                raise AssertionError(f"unguarded text cell: {cell!r}")
        for index in (4, 5, 6, 7, 8):
            assert not row[index].startswith("'")
            if row[index] != "":
                float(row[index])
