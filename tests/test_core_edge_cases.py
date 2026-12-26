from __future__ import annotations

import math

import icontract
import numpy as np
import pandas as pd
import pytest

from dataprism.charts import category_distribution_figure
from dataprism.models import (
    AnalysisConfig,
    ConfigurationError,
    GroupComparison,
    GroupSummary,
    PRESET_SCENARIOS,
    QualityIssue,
    ScenarioResult,
    ScenarioSpec,
)
from dataprism.scenarios import run_scenario
from dataprism.sensitivity import summarize_sensitivity
from dataprism.statistics import compare_groups, direction_from_difference
from dataprism.stratification import analyze_strata

FULL = PRESET_SCENARIOS


def _scenario(scenario_id: str) -> ScenarioSpec:
    return next(item for item in FULL if item.id == scenario_id)


def _tables(rows: list[dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.DataFrame(rows, index=pd.Index(range(1, len(rows) + 1), name="row_id"))
    typed = raw.copy(deep=True)
    typed["score"] = pd.to_numeric(typed["score"], errors="coerce")
    typed["score"] = typed["score"].where(np.isfinite(typed["score"]))
    return raw, typed


def _config(**overrides: object) -> AnalysisConfig:
    values: dict[str, object] = {
        "group_col": "group",
        "value_col": "score",
        "group_a": "A",
        "group_b": "B",
        "min_group_n": 1,
    }
    values.update(overrides)
    return AnalysisConfig(**values)  # type: ignore[arg-type]


def _outlier_tables(drop_record_id: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for index, value in enumerate([40, 40, 40, 40, 40, 40, 1000], start=1):
        row: dict[str, object] = {"group": "A", "score": str(value)}
        if not drop_record_id:
            row["record_id"] = f"a-{index}"
        rows.append(row)
    for index, value in enumerate([50] * 7, start=1):
        row = {"group": "B", "score": str(value)}
        if not drop_record_id:
            row["record_id"] = f"b-{index}"
        rows.append(row)
    return _tables(rows)


# --------------------------------------------------------------------------- #
# Scenarios
# --------------------------------------------------------------------------- #


def test_s2_dedup_ignores_row_id_and_keeps_first_full_row():
    raw, typed = _tables(
        [
            {"record_id": "1", "group": "A", "site": "N", "score": "10"},
            {"record_id": "1", "group": "A", "site": "N", "score": "10"},
            {"record_id": "2", "group": "B", "site": "N", "score": "20"},
            {"record_id": "3", "group": "B", "site": "S", "score": "30"},
        ]
    )
    result = run_scenario(raw, typed, _config(), _scenario("S2"))

    assert result.processed_df.index.tolist() == [1, 3, 4]
    dedup = next(step for step in result.audit if step.operation == "drop_duplicate_rows")
    assert dedup.removed_row_ids == [2]
    assert dedup.parameters["count"] == 1
    iqr = next(step for step in result.audit if step.operation == "filter_iqr")
    assert iqr.status == "skipped"
    assert iqr.parameters["reason"] == "insufficient_n"


def test_outlier_case_reverses_between_s0_and_s2():
    raw, typed = _outlier_tables()
    s0 = run_scenario(raw, typed, _config(min_group_n=5), _scenario("S0"))
    s2 = run_scenario(raw, typed, _config(min_group_n=5), _scenario("S2"))

    assert s0.comparison.status == "ok"
    assert s0.comparison.difference is not None and s0.comparison.difference > 0
    assert s0.comparison.direction == "a_higher"
    assert s2.comparison.difference == pytest.approx(-10.0)
    assert s2.comparison.direction == "b_higher"
    assert s2.comparison.a.valid_n == 6
    assert s2.comparison.b.valid_n == 7

    iqr = next(step for step in s2.audit if step.operation == "filter_iqr")
    assert iqr.status == "applied"
    assert iqr.removed_row_ids == [7]
    for key in ("q1", "q3", "iqr", "lower", "upper", "multiplier"):
        assert key in iqr.parameters
    assert math.isfinite(float(iqr.parameters["upper"]))
    assert math.isfinite(float(iqr.parameters["lower"]))
    assert len(s2.processed_df) == 13


def test_s2_iqr_is_computed_on_pooled_ab_not_within_groups():
    rows: list[dict[str, object]] = []
    for index in range(4):
        rows.append({"record_id": f"a-{index}", "group": "A", "score": "0"})
    for index in range(4):
        rows.append({"record_id": f"b-{index}", "group": "B", "score": "1"})
    rows.append({"record_id": "b-outlier", "group": "B", "score": "100"})
    raw, typed = _tables(rows)

    result = run_scenario(raw, typed, _config(), _scenario("S2"))
    iqr = next(step for step in result.audit if step.operation == "filter_iqr")

    # Pooled values: 0 x4, 1 x4, 100 x1; linear Q1=0, Q3=1 => [−1.5, 2.5].
    # Per-group IQR would be zero for both groups and would not remove 100.
    assert iqr.status == "applied"
    assert iqr.parameters["q1"] == pytest.approx(0.0)
    assert iqr.parameters["q3"] == pytest.approx(1.0)
    assert iqr.parameters["lower"] == pytest.approx(-1.5)
    assert iqr.parameters["upper"] == pytest.approx(2.5)
    assert iqr.removed_row_ids == [9]
    assert 9 not in result.processed_df.index


def test_s3_dedups_before_global_median_and_records_change():
    raw, typed = _tables(
        [
            {"record_id": "1", "group": "A", "score": "10"},
            {"record_id": "1", "group": "A", "score": "10"},
            {"record_id": "2", "group": "A", "score": ""},
            {"record_id": "3", "group": "B", "score": "20"},
            {"record_id": "4", "group": "B", "score": "30"},
            {"record_id": "5", "group": "B", "score": "40"},
        ]
    )
    result = run_scenario(raw, typed, _config(), _scenario("S3"))

    assert result.processed_df.index.tolist() == [1, 3, 4, 5, 6]
    impute = next(step for step in result.audit if step.operation == "impute_median")
    assert impute.status == "applied"
    assert impute.parameters["value"] == pytest.approx(25.0)
    assert impute.parameters["count"] == 1
    assert len(impute.changes) == 1
    change = impute.changes[0]
    assert (change.row_id, change.column) == (3, "score")
    assert change.before is None
    assert change.after == 25.0
    assert result.processed_df.at[3, "score"] == pytest.approx(25.0)
    assert result.comparison.a.mean == pytest.approx(17.5)
    assert result.comparison.b.mean == pytest.approx(30.0)
    assert result.comparison.difference == pytest.approx(-12.5)


def test_s3_all_invalid_skips_impute_and_marks_insufficient():
    raw, typed = _tables(
        [
            {"group": "A", "score": ""},
            {"group": "A", "score": "unknown"},
            {"group": "B", "score": "inf"},
            {"group": "B", "score": "-inf"},
        ]
    )
    result = run_scenario(raw, typed, _config(), _scenario("S3"))
    impute = next(step for step in result.audit if step.operation == "impute_median")

    assert impute.status == "skipped"
    assert impute.parameters["count"] == 0
    assert impute.changes == []
    assert result.comparison.status == "insufficient_data"
    assert result.comparison.difference is None
    assert result.comparison.direction is None
    assert len(result.processed_df) == 4


@pytest.mark.parametrize("scenario_id", ["S0", "S1", "S2", "S3"])
def test_all_scenarios_do_not_modify_either_input(scenario_id: str):
    raw, typed = _outlier_tables()
    raw_before = raw.copy(deep=True)
    typed_before = typed.copy(deep=True)
    run_scenario(raw, typed, _config(), _scenario(scenario_id))
    pd.testing.assert_frame_equal(raw, raw_before)
    pd.testing.assert_frame_equal(typed, typed_before)


def test_s0_and_s1_have_same_valid_means_but_different_row_counts():
    raw, typed = _tables(
        [
            {"group": "A", "score": "10"},
            {"group": "A", "score": "unknown"},
            {"group": "B", "score": "20"},
            {"group": "B", "score": "30"},
            {"group": "C", "score": "999"},
        ]
    )
    s0 = run_scenario(raw, typed, _config(min_group_n=1), _scenario("S0"))
    s1 = run_scenario(raw, typed, _config(min_group_n=1), _scenario("S1"))

    assert s0.comparison.a.valid_n == 1
    assert s1.comparison.a.valid_n == 1
    assert s0.comparison.difference == pytest.approx(s1.comparison.difference)
    assert len(s0.processed_df) == 4
    assert len(s1.processed_df) == 3
    assert s0.comparison.a.total_rows == 2
    assert s1.comparison.a.total_rows == 1
    assert s1.audit[1].removed_row_ids == [2]
    assert s0.audit[0].removed_row_ids == [5]


def test_scenario_rejects_unknown_id():
    raw, typed = _tables([{"group": "A", "score": "1"}, {"group": "B", "score": "2"}])
    with pytest.raises(ConfigurationError):
        run_scenario(
            raw,
            typed,
            _config(),
            ScenarioSpec("S9", "not a preset"),  # type: ignore[arg-type]
        )


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #


def test_direction_uses_strict_tolerance_boundaries():
    frame = pd.DataFrame(
        {"group": ["A", "A", "B", "B"], "score": [5.0, 5.0, 4.5, 4.5]},
        index=pd.Index([1, 2, 3, 4], name="row_id"),
    )
    result = compare_groups(frame, _config(zero_tolerance=0.5))
    assert result.difference == pytest.approx(0.5)
    assert result.direction == "approximately_equal"

    higher = frame.copy()
    higher["score"] = [5.1, 5.1, 4.5, 4.5]
    result = compare_groups(higher, _config(zero_tolerance=0.5))
    assert result.direction == "a_higher"

    lower = frame.copy()
    lower["score"] = [4.5, 4.5, 5.1, 5.1]
    result = compare_groups(lower, _config(zero_tolerance=0.5))
    assert result.direction == "b_higher"


def test_direction_from_difference_contracts_reject_non_finite_or_negative_tolerance():
    assert direction_from_difference(1.0, 0.5) == "a_higher"
    assert direction_from_difference(-1.0, 0.5) == "b_higher"
    assert direction_from_difference(0.5, 0.5) == "approximately_equal"
    with pytest.raises(icontract.ViolationError):
        direction_from_difference(float("nan"), 1e-9)
    with pytest.raises(icontract.ViolationError):
        direction_from_difference(1.0, -1e-9)
    with pytest.raises(icontract.ViolationError):
        direction_from_difference(1.0, float("inf"))


def test_statistics_exclude_other_groups_from_totals_and_handle_empty_group():
    frame = pd.DataFrame(
        {
            "group": ["A", "A", "B", "B", "C", "C"],
            "score": [None, float("inf"), 10.0, 20.0, 999.0, 1000.0],
        },
        index=pd.Index([1, 2, 3, 4, 5, 6], name="row_id"),
    )
    result = compare_groups(frame, _config(min_group_n=3))
    assert result.a.total_rows == 2
    assert result.a.valid_n == 0
    assert result.b.total_rows == 2
    assert result.b.valid_n == 2
    assert result.status == "insufficient_data"
    assert result.difference is None
    assert result.direction is None
    assert result.low_sample is True
    assert result.a.mean is None
    assert result.a.std is None
    assert result.b.std == pytest.approx(np.std([10.0, 20.0], ddof=1))


def test_statistics_accept_nullable_pandas_dtypes():
    frame = pd.DataFrame(
        {
            "group": pd.array(["A", "A", "B", "B"], dtype="string"),
            "score": pd.array([10.0, 20.0, 5.0, None], dtype="Float64"),
        },
        index=pd.Index([1, 2, 3, 4], name="row_id"),
    )
    result = compare_groups(frame, _config(min_group_n=2))
    assert result.status == "ok"
    assert result.a.mean == pytest.approx(15.0)
    assert result.b.valid_n == 1
    assert result.b.std is None
    assert result.difference == pytest.approx(10.0)
    assert result.low_sample is True


@pytest.mark.parametrize(
    "overrides",
    [
        {"min_group_n": 0},
        {"min_group_n": -1},
        {"min_group_n": True},
        {"min_group_n": 1.5},
        {"zero_tolerance": -1e-9},
        {"zero_tolerance": float("nan")},
        {"zero_tolerance": float("inf")},
        {"zero_tolerance": True},
        {"zero_tolerance": "bad"},
        {"iqr_multiplier": 0},
        {"iqr_multiplier": -1.0},
        {"iqr_multiplier": float("nan")},
        {"iqr_multiplier": True},
    ],
)
def test_statistics_rejects_invalid_config_values(overrides: dict[str, object]):
    frame = pd.DataFrame({"group": ["A", "B"], "score": [1.0, 2.0]})
    with pytest.raises(ConfigurationError):
        compare_groups(frame, _config(**overrides))


# --------------------------------------------------------------------------- #
# Sensitivity
# --------------------------------------------------------------------------- #


def _sensitivity_result(
    scenario_id: str,
    difference: float | None,
    low_sample: bool = False,
) -> ScenarioResult:
    comparison = GroupComparison(
        status="ok" if difference is not None else "insufficient_data",
        reason=None if difference is not None else "任一组没有有效目标值",
        a=GroupSummary(scenario_id + "-A", 5, 5 if difference is not None else 0, 10.0, 10.0, 1.0),
        b=GroupSummary(scenario_id + "-B", 5, 5 if difference is not None else 0, 10.0, 10.0, 1.0),
        difference=difference,
        direction=None
        if difference is None
        else direction_from_difference(difference, 1e-9),
        low_sample=low_sample,
    )
    return ScenarioResult(
        scenario=_scenario(scenario_id),
        processed_df=pd.DataFrame(),
        audit=[],
        comparison=comparison,
    )


def test_sensitivity_tolerance_is_used_for_reversal_and_baseline():
    results = [
        _sensitivity_result("S0", 0.5),
        _sensitivity_result("S1", 0.25),
        _sensitivity_result("S2", -0.5),
        _sensitivity_result("S3", -0.25),
    ]
    strict = summarize_sensitivity(results, 0.1)
    loose = summarize_sensitivity(results, 0.5)

    assert strict.direction_reversed is True
    assert strict.reversed_vs_baseline_ids == ["S2", "S3"]
    assert loose.direction_reversed is False
    assert loose.reversed_vs_baseline_ids == []
    assert loose.difference_min == pytest.approx(-0.5)
    assert loose.difference_max == pytest.approx(0.5)


def test_sensitivity_low_sample_is_independent_and_not_silently_dropped():
    summary = summarize_sensitivity(
        [
            _sensitivity_result("S0", 1.0),
            _sensitivity_result("S1", -2.0, low_sample=True),
            _sensitivity_result("S2", None, low_sample=True),
            _sensitivity_result("S3", 3.0),
        ],
        1e-9,
    )
    assert summary.calculable_ids == ["S0", "S1", "S3"]
    assert summary.incalculable_ids == ["S2"]
    assert summary.low_sample_ids == ["S1", "S2"]
    assert summary.direction_reversed is True
    assert summary.reversed_vs_baseline_ids == ["S1"]
    assert summary.difference_min == pytest.approx(-2.0)
    assert summary.difference_max == pytest.approx(3.0)
    assert "4 个方案中，3 个可计算" in summary.message
    assert "低样本方案 2 个" in summary.message
    assert "不可计算方案 1 个" in summary.message


def test_sensitivity_without_usable_baseline_or_results():
    no_baseline = summarize_sensitivity(
        [_sensitivity_result("S1", -5.0), _sensitivity_result("S2", 3.0)],
        0.0,
    )
    assert no_baseline.direction_reversed is True
    assert no_baseline.reversed_vs_baseline_ids == []

    zero_baseline = summarize_sensitivity(
        [_sensitivity_result("S0", 0.0), _sensitivity_result("S2", 5.0)],
        1e-9,
    )
    assert zero_baseline.direction_reversed is False
    assert zero_baseline.reversed_vs_baseline_ids == []

    empty = summarize_sensitivity([], 1e-9)
    assert empty.calculable_ids == []
    assert empty.incalculable_ids == []
    assert empty.low_sample_ids == []
    assert empty.difference_min is None
    assert empty.difference_max is None
    assert empty.direction_reversed is False
    assert "没有运行任何方案" in empty.message


@pytest.mark.parametrize("tolerance", [-1.0, float("nan"), float("inf"), True, "bad"])
def test_sensitivity_rejects_invalid_tolerance(tolerance: object):
    with pytest.raises(ConfigurationError):
        summarize_sensitivity([], tolerance)  # type: ignore[arg-type]


def test_sensitivity_rejects_duplicate_scenario_ids():
    with pytest.raises(ConfigurationError):
        summarize_sensitivity(
            [_sensitivity_result("S0", 1.0), _sensitivity_result("S0", 2.0)],
            1.0,
        )


# --------------------------------------------------------------------------- #
# Stratification
# --------------------------------------------------------------------------- #


def _simpson_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for _ in range(10):
        rows.append({"group": "A", "score": 70.0, "grade": "1"})
    for _ in range(90):
        rows.append({"group": "B", "score": 75.0, "grade": "1"})
    for _ in range(90):
        rows.append({"group": "A", "score": 90.0, "grade": "2"})
    for _ in range(10):
        rows.append({"group": "B", "score": 95.0, "grade": "2"})
    return rows


def _strat_frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows, index=pd.Index(range(1, len(rows) + 1), name="row_id"))


def test_stratification_uses_matched_overall_not_unmatched_overall_for_reversal():
    rows = _simpson_rows()
    for _ in range(20):
        rows.append({"group": "B", "score": 300.0, "grade": None})
    frame = _strat_frame(rows)
    config = AnalysisConfig(
        "group", "score", "A", "B", stratum_col="grade", min_group_n=5
    )
    result = analyze_strata(frame, config, "S0")

    assert result.overall.difference is not None and result.overall.difference < 0
    assert result.matched_overall.difference == pytest.approx(11.0)
    assert result.excluded_missing_row_ids == list(range(201, 221))
    assert all(item.comparison.difference == pytest.approx(-5.0) for item in result.strata)
    # The unmatched overall has the opposite sign, but reversal uses the matched scope.
    assert result.complete_reversal is True
    assert "完整方向反转" in result.message


def test_stratification_low_sample_layer_blocks_complete_reversal_and_is_listed():
    rows: list[dict[str, object]] = []
    for _ in range(10):
        rows.append({"group": "A", "score": 70.0, "grade": "1"})
    for _ in range(90):
        rows.append({"group": "B", "score": 75.0, "grade": "1"})
    for _ in range(90):
        rows.append({"group": "A", "score": 90.0, "grade": "2"})
    for _ in range(4):
        rows.append({"group": "B", "score": 95.0, "grade": "2"})
    frame = _strat_frame(rows)
    config = AnalysisConfig(
        "group", "score", "A", "B", stratum_col="grade", min_group_n=5
    )
    result = analyze_strata(frame, config, "S0")

    assert result.matched_overall.status == "ok"
    assert result.matched_overall.difference is not None
    assert result.matched_overall.difference > 0
    assert result.complete_reversal is False
    assert "低样本层：2" in result.message
    low = next(item for item in result.strata if item.label == "2")
    assert low.comparison.low_sample is True


def test_stratification_incomparable_layer_is_named_and_blocks_reversal():
    frame = _strat_frame(
        [
            {"group": "A", "score": 10.0, "grade": "1"},
            {"group": "A", "score": 20.0, "grade": "1"},
            {"group": "B", "score": 5.0, "grade": "1"},
            {"group": "B", "score": 15.0, "grade": "1"},
            {"group": "A", "score": 30.0, "grade": "2"},
        ]
    )
    config = AnalysisConfig(
        "group", "score", "A", "B", stratum_col="grade", min_group_n=1
    )
    result = analyze_strata(frame, config, "S0")

    assert result.complete_reversal is False
    assert "不可比较层：2" in result.message
    missing_group = next(item for item in result.strata if item.label == "2")
    assert missing_group.comparison.status == "insufficient_data"
    assert missing_group.a_share == pytest.approx(1.0 / 3.0)
    assert missing_group.b_share == 0.0


def test_stratification_zero_difference_layer_and_tolerance_prevent_reversal():
    rows: list[dict[str, object]] = []
    for _ in range(10):
        rows.append({"group": "A", "score": 70.0, "grade": "1"})
    for _ in range(90):
        rows.append({"group": "B", "score": 75.0, "grade": "1"})
    for _ in range(90):
        rows.append({"group": "A", "score": 90.0, "grade": "2"})
    for _ in range(90):
        rows.append({"group": "B", "score": 90.0, "grade": "2"})
    frame = _strat_frame(rows)
    config = AnalysisConfig(
        "group", "score", "A", "B", stratum_col="grade", min_group_n=5
    )
    result = analyze_strata(frame, config, "S0")
    assert result.complete_reversal is False
    assert "近似相同" in result.message

    simpson = analyze_strata(
        _strat_frame(_simpson_rows()),
        AnalysisConfig(
            "group",
            "score",
            "A",
            "B",
            stratum_col="grade",
            min_group_n=5,
            zero_tolerance=20.0,
        ),
        "S0",
    )
    assert simpson.complete_reversal is False
    assert "零容差" in simpson.message


def test_stratification_shares_are_none_when_matched_group_has_no_valid_values():
    frame = _strat_frame(
        [
            {"group": "A", "score": None, "grade": "1"},
            {"group": "B", "score": 10.0, "grade": "1"},
            {"group": "A", "score": None, "grade": "2"},
            {"group": "B", "score": 20.0, "grade": "2"},
        ]
    )
    config = AnalysisConfig(
        "group", "score", "A", "B", stratum_col="grade", min_group_n=1
    )
    result = analyze_strata(frame, config, "S0")
    assert result.matched_overall.status == "insufficient_data"
    assert result.complete_reversal is False
    assert all(item.a_share is None for item in result.strata)
    assert sum(item.b_share or 0.0 for item in result.strata) == pytest.approx(1.0)


def test_stratification_validates_configuration():
    frame = _strat_frame(_simpson_rows())
    with pytest.raises(ConfigurationError):
        analyze_strata(frame, _config(), "S0")
    with pytest.raises(ConfigurationError):
        analyze_strata(
            frame,
            _config(stratum_col="group"),
            "S0",
        )
    with pytest.raises(ConfigurationError):
        analyze_strata(
            frame,
            _config(stratum_col="missing_column"),
            "S0",
        )
    with pytest.raises(ConfigurationError):
        analyze_strata(
            frame,
            _config(stratum_col="grade"),
            "S9",  # type: ignore[arg-type]
        )


# --------------------------------------------------------------------------- #
# Category distribution display (top 20 + other)
# --------------------------------------------------------------------------- #


def test_category_distribution_figure_aggregates_after_twenty_and_keeps_full_params():
    categories = [{"value": f"cat-{index:02d}", "count": 100 - index} for index in range(25)]
    chart_categories = categories[:20] + [
        {"value": "其他", "count": sum(item["count"] for item in categories[20:])}
    ]
    issue = QualityIssue(
        rule_id="category_distribution",
        column="category",
        severity="info",
        count=sum(item["count"] for item in categories),
        denominator=sum(item["count"] for item in categories) + 3,
        row_ids=[],
        message="类别分布",
        parameters={
            "categories": categories,
            "chart_categories": chart_categories,
            "total_categories": 25,
            "missing_count": 3,
            "displayed_categories": 20,
            "truncated": True,
        },
    )
    figure = category_distribution_figure(issue)
    assert list(figure.data[0].x) == [f"cat-{index:02d}" for index in range(20)] + ["其他"]
    assert len(figure.data[0].x) == 21
    assert list(figure.data[0].y)[-1] == sum(item["count"] for item in categories[20:])
    assert len(issue.parameters["categories"]) == 25
    assert "前 20 类" in figure.layout.title.text
    assert "缺失 3 条" in figure.layout.annotations[0].text


def test_category_distribution_figure_does_not_truncate_small_distribution():
    issue = QualityIssue(
        rule_id="category_distribution",
        column="category",
        severity="info",
        count=5,
        denominator=5,
        row_ids=[],
        message="类别分布",
        parameters={
            "categories": [{"value": "a", "count": 3}, {"value": "b", "count": 2}],
            "chart_categories": [{"value": "a", "count": 3}, {"value": "b", "count": 2}],
            "total_categories": 2,
            "missing_count": 0,
            "displayed_categories": 20,
            "truncated": False,
        },
    )
    figure = category_distribution_figure(issue)
    assert list(figure.data[0].x) == ["a", "b"]
    assert "其他" not in figure.layout.title.text
