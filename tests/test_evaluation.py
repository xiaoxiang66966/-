"""Tests for the evaluation helper functions and the generated evaluation artifacts.

评测口径（空分母、基线不计 FP、IQR 不参与真值、偏移与方向变化、审计计数）
在小型 fixture 与真实 dataprism 函数上验证；另有一组测试在产物已生成时检查
``evaluation/*.csv`` 的契约与不变量。
"""
from __future__ import annotations

import copy
import csv
import json
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import _evaluation as ev  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "evaluation"
EVALUATION_DIR = ROOT / "evaluation"


def _det(**overrides):
    """构造一条检测指标行的默认参数，测试只需覆盖关心的字段。"""
    values = {
        "experiment_id": "student_mat__random_missing__p0.01__seed11",
        "dataset": "uci_student_mat",
        "contamination": "random_missing",
        "nominal_proportion": 0.01,
        "actual_proportion": 0.01,
        "seed": 11,
        "file": "data/injected/student_mat__random_missing__p0.01__seed11.csv",
        "rule_key": "missing:G3",
        "rule_id": "missing",
        "column": "G3",
        "predicted": (),
        "truth_injected": (),
        "truth_baseline": (),
    }
    values.update(overrides)
    return ev.build_detection_row(**values)


# ---------------------------------------------------------------------------
# 基础指标
# ---------------------------------------------------------------------------
def test_absolute_deviation_and_direction_changed_helpers():
    assert ev.absolute_deviation(1.0, -2.5) == pytest.approx(3.5)
    assert ev.absolute_deviation(1, 1) == 0.0
    assert ev.absolute_deviation(None, 1.0) is None
    assert ev.absolute_deviation(1.0, None) is None
    assert ev.absolute_deviation(1.0, float("nan")) is None
    assert ev.absolute_deviation(float("inf"), 1.0) is None
    assert ev.absolute_deviation("", 1.0) is None

    assert ev.direction_changed("a_higher", "b_higher") is True
    assert ev.direction_changed("a_higher", "a_higher") is False
    assert ev.direction_changed("approximately_equal", "a_higher") is True
    assert ev.direction_changed(None, "a_higher") is None
    assert ev.direction_changed("a_higher", None) is None
    assert ev.direction_changed("a_higher", "") is None


def test_detection_empty_denominator_conventions():
    # 无预测、无真值 → precision 与 recall 都是 None（不是 100%，也不是 0）。
    row = _det(predicted=(), truth_injected=())
    assert (row["predicted_count"], row["truth_count"], row["tp"], row["fp"], row["fn"]) == (
        0, 0, 0, 0, 0,
    )
    assert row["precision"] is None
    assert row["recall"] is None

    # 有预测、无真值 → precision=0，recall=None（不能把空真值当 100%）。
    row = _det(predicted=[1, 2], truth_injected=[])
    assert row["predicted_count"] == 2
    assert row["truth_count"] == 0
    assert (row["tp"], row["fp"], row["fn"]) == (0, 2, 0)
    assert row["precision"] == 0.0
    assert row["recall"] is None

    # 有真值、无预测 → precision=None，recall=0。
    row = _det(predicted=[], truth_injected=[1, 2])
    assert row["predicted_count"] == 0
    assert row["truth_count"] == 2
    assert (row["tp"], row["fp"], row["fn"]) == (0, 0, 2)
    assert row["precision"] is None
    assert row["recall"] == 0.0

    # 完全命中 → 1.0 / 1.0。
    row = _det(predicted=[1, 2], truth_injected=[1, 2])
    assert row["precision"] == 1.0
    assert row["recall"] == 1.0

    # 部分命中 → 精确计算；并验证计数不变量。
    row = _det(predicted=[1, 2, 3], truth_injected=[1, 2, 4])
    assert (row["tp"], row["fp"], row["fn"]) == (2, 1, 1)
    assert row["precision"] == pytest.approx(2 / 3)
    assert row["recall"] == pytest.approx(2 / 3)
    assert row["predicted_count"] == row["tp"] + row["fp"] == 3
    assert row["truth_count"] == row["tp"] + row["fn"] == 3
    assert isinstance(row["tp"], int) and isinstance(row["fp"], int) and isinstance(row["fn"], int)


def test_baseline_problems_are_not_false_positives():
    # 预测 {1,2,3}，注入真值 {2,4}，基线 {1,3,5}：
    # 1、3 是 baseline-only → 不计 FP，也不进 precision 的预测分母；
    # 5 是基线但未被预测到，不影响任何计数；4 是漏检。
    row = _det(predicted=[1, 2, 3], truth_injected=[2, 4], truth_baseline=[1, 3, 5])
    assert (row["tp"], row["fp"], row["fn"]) == (1, 0, 1)
    assert row["predicted_count"] == 1
    assert row["truth_count"] == 2
    assert row["precision"] == 1.0
    assert row["recall"] == pytest.approx(0.5)
    assert row["baseline_count"] == 3
    assert row["baseline_excluded_count"] == 2
    assert row["raw_predicted_count"] == 3
    assert row["baseline_handling"] == ev.BASELINE_HANDLING
    assert row["predicted_count"] == row["tp"] + row["fp"]
    assert row["truth_count"] == row["tp"] + row["fn"]

    # 只有基线预测、没有真值：全部被剔除 → 相当于“无预测”，precision/recall 均为 None。
    row = _det(predicted=[1], truth_injected=[], truth_baseline=[1])
    assert (row["tp"], row["fp"], row["fn"]) == (0, 0, 0)
    assert row["predicted_count"] == 0
    assert row["predicted_count"] == 0
    assert row["raw_predicted_count"] == 1
    assert row["baseline_excluded_count"] == 1
    assert row["precision"] is None
    assert row["recall"] is None

    # 非基线预测仍照常计 FP：预测 {1,2}，基线 {1}，无真值 → scored {2} → FP=1。
    row = _det(predicted=[1, 2], truth_injected=[], truth_baseline=[1])
    assert row["baseline_excluded_count"] == 1
    assert row["predicted_count"] == 1
    assert row["fp"] == 1
    assert row["precision"] == 0.0
    assert row["recall"] is None

    # 同一 row_id 同时在 baseline 与注入增量中：以注入真值为准，不制造 FN。
    row = _det(predicted=[2], truth_injected=[2], truth_baseline=[2])
    assert (row["tp"], row["fp"], row["fn"]) == (1, 0, 0)
    assert row["baseline_excluded_count"] == 0
    assert row["predicted_count"] == 1
    assert row["precision"] == 1.0
    assert row["recall"] == 1.0


# ---------------------------------------------------------------------------
# truth 解析、质量预测集合（IQR 排除）
# ---------------------------------------------------------------------------
def test_truth_fixture_parsing_and_validation():
    truth = json.loads((FIXTURES / "truth_sample.json").read_text(encoding="utf-8"))
    sets = ev.truth_rule_sets(truth)
    assert set(sets) == set(ev.RULE_KEYS)
    assert sets["missing:G3"]["baseline"] == {1, 2}
    assert sets["missing:G3"]["injected"] == {6, 7}
    assert sets["missing:G3"]["expected"] == {1, 2, 6, 7}
    # duplicate_row 只列后继重复，duplicate_key 列全部参与者——两者集合不同。
    assert sets["duplicate_row"]["injected"] == {8}
    assert sets["duplicate_key:record_id"]["injected"] == {8, 9}
    assert sets["range_violation:G3"]["baseline"] == {3}
    assert sets["conversion_failure:G3"]["injected"] == set()

    meta = ev.truth_meta(truth)
    assert meta["experiment_id"] == "student_mat__random_missing__p0.01__seed11"
    assert meta["contamination"] == "random_missing"
    assert meta["nominal_proportion"] == 0.01
    assert meta["actual_proportion"] == 0.02
    assert meta["seed"] == 11
    assert meta["source_sha256"] == "fixture-sha"

    checked = ev.validate_truth_bundle(truth, reference_sha256="fixture-sha")
    assert checked["experiment_id"] == meta["experiment_id"]

    # expected != baseline ∪ injected → 拒绝。
    bad = copy.deepcopy(truth)
    bad["expected_rule_row_ids"]["missing:G3"] = [1, 2, 6]
    with pytest.raises(ValueError):
        ev.validate_truth_bundle(bad, reference_sha256="fixture-sha")

    # truth 的源 SHA 与当前参考文件不一致 → 视为过期并拒绝。
    stale = copy.deepcopy(truth)
    stale["source_sha256"] = "another-sha"
    with pytest.raises(ValueError):
        ev.validate_truth_bundle(stale, reference_sha256="fixture-sha")


def test_prediction_sets_exclude_iqr_and_match_rule_columns():
    from dataprism.models import QualityIssue

    issues = [
        QualityIssue(
            "missing", "G3", "warning", 2, 16, [5, 6], "G3 缺失", {"skipped": False}
        ),
        QualityIssue(
            "missing", "school", "warning", 1, 16, [7], "school 缺失", {}
        ),
        QualityIssue(
            "conversion_failure", "G3", "warning", 1, 16, [8], "转换失败", {}
        ),
        QualityIssue(
            "iqr_candidate",
            "G3",
            "info",
            1,
            16,
            [9],
            "候选异常",
            {"q1": 9.0, "q3": 14.0, "lower": 1.5, "upper": 21.5, "multiplier": 1.5},
        ),
        QualityIssue("duplicate_row", None, "warning", 1, 16, [10], "重复行", {}),
        QualityIssue(
            "duplicate_key", "record_id", "warning", 2, 16, [10, 11], "主键重复", {}
        ),
        QualityIssue(
            "iqr_candidate",
            "G3",
            "info",
            0,
            3,
            [],
            "跳过",
            {"skipped": True, "reason": "有效样本少于 4"},
        ),
    ]
    predictions = ev.prediction_sets(issues)
    assert tuple(predictions.keys()) == ev.RULE_KEYS == (
        "missing:G3",
        "conversion_failure:G3",
        "range_violation:G3",
        "duplicate_row",
        "duplicate_key:record_id",
    )
    assert predictions["missing:G3"] == {5, 6}
    assert predictions["conversion_failure:G3"] == {8}
    assert predictions["range_violation:G3"] == set()
    assert predictions["duplicate_row"] == {10}
    assert predictions["duplicate_key:record_id"] == {10, 11}
    # IQR 候选不在任何预测集合中，也不是 truth 规则键。
    assert all("iqr" not in key for key in predictions)
    assert all(9 not in row_ids for row_ids in predictions.values())

    info = ev.iqr_candidate_info(issues)
    assert info["count"] == 1
    assert info["row_ids"] == {9}
    assert info["skipped"] is True  # 存在 skipped 项时如实记录
    assert info["skip_reason"] == "有效样本少于 4"
    assert info["q1"] == 9.0 and info["q3"] == 14.0
    assert info["lower"] == 1.5 and info["upper"] == 21.5
    assert info["multiplier"] == 1.5

    # issue_row_ids 跳过 skipped 项；不匹配列时返回空集。
    assert ev.issue_row_ids(issues, "iqr_candidate", "G3") == {9}
    assert ev.issue_row_ids(issues, "missing", "G3") == {5, 6}
    assert ev.issue_row_ids(issues, "missing", "other") == set()


# ---------------------------------------------------------------------------
# 场景比较：按容差的方向、不可计算时偏移/方向变化为空
# ---------------------------------------------------------------------------
def test_comparison_fields_respect_zero_tolerance_and_null_states():
    from dataprism.models import AnalysisConfig
    from dataprism.statistics import compare_groups

    config = AnalysisConfig(
        group_col="group",
        value_col="score",
        group_a="A",
        group_b="B",
        stratum_col=None,
        iqr_multiplier=1.5,
        min_group_n=2,
        zero_tolerance=1.0,
    )
    reference_df = pd.DataFrame(
        {
            "group": ["A"] * 4 + ["B"] * 4,
            "score": [12.0, 12.0, 12.0, 12.0, 10.0, 10.0, 10.0, 10.0],
        }
    )
    processed_df = pd.DataFrame(
        {
            "group": ["A"] * 4 + ["B"] * 4,
            "score": [11.0, 11.0, 11.0, 11.0, 10.0, 10.0, 10.0, 10.0],
        }
    )
    reference = compare_groups(reference_df, config)
    processed = compare_groups(processed_df, config)
    assert reference.direction == "a_higher"  # 2.0 > 1.0
    assert processed.difference == pytest.approx(1.0)
    assert processed.direction == "approximately_equal"  # 1.0 not > 1.0

    fields = ev.comparison_fields(processed, reference)
    assert fields["difference"] == pytest.approx(1.0)
    assert fields["reference_difference"] == pytest.approx(2.0)
    assert fields["absolute_deviation"] == pytest.approx(1.0)
    assert fields["direction"] == "approximately_equal"
    assert fields["reference_direction"] == "a_higher"
    assert fields["direction_changed"] is True
    assert fields["status"] == "ok"
    assert fields["low_sample"] is False
    assert (fields["n_a"], fields["n_b"]) == (4, 4)
    assert fields["mean_a"] == pytest.approx(11.0)
    assert fields["mean_b"] == pytest.approx(10.0)

    # 参考行与自身比较 → 偏移 0.0、方向变化 False。
    self_fields = ev.comparison_fields(reference, reference)
    assert self_fields["absolute_deviation"] == 0.0
    assert self_fields["direction_changed"] is False
    assert self_fields["reference_difference"] == pytest.approx(2.0)

    # 污染处理后 B 组全为无效值 → insufficient_data；偏移与方向变化均为 None，
    # 但状态、样本量等仍保留，便于 CSV 写出空值而不是删行。
    insufficient_df = pd.DataFrame(
        {
            "group": ["A"] * 4 + ["B"] * 4,
            "score": [10.0, 11.0, 12.0, 13.0, None, None, None, None],
        }
    )
    insufficient = compare_groups(insufficient_df, config)
    assert insufficient.status == "insufficient_data"
    assert insufficient.difference is None
    fields = ev.comparison_fields(insufficient, reference)
    assert fields["status"] == "insufficient_data"
    assert fields["low_sample"] is True
    assert (fields["n_a"], fields["n_b"]) == (4, 0)
    assert fields["mean_a"] == pytest.approx(11.5)
    assert fields["mean_b"] is None
    assert fields["difference"] is None
    assert fields["reference_difference"] == pytest.approx(2.0)
    assert fields["absolute_deviation"] is None
    assert fields["direction"] is None
    assert fields["reference_direction"] == "a_higher"
    assert fields["direction_changed"] is None

    # 参考与处理后都不可计算 → 偏移、方向变化均为 None。
    both_none = ev.comparison_fields(insufficient, insufficient)
    assert both_none["difference"] is None
    assert both_none["reference_difference"] is None
    assert both_none["absolute_deviation"] is None
    assert both_none["direction_changed"] is None
    assert both_none["direction"] is None
    assert both_none["reference_direction"] is None


# ---------------------------------------------------------------------------
# 审计计数定义
# ---------------------------------------------------------------------------
def test_audit_metrics_definitions():
    from dataprism.models import AuditStep, CellChange

    s2_audit = [
        AuditStep("retain_groups", "applied", 100, 90, [91, 92], [], "只保留 A/B", {}),
        AuditStep("drop_duplicate_rows", "applied", 90, 89, [5], [], "去重", {"count": 1}),
        AuditStep("drop_invalid_target", "applied", 89, 87, [6, 7], [], "删无效目标", {"count": 2}),
        AuditStep(
            "filter_iqr",
            "applied",
            87,
            84,
            [8, 9, 10],
            [],
            "IQR 过滤",
            {"q1": 9.0, "q3": 14.0, "lower": 1.5, "upper": 21.5, "multiplier": 1.5},
        ),
    ]
    metrics = ev.audit_metrics(SimpleNamespace(audit=s2_audit))
    # removed_count 不含 retain_groups；= 1 + 2 + 3。
    assert metrics["removed_count"] == 6
    assert metrics["group_excluded_count"] == 2
    assert metrics["duplicate_removed_count"] == 1
    assert metrics["invalid_target_removed_count"] == 2
    assert metrics["iqr_removed_count"] == 3
    assert metrics["imputed_count"] == 0
    assert metrics["iqr_filter_status"] == "applied"
    assert metrics["iqr_lower"] == 1.5
    assert metrics["iqr_upper"] == 21.5
    assert metrics["imputed_median"] is None
    assert metrics["audit_operations"] == (
        "retain_groups:applied>drop_duplicate_rows:applied>"
        "drop_invalid_target:applied>filter_iqr:applied"
    )

    # S3：删除重复计入 removed_count；CellChange 总数即 imputed_count。
    changes = [
        CellChange(11, "G3", None, 10.0, "中位数填补"),
        CellChange(12, "G3", None, 10.0, "中位数填补"),
    ]
    s3_audit = [
        AuditStep("retain_groups", "applied", 100, 90, [91, 92], [], "只保留 A/B", {}),
        AuditStep("drop_duplicate_rows", "applied", 90, 89, [5], [], "去重", {"count": 1}),
        AuditStep(
            "impute_median",
            "applied",
            89,
            89,
            [],
            changes,
            "中位数填补",
            {"value": 10.0, "count": 2},
        ),
    ]
    metrics = ev.audit_metrics(SimpleNamespace(audit=s3_audit))
    assert metrics["removed_count"] == 1
    assert metrics["imputed_count"] == 2
    assert metrics["iqr_removed_count"] == 0
    assert metrics["iqr_filter_status"] is None
    assert metrics["imputed_median"] == 10.0
    assert metrics["group_excluded_count"] == 2

    # S1：仅删目标无效值（含 retain_groups 的排除不计入 removed_count）。
    s1_audit = [
        AuditStep("retain_groups", "applied", 100, 90, [91, 92], [], "", {}),
        AuditStep("drop_invalid_target", "applied", 90, 85, [1, 2, 3, 4, 5], [], "", {}),
    ]
    metrics = ev.audit_metrics(SimpleNamespace(audit=s1_audit))
    assert metrics["removed_count"] == 5
    assert metrics["invalid_target_removed_count"] == 5
    assert metrics["duplicate_removed_count"] == 0
    assert metrics["iqr_removed_count"] == 0
    assert metrics["imputed_count"] == 0
    assert metrics["audit_operations"] == "retain_groups:applied>drop_invalid_target:applied"

    # 跳过的 IQR：iqr_removed_count=0，状态为 skipped。
    skipped_audit = [
        AuditStep("retain_groups", "applied", 100, 90, [91, 92], [], "", {}),
        AuditStep("drop_invalid_target", "applied", 90, 90, [], [], "", {}),
        AuditStep("filter_iqr", "skipped", 90, 90, [], [], "有效样本少于 4", {"n": 3}),
    ]
    metrics = ev.audit_metrics(SimpleNamespace(audit=skipped_audit))
    assert metrics["removed_count"] == 0
    assert metrics["iqr_removed_count"] == 0
    assert metrics["iqr_filter_status"] == "skipped"


def test_stratum_fields_keep_missing_and_are_serializable():
    stratum = SimpleNamespace(
        complete_reversal=False,
        matched_overall=SimpleNamespace(difference=0.875, direction="a_higher"),
        excluded_missing_row_ids=[1, 2],
        message="未满足完整方向反转条件；请查看缺组、低样本和可比较分层",
    )
    fields = ev.stratum_fields(stratum)
    assert fields["stratum_complete_reversal"] is False
    assert fields["stratum_matched_difference"] == 0.875
    assert fields["stratum_matched_direction"] == "a_higher"
    assert fields["stratum_excluded_missing_count"] == 2
    assert "未满足" in fields["stratum_message"]

    empty = ev.stratum_fields(None)
    assert all(value is None for value in empty.values())


def test_sensitivity_fields_helper():
    sensitivity = SimpleNamespace(
        calculable_ids=["S0", "S2", "S3"],
        incalculable_ids=["S1"],
        low_sample_ids=["S0"],
        direction_reversed=True,
        reversed_vs_baseline_ids=["S2"],
        difference_min=-10.0,
        difference_max=11.0,
        message="可计算方案的组间差异同时出现严格正负方向",
    )
    fields = ev.sensitivity_fields(sensitivity)
    assert fields["sensitivity_calculable_ids"] == "S0;S2;S3"
    assert fields["sensitivity_incalculable_ids"] == "S1"
    assert fields["sensitivity_low_sample_ids"] == "S0"
    assert fields["sensitivity_direction_reversed"] is True
    assert fields["sensitivity_reversed_vs_baseline_ids"] == "S2"
    assert fields["sensitivity_difference_min"] == -10.0
    assert fields["sensitivity_difference_max"] == 11.0
    assert "严格正负" in fields["sensitivity_message"]
    assert all(value is None for value in ev.sensitivity_fields(None).values())


# ---------------------------------------------------------------------------
# 汇总：保留 null 与状态，ddof=1
# ---------------------------------------------------------------------------
def test_aggregate_run_metrics_preserves_nulls_statuses_and_uses_sample_std():
    with (FIXTURES / "mini_results.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    grouped = ev.aggregate_run_metrics(
        rows, ["contamination", "nominal_proportion", "scenario_id"]
    )
    by_key = {
        (item["contamination"], item["nominal_proportion"], item["scenario_id"]): item
        for item in grouped
    }
    group = by_key[("random_missing", "0.01", "S0")]
    assert group["n_runs"] == 5
    assert group["status_counts"] == "insufficient_data=1; ok=4"
    assert group["n_ok"] == 4
    assert group["n_insufficient_data"] == 1
    assert group["n_other_status"] == 0
    assert group["n_low_sample"] == 1
    assert group["n_abs_dev_available"] == 4
    assert group["n_abs_dev_null"] == 1
    assert group["mean_absolute_deviation"] == pytest.approx(0.3)
    assert group["std_absolute_deviation"] == pytest.approx(
        statistics.stdev([0.0, 0.2, 0.4, 0.6])
    )
    assert group["min_absolute_deviation"] == 0.0
    assert group["max_absolute_deviation"] == pytest.approx(0.6)
    assert group["mean_difference"] == pytest.approx(1.0)
    assert group["reference_difference"] == pytest.approx(1.0)
    assert group["n_reference_difference_available"] == 4
    assert group["n_reference_difference_distinct"] == 1
    assert group["n_direction_comparable"] == 4
    assert group["n_direction_changed"] == 2
    assert group["n_direction_changed_null"] == 1
    assert group["direction_changed_rate"] == pytest.approx(0.5)

    # 全部不可计算（absolute_deviation、direction_changed 均为空）的组：
    # 均值/标准差/变化率均为 None，但 n_runs 与状态计数完整保留，不静默丢行。
    null_group = by_key[("range_error", "0.10", "S2")]
    assert null_group["n_runs"] == 2
    assert null_group["status_counts"] == "insufficient_data=2"
    assert null_group["n_ok"] == 0
    assert null_group["n_insufficient_data"] == 2
    assert null_group["n_abs_dev_available"] == 0
    assert null_group["n_abs_dev_null"] == 2
    assert null_group["mean_absolute_deviation"] is None
    assert null_group["std_absolute_deviation"] is None
    assert null_group["min_absolute_deviation"] is None
    assert null_group["max_absolute_deviation"] is None
    assert null_group["mean_difference"] is None
    assert null_group["reference_difference"] is None
    assert null_group["n_direction_comparable"] == 0
    assert null_group["n_direction_changed"] == 0
    assert null_group["n_direction_changed_null"] == 2
    assert null_group["direction_changed_rate"] is None

    assert ev.aggregate_run_metrics([], ["scenario_id"]) == []


def test_aggregate_detection_micro_sums_and_null_file_counts():
    rows = [
        # f1: tp1 fp1 fn1
        _det(experiment_id="f1", predicted=[1, 2], truth_injected=[1, 3]),
        # f2: 无预测无真值 → precision/recall 都为 null
        _det(experiment_id="f2", predicted=[], truth_injected=[]),
        # f3: 有预测无真值 → precision=0，recall=null
        _det(experiment_id="f3", predicted=[5], truth_injected=[]),
    ]
    grouped = ev.aggregate_detection(rows, ["rule_key"])
    assert len(grouped) == 1
    group = grouped[0]
    assert group["rule_key"] == "missing:G3"
    assert group["n_files"] == 3
    assert group["predicted_count"] == 3
    assert group["truth_count"] == 2
    assert (group["tp"], group["fp"], group["fn"]) == (1, 2, 1)
    assert group["precision"] == pytest.approx(1 / 3)
    assert group["recall"] == pytest.approx(1 / 2)
    assert group["n_files_precision_null"] == 1  # f2
    assert group["n_files_recall_null"] == 2  # f2, f3
    assert group["n_files_with_fp"] == 2
    assert group["n_files_with_fn"] == 1

    # 有真值、无预测：micro precision=None（无预测），recall=0；不能补成 100%。
    group = ev.aggregate_detection(
        [_det(experiment_id="f4", rule_key="duplicate_row", predicted=[], truth_injected=[9, 10])],
        ["rule_key"],
    )[0]
    assert group["predicted_count"] == 0
    assert group["truth_count"] == 2
    assert group["tp"] == 0
    assert group["fn"] == 2
    assert group["precision"] is None
    assert group["recall"] == 0.0

    # 无预测、无真值：两者均 None。
    group = ev.aggregate_detection(
        [_det(experiment_id="f5", rule_key="range_violation:G3", predicted=[], truth_injected=[])],
        ["rule_key"],
    )[0]
    assert group["precision"] is None
    assert group["recall"] is None
    assert group["n_files_precision_null"] == 1
    assert group["n_files_recall_null"] == 1

    assert ev.aggregate_detection([], ["rule_key"]) == []


# ---------------------------------------------------------------------------
# CSV / JSON 空值约定
# ---------------------------------------------------------------------------
def test_write_csv_writes_missing_as_empty_fields_not_text(tmp_path):
    target = tmp_path / "sample.csv"
    rows = [
        {
            "a": 1,
            "b": None,
            "c": float("nan"),
            "d": float("inf"),
            "e": True,
            "f": False,
            "g": 0.25,
        },
        {"a": 2, "b": "x", "c": None, "d": None, "e": None, "f": None, "g": None},
    ]
    columns = ["a", "b", "c", "d", "e", "f", "g"]
    count = ev.write_csv(target, rows, columns)
    assert count == 2
    text = target.read_text(encoding="utf-8")
    assert "None" not in text
    assert "nan" not in text.lower()
    assert "inf" not in text.lower()

    with target.open(encoding="utf-8", newline="") as handle:
        parsed = list(csv.DictReader(handle))
    assert parsed[0]["a"] == "1"
    assert parsed[0]["b"] == ""
    assert parsed[0]["c"] == ""
    assert parsed[0]["d"] == ""
    assert parsed[0]["e"] == "True"
    assert parsed[0]["f"] == "False"
    assert parsed[0]["g"] == "0.25"
    assert parsed[1]["b"] == "x"
    assert parsed[1]["g"] == ""


def test_write_json_is_strict(tmp_path):
    target = tmp_path / "meta.json"
    ev.write_json(target, {"ok": True, "value": None, "numbers": [1, 2.5]})
    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert loaded == {"ok": True, "value": None, "numbers": [1, 2.5]}
    assert target.read_text(encoding="utf-8").endswith("\n")

    with pytest.raises(ValueError):
        ev.write_json(tmp_path / "bad.json", {"value": float("nan")})


# ---------------------------------------------------------------------------
# 设计常量、配置读取、合成表与真实管线
# ---------------------------------------------------------------------------
def test_expected_experiment_ids_and_student_config_loading():
    ids = ev.expected_experiment_ids()
    assert len(ids) == 75
    assert len(set(ids)) == 75
    assert ids[0] == "student_mat__random_missing__p0.01__seed11"
    assert ids[-1] == "student_mat__selective_missing__p0.10__seed55"
    assert ev.student_experiment_id("range_error", 0.10, 33) == (
        "student_mat__range_error__p0.10__seed33"
    )
    for contamination in ev.CONTAMINATION_TYPES:
        assert sum(1 for item in ids if f"__{contamination}__" in item) == 15

    from run_evaluation import load_student_inputs

    config_doc, schema, config, options = load_student_inputs()
    assert config_doc["dataset_id"] == "uci_student_mat"
    assert config.value_col == "G3"
    assert config.group_col == "school"
    assert config.group_a == "GP" and config.group_b == "MS"
    assert config.stratum_col == "address"
    assert config.zero_tolerance == 1e-9
    assert config.min_group_n == 5
    assert options.encoding == "utf-8"
    assert list(options.missing_tokens) == []
    assert any(column.name == "record_id" and column.kind == "id" for column in schema)
    assert any(column.name == "G3" and column.kind == "numeric" for column in schema)
    assert len(schema) == len(config_doc["schema"])


def test_synthetic_generation_is_deterministic_and_within_limits():
    frame = ev.generate_synthetic_frame(1000)
    twin = ev.generate_synthetic_frame(1000)
    assert list(frame.columns) == list(ev.SYNTHETIC_COLUMNS) == [
        "record_id",
        "group",
        "site",
        "score",
    ]
    assert frame.equals(twin)
    assert len(frame) == 1000
    assert frame["record_id"].tolist() == list(range(1, 1001))
    assert set(frame["group"]) == {"A", "B"}
    assert frame["group"].value_counts().to_dict() == {"A": 500, "B": 500}
    assert set(frame["site"]) == {"site1", "site2", "site3"}
    assert frame["score"].notna().all()
    assert not frame.equals(ev.generate_synthetic_frame(1000, seed=43))

    big_frame, big_bytes = ev.prepare_synthetic_csv(100_000)
    assert big_frame.shape == (100_000, 4)
    assert big_frame["score"].notna().all()
    assert len(big_bytes) < 20 * 1024 * 1024
    assert big_bytes.count(b"\n") == 100_001  # 表头 + 100000 行
    assert big_frame.shape[1] <= 100


def test_timed_pipeline_on_synthetic_1000_rows():
    frame, csv_bytes = ev.prepare_synthetic_csv(1000, seed=ev.SYNTHETIC_SEED)
    elapsed, pipeline = ev.timed_pipeline(
        csv_bytes,
        "synthetic_1000.csv",
        ev.synthetic_schema(),
        ev.synthetic_config(),
        options=None,
        strata_scenarios=("S0",),
    )
    assert elapsed > 0
    assert len(pipeline["loaded"].raw_df) == 1000
    assert list(pipeline["loaded"].raw_df.columns) == list(ev.SYNTHETIC_COLUMNS)
    assert [result.scenario.id for result in pipeline["results"]] == list(ev.SCENARIO_IDS)
    assert all(result.comparison.status == "ok" for result in pipeline["results"])
    assert all(not result.comparison.low_sample for result in pipeline["results"])
    assert len(pipeline["sensitivity"].calculable_ids) == 4
    assert set(pipeline["strata"]) == {"S0"}
    assert len(pipeline["strata"]["S0"].strata) == 3
    pred = ev.prediction_sets(pipeline["issues"], ev.build_rule_specs("G3", "record_id"))
    # 合成表 4 列里没有 G3 / record_id 规则命中；数值无缺失。
    assert not any(pred.values())
    # 输入表未被管线修改（frame 是准备阶段的 DataFrame 副本）。
    assert len(frame) == 1000


def test_execute_pipeline_reproducibility_on_mini_student_fixture():
    from dataprism.models import AnalysisConfig, ColumnSpec, CsvOptions

    csv_bytes = (FIXTURES / "mini_student.csv").read_bytes()
    schema = [
        ColumnSpec("record_id", "id"),
        ColumnSpec("school", "categorical"),
        ColumnSpec("address", "categorical"),
        ColumnSpec("G3", "numeric", minimum=0, maximum=20),
    ]
    config = AnalysisConfig(
        group_col="school",
        value_col="G3",
        group_a="GP",
        group_b="MS",
        stratum_col="address",
        iqr_multiplier=1.5,
        min_group_n=2,
        zero_tolerance=1e-9,
    )
    pipeline = ev.execute_pipeline(
        csv_bytes,
        "mini_student.csv",
        schema,
        config,
        options=CsvOptions(),
        strata_scenarios=ev.SCENARIO_IDS,
    )
    assert [result.scenario.id for result in pipeline["results"]] == list(ev.SCENARIO_IDS)
    assert all(result.comparison.status == "ok" for result in pipeline["results"])
    # GP=12.75, MS=11.875 → 0.875；fixture 无缺失/重复/IQR 候选，四个方案应一致。
    for result in pipeline["results"]:
        assert result.comparison.difference == pytest.approx(0.875)
        assert result.comparison.direction == "a_higher"
        assert result.comparison.a.valid_n == 8
        assert result.comparison.b.valid_n == 8
    assert pipeline["sensitivity"].calculable_ids == list(ev.SCENARIO_IDS)
    assert pipeline["sensitivity"].direction_reversed is False
    assert set(pipeline["strata"]) == set(ev.SCENARIO_IDS)
    s0_strata = pipeline["strata"]["S0"]
    assert {stratum.label for stratum in s0_strata.strata} == {"R", "U"}
    assert s0_strata.matched_overall.difference == pytest.approx(0.875)
    assert s0_strata.complete_reversal is False
    predictions = ev.prediction_sets(pipeline["issues"], ev.build_rule_specs("G3", "record_id"))
    assert all(not row_ids for row_ids in predictions.values())

    check = ev.run_reproducibility_check(
        csv_bytes,
        "mini_student.csv",
        schema,
        config,
        options=CsvOptions(),
        runs=2,
        strata_scenarios=ev.SCENARIO_IDS,
    )
    assert check["identical"] is True
    assert check["runs"] == 2
    assert len(set(check["digests"])) == 1
    assert check["input_sha256"] == ev.sha256_bytes(csv_bytes)

    # 摘要覆盖真实统计/审计/处理后数据；输入字节改变会改变摘要。
    assert ev.pipeline_digest(pipeline) == check["digests"][0]
    altered = csv_bytes.replace(b"1,GP,U,10", b"1,GP,U,19")
    assert altered != csv_bytes
    altered_pipeline = ev.execute_pipeline(
        altered, "mini_student.csv", schema, config, options=CsvOptions(),
        strata_scenarios=ev.SCENARIO_IDS,
    )
    assert ev.pipeline_digest(altered_pipeline) != check["digests"][0]


# ---------------------------------------------------------------------------
# 已生成产物的契约与不变量（产物存在时生效）
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not (EVALUATION_DIR / "results.csv").exists(),
    reason="evaluation artifacts have not been generated yet",
)
def test_generated_evaluation_artifacts_contract():
    from collections import Counter

    # --- results.csv ---
    with (EVALUATION_DIR / "results.csv").open(encoding="utf-8", newline="") as handle:
        results = list(csv.DictReader(handle))
    assert len(results) == 304
    required = {
        "experiment_id",
        "dataset",
        "contamination",
        "nominal_proportion",
        "actual_proportion",
        "seed",
        "file",
        "scenario_id",
        "scenario_name",
        "status",
        "low_sample",
        "n_a",
        "n_b",
        "mean_a",
        "mean_b",
        "difference",
        "reference_difference",
        "absolute_deviation",
        "direction",
        "reference_direction",
        "direction_changed",
        "removed_count",
        "imputed_count",
        "iqr_removed_count",
        "iqr_candidate_count",
        "source_sha256",
        "sensitivity_calculable_ids",
        "sensitivity_reversed_vs_baseline_ids",
        "sensitivity_direction_reversed",
    }
    assert required <= set(results[0].keys())
    assert all(set(row.keys()) == set(results[0].keys()) for row in results)

    reference_rows = [row for row in results if row["contamination"] == "reference"]
    assert len(reference_rows) == 4
    assert {row["scenario_id"] for row in reference_rows} == set(ev.SCENARIO_IDS)
    for row in reference_rows:
        assert row["seed"] == ""
        assert float(row["nominal_proportion"]) == 0.0
        assert row["file"] == "data/processed/student_mat.csv"
        if row["status"] == "ok":
            assert float(row["absolute_deviation"]) == 0.0
            assert row["direction_changed"] == "False"
        else:
            assert row["absolute_deviation"] == ""
            assert row["direction_changed"] == ""

    contaminated = [row for row in results if row["contamination"] != "reference"]
    assert len(contaminated) == 300
    assert Counter(row["contamination"] for row in contaminated) == {
        **{name: 60 for name in ev.CONTAMINATION_TYPES}
    }
    assert Counter(row["scenario_id"] for row in contaminated) == {
        name: 75 for name in ev.SCENARIO_IDS
    }
    assert {row["seed"] for row in contaminated} == {str(seed) for seed in ev.SEEDS}
    assert {float(row["nominal_proportion"]) for row in contaminated} == set(
        ev.NOMINAL_PROPORTIONS
    )
    assert len({row["result_id"] for row in results}) == 304
    assert len({(row["experiment_id"], row["scenario_id"]) for row in results}) == 304

    sensitivity_columns = [
        column for column in results[0] if column.startswith("sensitivity_")
    ]
    assert len(sensitivity_columns) == 8
    for _, group in pd.DataFrame(results).groupby("experiment_id"):
        for column in sensitivity_columns:
            assert group[column].nunique(dropna=False) == 1
    for row in results:
        assert row["sensitivity_direction_reversed"] in {"True", "False"}
        assert row["sensitivity_calculable_ids"] != ""
        assert set(row["sensitivity_calculable_ids"].split(";")) <= set(ev.SCENARIO_IDS)

    for row in results:
        assert row["status"] in {"ok", "insufficient_data"}
        # 偏移非空 ⇒ 两侧差值存在且等式成立；方向变化非空 ⇒ 两侧方向存在。
        if row["absolute_deviation"] != "":
            assert row["difference"] != "" and row["reference_difference"] != ""
            assert float(row["absolute_deviation"]) == pytest.approx(
                abs(float(row["difference"]) - float(row["reference_difference"]))
            )
        else:
            if row["difference"] == "" or row["reference_difference"] == "":
                assert row["absolute_deviation"] == ""
        if row["direction_changed"] != "":
            assert row["direction"] != "" and row["reference_direction"] != ""
            assert row["direction_changed"] == str(
                row["direction"] != row["reference_direction"]
            )
        else:
            if row["direction"] == "" or row["reference_direction"] == "":
                assert row["direction_changed"] == ""
        assert int(row["removed_count"]) >= 0
        assert int(row["imputed_count"]) >= 0
        assert int(row["iqr_removed_count"]) >= 0
        assert int(row["iqr_candidate_count"]) >= 0
        assert len(row["source_sha256"]) == 64
        assert len(row["reference_file_sha256"]) == 64
        assert row["source_sha256"] == row["reference_file_sha256"] or (
            row["contamination"] != "reference"
        )
        assert row["imputed_count"] in {"0", ""} or row["scenario_id"] == "S3"
        assert int(row["removed_count"]) >= int(row["iqr_removed_count"])

    # --- detection_metrics.csv ---
    with (EVALUATION_DIR / "detection_metrics.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        metrics = list(csv.DictReader(handle))
    assert len(metrics) == 380
    for column in (
        "experiment_id",
        "file",
        "rule_key",
        "predicted_count",
        "truth_count",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "baseline_count",
        "baseline_excluded_count",
        "raw_predicted_count",
    ):
        assert column in metrics[0]
    assert {row["rule_key"] for row in metrics} == set(ev.RULE_KEYS)
    assert Counter(row["rule_key"] for row in metrics) == {key: 76 for key in ev.RULE_KEYS}
    assert not any("iqr" in row["rule_key"] for row in metrics)

    for row in metrics:
        tp, fp, fn = int(row["tp"]), int(row["fp"]), int(row["fn"])
        predicted_count = int(row["predicted_count"])
        truth_count = int(row["truth_count"])
        raw = int(row["raw_predicted_count"])
        excluded = int(row["baseline_excluded_count"])
        assert tp + fp == predicted_count
        assert tp + fn == truth_count
        assert predicted_count == raw - excluded
        assert min(tp, fp, fn) >= 0
        if predicted_count == 0:
            assert row["precision"] == ""  # null，不能写 100%
        else:
            assert float(row["precision"]) == pytest.approx(tp / predicted_count)
            assert 0.0 <= float(row["precision"]) <= 1.0
        if truth_count == 0:
            assert row["recall"] == ""
        else:
            assert float(row["recall"]) == pytest.approx(tp / truth_count)
            assert 0.0 <= float(row["recall"]) <= 1.0
        # 参考行没有注入真值；其预测全部为基线，被排除后 precision/recall 均为空。
        if row["contamination"] == "reference":
            assert truth_count == 0
            assert predicted_count == 0
            assert tp == fp == fn == 0
            assert row["precision"] == "" and row["recall"] == ""

    # --- iqr_candidates.csv ---
    with (EVALUATION_DIR / "iqr_candidates.csv").open(encoding="utf-8", newline="") as handle:
        iqr_rows = list(csv.DictReader(handle))
    assert len(iqr_rows) == 76
    assert sum(1 for row in iqr_rows if row["contamination"] == "reference") == 1
    for row in iqr_rows:
        assert int(row["iqr_candidate_count"]) >= 0
        assert int(row["baseline_iqr_candidate_count"]) >= 0
        assert int(row["candidate_delta_vs_reference"]) == (
            int(row["iqr_candidate_count"]) - int(row["baseline_iqr_candidate_count"])
        )
        ids = [item for item in row["iqr_candidate_row_ids"].split(";") if item]
        assert len(ids) == int(row["iqr_candidate_count"])
        assert len(set(ids)) == len(ids)

    # --- timings.csv ---
    with (EVALUATION_DIR / "timings.csv").open(encoding="utf-8", newline="") as handle:
        timing_rows = list(csv.DictReader(handle))
    assert len(timing_rows) == 9
    assert Counter(int(row["size_rows"]) for row in timing_rows) == {
        1000: 3,
        10000: 3,
        100000: 3,
    }
    for size in ev.TIMING_SIZES:
        size_rows = [row for row in timing_rows if int(row["size_rows"]) == size]
        assert [int(row["repeat"]) for row in size_rows] == [1, 2, 3]
        assert all(row["verified"] == "True" for row in size_rows)
        assert all(row["csv_prep_timed"] == "False" for row in size_rows)
        assert all(row["scenario_statuses"] == "ok|ok|ok|ok" for row in size_rows)
        elapsed = [float(row["elapsed_seconds"]) for row in size_rows]
        assert all(value > 0 for value in elapsed)
        assert all(
            float(row["median_seconds"]) == pytest.approx(statistics.median(elapsed))
            for row in size_rows
        )
        assert all(int(row["rows_loaded"]) == size for row in size_rows)
        assert all(int(row["column_count"]) == 4 for row in size_rows)
        assert all(int(row["csv_bytes"]) < 20 * 1024 * 1024 for row in size_rows)

    # --- run_metadata.json ---
    metadata = json.loads(
        (EVALUATION_DIR / "run_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["counts"]["results_rows"] == 304
    assert metadata["counts"]["detection_rows"] == 380
    assert metadata["counts"]["iqr_candidate_rows"] == 76
    assert metadata["counts"]["injected_files"] == 75
    assert metadata["generated_at_utc"].endswith("Z")
    assert metadata["python_version"]
    assert {"pandas", "numpy", "plotly"} <= set(metadata["packages"])
    assert metadata["platform"]["platform"]
    assert metadata["cpu_count"] and metadata["cpu_count"] >= 1
    assert metadata["memory"]["total_bytes"] > 0
    assert "load_csv" in metadata["timing"]["pipeline"]
    assert metadata["timing"]["csv_bytes_included_in_timer"] is False
    assert metadata["timing"]["repeat_count_met"] is True
    assert metadata["design"]["seeds"] == list(ev.SEEDS)
    assert metadata["design"]["nominal_proportions"] == list(ev.NOMINAL_PROPORTIONS)
    assert metadata["reproducibility"]["all_identical"] is True
    assert metadata["detection"]["baseline_consistency"]["matches_reference_predictions"] is True
    assert len(metadata["inputs"]["injected_files"]) == 75
    assert metadata["config"]["reference_sha256"] == (
        metadata["inputs"]["reference"]["sha256"]
    )
