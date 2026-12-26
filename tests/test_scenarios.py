from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

from dataprism.models import (
    AnalysisConfig,
    PRESET_SCENARIOS,
)
from dataprism.scenarios import run_scenario


def fake_comparison(df: pd.DataFrame, config: AnalysisConfig):
    from dataprism.models import (
        GroupComparison,
        GroupSummary,
    )

    def summary(label: str) -> GroupSummary:
        values = pd.to_numeric(
            df.loc[df[config.group_col].eq(label), config.value_col],
            errors="coerce",
        )
        values = values.where(values.map(lambda value: pd.notna(value)))
        mean = float(values.mean()) if values.notna().any() else None
        median = float(values.median()) if values.notna().any() else None
        std = float(values.std(ddof=1)) if values.count() >= 2 else None
        return GroupSummary(
            label=label,
            total_rows=int(df[config.group_col].eq(label).sum()),
            valid_n=int(values.notna().sum()),
            mean=mean,
            median=median,
            std=std,
        )

    a = summary(config.group_a)
    b = summary(config.group_b)
    if a.valid_n == 0 or b.valid_n == 0:
        return GroupComparison(
            "insufficient_data",
            "任一组没有有效目标值",
            a,
            b,
            None,
            None,
            a.valid_n < config.min_group_n or b.valid_n < config.min_group_n,
        )

    difference = float(a.mean - b.mean)
    if difference > config.zero_tolerance:
        direction = "a_higher"
    elif difference < -config.zero_tolerance:
        direction = "b_higher"
    else:
        direction = "approximately_equal"
    return GroupComparison(
        "ok",
        None,
        a,
        b,
        difference,
        direction,
        a.valid_n < config.min_group_n or b.valid_n < config.min_group_n,
    )


class ScenarioTests(unittest.TestCase):
    def setUp(self):
        self.config = AnalysisConfig(
            group_col="group",
            value_col="score",
            group_a="A",
            group_b="B",
            min_group_n=2,
        )
        raw = pd.DataFrame(
            {
                "group": ["A", "A", "B", "B", "C", "A"],
                "score": ["10", "20", "15", "25", "", "100"],
            },
            index=pd.Index([1, 2, 3, 4, 5, 6], name="row_id"),
        )
        typed = raw.copy()
        typed["score"] = pd.to_numeric(typed["score"], errors="coerce")
        typed["score"] = typed["score"].where(~typed["score"].isin([float("inf")]))
        self.raw = raw
        self.typed = typed

    def run_scenario(self, scenario_id: str):
        scenario = next(
            scenario
            for scenario in PRESET_SCENARIOS
            if scenario.id == scenario_id
        )
        with patch("dataprism.scenarios.compare_groups", fake_comparison):
            return run_scenario(self.raw, self.typed, self.config, scenario)

    def test_s0_keeps_invalid_target_and_all_a_b_rows(self):
        result = self.run_scenario("S0")
        self.assertEqual(len(result.processed_df), 5)
        self.assertEqual(result.audit[0].operation, "retain_groups")
        self.assertEqual(result.audit[0].removed_row_ids, [5])
        self.assertEqual(result.comparison.a.valid_n, 3)

    def test_s1_and_s0_have_same_valid_mean(self):
        raw = pd.DataFrame(
            {
                "group": ["A", "A", "B", "B", "C", "A"],
                "score": ["10", "unknown", "15", "25", "", "100"],
            },
            index=pd.Index([1, 2, 3, 4, 5, 6], name="row_id"),
        )
        typed = raw.copy()
        typed["score"] = pd.to_numeric(typed["score"], errors="coerce")
        config = AnalysisConfig("group", "score", "A", "B", min_group_n=2)

        s0_scenario = next(s for s in PRESET_SCENARIOS if s.id == "S0")
        s1_scenario = next(s for s in PRESET_SCENARIOS if s.id == "S1")
        with patch("dataprism.scenarios.compare_groups", fake_comparison):
            s0 = run_scenario(raw, typed, config, s0_scenario)
            s1 = run_scenario(raw, typed, config, s1_scenario)
        self.assertEqual(s0.comparison.difference, s1.comparison.difference)
        self.assertLess(len(s1.processed_df), len(s0.processed_df))

    def test_s2_drops_duplicates_then_invalid_then_filters_iqr(self):
        raw = pd.DataFrame(
            {
                "group": ["A", "A", "A", "A", "A", "A", "B", "B", "B", "B", "B", "B"],
                "score": ["40", "40", "40", "40", "40", "1000", "50", "50", "50", "50", "50", "50"],
                "id": [f"id-{number}" for number in range(1, 13)],
            },
            index=pd.Index(range(1, 13), name="row_id"),
        )
        typed = raw.copy()
        typed["score"] = pd.to_numeric(typed["score"], errors="coerce")

        scenario = next(s for s in PRESET_SCENARIOS if s.id == "S2")
        config = AnalysisConfig("group", "score", "A", "B", min_group_n=2)
        with patch("dataprism.scenarios.compare_groups", fake_comparison):
            result = run_scenario(raw, typed, config, scenario)

        iqr_audit = next(
            step for step in result.audit if step.operation == "filter_iqr"
        )
        self.assertEqual(iqr_audit.status, "applied")
        self.assertIn(6, iqr_audit.removed_row_ids)
        self.assertLess(result.comparison.difference, 0)

    def test_s2_skips_iqr_for_iqr_zero(self):
        raw = pd.DataFrame(
            {"group": ["A"] * 4 + ["B"] * 4, "score": [10, 10, 10, 10, 20, 20, 20, 20]},
            index=pd.Index(range(1, 9), name="row_id"),
        )
        typed = raw.copy()
        scenario = next(s for s in PRESET_SCENARIOS if s.id == "S2")
        config = AnalysisConfig("group", "score", "A", "B", min_group_n=2)
        with patch("dataprism.scenarios.compare_groups", fake_comparison):
            result = run_scenario(raw, typed, config, scenario)

        iqr_audit = next(
            step for step in result.audit if step.operation == "filter_iqr"
        )
        self.assertEqual(iqr_audit.status, "skipped")

    def test_s3_imputes_with_global_median_and_records_changes(self):
        raw = pd.DataFrame(
            {
                "group": ["A", "A", "B", "B"],
                "score": ["10", "", "20", "30"],
            },
            index=pd.Index([1, 2, 3, 4], name="row_id"),
        )
        typed = raw.copy()
        typed["score"] = pd.to_numeric(typed["score"], errors="coerce")
        scenario = next(s for s in PRESET_SCENARIOS if s.id == "S3")
        with patch("dataprism.scenarios.compare_groups", fake_comparison):
            result = run_scenario(raw, typed, self.config, scenario)

        impute = next(
            step for step in result.audit if step.operation == "impute_median"
        )
        self.assertEqual(impute.status, "applied")
        self.assertEqual(impute.parameters["value"], 20.0)
        self.assertEqual(impute.changes[0].row_id, 2)
        self.assertEqual(impute.changes[0].after, 20.0)

    def test_s3_skips_imputation_when_all_targets_are_invalid(self):
        raw = pd.DataFrame(
            {"group": ["A", "A", "B", "B"], "score": ["", "unknown", "inf", "-inf"]},
            index=pd.Index([1, 2, 3, 4], name="row_id"),
        )
        typed = raw.copy()
        typed["score"] = pd.to_numeric(typed["score"], errors="coerce")
        typed["score"] = typed["score"].replace([float("inf"), float("-inf")], pd.NA)
        scenario = next(s for s in PRESET_SCENARIOS if s.id == "S3")
        with patch("dataprism.scenarios.compare_groups", fake_comparison):
            result = run_scenario(raw, typed, self.config, scenario)

        impute = next(
            step for step in result.audit if step.operation == "impute_median"
        )
        self.assertEqual(impute.status, "skipped")
        self.assertEqual(impute.parameters["count"], 0)
        self.assertEqual(result.comparison.status, "insufficient_data")

    def test_scenario_does_not_modify_inputs(self):
        raw_before = self.raw.copy(deep=True)
        typed_before = self.typed.copy(deep=True)
        self.run_scenario("S3")
        pd.testing.assert_frame_equal(self.raw, raw_before)
        pd.testing.assert_frame_equal(self.typed, typed_before)


if __name__ == "__main__":
    unittest.main()
