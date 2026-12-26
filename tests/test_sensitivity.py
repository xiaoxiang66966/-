from __future__ import annotations

import unittest

from dataprism.models import (
    AnalysisConfig,
    ConfigurationError,
    GroupComparison,
    GroupSummary,
    PRESET_SCENARIOS,
    ScenarioResult,
)
from dataprism.sensitivity import summarize_sensitivity


def result(scenario_id: str, difference: float | None, low_sample: bool = False):
    scenario = next(
        scenario
        for scenario in PRESET_SCENARIOS
        if scenario.id == scenario_id
    )
    if difference is None:
        status = "insufficient_data"
        reason = "任一组没有有效目标值"
    else:
        status = "ok"
        reason = None
    comparison = GroupComparison(
        status=status,
        reason=reason,
        a=GroupSummary(scenario_id + "-A", 5, 5, 10.0, 10.0, 1.0),
        b=GroupSummary(scenario_id + "-B", 5, 5, 10.0, 10.0, 1.0),
        difference=difference,
        direction="a_higher" if difference and difference > 0 else "b_higher",
        low_sample=low_sample,
    )
    return ScenarioResult(
        scenario=scenario,
        processed_df=None,
        audit=[],
        comparison=comparison,
    )


class SensitivityTests(unittest.TestCase):
    def test_direction_reversal_and_baseline_reversal(self):
        summary = summarize_sensitivity(
            [
                result("S0", 10.0),
                result("S1", 10.0),
                result("S2", -5.0),
                result("S3", 2.0),
            ],
            1e-9,
        )
        self.assertTrue(summary.direction_reversed)
        self.assertEqual(summary.reversed_vs_baseline_ids, ["S2"])
        self.assertEqual(summary.difference_min, -5.0)
        self.assertEqual(summary.difference_max, 10.0)

    def test_low_sample_is_calculable_but_reported_separately(self):
        summary = summarize_sensitivity([result("S0", 3.0, True)], 0.0)
        self.assertEqual(summary.calculable_ids, ["S0"])
        self.assertEqual(summary.low_sample_ids, ["S0"])

    def test_duplicate_scenario_ids_are_rejected(self):
        with self.assertRaises(ConfigurationError):
            summarize_sensitivity([result("S0", 1.0), result("S0", 2.0)], 0.0)

    def test_invalid_and_non_finite_results_are_incalculable(self):
        summary = summarize_sensitivity(
            [result("S0", None), result("S1", float("inf"))],
            1e-9,
        )
        self.assertEqual(summary.calculable_ids, [])
        self.assertEqual(summary.incalculable_ids, ["S0", "S1"])
        self.assertIsNone(summary.difference_min)
        self.assertIsNone(summary.difference_max)

    def test_zero_baseline_does_not_generate_relative_reversal(self):
        summary = summarize_sensitivity(
            [result("S0", 0.0), result("S2", -5.0)],
            1e-9,
        )
        self.assertFalse(summary.direction_reversed)
        self.assertEqual(summary.reversed_vs_baseline_ids, [])

    def test_tolerance_must_be_finite_and_non_negative(self):
        for tolerance in (-1.0, float("inf"), float("nan"), "bad"):
            with self.subTest(tolerance=tolerance):
                with self.assertRaises(ConfigurationError):
                    summarize_sensitivity([], tolerance)


if __name__ == "__main__":
    unittest.main()
