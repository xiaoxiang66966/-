from __future__ import annotations

import unittest

import pandas as pd

from dataprism.models import AnalysisConfig
from dataprism.stratification import analyze_strata


class StratificationTests(unittest.TestCase):
    def test_simpson_reversal_with_matched_overall(self):
        df = pd.DataFrame(
            {
                "group": (
                    ["A"] * 10 + ["B"] * 90
                    + ["A"] * 90 + ["B"] * 10
                ),
                "score": (
                    [70.0] * 10 + [75.0] * 90
                    + [90.0] * 90 + [95.0] * 10
                ),
                "grade": ["1"] * 100 + ["2"] * 100,
            },
            index=pd.Index(range(1, 201), name="row_id"),
        )
        config = AnalysisConfig(
            group_col="group",
            value_col="score",
            group_a="A",
            group_b="B",
            stratum_col="grade",
            min_group_n=5,
        )
        result = analyze_strata(df, config, "S0")

        self.assertEqual(result.overall.difference, 88.0 - 77.0)
        self.assertEqual(result.matched_overall.difference, 88.0 - 77.0)
        self.assertTrue(result.complete_reversal)
        for stratum in result.strata:
            self.assertEqual(stratum.comparison.difference, -5.0)

    def test_missing_stratum_uses_matched_overall_and_records_row_ids(self):
        df = pd.DataFrame(
            {
                "group": ["A", "A", "B", "B", "A", "B"],
                "score": [10.0, 20.0, 5.0, 15.0, 30.0, 25.0],
                "grade": ["1", "1", "1", "1", None, None],
            },
            index=pd.Index([1, 2, 3, 4, 5, 6], name="row_id"),
        )
        config = AnalysisConfig(
            "group", "score", "A", "B",
            stratum_col="grade",
            min_group_n=1,
        )
        result = analyze_strata(df, config, "S0")

        self.assertEqual(result.excluded_missing_row_ids, [5, 6])
        self.assertEqual(result.overall.difference, 5.0)
        self.assertEqual(result.matched_overall.difference, 5.0)

    def test_missing_group_in_stratum_does_not_trigger_complete_reversal(self):
        df = pd.DataFrame(
            {
                "group": ["A", "A", "B", "B", "A"],
                "score": [10.0, 20.0, 5.0, 15.0, 30.0],
                "grade": ["1", "1", "1", "1", "2"],
            },
            index=pd.Index([1, 2, 3, 4, 5], name="row_id"),
        )
        config = AnalysisConfig(
            "group", "score", "A", "B",
            stratum_col="grade",
            min_group_n=1,
        )
        result = analyze_strata(df, config, "S0")

        self.assertFalse(result.complete_reversal)
        missing_group = next(
            stratum for stratum in result.strata
            if stratum.label == "2"
        )
        self.assertEqual(
            missing_group.comparison.status,
            "insufficient_data",
        )

    def test_stratum_shares_sum_to_one_for_each_group(self):
        df = pd.DataFrame(
            {
                "group": ["A", "A", "A", "B", "B", "B"],
                "score": [10.0, 20.0, 30.0, 15.0, 25.0, 35.0],
                "grade": ["1", "1", "2", "1", "1", "2"],
            },
            index=pd.Index([1, 2, 3, 4, 5, 6], name="row_id"),
        )
        config = AnalysisConfig(
            "group", "score", "A", "B",
            stratum_col="grade",
            min_group_n=1,
        )
        result = analyze_strata(df, config, "S0")

        self.assertAlmostEqual(
            sum(stratum.a_share for stratum in result.strata),
            1.0,
        )
        self.assertAlmostEqual(
            sum(stratum.b_share for stratum in result.strata),
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
