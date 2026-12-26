from __future__ import annotations

import math
import unittest

import pandas as pd

from dataprism.models import AnalysisConfig, ConfigurationError
from dataprism.statistics import compare_groups


class StatisticsTests(unittest.TestCase):
    def setUp(self):
        self.config = AnalysisConfig(
            group_col="group",
            value_col="score",
            group_a="A",
            group_b="B",
            min_group_n=5,
            zero_tolerance=1e-9,
        )

    def test_hand_calculation_and_sample_statistics(self):
        df = pd.DataFrame(
            {
                "group": ["A", "A", "A", "B", "B", "B"],
                "score": [10, 20, 30, 5, 15, 25],
            },
            index=pd.Index([1, 2, 3, 4, 5, 6], name="row_id"),
        )
        result = compare_groups(df, self.config)

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.a.valid_n, 3)
        self.assertEqual(result.b.valid_n, 3)
        self.assertEqual(result.a.mean, 20.0)
        self.assertEqual(result.b.mean, 15.0)
        self.assertEqual(result.a.median, 20.0)
        self.assertEqual(result.a.std, 10.0)
        self.assertEqual(result.difference, 5.0)
        self.assertEqual(result.direction, "a_higher")
        self.assertTrue(result.low_sample)

    def test_n_one_std_is_none_and_zero_direction_is_approximate(self):
        df = pd.DataFrame(
            {"group": ["A", "B"], "score": [1.0, 1.0]},
            index=pd.Index([1, 2], name="row_id"),
        )
        config = AnalysisConfig(
            group_col="group",
            value_col="score",
            group_a="A",
            group_b="B",
            min_group_n=1,
        )
        result = compare_groups(df, config)

        self.assertEqual(result.status, "ok")
        self.assertIsNone(result.a.std)
        self.assertIsNone(result.b.std)
        self.assertEqual(result.direction, "approximately_equal")
        self.assertFalse(result.low_sample)

    def test_missing_and_infinite_values_are_excluded(self):
        df = pd.DataFrame(
            {
                "group": ["A", "A", "A", "B", "B", "B"],
                "score": [10.0, float("nan"), float("inf"), 5.0, 7.0, None],
            },
            index=pd.Index([1, 2, 3, 4, 5, 6], name="row_id"),
        )
        result = compare_groups(df, self.config)

        self.assertEqual(result.a.total_rows, 3)
        self.assertEqual(result.a.valid_n, 1)
        self.assertEqual(result.b.valid_n, 2)
        self.assertEqual(result.status, "ok")

    def test_missing_one_group_is_incalculable(self):
        df = pd.DataFrame(
            {
                "group": ["A", "A", "C"],
                "score": [10.0, 20.0, 30.0],
            },
            index=pd.Index([1, 2, 3], name="row_id"),
        )
        result = compare_groups(df, self.config)

        self.assertEqual(result.status, "insufficient_data")
        self.assertIsNone(result.difference)
        self.assertIsNone(result.direction)
        self.assertTrue(result.low_sample)

    def test_negative_and_positive_tolerance_directions(self):
        df = pd.DataFrame(
            {
                "group": ["A", "A", "B", "B"],
                "score": [4.0, 4.0, 5.0, 5.0],
            },
            index=pd.Index([1, 2, 3, 4], name="row_id"),
        )
        config = AnalysisConfig(
            "group", "score", "A", "B",
            min_group_n=1,
            zero_tolerance=0.5,
        )
        result = compare_groups(df, config)
        self.assertEqual(result.direction, "b_higher")

    def test_invalid_config_is_rejected(self):
        df = pd.DataFrame({"group": ["A"], "score": [1.0]})
        with self.assertRaises(ConfigurationError):
            compare_groups(df, AnalysisConfig("missing", "score", "A", "B"))
        with self.assertRaises(ConfigurationError):
            compare_groups(df, AnalysisConfig("group", "score", "A", "A"))


if __name__ == "__main__":
    unittest.main()
