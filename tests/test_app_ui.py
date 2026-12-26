from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataprism.models import (
    AnalysisConfig,
    ColumnSpec,
    CsvOptions,
    GroupComparison,
    GroupSummary,
    ScenarioResult,
    ScenarioSpec,
)

import app


class StateKeyTests(unittest.TestCase):
    def setUp(self):
        self.options = CsvOptions(encoding="utf-8", missing_tokens=("NA",))
        self.schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric", 0.0, 100.0),
        ]
        self.config = AnalysisConfig(
            group_col="group",
            value_col="score",
            group_a="A",
            group_b="B",
            stratum_col=None,
        )
        self.scenario_ids = ["S0", "S1", "S2", "S3"]

    def compute(self, **overrides):
        arguments = {
            "file_sha256": "a" * 64,
            "csv_options": self.options,
            "schema": self.schema,
            "config": self.config,
            "scenario_ids": self.scenario_ids,
        }
        arguments.update(overrides)
        return app.compute_state_key(**arguments)

    def test_deterministic(self):
        self.assertEqual(self.compute(), self.compute())

    def test_missing_token_order_is_irrelevant(self):
        first = CsvOptions(encoding="utf-8", missing_tokens=("NA", "?"))
        second = CsvOptions(encoding="utf-8", missing_tokens=("?", "NA"))
        self.assertEqual(
            self.compute(csv_options=first),
            self.compute(csv_options=second),
        )

    def test_config_change_invalidates(self):
        changed = AnalysisConfig(
            group_col="group",
            value_col="score",
            group_a="A",
            group_b="B",
            min_group_n=10,
        )
        self.assertNotEqual(self.compute(), self.compute(config=changed))

    def test_schema_change_invalidates(self):
        changed = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric", 0.0, 120.0),
        ]
        self.assertNotEqual(self.compute(), self.compute(schema=changed))

    def test_scenario_selection_invalidates(self):
        self.assertNotEqual(self.compute(), self.compute(scenario_ids=["S0", "S2"]))

    def test_file_and_options_invalidate(self):
        self.assertNotEqual(self.compute(), self.compute(file_sha256="b" * 64))
        changed_options = CsvOptions(encoding="gb18030", missing_tokens=("NA",))
        self.assertNotEqual(self.compute(), self.compute(csv_options=changed_options))

    def test_app_version_participates(self):
        self.assertNotEqual(
            self.compute(app_version="0.0.9"),
            self.compute(app_version="0.1.0"),
        )


class SuggestConfigTests(unittest.TestCase):
    def test_prefers_two_level_group_and_measure_value(self):
        df = pd.DataFrame(
            {
                "group": ["A", "B", "A", "B"],
                "score": [10.0, 20.0, 30.0, 40.0],
                "age": [18, 19, 18, 19],
                "species": ["x", "y", "x", "y"],
            },
            index=pd.Index([1, 2, 3, 4], name="row_id"),
        )
        schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
            ColumnSpec("age", "numeric"),
            ColumnSpec("species", "categorical"),
        ]

        config = app.suggest_config(df, schema)

        self.assertIsNotNone(config)
        assert config is not None
        self.assertEqual(config.group_col, "group")
        self.assertEqual(
            sorted([config.group_a, config.group_b]), ["A", "B"]
        )
        self.assertEqual(config.value_col, "score")
        self.assertEqual(config.stratum_col, "species")

    def test_returns_none_without_numeric_or_group(self):
        schema = [ColumnSpec("group", "categorical"), ColumnSpec("note", "ignore")]
        df = pd.DataFrame(
            {"group": ["A", "B"], "note": ["x", "y"]},
            index=pd.Index([1, 2], name="row_id"),
        )
        self.assertIsNone(app.suggest_config(df, schema))

        numeric_only = pd.DataFrame(
            {"score": [1.0, 2.0]}, index=pd.Index([1, 2], name="row_id")
        )
        self.assertIsNone(app.suggest_config(numeric_only, [ColumnSpec("score", "numeric")]))


class DisplayHelperTests(unittest.TestCase):
    def test_direction_text(self):
        self.assertEqual(app.direction_text("a_higher"), "A 较高")
        self.assertEqual(app.direction_text("b_higher"), "B 较高")
        self.assertEqual(app.direction_text("approximately_equal"), "近似相同")
        self.assertEqual(app.direction_text(None), "—")

    def test_kind_label_mapping_is_bijective(self):
        self.assertEqual(
            set(app.KIND_LABELS),
            {"numeric", "categorical", "datetime", "id", "ignore"},
        )
        for kind, label in app.KIND_LABELS.items():
            self.assertEqual(app.LABEL_TO_KIND[label], kind)

    def test_comparison_rows_include_status_and_direction(self):
        summary_a = GroupSummary("A", 3, 3, 20.0, 20.0, 10.0)
        summary_b = GroupSummary("B", 3, 3, 15.0, 15.0, 10.0)
        comparison = GroupComparison(
            status="ok",
            reason=None,
            a=summary_a,
            b=summary_b,
            difference=5.0,
            direction="a_higher",
            low_sample=True,
        )
        result = ScenarioResult(
            scenario=ScenarioSpec("S0", "基准方案"),
            processed_df=pd.DataFrame(),
            audit=[],
            comparison=comparison,
        )

        rows = app.comparison_rows([result])

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["方案"], "S0 基准方案")
        self.assertEqual(rows[0]["状态"], "可计算")
        self.assertEqual(rows[0]["方向"], "A 较高")
        self.assertEqual(rows[0]["低样本"], "是")
        self.assertAlmostEqual(rows[0]["均值差（A−B）"], 5.0)


if __name__ == "__main__":
    unittest.main()
