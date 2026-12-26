"""Tests for dataprism.quality.inspect_dataset: six rules, denominators, skips and parameters."""
from __future__ import annotations

import json
import unittest

import pandas as pd

from dataprism.io import load_csv
from dataprism.models import ColumnSpec, ConfigurationError, CsvOptions
from dataprism.quality import inspect_dataset
from dataprism.schema import apply_schema

ANY = object()


def _raw_frame(records: dict[str, list]) -> pd.DataFrame:
    length = len(next(iter(records.values())))
    for column, values in records.items():
        if len(values) != length:
            raise AssertionError(f"fixture column {column!r} has inconsistent length")
    return pd.DataFrame(
        records, index=pd.Index(range(1, length + 1), name="row_id")
    )


def _run(records, schema):
    raw = _raw_frame(records)
    typed, conversion = apply_schema(raw, schema)
    issues = inspect_dataset(raw, typed, schema)
    return raw, typed, conversion, issues


def _run_csv(text, schema, options=None):
    loaded = load_csv(
        text.encode("utf-8"), "quality.csv", options if options is not None else CsvOptions()
    )
    typed, conversion = apply_schema(loaded.raw_df, schema)
    issues = inspect_dataset(loaded.raw_df, typed, schema)
    return loaded.raw_df, typed, conversion, issues


def _find(issues, rule_id, column=ANY):
    matches = [
        issue
        for issue in issues
        if issue.rule_id == rule_id and (column is ANY or issue.column == column)
    ]
    if len(matches) != 1:
        found = [(issue.rule_id, issue.column) for issue in issues]
        raise AssertionError(
            f"expected exactly one {rule_id!r}/{column!r} issue, found {len(matches)} in {found}"
        )
    return matches[0]


def _rule_ids(issues):
    return [issue.rule_id for issue in issues]


class MissingTests(unittest.TestCase):
    def test_missing_issue_for_every_column_including_zero_missing(self):
        schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
            ColumnSpec("note", "categorical"),
            ColumnSpec("record_id", "id"),
        ]
        raw, typed, conversion, issues = _run(
            {
                "group": ["A", "A", "B", "B"],
                "score": ["10", "", "  ", "20"],
                "note": ["hello", pd.NA, "world", pd.NA],
                "record_id": ["001", "002", "003", "004"],
            },
            schema,
        )
        missing = [issue for issue in issues if issue.rule_id == "missing"]
        self.assertEqual([issue.column for issue in missing], ["group", "score", "note", "record_id"])
        self.assertEqual(_rule_ids(issues)[:4], ["missing"] * 4)

        group = _find(issues, "missing", "group")
        self.assertEqual(group.count, 0)
        self.assertEqual(group.denominator, 4)
        self.assertEqual(group.row_ids, [])
        self.assertEqual(group.severity, "info")
        self.assertEqual(group.parameters["ratio"], 0.0)
        self.assertEqual(group.parameters["missing_count"], 0)

        score = _find(issues, "missing", "score")
        self.assertEqual(score.count, 2)
        self.assertEqual(score.denominator, 4)
        self.assertEqual(score.row_ids, [2, 3])
        self.assertEqual(score.severity, "warning")
        self.assertAlmostEqual(score.parameters["ratio"], 0.5)

        note = _find(issues, "missing", "note")
        self.assertEqual(note.count, 2)
        self.assertEqual(note.row_ids, [2, 4])

        record_id = _find(issues, "missing", "record_id")
        self.assertEqual(record_id.count, 0)
        self.assertEqual(record_id.row_ids, [])

    def test_missing_uses_normalised_missing_tokens_and_default_preserves_NA(self):
        schema = [ColumnSpec("label", "categorical")]
        text = "label\nNA\nna\nN/A\nNA\n?\n"
        raw, typed, conversion, default_issues = _run_csv(text, schema)
        default_missing = _find(default_issues, "missing", "label")
        # "NA" / "?" / "N/A" are ordinary category text unless configured as tokens.
        self.assertEqual(default_missing.count, 0)
        self.assertEqual(default_missing.row_ids, [])
        self.assertEqual(default_missing.denominator, 5)

        raw2, typed2, conversion2, token_issues = _run_csv(
            text, schema, CsvOptions(missing_tokens=("NA", "?"))
        )
        token_missing = _find(token_issues, "missing", "label")
        self.assertEqual(token_missing.count, 3)
        self.assertEqual(token_missing.row_ids, [1, 4, 5])
        self.assertEqual(token_missing.denominator, 5)


class DuplicateRowTests(unittest.TestCase):
    def test_duplicate_row_ignores_index_and_lists_later_duplicates_only(self):
        schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
            ColumnSpec("note", "categorical"),
        ]
        raw, typed, conversion, issues = _run(
            {
                "group": ["A", "A", "A", "B", "A"],
                "score": ["10", "10", "10", "20", "10"],
                "note": ["x", "x", "y", "x", "x"],
            },
            schema,
        )
        issue = _find(issues, "duplicate_row")
        self.assertIsNone(issue.column)
        self.assertEqual(issue.count, 2)
        self.assertEqual(issue.denominator, 5)
        self.assertEqual(issue.row_ids, [2, 5])  # first occurrence row 1 is kept
        self.assertEqual(issue.severity, "warning")
        self.assertAlmostEqual(issue.parameters["ratio"], 0.4)
        self.assertEqual(issue.parameters["duplicate_count"], 2)
        self.assertEqual(issue.parameters["deletable_count"], 2)
        self.assertEqual(issue.parameters["keep"], "first")

    def test_duplicate_row_ignores_index_labels(self):
        raw = pd.DataFrame(
            {"score": ["10", "10", "20"]},
            index=pd.Index([3, 9, 12], name="row_id"),
        )
        typed, _ = apply_schema(raw, [ColumnSpec("score", "numeric")])
        issues = inspect_dataset(raw, typed, [ColumnSpec("score", "numeric")])
        issue = _find(issues, "duplicate_row")
        self.assertEqual(issue.row_ids, [9])
        self.assertEqual(issue.count, 1)
        self.assertEqual(issue.denominator, 3)

    def test_duplicate_row_detects_all_missing_rows_as_identical(self):
        raw, typed, conversion, issues = _run_csv(
            "a,b\n,\n,\n1,2\n",
            [ColumnSpec("a", "categorical"), ColumnSpec("b", "categorical")],
        )
        issue = _find(issues, "duplicate_row")
        self.assertEqual(issue.count, 1)
        self.assertEqual(issue.row_ids, [2])
        self.assertEqual(issue.denominator, 3)

    def test_duplicate_row_compares_raw_cells_not_typed_values(self):
        # "10" and "10.0" both type to 10.0 but are different raw rows.
        raw, typed, conversion, issues = _run_csv(
            "group,score\nA,10\nA,10.0\n",
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric")],
        )
        self.assertEqual(typed["score"].tolist(), [10.0, 10.0])
        issue = _find(issues, "duplicate_row")
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.row_ids, [])
        self.assertEqual(issue.severity, "info")


class DuplicateKeyTests(unittest.TestCase):
    def test_duplicate_key_lists_all_participants_and_excludes_missing_ids(self):
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
        ]
        raw, typed, conversion, issues = _run(
            {
                "record_id": ["A1", "A2", "A1", pd.NA, "A2", "B1", "A1"],
                "group": ["A", "A", "B", "A", "B", "A", "B"],
                "score": ["10", "20", "30", "40", "50", "60", "70"],
            },
            schema,
        )
        issue = _find(issues, "duplicate_key", "record_id")
        self.assertEqual(issue.severity, "warning")
        self.assertEqual(issue.count, 5)
        self.assertEqual(issue.denominator, 6)  # six non-missing IDs
        self.assertEqual(issue.row_ids, [1, 2, 3, 5, 7])  # includes first occurrences
        self.assertNotIn(4, issue.row_ids)
        self.assertEqual(issue.parameters["duplicate_groups"], 2)
        self.assertEqual(issue.parameters["duplicate_record_count"], 5)
        self.assertEqual(issue.parameters["non_missing_count"], 6)
        self.assertEqual(issue.parameters["total_rows"], 7)
        self.assertAlmostEqual(issue.parameters["ratio"], 5 / 6)
        self.assertFalse(issue.parameters["skipped"])
        self.assertIsNone(issue.parameters["reason"])

    def test_duplicate_key_uses_trimmed_typed_ids_and_keeps_leading_zeros(self):
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
        ]
        raw, typed, conversion, issues = _run(
            {
                "record_id": [" A1 ", "A1", "01", "001"],
                "group": ["A", "B", "A", "B"],
                "score": ["10", "20", "30", "40"],
            },
            schema,
        )
        issue = _find(issues, "duplicate_key", "record_id")
        # " A1 " and "A1" are the same canonical ID; "01" and "001" stay distinct.
        self.assertEqual(issue.row_ids, [1, 2])
        self.assertEqual(issue.count, 2)
        self.assertEqual(issue.denominator, 4)
        self.assertEqual(issue.parameters["duplicate_groups"], 1)

    def test_every_id_column_is_checked_separately(self):
        schema = [
            ColumnSpec("id_a", "id"),
            ColumnSpec("id_b", "id"),
            ColumnSpec("score", "numeric"),
        ]
        raw, typed, conversion, issues = _run(
            {
                "id_a": ["1", "1", "2"],
                "id_b": ["x", "y", "x"],
                "score": ["10", "20", "30"],
            },
            schema,
        )
        key_issues = [issue for issue in issues if issue.rule_id == "duplicate_key"]
        self.assertEqual([issue.column for issue in key_issues], ["id_a", "id_b"])
        self.assertEqual(key_issues[0].row_ids, [1, 2])
        self.assertEqual(key_issues[0].denominator, 3)
        self.assertEqual(key_issues[1].row_ids, [1, 3])
        self.assertEqual(key_issues[1].denominator, 3)

    def test_duplicate_key_skipped_info_when_no_id_columns(self):
        schema = [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric")]
        raw, typed, conversion, issues = _run(
            {"group": ["A", "B"], "score": ["10", "20"]}, schema
        )
        key_issues = [issue for issue in issues if issue.rule_id == "duplicate_key"]
        self.assertEqual(len(key_issues), 1)
        issue = key_issues[0]
        self.assertIsNone(issue.column)
        self.assertEqual(issue.severity, "info")
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.denominator, 0)
        self.assertEqual(issue.row_ids, [])
        self.assertIs(issue.parameters["skipped"], True)
        self.assertTrue(issue.parameters["reason"])
        self.assertIsNone(issue.parameters["ratio"])
        self.assertEqual(issue.parameters["id_columns"], [])

    def test_duplicate_key_all_missing_id_column_has_zero_denominator(self):
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
        ]
        raw, typed, conversion, issues = _run(
            {
                "record_id": [pd.NA, "", "   "],
                "group": ["A", "B", "A"],
                "score": ["10", "20", "30"],
            },
            schema,
        )
        issue = _find(issues, "duplicate_key", "record_id")
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.denominator, 0)
        self.assertEqual(issue.row_ids, [])
        self.assertEqual(issue.severity, "info")
        # The rule was executed for the ID column; only the ratio is not
        # computable because there are no non-missing IDs.
        self.assertIs(issue.parameters["skipped"], False)
        self.assertIsNone(issue.parameters["reason"])
        self.assertIsNone(issue.parameters["ratio"])
        self.assertEqual(issue.parameters["non_missing_count"], 0)
        self.assertIn("分母为 0", issue.message)


class IqrTests(unittest.TestCase):
    def _single_numeric(self, values, minimum=None, maximum=None):
        spec = ColumnSpec("score", "numeric", minimum, maximum)
        return _run({"score": values}, [spec])

    def test_iqr_uses_linear_quantiles_and_flags_strict_outliers(self):
        raw, typed, conversion, issues = self._single_numeric(
            ["1", "2", "3", "4", "5", "100"]
        )
        issue = _find(issues, "iqr_candidate", "score")
        self.assertFalse(issue.parameters["skipped"])
        self.assertEqual(issue.parameters["n"], 6)
        self.assertEqual(issue.parameters["q1"], 2.25)
        self.assertEqual(issue.parameters["q3"], 4.75)
        self.assertEqual(issue.parameters["iqr"], 2.5)
        self.assertEqual(issue.parameters["lower"], -1.5)
        self.assertEqual(issue.parameters["upper"], 8.5)
        self.assertEqual(issue.parameters["multiplier"], 1.5)
        self.assertEqual(issue.count, 1)
        self.assertEqual(issue.denominator, 6)
        self.assertEqual(issue.row_ids, [6])
        self.assertEqual(issue.severity, "warning")
        self.assertAlmostEqual(issue.parameters["ratio"], 1 / 6)
        self.assertEqual(issue.parameters["candidate_count"], 1)

    def test_iqr_flags_both_low_and_high_outliers_in_row_order(self):
        raw, typed, conversion, issues = self._single_numeric(
            ["1", "2", "3", "4", "5", "100", "-100"]
        )
        issue = _find(issues, "iqr_candidate", "score")
        self.assertEqual(issue.parameters["q1"], 1.5)
        self.assertEqual(issue.parameters["q3"], 4.5)
        self.assertEqual(issue.parameters["iqr"], 3.0)
        self.assertEqual(issue.parameters["lower"], -3.0)
        self.assertEqual(issue.parameters["upper"], 9.0)
        self.assertEqual(issue.row_ids, [6, 7])
        self.assertEqual(issue.count, 2)
        self.assertEqual(issue.denominator, 7)

    def test_values_exactly_on_iqr_bounds_are_kept_but_strict_violations_flagged(self):
        # n=5: Q1=10, Q3=20, IQR=10, bounds [-5, 35]; both endpoints sit on bounds.
        _, _, _, issues = self._single_numeric(["-5", "10", "15", "20", "35"])
        boundary = _find(issues, "iqr_candidate", "score")
        self.assertFalse(boundary.parameters["skipped"])
        self.assertEqual(boundary.count, 0)
        self.assertEqual(boundary.row_ids, [])
        self.assertEqual(boundary.severity, "info")
        self.assertEqual(boundary.parameters["lower"], -5.0)
        self.assertEqual(boundary.parameters["upper"], 35.0)

        _, _, _, low_issues = self._single_numeric(["-5.0001", "10", "15", "20", "35"])
        low = _find(low_issues, "iqr_candidate", "score")
        self.assertEqual(low.row_ids, [1])
        self.assertEqual(low.count, 1)
        self.assertEqual(low.parameters["lower"], -5.0)

        _, _, _, high_issues = self._single_numeric(["-5", "10", "15", "20", "35.0001"])
        high = _find(high_issues, "iqr_candidate", "score")
        self.assertEqual(high.row_ids, [5])
        self.assertEqual(high.count, 1)

    def test_iqr_skipped_when_fewer_than_four_valid_values(self):
        raw, typed, conversion, issues = self._single_numeric(["1", "2", "3", "bad", ""])
        issue = _find(issues, "iqr_candidate", "score")
        self.assertIs(issue.parameters["skipped"], True)
        self.assertEqual(issue.severity, "info")
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.denominator, 3)  # finite valid values only
        self.assertEqual(issue.parameters["n"], 3)
        self.assertEqual(issue.row_ids, [])
        self.assertTrue(issue.parameters["reason"])
        self.assertIn("4", issue.parameters["reason"])
        self.assertIsNone(issue.parameters["q1"])
        self.assertIsNone(issue.parameters["q3"])
        self.assertIsNone(issue.parameters["iqr"])
        self.assertIsNone(issue.parameters["lower"])
        self.assertIsNone(issue.parameters["upper"])
        self.assertEqual(issue.parameters["multiplier"], 1.5)
        self.assertEqual(issue.parameters["ratio"], 0.0)
        self.assertEqual(issue.parameters["candidate_count"], 0)

    def test_iqr_all_missing_numeric_column_has_zero_denominator(self):
        raw, typed, conversion, issues = self._single_numeric([pd.NA, "", "   "])
        issue = _find(issues, "iqr_candidate", "score")
        self.assertIs(issue.parameters["skipped"], True)
        self.assertEqual(issue.severity, "info")
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.denominator, 0)
        self.assertEqual(issue.parameters["n"], 0)
        self.assertIsNone(issue.parameters["ratio"])
        self.assertEqual(issue.row_ids, [])
        self.assertTrue(issue.parameters["reason"])

    def test_iqr_runs_with_exactly_four_valid_values(self):
        raw, typed, conversion, issues = self._single_numeric(["1", "2", "3", "4"])
        issue = _find(issues, "iqr_candidate", "score")
        self.assertIs(issue.parameters["skipped"], False)
        self.assertEqual(issue.parameters["n"], 4)
        self.assertEqual(issue.parameters["q1"], 1.75)
        self.assertEqual(issue.parameters["q3"], 3.25)
        self.assertEqual(issue.parameters["lower"], -0.5)
        self.assertEqual(issue.parameters["upper"], 5.5)
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.severity, "info")
        self.assertEqual(issue.denominator, 4)

    def test_iqr_skipped_when_iqr_is_zero(self):
        # [5,5,5,5,5,100]: Q1=Q3=5 -> IQR=0; the extreme value is NOT flagged.
        _, _, _, issues = self._single_numeric(["5", "5", "5", "5", "5", "100"])
        issue = _find(issues, "iqr_candidate", "score")
        self.assertIs(issue.parameters["skipped"], True)
        self.assertEqual(issue.severity, "info")
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.row_ids, [])
        self.assertEqual(issue.denominator, 6)
        self.assertEqual(issue.parameters["n"], 6)
        self.assertEqual(issue.parameters["q1"], 5.0)
        self.assertEqual(issue.parameters["q3"], 5.0)
        self.assertEqual(issue.parameters["iqr"], 0.0)
        self.assertTrue(issue.parameters["reason"])
        self.assertIn("IQR", issue.parameters["reason"])

    def test_iqr_does_not_skip_a_two_group_split_with_nonzero_iqr(self):
        _, _, _, issues = self._single_numeric(
            ["10", "10", "10", "10", "20", "20", "20", "20"]
        )
        issue = _find(issues, "iqr_candidate", "score")
        self.assertIs(issue.parameters["skipped"], False)
        self.assertEqual(issue.parameters["n"], 8)
        self.assertEqual(issue.parameters["q1"], 10.0)
        self.assertEqual(issue.parameters["q3"], 20.0)
        self.assertEqual(issue.parameters["iqr"], 10.0)
        self.assertEqual(issue.count, 0)

    def test_iqr_excludes_missing_and_conversion_failures_from_denominator(self):
        raw, typed, conversion, issues = self._single_numeric(
            ["1", "2", "3", "4", "bad", ""]
        )
        issue = _find(issues, "iqr_candidate", "score")
        self.assertIs(issue.parameters["skipped"], False)
        self.assertEqual(issue.denominator, 4)
        self.assertEqual(issue.parameters["n"], 4)
        self.assertEqual(issue.parameters["q1"], 1.75)
        self.assertEqual(issue.parameters["q3"], 3.25)
        self.assertEqual(issue.count, 0)
        # conversion_failure is produced by apply_schema, never by inspect_dataset.
        self.assertEqual([item.column for item in conversion], ["score"])
        self.assertEqual(conversion[0].row_ids, [5])
        self.assertEqual(conversion[0].denominator, 5)
        self.assertNotIn("conversion_failure", _rule_ids(issues))


class CategoryDistributionTests(unittest.TestCase):
    def test_tie_order_missing_count_and_fixed_parameters(self):
        raw, typed, conversion, issues = _run(
            {
                "label": ["b", " a ", "a", "b", "c", pd.NA, "NA"],
            },
            [ColumnSpec("label", "categorical")],
        )
        issue = _find(issues, "category_distribution", "label")
        self.assertEqual(issue.severity, "info")
        self.assertEqual(issue.row_ids, [])
        self.assertEqual(issue.count, 6)
        self.assertEqual(issue.denominator, 7)
        params = issue.parameters
        self.assertEqual(
            params["categories"],
            [
                {"value": "a", "count": 2},
                {"value": "b", "count": 2},
                {"value": "NA", "count": 1},
                {"value": "c", "count": 1},
            ],
        )
        self.assertEqual(params["total_categories"], 4)
        self.assertEqual(params["missing_count"], 1)
        self.assertEqual(params["displayed_categories"], 20)
        self.assertIs(params["truncated"], False)
        self.assertEqual(params["chart_categories"], params["categories"])
        self.assertEqual(len(params["categories"]), 4)
        self.assertIn("类别", issue.message)
        # every category entry is JSON-safe and holds plain str/int
        for item in params["categories"]:
            self.assertIsInstance(item["value"], str)
            self.assertIs(type(item["count"]), int)
        json.dumps(params, ensure_ascii=False, allow_nan=False)

    def test_leading_zero_category_labels_stay_strings(self):
        _, _, _, issues = _run(
            {"label": ["01", "1", "01"]}, [ColumnSpec("label", "categorical")]
        )
        issue = _find(issues, "category_distribution", "label")
        self.assertEqual(
            issue.parameters["categories"],
            [{"value": "01", "count": 2}, {"value": "1", "count": 1}],
        )
        self.assertEqual(issue.count, 3)
        self.assertEqual(issue.denominator, 3)
        self.assertEqual(issue.parameters["missing_count"], 0)

    def test_exactly_20_categories_are_not_truncated(self):
        values = [f"c{i:02d}" for i in range(20)]
        _, _, _, issues = _run({"label": values}, [ColumnSpec("label", "categorical")])
        issue = _find(issues, "category_distribution", "label")
        params = issue.parameters
        self.assertEqual(params["total_categories"], 20)
        self.assertEqual(params["displayed_categories"], 20)
        self.assertIs(params["truncated"], False)
        self.assertEqual(len(params["categories"]), 20)
        self.assertEqual(params["chart_categories"], params["categories"])
        self.assertEqual(params["chart_categories"][0], {"value": "c00", "count": 1})
        self.assertEqual(params["chart_categories"][-1], {"value": "c19", "count": 1})
        self.assertEqual(params["missing_count"], 0)
        self.assertNotIn("其他", [item["value"] for item in params["chart_categories"]])

    def test_more_than_20_categories_returns_first_20_plus_other_but_keeps_all(self):
        values = []
        for i in range(1, 26):
            values.extend([f"cat{i:02d}"] * (26 - i))
        self.assertEqual(len(values), 325)
        _, _, _, issues = _run({"label": values}, [ColumnSpec("label", "categorical")])
        issue = _find(issues, "category_distribution", "label")
        params = issue.parameters

        self.assertEqual(issue.count, 325)
        self.assertEqual(issue.denominator, 325)
        self.assertEqual(params["missing_count"], 0)
        self.assertEqual(params["total_categories"], 25)
        self.assertEqual(params["displayed_categories"], 20)
        self.assertIs(params["truncated"], True)

        categories = params["categories"]
        self.assertEqual(len(categories), 25)  # complete data is never discarded
        self.assertEqual(categories[0], {"value": "cat01", "count": 25})
        self.assertEqual(categories[19], {"value": "cat20", "count": 6})
        self.assertEqual(categories[20], {"value": "cat21", "count": 5})
        self.assertEqual(categories[-1], {"value": "cat25", "count": 1})
        self.assertEqual(sum(item["count"] for item in categories), 325)

        chart = params["chart_categories"]
        self.assertEqual(len(chart), 21)
        self.assertEqual(chart[:20], categories[:20])
        self.assertEqual(chart[20], {"value": "其他", "count": 15})
        self.assertEqual(sum(item["count"] for item in chart), 325)

    def test_all_missing_category_column(self):
        _, _, _, issues = _run(
            {"label": [pd.NA, "", "   "]}, [ColumnSpec("label", "categorical")]
        )
        issue = _find(issues, "category_distribution", "label")
        params = issue.parameters
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.denominator, 3)
        self.assertEqual(issue.row_ids, [])
        self.assertEqual(issue.severity, "info")
        self.assertEqual(params["categories"], [])
        self.assertEqual(params["chart_categories"], [])
        self.assertEqual(params["total_categories"], 0)
        self.assertEqual(params["missing_count"], 3)
        self.assertIs(params["truncated"], False)
        self.assertEqual(params["displayed_categories"], 20)


class RangeViolationTests(unittest.TestCase):
    def test_range_violation_uses_closed_interval_and_finite_valid_values(self):
        schema = [ColumnSpec("score", "numeric", minimum=0.0, maximum=100.0)]
        raw, typed, conversion, issues = _run(
            {"score": ["-0.1", "0", "50", "100", "100.1", "bad", "", "inf"]}, schema
        )
        issue = _find(issues, "range_violation", "score")
        self.assertEqual(issue.count, 2)
        self.assertEqual(issue.denominator, 5)
        self.assertEqual(issue.row_ids, [1, 5])  # 0 and 100 are inside the closed range
        self.assertEqual(issue.severity, "warning")
        self.assertAlmostEqual(issue.parameters["ratio"], 0.4)
        params = issue.parameters
        self.assertEqual(params["minimum"], 0.0)
        self.assertEqual(params["maximum"], 100.0)
        self.assertEqual(params["n"], 5)
        self.assertEqual(params["violation_count"], 2)
        self.assertEqual(params["below_minimum_count"], 1)
        self.assertEqual(params["above_maximum_count"], 1)
        self.assertIs(params["closed_interval"], True)

        # conversion failures / missing rows are reported separately, not as range violations
        conv = conversion[0]
        self.assertEqual(conv.row_ids, [6, 8])
        self.assertEqual(_find(issues, "missing", "score").row_ids, [7])

    def test_one_sided_bounds_and_unbounded_numeric_column(self):
        schema = [
            ColumnSpec("x", "numeric", minimum=0.0),
            ColumnSpec("y", "numeric", maximum=10.0),
            ColumnSpec("z", "numeric"),
        ]
        raw, typed, conversion, issues = _run(
            {"x": ["-1", "0", "5"], "y": ["0", "10", "11"], "z": ["-999", "0", "999"]},
            schema,
        )
        range_issues = [issue for issue in issues if issue.rule_id == "range_violation"]
        self.assertEqual([issue.column for issue in range_issues], ["x", "y"])
        x, y = range_issues
        self.assertEqual(x.row_ids, [1])
        self.assertEqual(x.count, 1)
        self.assertEqual(x.parameters["minimum"], 0.0)
        self.assertIsNone(x.parameters["maximum"])
        self.assertEqual(x.parameters["below_minimum_count"], 1)
        self.assertEqual(x.parameters["above_maximum_count"], 0)
        self.assertEqual(y.row_ids, [3])
        self.assertIsNone(y.parameters["minimum"])
        self.assertEqual(y.parameters["maximum"], 10.0)
        self.assertEqual(y.parameters["below_minimum_count"], 0)
        self.assertEqual(y.parameters["above_maximum_count"], 1)

    def test_values_on_bounds_pass_and_empty_violation_is_info(self):
        schema = [ColumnSpec("score", "numeric", minimum=0.0, maximum=100.0)]
        _, _, _, issues = _run({"score": ["0", "100"]}, schema)
        issue = _find(issues, "range_violation", "score")
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.denominator, 2)
        self.assertEqual(issue.row_ids, [])
        self.assertEqual(issue.severity, "info")
        self.assertEqual(issue.parameters["ratio"], 0.0)
        self.assertEqual(issue.parameters["below_minimum_count"], 0)
        self.assertEqual(issue.parameters["above_maximum_count"], 0)

    def test_range_violation_with_zero_valid_denominator(self):
        schema = [ColumnSpec("score", "numeric", minimum=0.0, maximum=10.0)]
        _, _, conversion, issues = _run({"score": [pd.NA, "", "bad"]}, schema)
        issue = _find(issues, "range_violation", "score")
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.denominator, 0)
        self.assertEqual(issue.row_ids, [])
        self.assertEqual(issue.severity, "info")
        self.assertIsNone(issue.parameters["ratio"])
        self.assertEqual(issue.parameters["n"], 0)
        self.assertEqual(issue.parameters["minimum"], 0.0)
        self.assertEqual(issue.parameters["maximum"], 10.0)
        self.assertIn("分母为 0", issue.message)
        # the only raw non-missing value is "bad": a conversion failure, not a range violation
        self.assertEqual(conversion[0].count, 1)
        self.assertEqual(conversion[0].denominator, 1)

    def test_range_violation_is_not_returned_for_unbounded_numeric_column(self):
        _, _, _, issues = _run({"score": ["-100", "100"]}, [ColumnSpec("score", "numeric")])
        self.assertNotIn("range_violation", _rule_ids(issues))


class CoverageAndBoundaryTests(unittest.TestCase):
    def test_rule_order_and_kind_coverage(self):
        schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric", 0.0, 100.0),
            ColumnSpec("record_id", "id"),
            ColumnSpec("note", "ignore"),
            ColumnSpec("when", "datetime"),
        ]
        raw, typed, conversion, issues = _run(
            {
                "group": ["A", "B"],
                "score": ["10", "20"],
                "record_id": ["001", "002"],
                "note": ["x", "y"],
                "when": ["2024-01-01", "2024-01-02"],
            },
            schema,
        )
        self.assertEqual(
            _rule_ids(issues),
            [
                "missing",
                "missing",
                "missing",
                "missing",
                "missing",
                "duplicate_row",
                "duplicate_key",
                "iqr_candidate",
                "category_distribution",
                "range_violation",
            ],
        )
        self.assertEqual(
            [issue.column for issue in issues if issue.rule_id == "missing"],
            ["group", "score", "record_id", "note", "when"],
        )
        # conversion_failure issues come only from apply_schema: one per numeric/datetime column.
        self.assertEqual([issue.column for issue in conversion], ["score", "when"])
        self.assertNotIn("conversion_failure", _rule_ids(issues))
        # ignore and datetime columns receive no IQR / category / range checks.
        self.assertEqual(
            [issue.column for issue in issues if issue.rule_id == "iqr_candidate"], ["score"]
        )
        self.assertEqual(
            [issue.column for issue in issues if issue.rule_id == "category_distribution"],
            ["group"],
        )
        self.assertEqual(
            [issue.column for issue in issues if issue.rule_id == "range_violation"], ["score"]
        )

    def test_all_missing_dataset_has_zero_denominators_and_skip_reasons(self):
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("score", "numeric", minimum=0.0, maximum=10.0),
            ColumnSpec("label", "categorical"),
        ]
        raw, typed, conversion, issues = _run(
            {
                "record_id": [pd.NA, pd.NA, pd.NA],
                "score": [pd.NA, pd.NA, pd.NA],
                "label": [pd.NA, pd.NA, pd.NA],
            },
            schema,
        )
        for column in ("record_id", "score", "label"):
            missing = _find(issues, "missing", column)
            self.assertEqual(missing.count, 3)
            self.assertEqual(missing.denominator, 3)
            self.assertEqual(missing.row_ids, [1, 2, 3])
            self.assertAlmostEqual(missing.parameters["ratio"], 1.0)

        # three all-missing rows are identical raw records: the later two are removable duplicates.
        duplicate_row = _find(issues, "duplicate_row")
        self.assertEqual(duplicate_row.count, 2)
        self.assertEqual(duplicate_row.row_ids, [2, 3])
        self.assertEqual(duplicate_row.denominator, 3)

        key = _find(issues, "duplicate_key", "record_id")
        self.assertEqual(key.count, 0)
        self.assertEqual(key.denominator, 0)
        self.assertIs(key.parameters["skipped"], False)
        self.assertIsNone(key.parameters["reason"])
        self.assertIsNone(key.parameters["ratio"])

        conv = _find(conversion, "conversion_failure", "score")
        self.assertEqual(conv.count, 0)
        self.assertEqual(conv.denominator, 0)
        self.assertIsNone(conv.parameters["ratio"])
        self.assertIn("分母为 0", conv.message)

        iqr = _find(issues, "iqr_candidate", "score")
        self.assertIs(iqr.parameters["skipped"], True)
        self.assertEqual(iqr.count, 0)
        self.assertEqual(iqr.denominator, 0)
        self.assertEqual(iqr.row_ids, [])
        self.assertIsNone(iqr.parameters["ratio"])
        self.assertTrue(iqr.parameters["reason"])

        category = _find(issues, "category_distribution", "label")
        self.assertEqual(category.count, 0)
        self.assertEqual(category.denominator, 3)
        self.assertEqual(category.parameters["missing_count"], 3)
        self.assertEqual(category.parameters["categories"], [])
        self.assertEqual(category.parameters["chart_categories"], [])

        range_issue = _find(issues, "range_violation", "score")
        self.assertEqual(range_issue.count, 0)
        self.assertEqual(range_issue.denominator, 0)
        self.assertEqual(range_issue.row_ids, [])
        self.assertIsNone(range_issue.parameters["ratio"])
        self.assertIn("分母为 0", range_issue.message)

    def test_conversion_failures_and_missing_do_not_overlap(self):
        schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
        ]
        raw, typed, conversion, issues = _run(
            {
                "group": ["A", "A", "B", "A", "B"],
                "score": ["10", "", "bad", "inf", "20"],
            },
            schema,
        )
        conversion_issue = _find(conversion, "conversion_failure", "score")
        missing_issue = _find(issues, "missing", "score")
        self.assertEqual(conversion_issue.row_ids, [3, 4])
        self.assertEqual(conversion_issue.count, 2)
        self.assertEqual(conversion_issue.denominator, 4)  # non-missing raw: 10, bad, inf, 20
        self.assertEqual(missing_issue.row_ids, [2])
        self.assertEqual(missing_issue.count, 1)
        self.assertEqual(missing_issue.denominator, 5)
        self.assertTrue(set(conversion_issue.row_ids).isdisjoint(missing_issue.row_ids))
        self.assertEqual(conversion_issue.count + missing_issue.count, 3)
        self.assertNotIn("conversion_failure", _rule_ids(issues))

    def test_parameters_are_json_safe_and_never_include_raw_cells(self):
        schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric", 0.0, 100.0),
            ColumnSpec("when", "datetime"),
            ColumnSpec("record_id", "id"),
        ]
        raw, typed, conversion, issues = _run(
            {
                "group": ["A", "B", "A", "B"],
                "score": ["10", "SECRET_NUM", "30", "400"],
                "when": ["2024-01-01", "SECRET_DATE", "2024-01-03", "2024-01-04"],
                "record_id": ["001", "002", "001", "003"],
            },
            schema,
        )
        all_issues = list(conversion) + list(issues)
        encoded = json.dumps(
            [issue.parameters for issue in all_issues],
            ensure_ascii=False,
            allow_nan=False,
        )
        self.assertNotIn("SECRET_NUM", encoded)
        self.assertNotIn("SECRET_DATE", encoded)
        for issue in all_issues:
            self.assertIs(type(issue.count), int)
            self.assertIs(type(issue.denominator), int)
            self.assertTrue(all(type(row_id) is int for row_id in issue.row_ids))
            # parameters must round-trip strict JSON without NaN/Infinity.
            json.dumps(issue.parameters, ensure_ascii=False, allow_nan=False)

        # spot-check the failure counts still describe both raw values safely
        score_conv = _find(conversion, "conversion_failure", "score")
        self.assertEqual(score_conv.row_ids, [2])
        when_conv = _find(conversion, "conversion_failure", "when")
        self.assertEqual(when_conv.row_ids, [2])


class InspectContractTests(unittest.TestCase):
    def setUp(self):
        self.schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric", 0.0, 100.0),
        ]
        self.raw, self.typed, self.conversion, self.issues = _run(
            {
                "group": ["A", "B", "A"],
                "score": ["10", "bad", "30"],
            },
            self.schema,
        )

    def test_inspect_does_not_modify_inputs(self):
        raw_before = self.raw.copy(deep=True)
        typed_before = self.typed.copy(deep=True)
        schema_before = list(self.schema)
        first = inspect_dataset(self.raw, self.typed, self.schema)
        second = inspect_dataset(self.raw, self.typed, self.schema)
        pd.testing.assert_frame_equal(self.raw, raw_before)
        pd.testing.assert_frame_equal(self.typed, typed_before)
        self.assertEqual(self.schema, schema_before)
        self.assertEqual(
            [(item.rule_id, item.column, item.count, item.row_ids) for item in first],
            [(item.rule_id, item.column, item.count, item.row_ids) for item in second],
        )

    def test_inspect_rejects_misaligned_frames_and_bad_schema(self):
        with self.assertRaises(ConfigurationError):
            inspect_dataset(self.raw.iloc[:-1], self.typed, self.schema)
        with self.assertRaises(ConfigurationError):
            inspect_dataset(self.raw, self.typed.rename(columns={"group": "g"}), self.schema)
        with self.assertRaises(ConfigurationError):
            inspect_dataset({"group": ["A"]}, self.typed, self.schema)  # type: ignore[arg-type]

        bad_schemas = [
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric", 10.0, 1.0)],
            [ColumnSpec("group", "categorical", minimum=0.0), ColumnSpec("score", "numeric")],
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "number")],  # type: ignore[arg-type]
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric"), ColumnSpec("nope", "ignore")],
            [ColumnSpec("group", "categorical"), ColumnSpec("group", "categorical")],
        ]
        for schema in bad_schemas:
            with self.subTest(schema=schema):
                with self.assertRaises(ConfigurationError):
                    inspect_dataset(self.raw, self.typed, schema)

        duplicate_index = self.typed.copy()
        duplicate_index.index = pd.Index([1, 1, 3], name="row_id")
        with self.assertRaises(ConfigurationError):
            inspect_dataset(self.raw, duplicate_index, self.schema)

    def test_inspect_accepts_schema_subset_and_treats_other_columns_as_unconfigured(self):
        # Only the numeric column is configured; missing/duplicate checks still
        # cover every raw column, while id/category checks simply have no columns.
        raw = _raw_frame(
            {"group": ["A", "B"], "score": ["10", "20"], "record_id": ["001", "002"]}
        )
        typed = pd.DataFrame(
            {
                "group": pd.Series(["A", "B"], dtype=object),
                "score": pd.Series([10.0, 20.0], dtype="Float64"),
                "record_id": pd.Series(["001", "002"], dtype=object),
            },
            index=raw.index,
        )
        issues = inspect_dataset(raw, typed, [ColumnSpec("score", "numeric")])
        self.assertEqual(
            [issue.column for issue in issues if issue.rule_id == "missing"],
            ["group", "score", "record_id"],
        )
        key_issue = _find(issues, "duplicate_key")
        self.assertIs(key_issue.parameters["skipped"], True)
        self.assertEqual([issue.column for issue in issues if issue.rule_id == "iqr_candidate"], ["score"])
        self.assertEqual([issue.column for issue in issues if issue.rule_id == "category_distribution"], [])


if __name__ == "__main__":
    unittest.main()
