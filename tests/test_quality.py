"""Tests for dataprism.quality.inspect_dataset.

Covers all six rules, their denominators/row_ids/parameters, skip paths,
JSON-safety of parameters, input validation and cross-module integration with
load_csv/apply_schema.
"""
from __future__ import annotations

import json
import unittest

import pandas as pd

from dataprism.io import load_csv
from dataprism.models import ColumnSpec, ConfigurationError, CsvOptions
from dataprism.quality import inspect_dataset
from dataprism.schema import apply_schema

ANY = object()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def make_raw(columns: dict[str, list]) -> pd.DataFrame:
    """Build a raw frame with a 1-based row_id index and consistent lengths."""
    length = len(next(iter(columns.values())))
    for name, values in columns.items():
        if len(values) != length:
            raise AssertionError(f"column {name!r} has inconsistent length")
    return pd.DataFrame(columns, index=pd.Index(range(1, length + 1), name="row_id"))


def inspect_manual(columns: dict[str, list], schema):
    raw = make_raw(columns)
    typed, conversion = apply_schema(raw, schema)
    issues = inspect_dataset(raw, typed, schema)
    return raw, typed, conversion, issues


def inspect_csv(text: str, schema, options: CsvOptions | None = None):
    loaded = load_csv(
        text.encode("utf-8"),
        "quality.csv",
        options if options is not None else CsvOptions(),
    )
    typed, conversion = apply_schema(loaded.raw_df, schema)
    issues = inspect_dataset(loaded.raw_df, typed, schema)
    return loaded.raw_df, typed, conversion, issues


def pick(issues, rule_id: str, column=ANY):
    matches = [
        issue
        for issue in issues
        if issue.rule_id == rule_id and (column is ANY or issue.column == column)
    ]
    if len(matches) != 1:
        raise AssertionError(
            f"expected one {rule_id!r}/{column!r} issue, found {len(matches)}"
        )
    return matches[0]


def rules(issues) -> list[str]:
    return [issue.rule_id for issue in issues]


def assert_strict_json(test: unittest.TestCase, value) -> None:
    """Parameters must round-trip strict JSON without NaN/Infinity."""
    json.dumps(value, ensure_ascii=False, allow_nan=False)


# --------------------------------------------------------------------------- #
# missing
# --------------------------------------------------------------------------- #


class MissingRuleTests(unittest.TestCase):
    def test_every_column_gets_a_missing_issue_including_zero_missing(self):
        schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
            ColumnSpec("note", "categorical"),
            ColumnSpec("record_id", "id"),
        ]
        _, _, _, issues = inspect_manual(
            {
                "group": ["A", "A", "B", "B"],
                "score": ["10", "", "  ", "20"],
                "note": ["hello", pd.NA, "world", pd.NA],
                "record_id": ["001", "002", "003", "004"],
            },
            schema,
        )
        missing = [issue for issue in issues if issue.rule_id == "missing"]
        self.assertEqual(
            [issue.column for issue in missing],
            ["group", "score", "note", "record_id"],
        )
        self.assertEqual(rules(issues)[:4], ["missing"] * 4)

        group = pick(issues, "missing", "group")
        self.assertEqual(group.count, 0)
        self.assertEqual(group.denominator, 4)
        self.assertEqual(group.row_ids, [])
        self.assertEqual(group.severity, "info")
        self.assertEqual(group.parameters["missing_count"], 0)
        self.assertEqual(group.parameters["ratio"], 0.0)

        score = pick(issues, "missing", "score")
        self.assertEqual(score.count, 2)
        self.assertEqual(score.denominator, 4)
        self.assertEqual(score.row_ids, [2, 3])
        self.assertEqual(score.severity, "warning")
        self.assertAlmostEqual(score.parameters["ratio"], 0.5)

        note = pick(issues, "missing", "note")
        self.assertEqual(note.count, 2)
        self.assertEqual(note.row_ids, [2, 4])

        record_id = pick(issues, "missing", "record_id")
        self.assertEqual(record_id.count, 0)
        self.assertEqual(record_id.row_ids, [])

    def test_default_and_configured_missing_tokens(self):
        schema = [ColumnSpec("label", "categorical")]
        text = "label\nNA\nna\nN/A\nNA\n?\n"
        _, _, _, default_issues = inspect_csv(text, schema)
        default_missing = pick(default_issues, "missing", "label")
        # NA / ? / N/A are ordinary category text unless configured as tokens.
        self.assertEqual(default_missing.count, 0)
        self.assertEqual(default_missing.row_ids, [])
        self.assertEqual(default_missing.denominator, 5)

        _, _, _, token_issues = inspect_csv(
            text, schema, CsvOptions(missing_tokens=("NA", "?"))
        )
        token_missing = pick(token_issues, "missing", "label")
        self.assertEqual(token_missing.count, 3)
        self.assertEqual(token_missing.row_ids, [1, 4, 5])
        self.assertEqual(token_missing.denominator, 5)

    def test_missing_is_separate_from_conversion_failure(self):
        text = (
            "record_id,group,score,note\n"
            "001,A,10,ok\n"
            "002,A,, \n"
            "003,B,unknown,\n"
            "004,B,inf,hello\n"
            "005,A,30,NA\n"
        )
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
            ColumnSpec("note", "categorical"),
        ]
        raw, typed, conversion, issues = inspect_csv(
            text, schema, CsvOptions(missing_tokens=("NA", "hello"))
        )
        self.assertEqual(raw.index.tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(raw.index.name, "row_id")
        self.assertTrue(pd.isna(raw.at[2, "score"]))
        self.assertIs(raw.at[5, "note"], pd.NA)

        missing_score = pick(issues, "missing", "score")
        self.assertEqual(missing_score.count, 1)
        self.assertEqual(missing_score.denominator, 5)
        self.assertEqual(missing_score.row_ids, [2])

        missing_note = pick(issues, "missing", "note")
        self.assertEqual(missing_note.count, 4)
        self.assertEqual(missing_note.row_ids, [2, 3, 4, 5])

        missing_id = pick(issues, "missing", "record_id")
        self.assertEqual(missing_id.count, 0)
        self.assertEqual(missing_id.denominator, 5)
        self.assertEqual(missing_id.row_ids, [])

        conv_score = pick(conversion, "conversion_failure", "score")
        self.assertEqual(conv_score.count, 2)
        self.assertEqual(conv_score.denominator, 4)
        self.assertEqual(conv_score.row_ids, [3, 4])
        self.assertNotIn("conversion_failure", rules(issues))
        self.assertTrue(set(conv_score.row_ids).isdisjoint(missing_score.row_ids))


# --------------------------------------------------------------------------- #
# duplicate_row
# --------------------------------------------------------------------------- #


class DuplicateRowRuleTests(unittest.TestCase):
    def test_later_duplicates_only_and_first_occurrence_kept(self):
        schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
            ColumnSpec("note", "categorical"),
        ]
        _, _, _, issues = inspect_manual(
            {
                "group": ["A", "A", "A", "B", "A"],
                "score": ["10", "10", "10", "20", "10"],
                "note": ["x", "x", "y", "x", "x"],
            },
            schema,
        )
        issue = pick(issues, "duplicate_row")
        self.assertIsNone(issue.column)
        self.assertEqual(issue.count, 2)
        self.assertEqual(issue.denominator, 5)
        self.assertEqual(issue.row_ids, [2, 5])
        self.assertEqual(issue.severity, "warning")
        self.assertAlmostEqual(issue.parameters["ratio"], 0.4)
        self.assertEqual(issue.parameters["duplicate_count"], 2)
        self.assertEqual(issue.parameters["deletable_count"], 2)
        self.assertEqual(issue.parameters["keep"], "first")
        self.assertEqual(issue.parameters["total_rows"], 5)

    def test_index_labels_are_ignored(self):
        raw = pd.DataFrame(
            {"score": ["10", "10", "20"]},
            index=pd.Index([3, 9, 12], name="row_id"),
        )
        schema = [ColumnSpec("score", "numeric")]
        typed, _ = apply_schema(raw, schema)
        issue = pick(inspect_dataset(raw, typed, schema), "duplicate_row")
        self.assertEqual(issue.row_ids, [9])
        self.assertEqual(issue.count, 1)
        self.assertEqual(issue.denominator, 3)

    def test_all_missing_rows_are_identical_duplicates(self):
        _, _, _, issues = inspect_csv(
            "a,b\n,\n,\n1,2\n",
            [ColumnSpec("a", "categorical"), ColumnSpec("b", "categorical")],
        )
        issue = pick(issues, "duplicate_row")
        self.assertEqual(issue.count, 1)
        self.assertEqual(issue.row_ids, [2])
        self.assertEqual(issue.denominator, 3)

    def test_raw_cells_not_typed_values_are_compared(self):
        raw, typed, _, issues = inspect_csv(
            "group,score\nA,10\nA,10.0\n",
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric")],
        )
        self.assertEqual(typed["score"].tolist(), [10.0, 10.0])
        issue = pick(issues, "duplicate_row")
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.row_ids, [])
        self.assertEqual(issue.severity, "info")

    def test_contract_keeps_first_of_three_identical_rows(self):
        text = (
            "record_id,group,score,note\n"
            "001,A,10,x\n"
            "001,A,10,x\n"
            "002,B,20,y\n"
            "001,A,10,x\n"
        )
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
            ColumnSpec("note", "categorical"),
        ]
        _, _, _, issues = inspect_csv(text, schema)
        duplicate = pick(issues, "duplicate_row")
        self.assertEqual(duplicate.count, 2)
        self.assertEqual(duplicate.denominator, 4)
        self.assertEqual(duplicate.row_ids, [2, 4])
        self.assertIsNone(duplicate.column)
        assert_strict_json(self, duplicate.parameters)


# --------------------------------------------------------------------------- #
# duplicate_key
# --------------------------------------------------------------------------- #


class DuplicateKeyRuleTests(unittest.TestCase):
    def test_lists_all_participants_and_excludes_missing_ids(self):
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
        ]
        _, _, _, issues = inspect_manual(
            {
                "record_id": ["A1", "A2", "A1", pd.NA, "A2", "B1", "A1"],
                "group": ["A", "A", "B", "A", "B", "A", "B"],
                "score": ["10", "20", "30", "40", "50", "60", "70"],
            },
            schema,
        )
        issue = pick(issues, "duplicate_key", "record_id")
        self.assertEqual(issue.severity, "warning")
        self.assertEqual(issue.count, 5)
        self.assertEqual(issue.denominator, 6)
        self.assertEqual(issue.row_ids, [1, 2, 3, 5, 7])
        self.assertNotIn(4, issue.row_ids)
        self.assertEqual(issue.parameters["duplicate_groups"], 2)
        self.assertEqual(issue.parameters["duplicate_record_count"], 5)
        self.assertEqual(issue.parameters["non_missing_count"], 6)
        self.assertEqual(issue.parameters["total_rows"], 7)
        self.assertAlmostEqual(issue.parameters["ratio"], 5 / 6)
        self.assertIs(issue.parameters["skipped"], False)
        self.assertIsNone(issue.parameters["reason"])

    def test_trimmed_typed_ids_and_leading_zeros(self):
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
        ]
        _, _, _, issues = inspect_manual(
            {
                "record_id": [" A1 ", "A1", "01", "001"],
                "group": ["A", "B", "A", "B"],
                "score": ["10", "20", "30", "40"],
            },
            schema,
        )
        issue = pick(issues, "duplicate_key", "record_id")
        self.assertEqual(issue.row_ids, [1, 2])
        self.assertEqual(issue.count, 2)
        self.assertEqual(issue.denominator, 4)
        self.assertEqual(issue.parameters["duplicate_groups"], 1)

    def test_each_id_column_is_checked_separately(self):
        schema = [
            ColumnSpec("id_a", "id"),
            ColumnSpec("id_b", "id"),
            ColumnSpec("score", "numeric"),
        ]
        _, _, _, issues = inspect_manual(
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

    def test_no_id_columns_returns_one_skipped_info(self):
        schema = [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric")]
        _, _, _, issues = inspect_manual(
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
        self.assertIn("id", str(issue.parameters["reason"]).lower())
        self.assertIsNone(issue.parameters["ratio"])
        self.assertEqual(issue.parameters["id_columns"], [])

    def test_all_missing_id_column_has_zero_denominator(self):
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
        ]
        _, _, _, issues = inspect_manual(
            {
                "record_id": [pd.NA, "", "   "],
                "group": ["A", "B", "A"],
                "score": ["10", "20", "30"],
            },
            schema,
        )
        issue = pick(issues, "duplicate_key", "record_id")
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.denominator, 0)
        self.assertEqual(issue.row_ids, [])
        self.assertEqual(issue.severity, "info")
        self.assertIs(issue.parameters["skipped"], False)
        self.assertIsNone(issue.parameters["reason"])
        self.assertIsNone(issue.parameters["ratio"])
        self.assertEqual(issue.parameters["non_missing_count"], 0)
        self.assertIn("分母为 0", issue.message)

    def test_contract_missing_ids_do_not_participate(self):
        text = (
            "record_id,group,score\n"
            "001,A,10\n"
            "002,A,20\n"
            "001,B,30\n"
            ",A,40\n"
            ",B,50\n"
            "003,A,60\n"
        )
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
        ]
        _, _, _, issues = inspect_csv(text, schema, CsvOptions(missing_tokens=("NA",)))
        key = pick(issues, "duplicate_key", "record_id")
        self.assertEqual(key.count, 2)
        self.assertEqual(key.row_ids, [1, 3])
        self.assertEqual(key.denominator, 4)


# --------------------------------------------------------------------------- #
# iqr_candidate
# --------------------------------------------------------------------------- #


class IqrRuleTests(unittest.TestCase):
    def run_single(self, values, minimum=None, maximum=None):
        spec = ColumnSpec("score", "numeric", minimum, maximum)
        return inspect_manual({"score": values}, [spec])

    def test_linear_quantiles_and_strict_outliers(self):
        _, _, _, issues = self.run_single(["1", "2", "3", "4", "5", "100"])
        issue = pick(issues, "iqr_candidate", "score")
        self.assertIs(issue.parameters["skipped"], False)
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

    def test_low_and_high_outliers_in_row_order(self):
        _, _, _, issues = self.run_single(["1", "2", "3", "4", "5", "100", "-100"])
        issue = pick(issues, "iqr_candidate", "score")
        self.assertEqual(issue.parameters["q1"], 1.5)
        self.assertEqual(issue.parameters["q3"], 4.5)
        self.assertEqual(issue.parameters["iqr"], 3.0)
        self.assertEqual(issue.parameters["lower"], -3.0)
        self.assertEqual(issue.parameters["upper"], 9.0)
        self.assertEqual(issue.row_ids, [6, 7])
        self.assertEqual(issue.count, 2)
        self.assertEqual(issue.denominator, 7)

    def test_values_on_bounds_are_kept(self):
        _, _, _, issues = self.run_single(["-5", "10", "15", "20", "35"])
        boundary = pick(issues, "iqr_candidate", "score")
        self.assertIs(boundary.parameters["skipped"], False)
        self.assertEqual(boundary.count, 0)
        self.assertEqual(boundary.row_ids, [])
        self.assertEqual(boundary.severity, "info")
        self.assertEqual(boundary.parameters["lower"], -5.0)
        self.assertEqual(boundary.parameters["upper"], 35.0)

        _, _, _, low_issues = self.run_single(["-5.0001", "10", "15", "20", "35"])
        low = pick(low_issues, "iqr_candidate", "score")
        self.assertEqual(low.row_ids, [1])
        self.assertEqual(low.count, 1)
        self.assertEqual(low.parameters["lower"], -5.0)

        _, _, _, high_issues = self.run_single(["-5", "10", "15", "20", "35.0001"])
        high = pick(high_issues, "iqr_candidate", "score")
        self.assertEqual(high.row_ids, [5])
        self.assertEqual(high.count, 1)

    def test_skipped_when_fewer_than_four_valid_values(self):
        _, _, _, issues = self.run_single(["1", "2", "3", "bad", ""])
        issue = pick(issues, "iqr_candidate", "score")
        self.assertIs(issue.parameters["skipped"], True)
        self.assertEqual(issue.severity, "info")
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.denominator, 3)
        self.assertEqual(issue.parameters["n"], 3)
        self.assertEqual(issue.row_ids, [])
        self.assertIn("4", issue.parameters["reason"])
        for key in ("q1", "q3", "iqr", "lower", "upper"):
            self.assertIsNone(issue.parameters[key])
        self.assertEqual(issue.parameters["multiplier"], 1.5)
        self.assertEqual(issue.parameters["ratio"], 0.0)
        self.assertEqual(issue.parameters["candidate_count"], 0)

    def test_all_missing_column_has_zero_denominator(self):
        _, _, _, issues = self.run_single([pd.NA, "", "   "])
        issue = pick(issues, "iqr_candidate", "score")
        self.assertIs(issue.parameters["skipped"], True)
        self.assertEqual(issue.severity, "info")
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.denominator, 0)
        self.assertEqual(issue.parameters["n"], 0)
        self.assertIsNone(issue.parameters["ratio"])
        self.assertEqual(issue.row_ids, [])
        self.assertTrue(issue.parameters["reason"])

    def test_runs_with_exactly_four_valid_values(self):
        _, _, _, issues = self.run_single(["1", "2", "3", "4"])
        issue = pick(issues, "iqr_candidate", "score")
        self.assertIs(issue.parameters["skipped"], False)
        self.assertEqual(issue.parameters["n"], 4)
        self.assertEqual(issue.parameters["q1"], 1.75)
        self.assertEqual(issue.parameters["q3"], 3.25)
        self.assertEqual(issue.parameters["lower"], -0.5)
        self.assertEqual(issue.parameters["upper"], 5.5)
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.severity, "info")
        self.assertEqual(issue.denominator, 4)

    def test_skipped_when_iqr_is_zero(self):
        _, _, _, issues = self.run_single(["5", "5", "5", "5", "5", "100"])
        issue = pick(issues, "iqr_candidate", "score")
        self.assertIs(issue.parameters["skipped"], True)
        self.assertEqual(issue.severity, "info")
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.row_ids, [])
        self.assertEqual(issue.denominator, 6)
        self.assertEqual(issue.parameters["n"], 6)
        self.assertEqual(issue.parameters["q1"], 5.0)
        self.assertEqual(issue.parameters["q3"], 5.0)
        self.assertEqual(issue.parameters["iqr"], 0.0)
        self.assertEqual(issue.parameters["lower"], 5.0)
        self.assertEqual(issue.parameters["upper"], 5.0)
        self.assertIn("IQR", issue.parameters["reason"])

    def test_two_group_split_with_nonzero_iqr_is_not_skipped(self):
        _, _, _, issues = self.run_single(
            ["10", "10", "10", "10", "20", "20", "20", "20"]
        )
        issue = pick(issues, "iqr_candidate", "score")
        self.assertIs(issue.parameters["skipped"], False)
        self.assertEqual(issue.parameters["n"], 8)
        self.assertEqual(issue.parameters["q1"], 10.0)
        self.assertEqual(issue.parameters["q3"], 20.0)
        self.assertEqual(issue.parameters["iqr"], 10.0)
        self.assertEqual(issue.count, 0)

    def test_excludes_missing_and_conversion_failures_from_denominator(self):
        _, _, conversion, issues = self.run_single(["1", "2", "3", "4", "bad", ""])
        issue = pick(issues, "iqr_candidate", "score")
        self.assertIs(issue.parameters["skipped"], False)
        self.assertEqual(issue.denominator, 4)
        self.assertEqual(issue.parameters["n"], 4)
        self.assertEqual(issue.parameters["q1"], 1.75)
        self.assertEqual(issue.parameters["q3"], 3.25)
        self.assertEqual(issue.count, 0)
        self.assertEqual([item.column for item in conversion], ["score"])
        self.assertEqual(conversion[0].row_ids, [5])
        self.assertEqual(conversion[0].denominator, 5)
        self.assertNotIn("conversion_failure", rules(issues))

    def test_contract_linear_quantiles_on_csv(self):
        text = "record_id,group,score\n" + "".join(
            f"{index:03d},A,{value}\n"
            for index, value in enumerate([0, 10, 20, 30, 40, 100], start=1)
        )
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
        ]
        _, typed, _, issues = inspect_csv(text, schema)
        issue = pick(issues, "iqr_candidate", "score")
        values = pd.to_numeric(typed["score"])
        q1, q3 = values.quantile([0.25, 0.75], interpolation="linear")
        iqr = float(q3 - q1)
        lower = float(q1) - 1.5 * iqr
        upper = float(q3) + 1.5 * iqr
        self.assertAlmostEqual(issue.parameters["q1"], float(q1))
        self.assertAlmostEqual(issue.parameters["q3"], float(q3))
        self.assertAlmostEqual(issue.parameters["lower"], lower)
        self.assertAlmostEqual(issue.parameters["upper"], upper)
        expected = [
            int(row_id)
            for row_id, value in values.items()
            if value < lower or value > upper
        ]
        self.assertEqual(issue.row_ids, expected)
        self.assertEqual(issue.count, len(expected))
        self.assertEqual(issue.denominator, len(values))
        self.assertIs(issue.parameters["skipped"], False)
        self.assertAlmostEqual(issue.parameters["multiplier"], 1.5)

    def test_contract_skip_reasons_and_all_missing_denominator(self):
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
        ]
        for values, fragment in (
            ([1, 2, 3], "4"),
            ([10, 10, 10, 10, 10, 10, 10, 20], "IQR"),
        ):
            text = "record_id,group,score\n" + "".join(
                f"{index:03d},A,{value}\n" for index, value in enumerate(values, start=1)
            )
            _, _, _, issues = inspect_csv(text, schema)
            issue = pick(issues, "iqr_candidate", "score")
            self.assertEqual(issue.count, 0)
            self.assertEqual(issue.row_ids, [])
            self.assertIs(issue.parameters["skipped"], True)
            self.assertIn(
                fragment, str(issue.parameters["reason"]) + issue.message
            )
            self.assertEqual(issue.denominator, len(values))

        text = "record_id,score\n001,\n002,\n"
        _, _, conversion, issues = inspect_csv(
            text, [ColumnSpec("record_id", "id"), ColumnSpec("score", "numeric")]
        )
        issue = pick(issues, "iqr_candidate", "score")
        self.assertEqual(issue.denominator, 0)
        self.assertEqual(issue.count, 0)
        self.assertIs(issue.parameters["skipped"], True)
        conv = pick(conversion, "conversion_failure", "score")
        self.assertEqual(conv.count, 0)
        self.assertEqual(conv.denominator, 0)


# --------------------------------------------------------------------------- #
# category_distribution
# --------------------------------------------------------------------------- #


class CategoryDistributionRuleTests(unittest.TestCase):
    def test_tie_order_missing_count_and_parameters(self):
        _, _, _, issues = inspect_manual(
            {"label": ["b", " a ", "a", "b", "c", pd.NA, "NA"]},
            [ColumnSpec("label", "categorical")],
        )
        issue = pick(issues, "category_distribution", "label")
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
        self.assertIn("类别", issue.message)
        for item in params["categories"]:
            self.assertIsInstance(item["value"], str)
            self.assertIs(type(item["count"]), int)
        assert_strict_json(self, params)

    def test_leading_zero_labels_stay_strings(self):
        _, _, _, issues = inspect_manual(
            {"label": ["01", "1", "01"]}, [ColumnSpec("label", "categorical")]
        )
        issue = pick(issues, "category_distribution", "label")
        self.assertEqual(
            issue.parameters["categories"],
            [{"value": "01", "count": 2}, {"value": "1", "count": 1}],
        )
        self.assertEqual(issue.count, 3)
        self.assertEqual(issue.denominator, 3)
        self.assertEqual(issue.parameters["missing_count"], 0)

    def test_exactly_20_categories_are_not_truncated(self):
        values = [f"c{i:02d}" for i in range(20)]
        _, _, _, issues = inspect_manual(
            {"label": values}, [ColumnSpec("label", "categorical")]
        )
        params = pick(issues, "category_distribution", "label").parameters
        self.assertEqual(params["total_categories"], 20)
        self.assertEqual(params["displayed_categories"], 20)
        self.assertIs(params["truncated"], False)
        self.assertEqual(len(params["categories"]), 20)
        self.assertEqual(params["chart_categories"], params["categories"])
        self.assertEqual(params["chart_categories"][0], {"value": "c00", "count": 1})
        self.assertEqual(params["chart_categories"][-1], {"value": "c19", "count": 1})
        self.assertEqual(params["missing_count"], 0)
        self.assertNotIn("其他", [item["value"] for item in params["chart_categories"]])

    def test_more_than_20_categories_keeps_all_and_adds_other(self):
        values = []
        for i in range(1, 26):
            values.extend([f"cat{i:02d}"] * (26 - i))
        self.assertEqual(len(values), 325)
        _, _, _, issues = inspect_manual(
            {"label": values}, [ColumnSpec("label", "categorical")]
        )
        issue = pick(issues, "category_distribution", "label")
        params = issue.parameters
        self.assertEqual(issue.count, 325)
        self.assertEqual(issue.denominator, 325)
        self.assertEqual(params["missing_count"], 0)
        self.assertEqual(params["total_categories"], 25)
        self.assertEqual(params["displayed_categories"], 20)
        self.assertIs(params["truncated"], True)

        categories = params["categories"]
        self.assertEqual(len(categories), 25)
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
        _, _, _, issues = inspect_manual(
            {"label": [pd.NA, "", "   "]}, [ColumnSpec("label", "categorical")]
        )
        issue = pick(issues, "category_distribution", "label")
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

    def test_contract_top20_plus_other_on_csv(self):
        category_names = [f"c{index:02d}" for index in range(25)]
        lines = ["record_id,category,group"]
        record = 0
        for index, name in enumerate(category_names):
            for _ in range(25 - index):
                record += 1
                lines.append(f"{record:03d},{name},A")
        lines.append("999,,B")
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("category", "categorical"),
            ColumnSpec("group", "categorical"),
        ]
        _, _, _, issues = inspect_csv("\n".join(lines) + "\n", schema)
        issue = pick(issues, "category_distribution", "category")
        params = issue.parameters
        self.assertEqual(issue.row_ids, [])
        self.assertEqual(issue.count, sum(range(1, 26)))
        self.assertEqual(issue.denominator, sum(range(1, 26)) + 1)
        self.assertEqual(params["missing_count"], 1)
        self.assertEqual(params["total_categories"], 25)
        self.assertIs(params["truncated"], True)
        self.assertEqual(len(params["categories"]), 25)
        self.assertEqual(len(params["chart_categories"]), 21)
        self.assertEqual(params["chart_categories"][-1]["value"], "其他")
        self.assertEqual(
            params["chart_categories"][-1]["count"], sum(range(1, 6))
        )
        self.assertEqual(
            [item["count"] for item in params["categories"][:3]], [25, 24, 23]
        )
        self.assertEqual(
            sum(item["count"] for item in params["chart_categories"]), issue.count
        )
        assert_strict_json(self, params)

    def test_contract_category_is_info_and_not_row_level_error(self):
        text = "record_id,category\n001,A\n002,B\n003,A\n"
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("category", "categorical"),
        ]
        _, _, _, issues = inspect_csv(text, schema)
        issue = pick(issues, "category_distribution", "category")
        self.assertEqual(issue.severity, "info")
        self.assertEqual(issue.row_ids, [])
        self.assertEqual(issue.count, 3)
        self.assertEqual(issue.denominator, 3)


# --------------------------------------------------------------------------- #
# range_violation
# --------------------------------------------------------------------------- #


class RangeViolationRuleTests(unittest.TestCase):
    def test_closed_interval_and_finite_valid_values(self):
        schema = [ColumnSpec("score", "numeric", minimum=0.0, maximum=100.0)]
        _, _, conversion, issues = inspect_manual(
            {"score": ["-0.1", "0", "50", "100", "100.1", "bad", "", "inf"]},
            schema,
        )
        issue = pick(issues, "range_violation", "score")
        self.assertEqual(issue.count, 2)
        self.assertEqual(issue.denominator, 5)
        self.assertEqual(issue.row_ids, [1, 5])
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

        self.assertEqual(conversion[0].row_ids, [6, 8])
        self.assertEqual(pick(issues, "missing", "score").row_ids, [7])

    def test_one_sided_bounds_and_unbounded_numeric_column(self):
        schema = [
            ColumnSpec("x", "numeric", minimum=0.0),
            ColumnSpec("y", "numeric", maximum=10.0),
            ColumnSpec("z", "numeric"),
        ]
        _, _, _, issues = inspect_manual(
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
        _, _, _, issues = inspect_manual({"score": ["0", "100"]}, schema)
        issue = pick(issues, "range_violation", "score")
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.denominator, 2)
        self.assertEqual(issue.row_ids, [])
        self.assertEqual(issue.severity, "info")
        self.assertEqual(issue.parameters["ratio"], 0.0)
        self.assertEqual(issue.parameters["below_minimum_count"], 0)
        self.assertEqual(issue.parameters["above_maximum_count"], 0)

    def test_zero_valid_denominator(self):
        schema = [ColumnSpec("score", "numeric", minimum=0.0, maximum=10.0)]
        _, _, conversion, issues = inspect_manual(
            {"score": [pd.NA, "", "bad"]}, schema
        )
        issue = pick(issues, "range_violation", "score")
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.denominator, 0)
        self.assertEqual(issue.row_ids, [])
        self.assertEqual(issue.severity, "info")
        self.assertIsNone(issue.parameters["ratio"])
        self.assertEqual(issue.parameters["n"], 0)
        self.assertEqual(issue.parameters["minimum"], 0.0)
        self.assertEqual(issue.parameters["maximum"], 10.0)
        self.assertIn("分母为 0", issue.message)
        self.assertEqual(conversion[0].count, 1)
        self.assertEqual(conversion[0].denominator, 1)

    def test_unbounded_numeric_column_has_no_range_issue(self):
        _, _, _, issues = inspect_manual(
            {"score": ["-100", "100"]}, [ColumnSpec("score", "numeric")]
        )
        self.assertNotIn("range_violation", rules(issues))

    def test_contract_closed_interval_excludes_missing_and_invalid(self):
        text = (
            "record_id,group,score\n"
            "001,A,-1\n"
            "002,A,0\n"
            "003,B,20\n"
            "004,B,21\n"
            "005,A,\n"
            "006,A,unknown\n"
        )
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric", 0.0, 20.0),
        ]
        _, _, conversion, issues = inspect_csv(text, schema)
        issue = pick(issues, "range_violation", "score")
        self.assertEqual(issue.row_ids, [1, 4])
        self.assertEqual(issue.count, 2)
        self.assertEqual(issue.denominator, 4)
        self.assertEqual(issue.parameters["minimum"], 0.0)
        self.assertEqual(issue.parameters["maximum"], 20.0)
        self.assertNotIn(2, issue.row_ids)
        self.assertNotIn(3, issue.row_ids)
        self.assertEqual(pick(conversion, "conversion_failure", "score").row_ids, [6])

    def test_contract_only_bounded_numeric_columns_produce_range_issues(self):
        text = (
            "record_id,group,score,other\n"
            "001,A,10,99\n"
            "002,B,20,100\n"
        )
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric", 0.0, 20.0),
            ColumnSpec("other", "numeric"),
        ]
        _, _, _, issues = inspect_csv(text, schema)
        range_issues = [issue for issue in issues if issue.rule_id == "range_violation"]
        self.assertEqual([issue.column for issue in range_issues], ["score"])
        self.assertEqual(range_issues[0].count, 0)


# --------------------------------------------------------------------------- #
# Ordering, integration and JSON safety
# --------------------------------------------------------------------------- #


class IntegrationTests(unittest.TestCase):
    def test_rule_order_and_kind_coverage(self):
        schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric", 0.0, 100.0),
            ColumnSpec("record_id", "id"),
            ColumnSpec("note", "ignore"),
            ColumnSpec("when", "datetime"),
        ]
        _, _, conversion, issues = inspect_manual(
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
            rules(issues),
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
        self.assertEqual([issue.column for issue in conversion], ["score", "when"])
        self.assertNotIn("conversion_failure", rules(issues))
        self.assertEqual(
            [issue.column for issue in issues if issue.rule_id == "iqr_candidate"],
            ["score"],
        )
        self.assertEqual(
            [
                issue.column
                for issue in issues
                if issue.rule_id == "category_distribution"
            ],
            ["group"],
        )
        self.assertEqual(
            [issue.column for issue in issues if issue.rule_id == "range_violation"],
            ["score"],
        )

    def test_all_missing_dataset_zero_denominators_and_skip_reasons(self):
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("score", "numeric", minimum=0.0, maximum=10.0),
            ColumnSpec("label", "categorical"),
        ]
        _, _, conversion, issues = inspect_manual(
            {
                "record_id": [pd.NA, pd.NA, pd.NA],
                "score": [pd.NA, pd.NA, pd.NA],
                "label": [pd.NA, pd.NA, pd.NA],
            },
            schema,
        )
        for column in ("record_id", "score", "label"):
            missing = pick(issues, "missing", column)
            self.assertEqual(missing.count, 3)
            self.assertEqual(missing.denominator, 3)
            self.assertEqual(missing.row_ids, [1, 2, 3])
            self.assertAlmostEqual(missing.parameters["ratio"], 1.0)

        duplicate_row = pick(issues, "duplicate_row")
        self.assertEqual(duplicate_row.count, 2)
        self.assertEqual(duplicate_row.row_ids, [2, 3])
        self.assertEqual(duplicate_row.denominator, 3)

        key = pick(issues, "duplicate_key", "record_id")
        self.assertEqual(key.count, 0)
        self.assertEqual(key.denominator, 0)
        self.assertIs(key.parameters["skipped"], False)
        self.assertIsNone(key.parameters["reason"])
        self.assertIsNone(key.parameters["ratio"])

        conv = pick(conversion, "conversion_failure", "score")
        self.assertEqual(conv.count, 0)
        self.assertEqual(conv.denominator, 0)
        self.assertIsNone(conv.parameters["ratio"])
        self.assertIn("分母为 0", conv.message)

        iqr = pick(issues, "iqr_candidate", "score")
        self.assertIs(iqr.parameters["skipped"], True)
        self.assertEqual(iqr.count, 0)
        self.assertEqual(iqr.denominator, 0)
        self.assertEqual(iqr.row_ids, [])
        self.assertIsNone(iqr.parameters["ratio"])
        self.assertTrue(iqr.parameters["reason"])

        category = pick(issues, "category_distribution", "label")
        self.assertEqual(category.count, 0)
        self.assertEqual(category.denominator, 3)
        self.assertEqual(category.parameters["missing_count"], 3)
        self.assertEqual(category.parameters["categories"], [])
        self.assertEqual(category.parameters["chart_categories"], [])

        range_issue = pick(issues, "range_violation", "score")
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
        _, _, conversion, issues = inspect_manual(
            {
                "group": ["A", "A", "B", "A", "B"],
                "score": ["10", "", "bad", "inf", "20"],
            },
            schema,
        )
        conversion_issue = pick(conversion, "conversion_failure", "score")
        missing_issue = pick(issues, "missing", "score")
        self.assertEqual(conversion_issue.row_ids, [3, 4])
        self.assertEqual(conversion_issue.count, 2)
        self.assertEqual(conversion_issue.denominator, 4)
        self.assertEqual(missing_issue.row_ids, [2])
        self.assertEqual(missing_issue.count, 1)
        self.assertEqual(missing_issue.denominator, 5)
        self.assertTrue(
            set(conversion_issue.row_ids).isdisjoint(missing_issue.row_ids)
        )
        self.assertEqual(conversion_issue.count + missing_issue.count, 3)
        self.assertNotIn("conversion_failure", rules(issues))

    def test_parameters_are_json_safe_and_never_include_raw_cells(self):
        schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric", 0.0, 100.0),
            ColumnSpec("when", "datetime"),
            ColumnSpec("record_id", "id"),
        ]
        _, _, conversion, issues = inspect_manual(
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
            assert_strict_json(self, issue.parameters)

        score_conv = pick(conversion, "conversion_failure", "score")
        self.assertEqual(score_conv.row_ids, [2])
        when_conv = pick(conversion, "conversion_failure", "when")
        self.assertEqual(when_conv.row_ids, [2])

    def test_contract_all_issues_json_serializable_and_ratios_valid(self):
        text = (
            "record_id,group,score,category\n"
            "001,A,10,a\n"
            "002,A,10,a\n"
            "001,B,500,b\n"
            "003,B,unknown,z\n"
            "004,A,,\n"
        )
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric", 0.0, 20.0),
            ColumnSpec("category", "categorical"),
        ]
        _, _, conversion, issues = inspect_csv(text, schema)
        for issue in list(conversion) + list(issues):
            assert_strict_json(self, issue.parameters)
            self.assertTrue(
                0 <= issue.count <= issue.denominator or issue.denominator == 0
            )
            self.assertIsInstance(issue.row_ids, list)
            self.assertTrue(
                all(isinstance(row_id, int) and row_id >= 1 for row_id in issue.row_ids)
            )
            self.assertGreaterEqual(issue.denominator, 0)
            self.assertIn(issue.severity, ("info", "warning", "error"))


# --------------------------------------------------------------------------- #
# Input contract and schema validation
# --------------------------------------------------------------------------- #


class InputContractTests(unittest.TestCase):
    def setUp(self):
        self.schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric", 0.0, 100.0),
        ]
        self.raw, self.typed, self.conversion, self.issues = inspect_manual(
            {
                "group": ["A", "B", "A"],
                "score": ["10", "bad", "30"],
            },
            self.schema,
        )

    def test_does_not_modify_inputs_and_is_deterministic(self):
        raw_before = self.raw.copy(deep=True)
        typed_before = self.typed.copy(deep=True)
        schema_before = list(self.schema)
        first = inspect_dataset(self.raw, self.typed, self.schema)
        second = inspect_dataset(self.raw, self.typed, self.schema)
        pd.testing.assert_frame_equal(self.raw, raw_before)
        pd.testing.assert_frame_equal(self.typed, typed_before)
        self.assertEqual(self.schema, schema_before)
        self.assertEqual(
            [
                (item.rule_id, item.column, item.count, item.row_ids)
                for item in first
            ],
            [
                (item.rule_id, item.column, item.count, item.row_ids)
                for item in second
            ],
        )

    def test_contract_does_not_mutate_csv_loaded_inputs(self):
        text = (
            "record_id,group,score\n"
            "001,A,100\n"
            "002,A,100\n"
            "003,B,20\n"
            "004,B,unknown\n"
        )
        schema = [
            ColumnSpec("record_id", "id"),
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric", 0.0, 100.0),
        ]
        loaded = load_csv(text.encode("utf-8"), "x.csv")
        typed, _ = apply_schema(loaded.raw_df, schema)
        raw_before = loaded.raw_df.copy(deep=True)
        typed_before = typed.copy(deep=True)
        inspect_dataset(loaded.raw_df, typed, schema)
        pd.testing.assert_frame_equal(loaded.raw_df, raw_before)
        pd.testing.assert_frame_equal(typed, typed_before)

    def test_rejects_misaligned_frames_and_non_frames(self):
        with self.assertRaises(ConfigurationError):
            inspect_dataset(self.raw.iloc[:-1], self.typed, self.schema)
        with self.assertRaises(ConfigurationError):
            inspect_dataset(
                self.raw, self.typed.rename(columns={"group": "g"}), self.schema
            )
        with self.assertRaises(ConfigurationError):
            inspect_dataset({"group": ["A"]}, self.typed, self.schema)
        with self.assertRaises(ConfigurationError):
            inspect_dataset(self.raw, {"group": ["A"]}, self.schema)

        duplicate_index = self.typed.copy()
        duplicate_index.index = pd.Index([1, 1, 3], name="row_id")
        with self.assertRaises(ConfigurationError):
            inspect_dataset(self.raw, duplicate_index, self.schema)

    def test_rejects_invalid_schema_definitions(self):
        bad_schemas = [
            None,
            {"score": "numeric"},
            [{"name": "score", "kind": "numeric"}],
            [
                ColumnSpec("group", "categorical"),
                ColumnSpec("score", "numeric", 10.0, 1.0),
            ],
            [ColumnSpec("group", "categorical", minimum=0.0), ColumnSpec("score", "numeric")],
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "number")],
            [
                ColumnSpec("group", "categorical"),
                ColumnSpec("score", "numeric"),
                ColumnSpec("nope", "ignore"),
            ],
            [
                ColumnSpec("group", "categorical"),
                ColumnSpec("group", "categorical"),
            ],
            [ColumnSpec("", "ignore")],
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric", True, None)],
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric", False, None)],
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric", float("nan"), None)],
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric", None, float("inf"))],
        ]
        for schema in bad_schemas:
            with self.subTest(schema=schema):
                with self.assertRaises(ConfigurationError):
                    inspect_dataset(self.raw, self.typed, schema)

    def test_accepts_schema_subset_and_tuple(self):
        raw = make_raw(
            {
                "group": ["A", "B"],
                "score": ["10", "20"],
                "record_id": ["001", "002"],
            }
        )
        typed = pd.DataFrame(
            {
                "group": pd.Series(["A", "B"], dtype=object),
                "score": pd.Series([10.0, 20.0], dtype="Float64"),
                "record_id": pd.Series(["001", "002"], dtype=object),
            },
            index=raw.index,
        )
        issues = inspect_dataset(raw, typed, (ColumnSpec("score", "numeric"),))
        self.assertEqual(
            [issue.column for issue in issues if issue.rule_id == "missing"],
            ["group", "score", "record_id"],
        )
        key_issue = pick(issues, "duplicate_key")
        self.assertIs(key_issue.parameters["skipped"], True)
        self.assertEqual(
            [issue.column for issue in issues if issue.rule_id == "iqr_candidate"],
            ["score"],
        )
        self.assertEqual(
            [
                issue.column
                for issue in issues
                if issue.rule_id == "category_distribution"
            ],
            [],
        )
        self.assertNotIn(
            "range_violation", [issue.rule_id for issue in issues]
        )


if __name__ == "__main__":
    unittest.main()
