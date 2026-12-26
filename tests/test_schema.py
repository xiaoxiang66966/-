"""Tests for dataprism.schema: inference, strict typed conversion and config validation."""
from __future__ import annotations

import json
import math
import unittest
import warnings

import pandas as pd

from dataprism.models import (
    AnalysisConfig,
    ColumnSpec,
    ConfigurationError,
    DatasetValidationError,
)
from dataprism.schema import apply_schema, infer_schema, validate_config


def _frame(values, name="row_id"):
    return pd.DataFrame(
        values,
        index=pd.Index(range(1, len(next(iter(values.values()))) + 1), name=name),
    )


def _kinds(schema):
    return [(spec.name, spec.kind) for spec in schema]


class InferSchemaTests(unittest.TestCase):
    def test_basic_numeric_datetime_categorical_and_id_suggestions(self):
        raw = _frame(
            {
                "record_id": ["001", "002", "003", "004"],
                "amount": ["1.5", "2", "3.25", "4"],
                "count": ["1", "2", "3", "4"],
                "when": [
                    "2024-01-01",
                    "2024-02-03 10:30:00",
                    "2024-03-04T12:00:00",
                    "2024-04-05",
                ],
                "label": ["A", "B", "A", "C"],
                "status": ["active", "inactive", "active", "pending"],
            }
        )
        before = raw.copy(deep=True)
        schema = infer_schema(raw)

        self.assertEqual(
            _kinds(schema),
            [
                ("record_id", "id"),
                ("amount", "numeric"),
                ("count", "numeric"),
                ("when", "datetime"),
                ("label", "categorical"),
                ("status", "categorical"),
            ],
        )
        self.assertEqual([spec.name for spec in schema], raw.columns.tolist())
        for spec in schema:
            self.assertIsNone(spec.minimum)
            self.assertIsNone(spec.maximum)
        # inference is read-only
        pd.testing.assert_frame_equal(raw, before)

    def test_leading_zero_codes_are_not_numeric(self):
        raw = _frame(
            {
                "zip_code": ["00123", "00456", "00789"],
                "code": ["001", "002", "010"],
                "decimal": ["0.5", "0.25", "1"],
                "plain_zero": ["0", "1", "2"],
                "mixed": ["1", "2", "003"],
                "negative_zero": ["-01", "2", "3"],
                "float_leading_zero": ["00.5", "1.5", "2.5"],
            }
        )
        kinds = dict(_kinds(infer_schema(raw)))
        self.assertEqual(kinds["zip_code"], "categorical")
        self.assertEqual(kinds["code"], "categorical")
        self.assertEqual(kinds["decimal"], "numeric")
        self.assertEqual(kinds["plain_zero"], "numeric")
        # a single leading-zero token makes the whole column textual
        self.assertEqual(kinds["mixed"], "categorical")
        self.assertEqual(kinds["negative_zero"], "categorical")
        self.assertEqual(kinds["float_leading_zero"], "categorical")

    def test_id_requires_id_like_name_and_unique_non_missing_values(self):
        raw = _frame(
            {
                "record_id": ["1", "2", "3"],
                "id": ["001", "002", "003"],
                "studentID": ["S01", "S02", "S03"],
                "user_id": ["u1", "u2", "u1"],
                "student_id": ["1", "1", "2"],
                "编号": ["A01", "A02", "A03"],
                "序号": ["1", "2", "3"],
                "paid": ["1", "2", "3"],
                "valid": ["10", "20", "30"],
                "id_with_blank": [pd.NA, "001", "002"],
            }
        )
        kinds = dict(_kinds(infer_schema(raw)))
        self.assertEqual(kinds["record_id"], "id")
        self.assertEqual(kinds["id"], "id")
        self.assertEqual(kinds["studentID"], "id")
        self.assertEqual(kinds["编号"], "id")
        self.assertEqual(kinds["序号"], "id")
        self.assertEqual(kinds["id_with_blank"], "id")
        # duplicate IDs and other id-ish names are not silently claimed as keys
        self.assertEqual(kinds["user_id"], "categorical")
        self.assertEqual(kinds["student_id"], "categorical")
        # names that merely end in "id" are not false positives
        self.assertEqual(kinds["paid"], "numeric")
        self.assertEqual(kinds["valid"], "numeric")

    def test_numeric_suggestion_uses_80_percent_threshold_and_ignores_nonfinite(self):
        raw = _frame(
            {
                "exactly_80": ["10", "20", "30", "40", "unknown"],
                "below_80": ["10", "20", "30", "bad", "worse"],
                "with_inf": ["10", "20", "30", "40", "inf"],
                "with_inf_below_80": ["10", "20", "30", "inf", "bad"],
                "all_bad": ["bad", "worse", "unknown", "??", "missing"],
                "text": ["alpha", "beta", "gamma", "delta", "epsilon"],
            }
        )
        kinds = dict(_kinds(infer_schema(raw)))
        # 4/5 = 80% -> numeric so bad cells surface as conversion_failure
        self.assertEqual(kinds["exactly_80"], "numeric")
        # 3/5 = 60% -> conservative fallback to categorical
        self.assertEqual(kinds["below_80"], "categorical")
        # "inf" is not a finite numeric value: 4/5 finite is still exactly 80%
        self.assertEqual(kinds["with_inf"], "numeric")
        # if "inf" is wrongly counted, 4/5 would look numeric; correctly it is 3/5
        self.assertEqual(kinds["with_inf_below_80"], "categorical")
        self.assertEqual(kinds["all_bad"], "categorical")
        self.assertEqual(kinds["text"], "categorical")

    def test_numeric_threshold_three_of_four_is_not_enough(self):
        raw = _frame({"three_of_four": ["10", "20", "30", "bad"]})
        self.assertEqual(infer_schema(raw)[0].kind, "categorical")

    def test_datetime_requires_all_values_to_be_iso_like_and_valid(self):
        raw = _frame(
            {
                "iso_dates": ["2024-01-01", "2024-12-31", "2024-06-15"],
                "iso_datetimes": [
                    "2024-01-01T10:20:30",
                    "2024-01-02 10:20",
                    "2024-01-03T10:20:30Z",
                ],
                "has_text": ["2024-01-01", "not-a-date", "2024-02-02"],
                "bad_calendar": ["2024-01-01", "2024-13-40", "2024-02-02"],
                "numeric_dates": ["20240101", "20240102", "20240103"],
                "dotted": ["2024.01.01", "2024.01.02", "2024.01.03"],
            }
        )
        kinds = dict(_kinds(infer_schema(raw)))
        self.assertEqual(kinds["iso_dates"], "datetime")
        self.assertEqual(kinds["iso_datetimes"], "datetime")
        self.assertEqual(kinds["has_text"], "categorical")
        self.assertEqual(kinds["bad_calendar"], "categorical")
        # pure 8-digit numeric tokens stay numeric (conservative, not datetime)
        self.assertEqual(kinds["numeric_dates"], "numeric")
        self.assertEqual(kinds["dotted"], "categorical")

    def test_all_missing_column_is_ignore_while_single_value_is_categorical(self):
        raw = _frame(
            {
                "empty": [pd.NA, "", "   ", pd.NA],
                "one": ["x", pd.NA, pd.NA, pd.NA],
                "flag": ["true", "false", "true", "false"],
            }
        )
        kinds = dict(_kinds(infer_schema(raw)))
        self.assertEqual(kinds["empty"], "ignore")
        self.assertEqual(kinds["one"], "categorical")
        self.assertEqual(kinds["flag"], "categorical")

    def test_infer_schema_rejects_non_frame_or_duplicate_columns(self):
        with self.assertRaises(DatasetValidationError):
            infer_schema({"a": ["1"]})  # type: ignore[arg-type]
        duplicated = pd.DataFrame([[1, 2]], columns=["a", "a"])
        with self.assertRaises(DatasetValidationError):
            infer_schema(duplicated)


class ApplySchemaNumericTests(unittest.TestCase):
    def test_numeric_conversion_and_failures_are_separate_from_original_missing(self):
        raw = _frame(
            {
                "score": [
                    "10",
                    "",
                    " 20.5 ",
                    "bad",
                    "inf",
                    "-inf",
                    "nan",
                    "   ",
                ]
            }
        )
        schema = [ColumnSpec("score", "numeric")]
        typed, issues = apply_schema(raw, schema)

        self.assertEqual(str(typed["score"].dtype), "Float64")
        self.assertEqual(typed.loc[1, "score"], 10.0)
        self.assertEqual(typed.loc[3, "score"], 20.5)
        for row_id in (2, 4, 5, 6, 7, 8):
            self.assertTrue(pd.isna(typed.loc[row_id, "score"]))
        self.assertEqual(typed.index.tolist(), list(range(1, 9)))
        self.assertEqual(typed.index.name, "row_id")

        self.assertEqual(len(issues), 1)
        issue = issues[0]
        self.assertEqual(issue.rule_id, "conversion_failure")
        self.assertEqual(issue.column, "score")
        self.assertEqual(issue.count, 4)
        # denominator = original non-missing values (10, 20.5, bad, inf, -inf, nan)
        self.assertEqual(issue.denominator, 6)
        self.assertEqual(issue.row_ids, [4, 5, 6, 7])
        self.assertEqual(issue.severity, "warning")
        self.assertAlmostEqual(issue.parameters["ratio"], 4 / 6)
        self.assertEqual(issue.parameters["kind"], "numeric")
        self.assertEqual(issue.parameters["invalid_count"], 1)
        self.assertEqual(issue.parameters["non_finite_count"], 3)
        self.assertEqual(issue.parameters["failure_count"], 4)
        self.assertEqual(issue.parameters["non_missing_count"], 6)
        self.assertFalse(issue.parameters["skipped"])
        self.assertIsNone(issue.parameters["reason"])

        # Raw missing rows are NOT conversion failures: the two sets are disjoint.
        raw_missing_row_ids = [
            row_id
            for row_id, value in raw["score"].items()
            if pd.isna(value) or (isinstance(value, str) and value.strip() == "")
        ]
        self.assertEqual(raw_missing_row_ids, [2, 8])
        self.assertTrue(set(raw_missing_row_ids).isdisjoint(issue.row_ids))

    def test_zero_failure_issue_is_still_returned_for_every_numeric_and_datetime_column(self):
        raw = _frame(
            {
                "n": ["1", "2", "3"],
                "d": ["2024-01-01", "2024-01-02", "2024-01-03"],
                "c": ["a", "b", "c"],
                "ign": ["x", "y", "z"],
            }
        )
        schema = [
            ColumnSpec("n", "numeric"),
            ColumnSpec("d", "datetime"),
            ColumnSpec("c", "categorical"),
            ColumnSpec("ign", "ignore"),
        ]
        typed, issues = apply_schema(raw, schema)

        self.assertEqual([issue.rule_id for issue in issues], ["conversion_failure", "conversion_failure"])
        self.assertEqual([issue.column for issue in issues], ["n", "d"])
        for issue in issues:
            self.assertEqual(issue.count, 0)
            self.assertEqual(issue.denominator, 3)
            self.assertEqual(issue.row_ids, [])
            self.assertEqual(issue.severity, "info")
            self.assertEqual(issue.parameters["failure_count"], 0)
            self.assertEqual(issue.parameters["ratio"], 0.0)
            self.assertEqual(issue.parameters["non_missing_count"], 3)
            self.assertEqual(issue.parameters["skipped"], False)
        self.assertEqual(issues[0].parameters["invalid_count"], 0)
        self.assertEqual(issues[0].parameters["non_finite_count"], 0)
        self.assertEqual(issues[1].parameters["kind"], "datetime")
        self.assertEqual(issues[1].parameters["invalid_count"], 0)
        self.assertEqual(typed["n"].tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(typed["c"].tolist(), ["a", "b", "c"])
        self.assertEqual(typed["ign"].tolist(), ["x", "y", "z"])

    def test_numeric_valid_forms_and_nullable_dtype(self):
        raw = _frame(
            {
                "v": ["1e3", "+2.5", "-0", "0.5", ".5", " 3 ", "1.", "-2E-2"],
            }
        )
        typed, issues = apply_schema(raw, [ColumnSpec("v", "numeric")])

        self.assertEqual(str(typed["v"].dtype), "Float64")
        self.assertEqual(
            [float(value) for value in typed["v"].tolist()],
            [1000.0, 2.5, 0.0, 0.5, 0.5, 3.0, 1.0, -0.02],
        )
        self.assertEqual(issues[0].count, 0)
        self.assertEqual(issues[0].denominator, 8)

    def test_numeric_conversion_failure_with_zero_denominator(self):
        raw = _frame({"score": [pd.NA, pd.NA, pd.NA]})
        typed, issues = apply_schema(raw, [ColumnSpec("score", "numeric")])

        self.assertEqual(len(issues), 1)
        issue = issues[0]
        self.assertEqual(issue.count, 0)
        self.assertEqual(issue.denominator, 0)
        self.assertEqual(issue.row_ids, [])
        self.assertIsNone(issue.parameters["ratio"])
        self.assertEqual(issue.parameters["non_missing_count"], 0)
        self.assertFalse(issue.parameters["skipped"])
        self.assertIsNone(issue.parameters["reason"])
        self.assertEqual(issue.severity, "info")
        self.assertIn("分母为 0", issue.message)
        self.assertTrue(typed["score"].isna().all())

    def test_direct_raw_blank_cells_are_missing_not_conversion_failures(self):
        raw = _frame({"score": [" 10 ", "x", ""]})
        typed, issues = apply_schema(raw, [ColumnSpec("score", "numeric")])
        self.assertEqual(issues[0].count, 1)
        self.assertEqual(issues[0].denominator, 2)  # " 10 " and "x"
        self.assertEqual(issues[0].row_ids, [2])
        self.assertEqual(typed.loc[1, "score"], 10.0)
        self.assertTrue(pd.isna(typed.loc[3, "score"]))

    def test_bounds_are_not_applied_or_clamped_during_conversion(self):
        raw = _frame({"score": ["-5", "105", "50"]})
        typed, issues = apply_schema(
            raw, [ColumnSpec("score", "numeric", minimum=0.0, maximum=100.0)]
        )
        self.assertEqual(typed["score"].tolist(), [-5.0, 105.0, 50.0])
        self.assertEqual(issues[0].count, 0)


class ApplySchemaDatetimeTests(unittest.TestCase):
    def test_datetime_becomes_normalised_iso_strings_with_failures(self):
        raw = _frame(
            {
                "when": [
                    "2024-01-02",
                    "2024-01-02 10:30:00",
                    "2024-01-02T10:30:00+08:00",
                    "bad",
                    "",
                    "2024-01-02T10:30:00Z",
                    "20240103",
                    "1",
                ]
            }
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            typed, issues = apply_schema(raw, [ColumnSpec("when", "datetime")])

        # pandas' mixed-time-zone FutureWarning is internal and must not leak.
        self.assertFalse(any("mixed time zones" in str(item.message) for item in caught))

        self.assertEqual(typed["when"].dtype, object)
        self.assertEqual(typed.loc[1, "when"], "2024-01-02T00:00:00")
        self.assertEqual(typed.loc[2, "when"], "2024-01-02T10:30:00")
        self.assertEqual(typed.loc[3, "when"], "2024-01-02T10:30:00+08:00")
        self.assertEqual(typed.loc[6, "when"], "2024-01-02T10:30:00+00:00")
        self.assertEqual(typed.loc[7, "when"], "2024-01-03T00:00:00")
        for row_id in (4, 5, 8):
            self.assertTrue(pd.isna(typed.loc[row_id, "when"]))
        # all non-missing typed values are plain ISO strings (JSON serialisable)
        iso_values = [value for value in typed["when"].tolist() if not pd.isna(value)]
        self.assertTrue(all(isinstance(value, str) for value in iso_values))
        json.dumps(iso_values, allow_nan=False)

        self.assertEqual(len(issues), 1)
        issue = issues[0]
        self.assertEqual(issue.rule_id, "conversion_failure")
        self.assertEqual(issue.column, "when")
        self.assertEqual(issue.count, 2)
        self.assertEqual(issue.row_ids, [4, 8])
        self.assertEqual(issue.denominator, 7)  # every non-missing raw value
        self.assertEqual(issue.parameters["kind"], "datetime")
        self.assertEqual(issue.parameters["invalid_count"], 2)
        self.assertEqual(issue.parameters["failure_count"], 2)
        self.assertEqual(issue.parameters["non_missing_count"], 7)
        self.assertAlmostEqual(issue.parameters["ratio"], 2 / 7)
        self.assertEqual(issue.severity, "warning")

    def test_datetime_failure_counts_exclude_original_missing(self):
        raw = _frame({"d": ["2024-01-01", pd.NA, "not-a-date", "", "2024-02-02"]})
        typed, issues = apply_schema(raw, [ColumnSpec("d", "datetime")])
        issue = issues[0]
        self.assertEqual(issue.count, 1)
        self.assertEqual(issue.row_ids, [3])
        self.assertEqual(issue.denominator, 3)  # rows 1, 3, 5 are non-missing
        self.assertEqual(typed.loc[1, "d"], "2024-01-01T00:00:00")
        self.assertEqual(typed.loc[5, "d"], "2024-02-02T00:00:00")
        self.assertTrue(pd.isna(typed.loc[2, "d"]))
        self.assertTrue(pd.isna(typed.loc[3, "d"]))
        self.assertTrue(pd.isna(typed.loc[4, "d"]))

    def test_datetime_zero_failure_and_zero_denominator(self):
        raw = _frame({"d": ["2024-01-01", "2024-01-02"]})
        typed, issues = apply_schema(raw, [ColumnSpec("d", "datetime")])
        self.assertEqual(issues[0].count, 0)
        self.assertEqual(issues[0].severity, "info")
        self.assertEqual(typed["d"].tolist(), ["2024-01-01T00:00:00", "2024-01-02T00:00:00"])

        empty_raw = _frame({"d": [pd.NA, pd.NA]})
        typed2, issues2 = apply_schema(empty_raw, [ColumnSpec("d", "datetime")])
        self.assertEqual(issues2[0].count, 0)
        self.assertEqual(issues2[0].denominator, 0)
        self.assertIsNone(issues2[0].parameters["ratio"])
        self.assertEqual(issues2[0].severity, "info")
        self.assertTrue(typed2["d"].isna().all())

    def test_datetime_relative_words_are_conversion_failures_not_clock_dates(self):
        raw = _frame({"d": ["today", "now", "2024-01-01"]})
        typed, issues = apply_schema(raw, [ColumnSpec("d", "datetime")])
        self.assertEqual(issues[0].count, 2)
        self.assertEqual(issues[0].row_ids, [1, 2])
        self.assertEqual(issues[0].denominator, 3)
        self.assertTrue(pd.isna(typed.loc[1, "d"]))
        self.assertTrue(pd.isna(typed.loc[2, "d"]))
        self.assertEqual(typed.loc[3, "d"], "2024-01-01T00:00:00")


class ApplySchemaTextAndIgnoreTests(unittest.TestCase):
    def test_categorical_id_trim_whitespace_and_keep_leading_zeros(self):
        raw = _frame(
            {
                "group": [" A ", "B ", "   ", "A"],
                "record_id": ["001", "002", "  ", "003"],
                "code": ["0010", "10", "", "0010"],
            }
        )
        schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("record_id", "id"),
            ColumnSpec("code", "categorical"),
        ]
        typed, issues = apply_schema(raw, schema)
        self.assertEqual(issues, [])
        self.assertEqual(typed["group"].dtype, object)
        self.assertEqual(typed["record_id"].dtype, object)
        self.assertEqual(typed["code"].dtype, object)
        self.assertEqual(typed.loc[1, "group"], "A")
        self.assertEqual(typed.loc[2, "group"], "B")
        self.assertEqual(typed.loc[4, "group"], "A")
        self.assertTrue(pd.isna(typed.loc[3, "group"]))
        self.assertEqual(typed.loc[1, "record_id"], "001")
        self.assertEqual(typed.loc[2, "record_id"], "002")
        self.assertEqual(typed.loc[4, "record_id"], "003")
        self.assertTrue(pd.isna(typed.loc[3, "record_id"]))
        self.assertEqual(typed.loc[1, "code"], "0010")
        self.assertEqual(typed.loc[2, "code"], "10")
        self.assertTrue(pd.isna(typed.loc[3, "code"]))
        # all text values are real Python strings, not numeric scalars
        for column in ("group", "record_id", "code"):
            for value in typed[column].dropna().tolist():
                self.assertIsInstance(value, str)

    def test_numeric_looking_categories_are_not_numericised(self):
        raw = _frame({"school": ["1", "2", "1"], "zip": ["001", "002", "001"]})
        schema = [ColumnSpec("school", "categorical"), ColumnSpec("zip", "id")]
        typed, issues = apply_schema(raw, schema)
        self.assertEqual(issues, [])
        self.assertEqual(typed["school"].tolist(), ["1", "2", "1"])
        self.assertEqual(typed["zip"].tolist(), ["001", "002", "001"])

    def test_ignore_column_is_preserved_verbatim(self):
        raw = _frame({"note": [" 10 ", "x", pd.NA], "num": [" 10 ", "x", ""]})
        schema = [ColumnSpec("note", "ignore"), ColumnSpec("num", "numeric")]
        typed, issues = apply_schema(raw, schema)
        self.assertEqual(typed.loc[1, "note"], " 10 ")
        self.assertEqual(typed.loc[2, "note"], "x")
        self.assertTrue(pd.isna(typed.loc[3, "note"]))
        self.assertEqual(typed["note"].dtype, object)
        # ignore columns never produce conversion failures
        self.assertEqual([issue.column for issue in issues], ["num"])
        self.assertEqual(issues[0].row_ids, [2])
        self.assertEqual(issues[0].denominator, 2)
        self.assertEqual(typed.loc[1, "num"], 10.0)
        self.assertTrue(pd.isna(typed.loc[3, "num"]))


class ApplySchemaStructureTests(unittest.TestCase):
    def setUp(self):
        self.raw = _frame(
            {
                "group": ["A", "B", "A"],
                "score": ["10", "bad", "30"],
                "note": ["x", "y", "z"],
            }
        )
        self.schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
            ColumnSpec("note", "ignore"),
        ]
        self.before = self.raw.copy(deep=True)

    def test_apply_does_not_modify_inputs_and_returns_independent_frame(self):
        schema_before = list(self.schema)
        typed, issues = apply_schema(self.raw, self.schema)
        pd.testing.assert_frame_equal(self.raw, self.before)
        self.assertEqual(self.schema, schema_before)

        typed.loc[1, "score"] = 999.0
        typed.loc[1, "group"] = "changed"
        pd.testing.assert_frame_equal(self.raw, self.before)
        self.assertEqual(issues[0].row_ids, [2])

    def test_existing_row_ids_are_preserved_and_used_in_issue_row_ids(self):
        raw = pd.DataFrame(
            {"score": ["10", "bad", "20"]},
            index=pd.Index([2, 5, 9], name="row_id"),
        )
        typed, issues = apply_schema(raw, [ColumnSpec("score", "numeric")])
        self.assertEqual(typed.index.tolist(), [2, 5, 9])
        self.assertEqual(typed.index.name, "row_id")
        self.assertEqual(issues[0].row_ids, [5])

    def test_schema_must_cover_every_column_exactly_once(self):
        missing = self.schema[:2]
        extra = self.schema + [ColumnSpec("unknown", "ignore")]
        duplicate = [self.schema[0], ColumnSpec("group", "categorical")]
        for label, schema in {
            "missing column": missing,
            "unknown column": extra,
            "duplicate column": duplicate,
        }.items():
            with self.subTest(label=label):
                with self.assertRaises(ConfigurationError):
                    apply_schema(self.raw, schema)

    def test_schema_order_may_differ_but_output_keeps_raw_column_order(self):
        typed, _ = apply_schema(self.raw, list(reversed(self.schema)))
        self.assertEqual(typed.columns.tolist(), self.raw.columns.tolist())
        self.assertEqual(typed["group"].tolist(), ["A", "B", "A"])
        self.assertEqual(typed.loc[1, "score"], 10.0)

    def test_invalid_schema_definitions_raise_configuration_error(self):
        cases = {
            "schema None": None,
            "schema string": "group,score,note",
            "non ColumnSpec": [("group", "categorical"), ("score", "numeric"), ("note", "ignore")],
            "unknown kind": [
                ColumnSpec("group", "categorical"),
                ColumnSpec("score", "number"),  # type: ignore[arg-type]
                ColumnSpec("note", "ignore"),
            ],
            "empty name": [ColumnSpec("", "ignore"), ColumnSpec("score", "numeric"), ColumnSpec("note", "ignore")],
            "min greater than max": [
                ColumnSpec("group", "categorical"),
                ColumnSpec("score", "numeric", minimum=10.0, maximum=1.0),
                ColumnSpec("note", "ignore"),
            ],
            "nan minimum": [
                ColumnSpec("group", "categorical"),
                ColumnSpec("score", "numeric", minimum=float("nan")),
                ColumnSpec("note", "ignore"),
            ],
            "infinite maximum": [
                ColumnSpec("group", "categorical"),
                ColumnSpec("score", "numeric", maximum=float("inf")),
                ColumnSpec("note", "ignore"),
            ],
            "string boundary": [
                ColumnSpec("group", "categorical"),
                ColumnSpec("score", "numeric", minimum="0"),  # type: ignore[arg-type]
                ColumnSpec("note", "ignore"),
            ],
            "bool boundary": [
                ColumnSpec("group", "categorical"),
                ColumnSpec("score", "numeric", minimum=True),  # type: ignore[arg-type]
                ColumnSpec("note", "ignore"),
            ],
            "boundary on categorical": [
                ColumnSpec("group", "categorical", minimum=0.0),
                ColumnSpec("score", "numeric"),
                ColumnSpec("note", "ignore"),
            ],
            "boundary on ignore": [
                ColumnSpec("group", "categorical"),
                ColumnSpec("score", "numeric"),
                ColumnSpec("note", "ignore", maximum=10.0),
            ],
        }
        for label, schema in cases.items():
            with self.subTest(label=label):
                with self.assertRaises(ConfigurationError):
                    apply_schema(self.raw, schema)  # type: ignore[arg-type]

    def test_apply_rejects_malformed_raw_frames(self):
        with self.assertRaises(ConfigurationError):
            apply_schema({"a": ["1"]}, [ColumnSpec("a", "numeric")])  # type: ignore[arg-type]
        duplicate_columns = pd.DataFrame([[1, 2]], columns=["a", "a"])
        with self.assertRaises(ConfigurationError):
            apply_schema(duplicate_columns, [ColumnSpec("a", "numeric")])
        duplicate_index = pd.DataFrame(
            {"a": ["1", "2"]}, index=pd.Index([1, 1], name="row_id")
        )
        with self.assertRaises(ConfigurationError):
            apply_schema(duplicate_index, [ColumnSpec("a", "numeric")])


class ValidateConfigTests(unittest.TestCase):
    def setUp(self):
        self.schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric", 0.0, 100.0),
            ColumnSpec("site", "categorical"),
            ColumnSpec("record_id", "id"),
            ColumnSpec("note", "ignore"),
            ColumnSpec("when", "datetime"),
        ]
        raw = _frame(
            {
                "group": ["A", "A", "B", "B", pd.NA],
                "score": ["10", "20", "30", "bad", ""],
                "site": ["s1", "s2", "s1", "s2", "s1"],
                "record_id": ["001", "002", "003", "004", "005"],
                "note": ["x", "y", "z", "w", "v"],
                "when": ["2024-01-01", "2024-01-02", "bad", "2024-01-03", ""],
            }
        )
        self.typed, _ = apply_schema(raw, self.schema)
        self.config = AnalysisConfig(
            group_col="group",
            value_col="score",
            group_a="A",
            group_b="B",
            min_group_n=2,
        )

    def _check_invalid(self, config):
        before = self.config
        with self.assertRaises(ConfigurationError):
            validate_config(self.typed, self.schema, config)

    def test_valid_config_returns_none_including_stratum_and_zero_tolerance(self):
        self.assertIsNone(validate_config(self.typed, self.schema, self.config))
        with_stratum = AnalysisConfig(
            group_col="group",
            value_col="score",
            group_a="A",
            group_b="B",
            stratum_col="site",
            min_group_n=1,
            iqr_multiplier=0.1,
            zero_tolerance=0.0,
        )
        self.assertIsNone(validate_config(self.typed, self.schema, with_stratum))

    def test_missing_fields_and_incompatible_roles_are_rejected(self):
        invalid = [
            AnalysisConfig("missing", "score", "A", "B"),
            AnalysisConfig("group", "missing", "A", "B"),
            AnalysisConfig("group", "score", "A", "B", stratum_col="missing"),
            # target must be numeric: categorical / id / datetime / ignore all rejected
            AnalysisConfig("group", "group", "A", "B"),
            AnalysisConfig("group", "record_id", "A", "B"),
            AnalysisConfig("group", "when", "A", "B"),
            AnalysisConfig("group", "note", "A", "B"),
            AnalysisConfig("group", "site", "A", "B"),
            # group and stratum must be categorical
            AnalysisConfig("score", "score", "A", "B"),
            AnalysisConfig("record_id", "score", "A", "B"),
            AnalysisConfig("group", "score", "A", "B", stratum_col="score"),
            AnalysisConfig("group", "score", "A", "B", stratum_col="record_id"),
            AnalysisConfig("group", "score", "A", "B", stratum_col="when"),
        ]
        for config in invalid:
            with self.subTest(config=config):
                self._check_invalid(config)

    def test_group_labels_must_be_distinct_existing_strings(self):
        invalid = [
            AnalysisConfig("group", "score", "A", "A"),
            AnalysisConfig("group", "score", "A", "C"),
            AnalysisConfig("group", "score", "C", "B"),
            AnalysisConfig("group", "score", " A ", "B"),
            AnalysisConfig("group", "score", "", "B"),
            AnalysisConfig("group", "score", 1, "B"),  # type: ignore[arg-type]
        ]
        for config in invalid:
            with self.subTest(config=config):
                self._check_invalid(config)

    def test_stratum_must_differ_from_group_and_target(self):
        invalid = [
            AnalysisConfig("group", "score", "A", "B", stratum_col="group"),
            AnalysisConfig("group", "score", "A", "B", stratum_col="score"),
            AnalysisConfig("group", "score", "A", "B", stratum_col=""),
        ]
        for config in invalid:
            with self.subTest(config=config):
                self._check_invalid(config)

    def test_invalid_numeric_parameters_are_rejected(self):
        for value in (0, 0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, "1.5", None):
            with self.subTest(field="iqr_multiplier", value=value):
                self._check_invalid(
                    AnalysisConfig("group", "score", "A", "B", iqr_multiplier=value)  # type: ignore[arg-type]
                )
        for value in (0, -1, 1.5, 2.0, True, "5", None):
            with self.subTest(field="min_group_n", value=value):
                self._check_invalid(
                    AnalysisConfig("group", "score", "A", "B", min_group_n=value)  # type: ignore[arg-type]
                )
        for value in (-1e-12, float("nan"), float("inf"), float("-inf"), True, "0", None):
            with self.subTest(field="zero_tolerance", value=value):
                self._check_invalid(
                    AnalysisConfig("group", "score", "A", "B", zero_tolerance=value)  # type: ignore[arg-type]
                )

    def test_schema_boundary_and_structure_errors_are_rejected(self):
        bad_schemas = [
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric", 10.0, 1.0)],
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric", float("nan"), 1.0)],
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric", 0.0, float("inf"))],
            [ColumnSpec("group", "categorical", minimum=0.0), ColumnSpec("score", "numeric")],
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric"), ColumnSpec("unknown", "ignore")],
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric"), ColumnSpec("score", "numeric")],
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "text")],
            [ColumnSpec("group", "categorical")],  # referenced score missing from schema
        ]
        for schema in bad_schemas:
            with self.subTest(schema=schema):
                with self.assertRaises(ConfigurationError):
                    validate_config(self.typed, schema, self.config)

    def test_bad_frames_and_config_objects_raise_configuration_error(self):
        with self.assertRaises(ConfigurationError):
            validate_config({"group": ["A"]}, self.schema, self.config)  # type: ignore[arg-type]
        with self.assertRaises(ConfigurationError):
            validate_config(self.typed, self.schema, {"group_col": "group"})  # type: ignore[arg-type]

    def test_small_or_all_missing_samples_are_result_states_not_config_errors(self):
        raw = _frame(
            {
                "group": ["A", "B", "A"],
                "score": ["", "", ""],
                "site": ["s1", "s2", "s1"],
            }
        )
        schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric", 0.0, 100.0),
            ColumnSpec("site", "categorical"),
        ]
        typed, _ = apply_schema(raw, schema)
        config = AnalysisConfig(
            group_col="group",
            value_col="score",
            group_a="A",
            group_b="B",
            stratum_col="site",
            min_group_n=5,
        )
        self.assertIsNone(validate_config(typed, schema, config))

    def test_validate_config_does_not_modify_inputs(self):
        typed_before = self.typed.copy(deep=True)
        schema_before = list(self.schema)
        self.assertIsNone(validate_config(self.typed, self.schema, self.config))
        pd.testing.assert_frame_equal(self.typed, typed_before)
        self.assertEqual(self.schema, schema_before)


if __name__ == "__main__":
    unittest.main()
