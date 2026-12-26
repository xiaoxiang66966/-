"""dataprism.schema 的单元测试：类型推断、类型化转换与配置校验。

测试只依赖公开契约（``infer_schema`` / ``apply_schema`` / ``validate_config``）
以及 quality.py 仍在使用的三个私有辅助函数。
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from dataprism.models import (
    AnalysisConfig,
    ColumnSpec,
    ConfigurationError,
    DatasetValidationError,
)
from dataprism.schema import (
    _is_missing_value,
    _require_frame,
    _validate_schema_map,
    apply_schema,
    infer_schema,
    validate_config,
)


# --------------------------------------------------------------------------- #
# 测试辅助
# --------------------------------------------------------------------------- #


def make_frame(records: dict[str, list], index_name: str = "row_id") -> pd.DataFrame:
    """按列构造原始表，默认使用从 1 开始、名为 row_id 的整数索引。"""
    length = len(next(iter(records.values()))) if records else 0
    return pd.DataFrame(
        records,
        index=pd.Index(range(1, length + 1), name=index_name),
    )


def kinds_of(schema: list[ColumnSpec]) -> dict[str, str]:
    return {spec.name: spec.kind for spec in schema}


def numeric_issue(raw: pd.DataFrame, column: str = "score"):
    typed, issues = apply_schema(raw, [ColumnSpec(column, "numeric")])
    assert len(issues) == 1
    return typed, issues[0]


def datetime_issue(raw: pd.DataFrame, column: str = "d"):
    typed, issues = apply_schema(raw, [ColumnSpec(column, "datetime")])
    assert len(issues) == 1
    return typed, issues[0]


# --------------------------------------------------------------------------- #
# infer_schema
# --------------------------------------------------------------------------- #


class TestInferSchema:
    def test_basic_roles_in_column_order_without_bounds_or_mutation(self):
        raw = make_frame(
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

        assert [(spec.name, spec.kind) for spec in schema] == [
            ("record_id", "id"),
            ("amount", "numeric"),
            ("count", "numeric"),
            ("when", "datetime"),
            ("label", "categorical"),
            ("status", "categorical"),
        ]
        assert [spec.name for spec in schema] == raw.columns.tolist()
        assert all(spec.minimum is None and spec.maximum is None for spec in schema)
        pd.testing.assert_frame_equal(raw, before)

    @pytest.mark.parametrize(
        "column, expected",
        [
            ("zip_code", "categorical"),
            ("code", "categorical"),
            ("mixed", "categorical"),
            ("negative_zero", "categorical"),
            ("float_leading_zero", "categorical"),
            ("decimal", "numeric"),
            ("plain_zero", "numeric"),
        ],
    )
    def test_leading_zero_tokens_force_categorical(self, column, expected):
        raw = make_frame(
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
        assert kinds_of(infer_schema(raw))[column] == expected

    def test_id_names_require_unique_non_missing_values(self):
        raw = make_frame(
            {
                "record_id": ["1", "2", "3"],
                "recordid": ["1", "2", "3"],
                "id": ["001", "002", "003"],
                "uuid": ["u-1", "u-2", "u-3"],
                "rowid": ["1", "2", "3"],
                "studentID": ["S01", "S02", "S03"],
                "studentId": ["S01", "S02", "S03"],
                "编号": ["A01", "A02", "A03"],
                "序号": ["1", "2", "3"],
                "学号": ["2024001", "2024002", "2024003"],
                "工号": ["E01", "E02", "E03"],
                "身份证号": ["X1", "X2", "X3"],
                "user_id": ["u1", "u2", "u1"],
                "student_id": ["1", "1", "2"],
                "id_with_blank": [pd.NA, "001", "002"],
                "paid": ["1", "2", "3"],
                "valid": ["10", "20", "30"],
            }
        )
        kinds = kinds_of(infer_schema(raw))

        for column in (
            "record_id",
            "recordid",
            "id",
            "uuid",
            "rowid",
            "studentID",
            "studentId",
            "编号",
            "序号",
            "学号",
            "工号",
            "身份证号",
            "id_with_blank",
        ):
            assert kinds[column] == "id", column
        # 重复的 ID 类名称列退回 categorical，不静默声称是主键。
        assert kinds["user_id"] == "categorical"
        assert kinds["student_id"] == "categorical"
        # 只是以小写 id 结尾的普通数值列不应误判为 ID。
        assert kinds["paid"] == "numeric"
        assert kinds["valid"] == "numeric"

    def test_numeric_threshold_is_eighty_percent_of_finite_tokens(self):
        raw = make_frame(
            {
                "exactly_80": ["10", "20", "30", "40", "unknown"],
                "below_80": ["10", "20", "30", "bad", "worse"],
                "with_inf": ["10", "20", "30", "40", "inf"],
                "with_inf_below_80": ["10", "20", "30", "inf", "bad"],
                "all_bad": ["bad", "worse", "unknown", "??", "missing"],
                "text": ["alpha", "beta", "gamma", "delta", "epsilon"],
                "eight_digits": ["20240101", "20240102", "20240103", "20240104", "20240105"],
                "fullwidth": ["１２", "２３", "３４", "４５", "５６"],
                "underscore": ["1_000", "2_000", "3_000", "4_000", "5_000"],
                "nan_token": ["10", "20", "nan", "30", "bad"],
                "three_of_five": ["10", "20", "30", "bad", "worse"],
            }
        )
        kinds = kinds_of(infer_schema(raw))

        assert kinds["exactly_80"] == "numeric"
        assert kinds["below_80"] == "categorical"
        # inf 不算有限数值：4/5 有限恰好 80%，仍建议 numeric。
        assert kinds["with_inf"] == "numeric"
        # 若把 inf 误算为数值会是 4/5；正确为 3/5，退回 categorical。
        assert kinds["with_inf_below_80"] == "categorical"
        assert kinds["all_bad"] == "categorical"
        assert kinds["text"] == "categorical"
        # 8 位纯数字是有限数值，推断为 numeric 而非 datetime。
        assert kinds["eight_digits"] == "numeric"
        # 非 ASCII 数字与下划线不算有限数值。
        assert kinds["fullwidth"] == "categorical"
        assert kinds["underscore"] == "categorical"
        assert kinds["nan_token"] == "categorical"
        assert kinds["three_of_five"] == "categorical"

    def test_numeric_threshold_three_of_four_is_not_enough(self):
        raw = make_frame({"three_of_four": ["10", "20", "30", "bad"]})
        assert infer_schema(raw)[0].kind == "categorical"

    def test_datetime_requires_all_tokens_iso_like_and_parseable(self):
        raw = make_frame(
            {
                "iso_dates": ["2024-01-01", "2024-12-31", "2024-06-15"],
                "iso_datetimes": [
                    "2024-01-01T10:20:30",
                    "2024-01-02 10:20",
                    "2024-01-03T10:20:30Z",
                ],
                "iso_slash": ["2024/01/01", "2024/02/02", "2024/03/03"],
                "iso_offset": [
                    "2024-01-01T10:20:30+08:00",
                    "2024-01-02T10:20:30+0800",
                    "2024-01-03T10:20:30Z",
                ],
                "has_text": ["2024-01-01", "not-a-date", "2024-02-02"],
                "bad_calendar": ["2024-01-01", "2024-13-40", "2024-02-02"],
                "numeric_dates": ["20240101", "20240102", "20240103"],
                "dotted": ["2024.01.01", "2024.01.02", "2024.01.03"],
            }
        )
        kinds = kinds_of(infer_schema(raw))

        assert kinds["iso_dates"] == "datetime"
        assert kinds["iso_datetimes"] == "datetime"
        assert kinds["iso_slash"] == "datetime"
        assert kinds["iso_offset"] == "datetime"
        assert kinds["has_text"] == "categorical"
        assert kinds["bad_calendar"] == "categorical"
        assert kinds["numeric_dates"] == "numeric"
        assert kinds["dotted"] == "categorical"

    def test_all_missing_is_ignore_while_partial_values_fall_back_to_text(self):
        raw = make_frame(
            {
                "empty": [pd.NA, "", "   ", pd.NA],
                "one": ["x", pd.NA, pd.NA, pd.NA],
                "flag": ["true", "false", "true", "false"],
            }
        )
        kinds = kinds_of(infer_schema(raw))
        assert kinds["empty"] == "ignore"
        assert kinds["one"] == "categorical"
        assert kinds["flag"] == "categorical"

    def test_infer_schema_rejects_non_frame_and_duplicate_columns(self):
        with pytest.raises(DatasetValidationError):
            infer_schema({"a": ["1"]})  # type: ignore[arg-type]
        with pytest.raises(DatasetValidationError):
            infer_schema(pd.DataFrame([[1, 2]], columns=["a", "a"]))


# --------------------------------------------------------------------------- #
# apply_schema: numeric
# --------------------------------------------------------------------------- #


class TestApplySchemaNumeric:
    def test_conversion_and_failure_issue_are_separate_from_raw_missing(self):
        raw = make_frame(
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
        typed, issue = numeric_issue(raw)

        assert str(typed["score"].dtype) == "Float64"
        assert typed.loc[1, "score"] == 10.0
        assert typed.loc[3, "score"] == 20.5
        for row_id in (2, 4, 5, 6, 7, 8):
            assert pd.isna(typed.loc[row_id, "score"])
        assert typed.index.tolist() == list(range(1, 9))
        assert typed.index.name == "row_id"

        assert issue.rule_id == "conversion_failure"
        assert issue.column == "score"
        assert issue.severity == "warning"
        assert issue.count == 4
        assert issue.denominator == 6  # 10, 20.5, bad, inf, -inf, nan
        assert issue.row_ids == [4, 5, 6, 7]
        params = issue.parameters
        assert params["kind"] == "numeric"
        assert params["skipped"] is False
        assert params["reason"] is None
        assert params["failure_count"] == 4
        assert params["invalid_count"] == 1
        assert params["non_finite_count"] == 3
        assert params["non_missing_count"] == 6
        assert params["total_rows"] == 8
        assert params["ratio"] == pytest.approx(4 / 6)

        # 原始缺失（空串/纯空白）不是转换失败，两者行号不相交。
        raw_missing_rows = [2, 8]
        assert set(raw_missing_rows).isdisjoint(issue.row_ids)

    def test_valid_numeric_forms_and_nullable_dtype(self):
        raw = make_frame(
            {"v": ["1e3", "+2.5", "-0", "0.5", ".5", " 3 ", "1.", "-2E-2"]}
        )
        typed, issues = apply_schema(raw, [ColumnSpec("v", "numeric")])

        assert str(typed["v"].dtype) == "Float64"
        assert [float(value) for value in typed["v"].tolist()] == [
            1000.0,
            2.5,
            0.0,
            0.5,
            0.5,
            3.0,
            1.0,
            -0.02,
        ]
        assert issues[0].count == 0
        assert issues[0].denominator == 8

    def test_every_numeric_and_datetime_column_gets_an_issue_even_with_zero_failures(self):
        raw = make_frame(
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

        assert [issue.rule_id for issue in issues] == [
            "conversion_failure",
            "conversion_failure",
        ]
        assert [issue.column for issue in issues] == ["n", "d"]
        for issue in issues:
            assert issue.count == 0
            assert issue.denominator == 3
            assert issue.row_ids == []
            assert issue.severity == "info"
            assert issue.parameters["failure_count"] == 0
            assert issue.parameters["ratio"] == 0.0
            assert issue.parameters["non_missing_count"] == 3
            assert issue.parameters["total_rows"] == 3
            assert issue.parameters["skipped"] is False
            assert issue.parameters["reason"] is None
        assert issues[0].parameters["kind"] == "numeric"
        assert issues[0].parameters["invalid_count"] == 0
        assert issues[0].parameters["non_finite_count"] == 0
        assert issues[1].parameters["kind"] == "datetime"
        assert issues[1].parameters["invalid_count"] == 0
        assert typed["n"].tolist() == [1.0, 2.0, 3.0]
        assert typed["c"].tolist() == ["a", "b", "c"]
        assert typed["ign"].tolist() == ["x", "y", "z"]

    def test_zero_denominator_reports_null_ratio_and_message(self):
        raw = make_frame({"score": [pd.NA, pd.NA, pd.NA]})
        typed, issue = numeric_issue(raw)

        assert issue.count == 0
        assert issue.denominator == 0
        assert issue.row_ids == []
        assert issue.severity == "info"
        assert issue.parameters["ratio"] is None
        assert issue.parameters["non_missing_count"] == 0
        assert issue.parameters["total_rows"] == 3
        assert issue.parameters["skipped"] is False
        assert issue.parameters["reason"] is None
        assert "分母为 0" in issue.message
        assert typed["score"].isna().all()

    def test_raw_blank_cells_are_missing_not_conversion_failures(self):
        raw = make_frame({"score": [" 10 ", "x", ""]})
        typed, issue = numeric_issue(raw)

        assert issue.count == 1
        assert issue.denominator == 2
        assert issue.row_ids == [2]
        assert typed.loc[1, "score"] == 10.0
        assert pd.isna(typed.loc[3, "score"])

    def test_non_ascii_and_underscore_numeric_tokens_fail_conversion(self):
        raw = make_frame({"score": ["１０", "1_000", "5"]})
        typed, issue = numeric_issue(raw)

        assert issue.count == 2
        assert issue.denominator == 3
        assert issue.row_ids == [1, 2]
        assert issue.parameters["invalid_count"] == 2
        assert issue.parameters["non_finite_count"] == 0
        assert typed.loc[3, "score"] == 5.0
        assert pd.isna(typed.loc[1, "score"])
        assert pd.isna(typed.loc[2, "score"])

    def test_bounds_are_not_applied_or_clamped_during_conversion(self):
        raw = make_frame({"score": ["-5", "105", "50"]})
        typed, issues = apply_schema(
            raw, [ColumnSpec("score", "numeric", minimum=0.0, maximum=100.0)]
        )
        assert typed["score"].tolist() == [-5.0, 105.0, 50.0]
        assert issues[0].count == 0

    def test_empty_frame_keeps_nullable_dtype_and_zero_counts(self):
        raw = pd.DataFrame(
            {"score": pd.Series([], dtype=object)},
            index=pd.Index([], name="row_id"),
        )
        typed, issues = apply_schema(raw, [ColumnSpec("score", "numeric")])

        assert str(typed["score"].dtype) == "Float64"
        assert typed.empty
        assert issues[0].count == 0
        assert issues[0].denominator == 0
        assert issues[0].parameters["ratio"] is None


# --------------------------------------------------------------------------- #
# apply_schema: datetime
# --------------------------------------------------------------------------- #


class TestApplySchemaDatetime:
    def test_normalised_iso_strings_failures_and_no_mixed_timezone_warning(self):
        raw = make_frame(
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
            typed, issue = datetime_issue(raw, "when")

        assert not any("mixed time zones" in str(item.message) for item in caught)

        assert typed["when"].dtype == object
        assert typed.loc[1, "when"] == "2024-01-02T00:00:00"
        assert typed.loc[2, "when"] == "2024-01-02T10:30:00"
        assert typed.loc[3, "when"] == "2024-01-02T10:30:00+08:00"
        assert typed.loc[6, "when"] == "2024-01-02T10:30:00+00:00"
        assert typed.loc[7, "when"] == "2024-01-03T00:00:00"
        for row_id in (4, 5, 8):
            assert pd.isna(typed.loc[row_id, "when"])
        iso_values = [value for value in typed["when"].tolist() if not pd.isna(value)]
        assert all(isinstance(value, str) for value in iso_values)
        json.dumps(iso_values, allow_nan=False)

        assert issue.rule_id == "conversion_failure"
        assert issue.column == "when"
        assert issue.count == 2
        assert issue.row_ids == [4, 8]
        assert issue.denominator == 7
        assert issue.severity == "warning"
        params = issue.parameters
        assert params["kind"] == "datetime"
        assert params["skipped"] is False
        assert params["reason"] is None
        assert params["failure_count"] == 2
        assert params["invalid_count"] == 2
        assert params["non_missing_count"] == 7
        assert params["total_rows"] == 8
        assert params["ratio"] == pytest.approx(2 / 7)

    def test_failure_counts_exclude_original_missing(self):
        raw = make_frame({"d": ["2024-01-01", pd.NA, "not-a-date", "", "2024-02-02"]})
        typed, issue = datetime_issue(raw)

        assert issue.count == 1
        assert issue.row_ids == [3]
        assert issue.denominator == 3
        assert typed.loc[1, "d"] == "2024-01-01T00:00:00"
        assert typed.loc[5, "d"] == "2024-02-02T00:00:00"
        for row_id in (2, 3, 4):
            assert pd.isna(typed.loc[row_id, "d"])

    def test_zero_failure_and_zero_denominator(self):
        raw = make_frame({"d": ["2024-01-01", "2024-01-02"]})
        typed, issue = datetime_issue(raw)
        assert issue.count == 0
        assert issue.severity == "info"
        assert typed["d"].tolist() == [
            "2024-01-01T00:00:00",
            "2024-01-02T00:00:00",
        ]

        empty_raw = make_frame({"d": [pd.NA, pd.NA]})
        typed2, issue2 = datetime_issue(empty_raw)
        assert issue2.count == 0
        assert issue2.denominator == 0
        assert issue2.parameters["ratio"] is None
        assert issue2.severity == "info"
        assert "分母为 0" in issue2.message
        assert typed2["d"].isna().all()

    @pytest.mark.parametrize("word", ["today", "now", "tomorrow", "yesterday"])
    def test_relative_words_are_conversion_failures(self, word):
        raw = make_frame({"d": [word, "2024-01-01"]})
        typed, issue = datetime_issue(raw)

        assert issue.count == 1
        assert issue.row_ids == [1]
        assert issue.denominator == 2
        assert pd.isna(typed.loc[1, "d"])
        assert typed.loc[2, "d"] == "2024-01-01T00:00:00"

    @pytest.mark.parametrize("token", ["1", "1.5", "1e3", "2024010", "202401011"])
    def test_pure_numeric_tokens_other_than_eight_digit_date_fail(self, token):
        raw = make_frame({"d": [token]})
        typed, issue = datetime_issue(raw)

        assert issue.count == 1
        assert issue.row_ids == [1]
        assert pd.isna(typed.loc[1, "d"])

    def test_eight_digit_yyyymmdd_is_accepted(self):
        raw = make_frame({"d": ["20240103"]})
        typed, issue = datetime_issue(raw)
        assert issue.count == 0
        assert typed.loc[1, "d"] == "2024-01-03T00:00:00"

    def test_empty_datetime_frame(self):
        raw = pd.DataFrame(
            {"d": pd.Series([], dtype=object)},
            index=pd.Index([], name="row_id"),
        )
        typed, issues = apply_schema(raw, [ColumnSpec("d", "datetime")])
        assert typed["d"].dtype == object
        assert typed.empty
        assert issues[0].count == 0
        assert issues[0].denominator == 0
        assert issues[0].parameters["ratio"] is None


# --------------------------------------------------------------------------- #
# apply_schema: categorical / id / ignore
# --------------------------------------------------------------------------- #


class TestApplySchemaTextAndIgnore:
    def test_text_roles_trim_whitespace_keep_leading_zeros_and_missing(self):
        raw = make_frame(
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

        assert issues == []
        for column in ("group", "record_id", "code"):
            assert typed[column].dtype == object
            for value in typed[column].dropna().tolist():
                assert isinstance(value, str)
        assert typed.loc[1, "group"] == "A"
        assert typed.loc[2, "group"] == "B"
        assert typed.loc[4, "group"] == "A"
        assert pd.isna(typed.loc[3, "group"])
        assert typed.loc[1, "record_id"] == "001"
        assert typed.loc[2, "record_id"] == "002"
        assert typed.loc[4, "record_id"] == "003"
        assert pd.isna(typed.loc[3, "record_id"])
        assert typed.loc[1, "code"] == "0010"
        assert typed.loc[2, "code"] == "10"
        assert pd.isna(typed.loc[3, "code"])

    def test_numeric_looking_text_columns_are_not_numericised(self):
        raw = make_frame({"school": ["1", "2", "1"], "zip": ["001", "002", "001"]})
        typed, issues = apply_schema(
            raw, [ColumnSpec("school", "categorical"), ColumnSpec("zip", "id")]
        )
        assert issues == []
        assert typed["school"].tolist() == ["1", "2", "1"]
        assert typed["zip"].tolist() == ["001", "002", "001"]

    def test_ignore_column_is_copied_verbatim_and_independently(self):
        raw = make_frame({"note": [" 10 ", "x", pd.NA], "num": [" 10 ", "x", ""]})
        typed, issues = apply_schema(
            raw, [ColumnSpec("note", "ignore"), ColumnSpec("num", "numeric")]
        )

        assert typed.loc[1, "note"] == " 10 "
        assert typed.loc[2, "note"] == "x"
        assert pd.isna(typed.loc[3, "note"])
        assert typed["note"].dtype == object
        assert [issue.column for issue in issues] == ["num"]
        assert issues[0].row_ids == [2]
        assert issues[0].denominator == 2
        assert typed.loc[1, "num"] == 10.0
        assert pd.isna(typed.loc[3, "num"])

        typed.loc[1, "note"] = "changed"
        assert raw.loc[1, "note"] == " 10 "


# --------------------------------------------------------------------------- #
# apply_schema: 结构与输入校验
# --------------------------------------------------------------------------- #


class TestApplySchemaStructure:
    def setup_method(self):
        self.raw = make_frame(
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

    def test_does_not_modify_inputs_and_returns_independent_frame(self):
        schema_before = list(self.schema)
        typed, issues = apply_schema(self.raw, self.schema)

        pd.testing.assert_frame_equal(self.raw, self.before)
        assert self.schema == schema_before

        typed.loc[1, "score"] = 999.0
        typed.loc[1, "group"] = "changed"
        pd.testing.assert_frame_equal(self.raw, self.before)
        assert issues[0].row_ids == [2]

    def test_existing_row_ids_are_preserved_and_used_in_issue_row_ids(self):
        raw = pd.DataFrame(
            {"score": ["10", "bad", "20"]},
            index=pd.Index([2, 5, 9], name="row_id"),
        )
        typed, issues = apply_schema(raw, [ColumnSpec("score", "numeric")])

        assert typed.index.tolist() == [2, 5, 9]
        assert typed.index.name == "row_id"
        assert issues[0].row_ids == [5]

    def test_output_keeps_raw_column_order_and_axis_names(self):
        raw = self.raw.copy()
        raw.columns.name = "fields"
        typed, _ = apply_schema(raw, list(reversed(self.schema)))

        assert typed.columns.tolist() == raw.columns.tolist()
        assert typed.columns.name == "fields"
        assert typed.index.equals(raw.index)
        assert typed["group"].tolist() == ["A", "B", "A"]
        assert typed.loc[1, "score"] == 10.0

    def test_schema_tuple_is_accepted(self):
        typed, _ = apply_schema(self.raw, tuple(self.schema))
        assert typed.columns.tolist() == self.raw.columns.tolist()

    @pytest.mark.parametrize(
        "label, schema_factory",
        [
            ("missing column", lambda s: s[:2]),
            ("unknown column", lambda s: s + [ColumnSpec("unknown", "ignore")]),
            ("duplicate column", lambda s: [s[0], ColumnSpec("group", "categorical")]),
        ],
    )
    def test_schema_must_cover_every_column_exactly_once(self, label, schema_factory):
        with pytest.raises(ConfigurationError):
            apply_schema(self.raw, schema_factory(self.schema))

    @pytest.mark.parametrize(
        "label, schema",
        [
            ("schema None", None),
            ("schema string", "group,score,note"),
            (
                "non ColumnSpec",
                [("group", "categorical"), ("score", "numeric"), ("note", "ignore")],
            ),
            (
                "unknown kind",
                [
                    ColumnSpec("group", "categorical"),
                    ColumnSpec("score", "number"),
                    ColumnSpec("note", "ignore"),
                ],
            ),
            (
                "empty name",
                [
                    ColumnSpec("", "ignore"),
                    ColumnSpec("score", "numeric"),
                    ColumnSpec("note", "ignore"),
                ],
            ),
            (
                "whitespace name",
                [
                    ColumnSpec("   ", "ignore"),
                    ColumnSpec("score", "numeric"),
                    ColumnSpec("note", "ignore"),
                ],
            ),
            (
                "non-string name",
                [
                    ColumnSpec(1, "ignore"),
                    ColumnSpec("score", "numeric"),
                    ColumnSpec("note", "ignore"),
                ],
            ),
            (
                "min greater than max",
                [
                    ColumnSpec("group", "categorical"),
                    ColumnSpec("score", "numeric", minimum=10.0, maximum=1.0),
                    ColumnSpec("note", "ignore"),
                ],
            ),
            (
                "nan minimum",
                [
                    ColumnSpec("group", "categorical"),
                    ColumnSpec("score", "numeric", minimum=float("nan")),
                    ColumnSpec("note", "ignore"),
                ],
            ),
            (
                "infinite maximum",
                [
                    ColumnSpec("group", "categorical"),
                    ColumnSpec("score", "numeric", maximum=float("inf")),
                    ColumnSpec("note", "ignore"),
                ],
            ),
            (
                "string boundary",
                [
                    ColumnSpec("group", "categorical"),
                    ColumnSpec("score", "numeric", minimum="0"),
                    ColumnSpec("note", "ignore"),
                ],
            ),
            (
                "bool boundary",
                [
                    ColumnSpec("group", "categorical"),
                    ColumnSpec("score", "numeric", minimum=True),
                    ColumnSpec("note", "ignore"),
                ],
            ),
            (
                "boundary on categorical",
                [
                    ColumnSpec("group", "categorical", minimum=0.0),
                    ColumnSpec("score", "numeric"),
                    ColumnSpec("note", "ignore"),
                ],
            ),
            (
                "boundary on ignore",
                [
                    ColumnSpec("group", "categorical"),
                    ColumnSpec("score", "numeric"),
                    ColumnSpec("note", "ignore", maximum=10.0),
                ],
            ),
        ],
    )
    def test_invalid_schema_definitions_raise_configuration_error(self, label, schema):
        with pytest.raises(ConfigurationError):
            apply_schema(self.raw, schema)  # type: ignore[arg-type]

    def test_malformed_raw_frames_raise_configuration_error(self):
        with pytest.raises(ConfigurationError):
            apply_schema({"a": ["1"]}, [ColumnSpec("a", "numeric")])  # type: ignore[arg-type]
        with pytest.raises(ConfigurationError):
            apply_schema(
                pd.DataFrame([[1, 2]], columns=["a", "a"]),
                [ColumnSpec("a", "numeric")],
            )
        with pytest.raises(ConfigurationError):
            apply_schema(
                pd.DataFrame({"a": ["1", "2"]}, index=pd.Index([1, 1], name="row_id")),
                [ColumnSpec("a", "numeric")],
            )
        with pytest.raises(ConfigurationError):
            apply_schema(
                pd.DataFrame(
                    {"a": ["1", "2"]},
                    index=pd.Index([1, np.nan], name="row_id"),
                ),
                [ColumnSpec("a", "numeric")],
            )

    def test_non_string_data_columns_are_rejected(self):
        raw = pd.DataFrame([[1]], columns=[0])
        with pytest.raises(ConfigurationError):
            apply_schema(raw, [ColumnSpec("0", "ignore")])


# --------------------------------------------------------------------------- #
# validate_config
# --------------------------------------------------------------------------- #


class TestValidateConfig:
    def setup_method(self):
        self.schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric", 0.0, 100.0),
            ColumnSpec("site", "categorical"),
            ColumnSpec("record_id", "id"),
            ColumnSpec("note", "ignore"),
            ColumnSpec("when", "datetime"),
        ]
        raw = make_frame(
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

    def assert_invalid(self, config):
        with pytest.raises(ConfigurationError):
            validate_config(self.typed, self.schema, config)

    def test_valid_config_returns_none_including_stratum_and_zero_tolerance(self):
        assert validate_config(self.typed, self.schema, self.config) is None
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
        assert validate_config(self.typed, self.schema, with_stratum) is None

    def test_schema_subset_covering_required_fields_is_allowed(self):
        subset = [self.schema[0], self.schema[1], self.schema[2]]
        assert validate_config(self.typed, subset, self.config) is None

    @pytest.mark.parametrize(
        "config",
        [
            AnalysisConfig("missing", "score", "A", "B"),
            AnalysisConfig("group", "missing", "A", "B"),
            AnalysisConfig("group", "score", "A", "B", stratum_col="missing"),
            # 目标列必须是 numeric
            AnalysisConfig("group", "group", "A", "B"),
            AnalysisConfig("group", "record_id", "A", "B"),
            AnalysisConfig("group", "when", "A", "B"),
            AnalysisConfig("group", "note", "A", "B"),
            AnalysisConfig("group", "site", "A", "B"),
            # 分组字段必须是 categorical
            AnalysisConfig("score", "score", "A", "B"),
            AnalysisConfig("record_id", "score", "A", "B"),
            # 分层字段必须是 categorical
            AnalysisConfig("group", "score", "A", "B", stratum_col="score"),
            AnalysisConfig("group", "score", "A", "B", stratum_col="record_id"),
            AnalysisConfig("group", "score", "A", "B", stratum_col="when"),
        ],
    )
    def test_missing_fields_and_incompatible_roles_are_rejected(self, config):
        self.assert_invalid(config)

    @pytest.mark.parametrize(
        "config",
        [
            AnalysisConfig("group", "score", "A", "A"),
            AnalysisConfig("group", "score", "A", "C"),
            AnalysisConfig("group", "score", "C", "B"),
            AnalysisConfig("group", "score", " A ", "B"),
            AnalysisConfig("group", "score", "", "B"),
            AnalysisConfig("group", "score", 1, "B"),
        ],
    )
    def test_group_labels_must_be_distinct_existing_strings(self, config):
        self.assert_invalid(config)

    @pytest.mark.parametrize(
        "config",
        [
            AnalysisConfig("group", "score", "A", "B", stratum_col="group"),
            AnalysisConfig("group", "score", "A", "B", stratum_col="score"),
            AnalysisConfig("group", "score", "A", "B", stratum_col=""),
        ],
    )
    def test_stratum_must_differ_from_group_and_target(self, config):
        self.assert_invalid(config)

    @pytest.mark.parametrize(
        "field, value",
        [
            ("iqr_multiplier", value)
            for value in (0, 0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, "1.5", None)
        ]
        + [
            ("min_group_n", value)
            for value in (0, -1, 1.5, 2.0, True, "5", None)
        ]
        + [
            ("zero_tolerance", value)
            for value in (-1e-12, float("nan"), float("inf"), float("-inf"), True, "0", None)
        ],
    )
    def test_invalid_numeric_parameters_are_rejected(self, field, value):
        config = AnalysisConfig("group", "score", "A", "B", **{field: value})
        self.assert_invalid(config)

    @pytest.mark.parametrize(
        "bad_schema",
        [
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric", 10.0, 1.0)],
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric", float("nan"), 1.0)],
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric", 0.0, float("inf"))],
            [ColumnSpec("group", "categorical", minimum=0.0), ColumnSpec("score", "numeric")],
            [
                ColumnSpec("group", "categorical"),
                ColumnSpec("score", "numeric"),
                ColumnSpec("unknown", "ignore"),
            ],
            [
                ColumnSpec("group", "categorical"),
                ColumnSpec("score", "numeric"),
                ColumnSpec("score", "numeric"),
            ],
            [ColumnSpec("group", "categorical"), ColumnSpec("score", "text")],
            [ColumnSpec("group", "categorical")],  # 被引用的 score 不在 schema 中
        ],
    )
    def test_schema_boundary_and_structure_errors_are_rejected(self, bad_schema):
        with pytest.raises(ConfigurationError):
            validate_config(self.typed, bad_schema, self.config)

    def test_bad_frames_and_config_objects_raise_configuration_error(self):
        with pytest.raises(ConfigurationError):
            validate_config({"group": ["A"]}, self.schema, self.config)  # type: ignore[arg-type]
        with pytest.raises(ConfigurationError):
            validate_config(self.typed, self.schema, {"group_col": "group"})  # type: ignore[arg-type]
        duplicate_index = self.typed.copy()
        duplicate_index.index = pd.Index([1, 1, 3, 4, 5], name="row_id")
        with pytest.raises(ConfigurationError):
            validate_config(duplicate_index, self.schema, self.config)
        nan_index = self.typed.copy()
        nan_index.index = pd.Index([1, np.nan, 3, 4, 5], name="row_id")
        with pytest.raises(ConfigurationError):
            validate_config(nan_index, self.schema, self.config)
        duplicate_columns = self.typed.copy()
        duplicate_columns.columns = ["group", "group", "site", "record_id", "note", "when"]
        with pytest.raises(ConfigurationError):
            validate_config(duplicate_columns, self.schema, self.config)

    def test_small_or_all_missing_samples_are_result_states_not_config_errors(self):
        raw = make_frame(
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
        assert validate_config(typed, schema, config) is None

    def test_validate_config_does_not_modify_inputs(self):
        typed_before = self.typed.copy(deep=True)
        schema_before = list(self.schema)
        config_before = self.config
        assert validate_config(self.typed, self.schema, self.config) is None
        pd.testing.assert_frame_equal(self.typed, typed_before)
        assert self.schema == schema_before
        assert self.config == config_before


# --------------------------------------------------------------------------- #
# quality.py 依赖的私有辅助函数契约
# --------------------------------------------------------------------------- #


class TestQualityFacingHelpers:
    @pytest.mark.parametrize(
        "value, expected",
        [
            (None, True),
            (pd.NA, True),
            (pd.NaT, True),
            (np.nan, True),
            ("", True),
            ("   ", True),
            (" x ", False),
            (0, False),
            (0.0, False),
            (False, False),
        ],
    )
    def test_is_missing_value(self, value, expected):
        assert _is_missing_value(value) is expected

    def test_require_frame_checks_frame_columns_and_index(self):
        frame = make_frame({"a": ["1"]})
        assert _require_frame(frame, "raw_df") is frame
        with pytest.raises(ConfigurationError):
            _require_frame({"a": ["1"]}, "raw_df")
        with pytest.raises(ConfigurationError):
            _require_frame(pd.DataFrame([[1, 2]], columns=["a", "a"]), "raw_df")
        with pytest.raises(ConfigurationError):
            _require_frame(
                pd.DataFrame({"a": ["1", "2"]}, index=pd.Index([1, 1], name="row_id")),
                "raw_df",
            )
        with pytest.raises(ConfigurationError):
            _require_frame(
                pd.DataFrame(
                    {"a": ["1", "2"]},
                    index=pd.Index([1, np.nan], name="row_id"),
                ),
                "raw_df",
            )

    def test_validate_schema_map_returns_mapping_and_checks_coverage(self):
        columns = ["group", "score"]
        schema = [
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric", 0.0, 100.0),
        ]
        mapping = _validate_schema_map(schema, columns, require_all=True)
        assert set(mapping) == {"group", "score"}
        assert mapping["score"].kind == "numeric"
        assert _validate_schema_map(schema, columns, require_all=False) == mapping

        # 子集模式允许未覆盖全部数据列
        subset = _validate_schema_map(schema[:1], columns, require_all=False)
        assert set(subset) == {"group"}
        with pytest.raises(ConfigurationError):
            _validate_schema_map(schema[:1], columns, require_all=True)
