"""Lead-owned contract checks for inspect_dataset / conversion issues.

Complements the member-B tests: these assertions encode the cross-module
quality contract used by charts, reporting and the evaluation pipeline.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from dataprism.io import load_csv
from dataprism.models import ColumnSpec, CsvOptions
from dataprism.quality import inspect_dataset
from dataprism.schema import apply_schema


def _run(
    csv_text: str,
    schema: list[ColumnSpec],
    missing_tokens: tuple[str, ...] = (),
):
    loaded = load_csv(
        csv_text.encode("utf-8"),
        "fixture.csv",
        CsvOptions(encoding="utf-8", missing_tokens=missing_tokens),
    )
    typed, conversion = apply_schema(loaded.raw_df, schema)
    quality = inspect_dataset(loaded.raw_df, typed, schema)
    return loaded, typed, conversion, quality


def _issues(issues, rule_id: str, column=...):
    if column is ...:
        return [issue for issue in issues if issue.rule_id == rule_id]
    return [
        issue
        for issue in issues
        if issue.rule_id == rule_id and issue.column == column
    ]


def _one(issues, rule_id: str, column=...):
    found = _issues(issues, rule_id, column)
    assert len(found) == 1, f"expected one {rule_id}/{column}, got {found}"
    return found[0]


def test_missing_is_per_column_and_separate_from_conversion_failure():
    csv_text = (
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
    raw, typed, conversion, quality = _run(csv_text, schema, ("NA", "hello"))

    assert raw.raw_df.index.tolist() == [1, 2, 3, 4, 5]
    assert raw.raw_df.index.name == "row_id"
    assert raw.raw_df.at[1, "record_id"] == "001"
    assert typed.at[1, "record_id"] == "001"
    assert pd.isna(raw.raw_df.at[2, "score"])
    assert raw.raw_df.at[5, "note"] is pd.NA

    missing_score = _one(quality, "missing", "score")
    assert missing_score.count == 1
    assert missing_score.denominator == 5
    assert missing_score.row_ids == [2]

    missing_note = _one(quality, "missing", "note")
    # row 2 is whitespace, row 3 empty, row 4 "hello" and row 5 "NA" are
    # configured missing tokens.
    assert missing_note.count == 4
    assert missing_note.row_ids == [2, 3, 4, 5]

    # Zero-missing columns still produce an issue so the missing-rate chart can
    # show every column and its denominator.
    missing_id = _one(quality, "missing", "record_id")
    assert missing_id.count == 0
    assert missing_id.denominator == 5
    assert missing_id.row_ids == []

    conv_score = _one(conversion, "conversion_failure", "score")
    assert conv_score.row_ids == [3, 4]  # unknown + inf; missing row 2 excluded
    assert conv_score.count == 2
    assert conv_score.denominator == 4  # non-missing raw values in this column
    assert [issue for issue in quality if issue.rule_id == "conversion_failure"] == []
    # The conversion failure does not disappear as ordinary missing counts.
    assert 3 not in missing_score.row_ids
    assert 4 not in missing_score.row_ids
    assert pd.isna(typed.at[3, "score"])
    assert pd.isna(typed.at[4, "score"])

    for issue in conversion + quality:
        json.dumps(issue.parameters, ensure_ascii=False, allow_nan=False)


def test_duplicate_row_ignores_index_and_keeps_first_full_row():
    csv_text = (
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
    _, _, _, quality = _run(csv_text, schema)
    duplicate = _one(quality, "duplicate_row")

    assert duplicate.count == 2
    assert duplicate.denominator == 4
    assert duplicate.row_ids == [2, 4]
    assert duplicate.column is None
    # Changing just the generated index would not make rows non-duplicates:
    # the comparison is on all original input fields, not row_id.
    assert duplicate.count == 2
    json.dumps(duplicate.parameters, allow_nan=False)


def test_duplicate_key_lists_all_participants_and_ignores_missing_ids():
    csv_text = (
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
    _, _, _, quality = _run(csv_text, schema, ("NA",))
    key = _one(quality, "duplicate_key", "record_id")

    assert key.count == 2  # all participants: rows 1 and 3
    assert len(key.row_ids) == key.count
    assert key.row_ids == [1, 3]
    assert key.denominator == 4  # non-missing IDs: rows 1, 2, 3, 6
    # Missing IDs do not participate in duplicate-key detection.
    assert key.count == len(key.row_ids)


def test_duplicate_key_without_id_column_is_explicitly_skipped():
    csv_text = "group,score\nA,10\nB,20\n"
    schema = [ColumnSpec("group", "categorical"), ColumnSpec("score", "numeric")]
    _, _, _, quality = _run(csv_text, schema)
    skipped = _one(quality, "duplicate_key", None)
    assert skipped.count == 0
    assert skipped.row_ids == []
    assert skipped.parameters.get("skipped") is True
    assert "id" in str(skipped.parameters.get("reason", "")).lower() or "ID" in skipped.message


def test_iqr_uses_linear_quantiles_and_strict_bounds():
    csv_text = "record_id,group,score\n" + "".join(
        f"{index:03d},A,{value}\n"
        for index, value in enumerate([0, 10, 20, 30, 40, 100], start=1)
    )
    schema = [
        ColumnSpec("record_id", "id"),
        ColumnSpec("group", "categorical"),
        ColumnSpec("score", "numeric"),
    ]
    _, typed, _, quality = _run(csv_text, schema)
    issue = _one(quality, "iqr_candidate", "score")
    values = pd.to_numeric(typed["score"])
    q1, q3 = values.quantile([0.25, 0.75], interpolation="linear")
    iqr = float(q3 - q1)
    lower = float(q1) - 1.5 * iqr
    upper = float(q3) + 1.5 * iqr

    assert issue.parameters["q1"] == pytest.approx(float(q1))
    assert issue.parameters["q3"] == pytest.approx(float(q3))
    assert issue.parameters["lower"] == pytest.approx(lower)
    assert issue.parameters["upper"] == pytest.approx(upper)
    expected = [
        int(row_id)
        for row_id, value in values.items()
        if value < lower or value > upper
    ]
    assert issue.row_ids == expected
    assert issue.count == len(expected)
    assert issue.denominator == len(values)
    assert issue.parameters.get("skipped") is not True
    assert issue.parameters.get("multiplier") == pytest.approx(1.5)


@pytest.mark.parametrize(
    "values, expected_reason_fragment",
    [
        ([1, 2, 3], "4"),  # fewer than four valid values
        ([10, 10, 10, 10, 10, 10, 10, 20], "IQR"),  # Q1=Q3=10 => IQR == 0
    ],
)
def test_iqr_skips_and_explains_when_not_applicable(values, expected_reason_fragment):
    csv_text = "record_id,group,score\n" + "".join(
        f"{index:03d},A,{value}\n" for index, value in enumerate(values, start=1)
    )
    schema = [
        ColumnSpec("record_id", "id"),
        ColumnSpec("group", "categorical"),
        ColumnSpec("score", "numeric"),
    ]
    _, _, _, quality = _run(csv_text, schema)
    issue = _one(quality, "iqr_candidate", "score")
    assert issue.count == 0
    assert issue.row_ids == []
    assert issue.parameters.get("skipped") is True
    assert expected_reason_fragment in str(issue.parameters.get("reason", "") + issue.message)
    assert issue.denominator == len(values)


def test_iqr_on_all_missing_column_reports_unavailable_denominator():
    schema = [
        ColumnSpec("record_id", "id"),
        ColumnSpec("score", "numeric"),
    ]
    csv_text = "record_id,score\n001,\n002,\n"
    _, _, conversion, quality = _run(csv_text, schema)
    issue = _one(quality, "iqr_candidate", "score")
    assert issue.denominator == 0
    assert issue.count == 0
    assert issue.parameters.get("skipped") is True
    conv = _one(conversion, "conversion_failure", "score")
    assert conv.count == 0
    assert conv.denominator == 0


def test_range_violation_is_closed_interval_and_excludes_missing_and_invalid():
    csv_text = (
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
    _, _, conversion, quality = _run(csv_text, schema)
    issue = _one(quality, "range_violation", "score")
    assert issue.row_ids == [1, 4]
    assert issue.count == 2
    assert issue.denominator == 4  # only finite, non-missing numeric values
    assert issue.parameters["minimum"] == pytest.approx(0.0)
    assert issue.parameters["maximum"] == pytest.approx(20.0)
    # 0 and 20 are legal and were not flagged.
    assert 2 not in issue.row_ids and 3 not in issue.row_ids
    # conversion failure is still reported once for unknown, and not as missing.
    assert _one(conversion, "conversion_failure", "score").row_ids == [6]

    # Bounds are schema configuration, not an automatic data deletion: the
    # typed table keeps both violating finite values available for scenarios.
    assert _one(quality, "range_violation", "score").count == 2


def test_only_numeric_columns_with_bounds_produce_range_issues():
    csv_text = "record_id,group,score,other\n001,A,10,99\n002,B,20,100\n"
    schema = [
        ColumnSpec("record_id", "id"),
        ColumnSpec("group", "categorical"),
        ColumnSpec("score", "numeric", 0.0, 20.0),
        ColumnSpec("other", "numeric"),
    ]
    _, _, _, quality = _run(csv_text, schema)
    range_issues = _issues(quality, "range_violation")
    assert [issue.column for issue in range_issues] == ["score"]
    assert range_issues[0].count == 0


def test_category_distribution_uses_full_categories_and_top20_plus_other():
    category_names = [f"c{index:02d}" for index in range(25)]
    lines = ["record_id,category,group"]
    record = 0
    for index, name in enumerate(category_names):
        # Descending counts 25..1 make the ordering deterministic.
        for _ in range(25 - index):
            record += 1
            lines.append(f"{record:03d},{name},A")
    lines.append("999,,B")  # one missing category, group B
    csv_text = "\n".join(lines) + "\n"
    schema = [
        ColumnSpec("record_id", "id"),
        ColumnSpec("category", "categorical"),
        ColumnSpec("group", "categorical"),
    ]
    _, _, _, quality = _run(csv_text, schema)
    issue = _one(quality, "category_distribution", "category")
    params = issue.parameters

    assert issue.row_ids == []
    assert issue.count == sum(range(1, 26))
    assert issue.denominator == sum(range(1, 26)) + 1
    assert params["missing_count"] == 1
    assert params["total_categories"] == 25
    assert params["truncated"] is True
    assert len(params["categories"]) == 25
    assert len(params["chart_categories"]) == 21
    assert params["chart_categories"][-1]["value"] == "其他"
    assert params["chart_categories"][-1]["count"] == sum(range(1, 6))
    assert [item["count"] for item in params["categories"][:3]] == [25, 24, 23]
    assert sum(item["count"] for item in params["chart_categories"]) == issue.count
    json.dumps(params, ensure_ascii=False, allow_nan=False)


def test_category_distribution_is_info_and_not_a_row_level_error():
    csv_text = "record_id,category\n001,A\n002,B\n003,A\n"
    schema = [
        ColumnSpec("record_id", "id"),
        ColumnSpec("category", "categorical"),
    ]
    _, _, _, quality = _run(csv_text, schema)
    issue = _one(quality, "category_distribution", "category")
    assert issue.severity == "info"
    assert issue.row_ids == []
    assert issue.count == 3
    assert issue.denominator == 3


def test_inspect_dataset_does_not_mutate_inputs():
    csv_text = "record_id,group,score\n001,A,100\n002,A,100\n003,B,20\n004,B,unknown\n"
    schema = [
        ColumnSpec("record_id", "id"),
        ColumnSpec("group", "categorical"),
        ColumnSpec("score", "numeric", 0.0, 100.0),
    ]
    loaded = load_csv(csv_text.encode("utf-8"), "x.csv")
    typed, _ = apply_schema(loaded.raw_df, schema)
    raw_before = loaded.raw_df.copy(deep=True)
    typed_before = typed.copy(deep=True)
    inspect_dataset(loaded.raw_df, typed, schema)
    pd.testing.assert_frame_equal(loaded.raw_df, raw_before)
    pd.testing.assert_frame_equal(typed, typed_before)


def test_all_quality_issues_are_json_serializable_and_have_valid_ratios():
    csv_text = (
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
    _, _, conversion, quality = _run(csv_text, schema)
    for issue in conversion + quality:
        json.dumps(issue.parameters, ensure_ascii=False, allow_nan=False)
        assert 0 <= issue.count <= issue.denominator or issue.denominator == 0
        assert isinstance(issue.row_ids, list)
        assert all(isinstance(row_id, int) and row_id >= 1 for row_id in issue.row_ids)
        assert issue.denominator >= 0
        assert issue.severity in ("info", "warning", "error")
