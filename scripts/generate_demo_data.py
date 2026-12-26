#!/usr/bin/env python3
"""Generate DataPrism's deterministic synthetic demo datasets.

The generator uses the fixed seed 42, never touches the network and writes only
UTF-8 / LF files below ``data/demo`` by default:

* ``clean.csv``              90 synthetic records, two groups, three sites,
                             deliberately free of missing/duplicate/invalid
                             values and of IQR candidates.
* ``injected.csv``           ``clean.csv`` plus known missing cells, illegal
                             numeric strings and full-row duplicates appended at
                             the end.
* ``injected_truth.json``    exact operations and expected rule row_id sets.
* ``simpson.csv``            exact Simpson's-paradox teaching example (200 rows).
* ``outlier_sensitive.csv``  exact outlier-sensitivity teaching example (14 rows).

``row_id`` always means the 1-based data record position in the CSV (header
excluded); ``output_position`` is the corresponding 0-based position.  This is
different from the business identifier ``record_id``.

Run ``python scripts/generate_demo_data.py`` to (re)generate the files and
``python scripts/generate_demo_data.py --check`` to verify that the files on
disk are byte-identical to a fresh deterministic regeneration (for CI).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "demo"
DEFAULT_SEED = 42
GENERATOR = "scripts/generate_demo_data.py"
GENERATOR_VERSION = "0.1.0"
TRUTH_VERSION = "1.0"

CLEAN_HEADER = ["record_id", "group", "site", "score"]
INJECTED_HEADER = CLEAN_HEADER
SIMPSON_HEADER = ["record_id", "group", "grade", "score"]
OUTLIER_HEADER = ["record_id", "group", "score"]

DEMO_FILES = (
    "clean.csv",
    "injected.csv",
    "injected_truth.json",
    "simpson.csv",
    "outlier_sensitive.csv",
)

# Same tracked rule keys that the Student contamination truth uses: column
# scoped rules are "<rule_id>:<column>", the row level duplicate rule has no
# column suffix.  The demo has no range configuration, so no range key exists.
DEMO_RULE_KEYS = (
    "missing:score",
    "conversion_failure:score",
    "duplicate_row",
    "duplicate_key:record_id",
)

# --------------------------------------------------------------------------
# Design constants (fixed seed 42 -> fixed rows / operations)
# --------------------------------------------------------------------------
SITES = ("north", "central", "south")
GROUPS = ("A", "B")

# 15 symmetric offsets sum to zero for each group x site cell.  With the bases
# and site effects below: group A mean = 78, group B mean = 70; site means are
# north 81/73, central 78/70, south 75/67.  Scores stay in [63, 85], so the
# pooled IQR fences are [58, 90] and there are no IQR candidates.
CLEAN_OFFSETS = (-4, -3, -2, -2, -1, -1, 0, 0, 0, 1, 1, 2, 2, 3, 4)
CLEAN_BASE = {"A": 78, "B": 70}
SITE_EFFECT = {"north": 3, "central": 0, "south": -3}

# Injected rows are hand-picked, disjoint 1-based source row numbers:
# missing and type errors never touch a row that is also duplicated, and the
# rows used as duplication sources are copied from the untouched clean rows.
INJECTED_MISSING_ROWS = (4, 22, 38, 51, 70)
INJECTED_TYPE_ERROR_ROWS = (9, 58)
INJECTED_DUPLICATE_ROWS = (12, 80)

SIMPSON_YEAR1_A = [65, 67, 68, 69, 70, 70, 71, 72, 73, 75]
SIMPSON_YEAR1_B = [71, 72, 73, 74, 75, 75, 76, 77, 78, 79] * 9
SIMPSON_YEAR2_A = [86, 87, 88, 89, 90, 90, 91, 92, 93, 94] * 9
SIMPSON_YEAR2_B = [90, 92, 93, 94, 95, 95, 96, 97, 98, 100]

OUTLIER_A = [40] * 6 + [1000]
OUTLIER_B = [50] * 7

SUGGESTED_CONFIG = {
    "group_col": "group",
    "value_col": "score",
    "group_a": "A",
    "group_b": "B",
    "stratum_col": "site",
    "iqr_multiplier": 1.5,
    "min_group_n": 5,
    "zero_tolerance": 1e-9,
}


# --------------------------------------------------------------------------
# Small numeric / CSV helpers
# --------------------------------------------------------------------------
def _parse_finite(raw: Any) -> float | None:
    """Return a finite float, or ``None`` for missing / invalid / non-finite."""
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "":
        return None
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    if not items:
        raise ValueError("mean of empty sequence")
    return math.fsum(items) / len(items)


def _linear_quantile(values: Sequence[float], probability: float) -> float:
    """Quantile with linear interpolation, equivalent to pandas/numpy default."""
    ordered = sorted(float(v) for v in values)
    if not ordered:
        raise ValueError("quantile of empty sequence")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _iqr_fences(values: Sequence[float], multiplier: float = 1.5) -> tuple[float, float, float]:
    """Return (q1, q3, iqr); raises for fewer than 4 values."""
    q1 = _linear_quantile(values, 0.25)
    q3 = _linear_quantile(values, 0.75)
    return q1, q3, q3 - q1


def iqr_candidate_row_ids(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[int]:
    """Row ids flagged by the pooled IQR candidate rule for ``score``.

    This mirrors the documented quality rule: at least 4 finite values and a
    non-zero IQR are required; only values strictly outside the fences count.
    IQR candidates are *not* injected truth -- this helper only feeds the
    non-truth diagnostics field and sanity checks.
    """
    score_idx = header.index("score")
    pairs: list[tuple[float, int]] = []
    for pos, row in enumerate(rows):
        value = _parse_finite(row[score_idx])
        if value is not None:
            pairs.append((value, pos + 1))
    values = [value for value, _ in pairs]
    if len(values) < 4:
        return []
    q1, q3, iqr = _iqr_fences(values)
    if iqr == 0:
        return []
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return sorted(row_id for value, row_id in pairs if value < lower or value > upper)


def _csv_bytes(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> bytes:
    """Serialise rows as UTF-8, LF-only, minimal-quoting CSV."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(list(header))
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"row width {len(row)} != header width {len(header)}")
        writer.writerow(list(row))
    return buffer.getvalue().encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(payload: Any) -> bytes:
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    return (text + "\n").encode("utf-8")


def _role_row_map(header: Sequence[str], rows: Sequence[Sequence[str]], column: str) -> dict[str, Any]:
    idx = header.index(column)
    return {row[0]: row[idx] for row in rows}


# --------------------------------------------------------------------------
# Dataset builders
# --------------------------------------------------------------------------
def build_clean_rows(seed: int = DEFAULT_SEED) -> list[list[str]]:
    """Build the 90-row clean demo table deterministically."""
    rng = random.Random(seed)
    rows: list[list[str]] = []
    for site in SITES:
        for group in GROUPS:
            offsets = list(CLEAN_OFFSETS)
            rng.shuffle(offsets)
            for offset in offsets:
                score = CLEAN_BASE[group] + SITE_EFFECT[site] + offset
                rows.append([f"D{len(rows) + 1:03d}", group, site, str(score)])
    return rows


def build_simpson_rows() -> list[list[str]]:
    """Build the exact 200-row Simpson's-paradox teaching table."""
    specs: tuple[tuple[str, str, Sequence[int]], ...] = (
        ("year1", "A", SIMPSON_YEAR1_A),
        ("year1", "B", SIMPSON_YEAR1_B),
        ("year2", "A", SIMPSON_YEAR2_A),
        ("year2", "B", SIMPSON_YEAR2_B),
    )
    rows: list[list[str]] = []
    for grade, group, scores in specs:
        for score in scores:
            rows.append([f"S{len(rows) + 1:03d}", group, grade, str(score)])
    return rows


def build_outlier_rows() -> list[list[str]]:
    """Build the exact 14-row outlier-sensitivity teaching table."""
    rows: list[list[str]] = []
    for group, scores in (("A", OUTLIER_A), ("B", OUTLIER_B)):
        for score in scores:
            rows.append([f"O{len(rows) + 1:03d}", group, str(score)])
    return rows


def evaluate_demo_rules(header: Sequence[str], rows: Sequence[Sequence[str]]) -> dict[str, list[int]]:
    """Independently recompute the demo truth rules on a raw string table.

    Implements the documented semantics for the demo schema only:
    blank -> missing; raw non-missing score that is not a finite number ->
    conversion_failure; whole-row exact duplicates keep the first row;
    duplicate_key lists every non-missing record_id participant.
    IQR candidates are deliberately not part of truth.
    """
    score_idx = header.index("score")
    record_idx = header.index("record_id")

    def is_missing(raw: str) -> bool:
        return str(raw).strip() == ""

    missing_rows: list[int] = []
    conversion_rows: list[int] = []
    for pos, row in enumerate(rows):
        raw = row[score_idx]
        if is_missing(raw):
            missing_rows.append(pos + 1)
        elif _parse_finite(raw) is None:
            conversion_rows.append(pos + 1)

    # Full-row duplicates on the raw fields (row_id is not a column here).
    first_seen: dict[tuple[Any, ...], int] = {}
    duplicate_rows: list[int] = []
    for pos, row in enumerate(rows):
        key = tuple(None if is_missing(cell) else str(cell) for cell in row)
        if key in first_seen:
            duplicate_rows.append(pos + 1)
        else:
            first_seen[key] = pos + 1

    # duplicate_key: all participants (including the first occurrence).
    id_counts = Counter(
        str(row[record_idx]).strip()
        for row in rows
        if not is_missing(row[record_idx])
    )
    duplicate_key_rows = sorted(
        pos + 1
        for pos, row in enumerate(rows)
        if not is_missing(row[record_idx])
        and id_counts[str(row[record_idx]).strip()] > 1
    )

    return {
        "missing:score": sorted(missing_rows),
        "conversion_failure:score": sorted(conversion_rows),
        "duplicate_row": sorted(duplicate_rows),
        "duplicate_key:record_id": duplicate_key_rows,
    }


def build_injected_rows(
    clean_rows: Sequence[Sequence[str]],
) -> tuple[list[list[str]], list[dict[str, Any]]]:
    """Apply the fixed demo injections and return (output rows, operations).

    Original rows 1..90 keep their order.  Two untouched clean rows are copied
    in full (including ``record_id``) and appended as output rows 91 and 92.
    Missing cells and illegal numeric strings are applied only to original
    rows that are not duplication sources, so operations never overlap in a
    way that would make truth ambiguous.
    """
    header = list(INJECTED_HEADER)
    total = len(clean_rows)
    missing_rows = list(INJECTED_MISSING_ROWS)
    type_rows = list(INJECTED_TYPE_ERROR_ROWS)
    duplicate_rows = list(INJECTED_DUPLICATE_ROWS)
    modified = set(missing_rows) | set(type_rows)
    if modified & set(duplicate_rows):
        raise AssertionError("missing/type-error rows must not be duplication sources")
    if len(modified) != len(missing_rows) + len(type_rows):
        raise AssertionError("demo injection rows must be disjoint")
    if not all(1 <= r <= total for r in list(modified) + duplicate_rows):
        raise AssertionError("demo injection row number out of range")

    out = [list(row) for row in clean_rows]
    raw_ops: list[dict[str, Any]] = []

    for row_id in sorted(missing_rows):
        before = str(out[row_id - 1][3])
        if _parse_finite(before) is None:
            raise AssertionError(f"missing injection row {row_id} has no valid numeric score")
        out[row_id - 1][3] = ""
        raw_ops.append(
            {
                "contamination": "missing",
                "action": "set_missing",
                "source_record_id": str(clean_rows[row_id - 1][0]),
                "source_row_id": row_id,
                "output_row_id": row_id,
                "output_position": row_id - 1,
                "column": "score",
                "before": before,
                "after": "",
                "reason": (
                    "missing: set score to an empty string on an original, non-duplicated "
                    "record; raw value becomes missing"
                ),
            }
        )

    for row_id in sorted(type_rows):
        before = str(out[row_id - 1][3])
        if _parse_finite(before) is None:
            raise AssertionError(f"type-error injection row {row_id} has no valid numeric score")
        out[row_id - 1][3] = "unknown"
        raw_ops.append(
            {
                "contamination": "type_error",
                "action": "set_type_error",
                "source_record_id": str(clean_rows[row_id - 1][0]),
                "source_row_id": row_id,
                "output_row_id": row_id,
                "output_position": row_id - 1,
                "column": "score",
                "before": before,
                "after": "unknown",
                "reason": (
                    "type_error: replace score with the non-numeric string 'unknown' "
                    "on an original, non-duplicated record; raw value is not missing"
                ),
            }
        )

    for source_row in duplicate_rows:
        copied = list(clean_rows[source_row - 1])
        if out[source_row - 1] != list(clean_rows[source_row - 1]):
            raise AssertionError("a duplication source row was modified by another operation")
        out.append(copied)
        position = len(out) - 1
        raw_ops.append(
            {
                "contamination": "duplicate_rows",
                "action": "append_duplicate",
                "source_record_id": str(copied[0]),
                "source_row_id": source_row,
                "output_row_id": position + 1,
                "output_position": position,
                "column": None,
                "before": None,
                "after": None,
                "copied_from_output_row_id": source_row,
                "copied_row": dict(zip(header, copied)),
                "reason": (
                    f"duplicate_rows: append a full-row duplicate of source record "
                    f"{copied[0]} (all fields including record_id copied unchanged) "
                    f"at the end of the file"
                ),
            }
        )

    raw_ops.sort(key=lambda op: op["output_row_id"])
    operations: list[dict[str, Any]] = []
    for index, op in enumerate(raw_ops):
        ordered = {"operation_index": index}
        ordered.update(op)
        operations.append(ordered)
    return out, operations


# --------------------------------------------------------------------------
# Validation of design invariants (actual values computed from the rows)
# --------------------------------------------------------------------------
def _assert_close(actual: float, expected: float, label: str, tolerance: float = 1e-12) -> None:
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=tolerance):
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


def _validate_clean_rows(rows: Sequence[Sequence[str]]) -> None:
    assert len(rows) == 90, f"clean.csv must have 90 rows, got {len(rows)}"
    assert all(len(row) == 4 for row in rows), "clean.csv row width"
    ids = [row[0] for row in rows]
    assert ids == [f"D{i:03d}" for i in range(1, 91)], "clean record_id must be unique D001..D090"
    assert all(cell.strip() != "" for row in rows for cell in row), "clean.csv has no missing cells"
    group_counts = Counter(row[1] for row in rows)
    assert group_counts == {"A": 45, "B": 45}, f"clean group counts: {dict(group_counts)}"
    site_counts = Counter(row[2] for row in rows)
    assert site_counts == {"north": 30, "central": 30, "south": 30}, f"clean site counts: {dict(site_counts)}"
    combo_counts = Counter((row[1], row[2]) for row in rows)
    assert all(count == 15 for count in combo_counts.values()) and len(combo_counts) == 6

    scores: list[float] = []
    for row in rows:
        value = _parse_finite(row[3])
        assert value is not None and value == int(value), f"clean score not an integer: {row[3]!r}"
        assert 0 <= value <= 100, f"clean score outside sensible 0..100: {value}"
        scores.append(value)
    assert len(set(tuple(row) for row in rows)) == 90, "clean.csv must contain no full-row duplicates"
    assert len(set(ids)) == 90
    assert iqr_candidate_row_ids(CLEAN_HEADER, rows) == [], "clean.csv must have no IQR candidates"
    for group in GROUPS:
        subset = [row for row in rows if row[1] == group]
        assert iqr_candidate_row_ids(CLEAN_HEADER, subset) == [], f"clean group {group} IQR candidates"

    # Known design means, recomputed from the generated values.
    _assert_close(_mean(float(row[3]) for row in rows if row[1] == "A"), 78.0, "clean A mean")
    _assert_close(_mean(float(row[3]) for row in rows if row[1] == "B"), 70.0, "clean B mean")
    expected_site_means = {
        ("A", "north"): 81.0,
        ("B", "north"): 73.0,
        ("A", "central"): 78.0,
        ("B", "central"): 70.0,
        ("A", "south"): 75.0,
        ("B", "south"): 67.0,
    }
    for (group, site), expected_mean in expected_site_means.items():
        actual = _mean(float(row[3]) for row in rows if row[1] == group and row[2] == site)
        _assert_close(actual, expected_mean, f"clean mean {group}/{site}")


def _validate_simpson_rows(rows: Sequence[Sequence[str]]) -> None:
    assert len(rows) == 200, f"simpson.csv must have exactly 200 rows, got {len(rows)}"
    assert all(len(row) == 4 for row in rows)
    ids = [row[0] for row in rows]
    assert ids == [f"S{i:03d}" for i in range(1, 201)], "simpson record_id must be unique S001..S200"
    assert len(set(ids)) == 200
    assert all(cell.strip() != "" for row in rows for cell in row)
    groups = Counter(row[1] for row in rows)
    assert groups == {"A": 100, "B": 100}, f"simpson group counts: {dict(groups)}"
    grades = Counter(row[2] for row in rows)
    assert grades == {"year1": 100, "year2": 100}, f"simpson grade counts: {dict(grades)}"
    scores = [_parse_finite(row[3]) for row in rows]
    assert all(value is not None and value == int(value) for value in scores)
    assert len(set(tuple(row) for row in rows)) == 200, "simpson full rows must be unique"
    assert iqr_candidate_row_ids(SIMPSON_HEADER, rows) == [], "simpson.csv must have no IQR candidates"

    cells = {
        ("year1", "A"): (10, 70.0),
        ("year1", "B"): (90, 75.0),
        ("year2", "A"): (90, 90.0),
        ("year2", "B"): (10, 95.0),
    }
    observed: dict[tuple[str, str], tuple[int, float]] = {}
    for key, (expected_n, expected_mean) in cells.items():
        subset = [float(row[3]) for row in rows if row[2] == key[0] and row[1] == key[1]]
        assert len(subset) == expected_n, f"simpson cell {key} n={len(subset)} expected {expected_n}"
        actual_mean = _mean(subset)
        _assert_close(actual_mean, expected_mean, f"simpson cell {key} mean")
        observed[key] = (len(subset), actual_mean)

    overall_a = _mean(float(row[3]) for row in rows if row[1] == "A")
    overall_b = _mean(float(row[3]) for row in rows if row[1] == "B")
    _assert_close(overall_a, 88.0, "simpson overall A mean")
    _assert_close(overall_b, 77.0, "simpson overall B mean")
    overall_diff = overall_a - overall_b
    _assert_close(overall_diff, 11.0, "simpson overall A-B difference")

    for grade in ("year1", "year2"):
        mean_a = observed[(grade, "A")][1]
        mean_b = observed[(grade, "B")][1]
        within_diff = mean_a - mean_b
        _assert_close(within_diff, -5.0, f"simpson {grade} within-grade A-B difference")

    # The whole point of the teaching example: positive overall, negative in
    # both observed strata (complete reversal against matched overall).
    assert overall_diff > 0 and all(
        observed[(grade, "A")][1] - observed[(grade, "B")][1] < 0 for grade in ("year1", "year2")
    ), "simpson direction reversal invariant failed"


def _validate_outlier_rows(rows: Sequence[Sequence[str]]) -> None:
    assert len(rows) == 14, f"outlier_sensitive.csv must have 14 rows, got {len(rows)}"
    assert all(len(row) == 3 for row in rows)
    ids = [row[0] for row in rows]
    assert ids == [f"O{i:03d}" for i in range(1, 15)], "outlier record_id must be unique O001..O014"
    assert len(set(ids)) == 14
    assert len(set(tuple(row) for row in rows)) == 14, "outlier rows must be unique via record_id"
    a_scores = [_parse_finite(row[2]) for row in rows if row[1] == "A"]
    b_scores = [_parse_finite(row[2]) for row in rows if row[1] == "B"]
    assert a_scores == [40.0] * 6 + [1000.0], f"outlier A values: {a_scores}"
    assert b_scores == [50.0] * 7, f"outlier B values: {b_scores}"

    mean_a = _mean(a_scores)  # type: ignore[arg-type]
    mean_b = _mean(b_scores)  # type: ignore[arg-type]
    diff_s0 = mean_a - mean_b
    assert diff_s0 > 0, "S0 must have A higher"
    _assert_close(mean_a, 1240.0 / 7.0, "outlier A mean")
    _assert_close(mean_b, 50.0, "outlier B mean")

    all_scores = [value for value in a_scores + b_scores if value is not None]
    q1, q3, iqr = _iqr_fences(all_scores)
    assert iqr > 0, "merged IQR must be non-zero for S2 to filter"
    _assert_close(q1, 40.0, "outlier Q1")
    _assert_close(q3, 50.0, "outlier Q3")
    _assert_close(iqr, 10.0, "outlier merged IQR")
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    # Simulate S2 on the merged A/B target values: no duplicate rows, then
    # filter strictly outside the IQR fences.
    kept: list[tuple[str, float]] = []
    removed: list[int] = []
    for pos, row in enumerate(rows):
        value = _parse_finite(row[2])
        assert value is not None
        if value < lower or value > upper:
            removed.append(pos + 1)
        else:
            kept.append((row[1], value))
    assert removed == [7], f"only the 1000 outlier row should be filtered, got {removed}"
    s2_a = [value for group, value in kept if group == "A"]
    s2_b = [value for group, value in kept if group == "B"]
    assert s2_a == [40.0] * 6 and s2_b == [50.0] * 7, "S2 sample must drop only the 1000 value"
    diff_s2 = _mean(s2_a) - _mean(s2_b)
    assert diff_s2 < 0, "S2 must have B higher"
    _assert_close(diff_s2, -10.0, "outlier S2 A-B difference")
    assert (diff_s0 > 0) and (diff_s2 < 0), "outlier direction must reverse from S0 to S2"
    assert iqr_candidate_row_ids(OUTLIER_HEADER, rows) == [7], "outlier IQR candidate must be row 7 only"


def _validate_injected(
    clean_rows: Sequence[Sequence[str]],
    injected_rows: Sequence[Sequence[str]],
    truth: dict[str, Any],
) -> None:
    assert len(injected_rows) == 92, f"injected.csv must have 92 rows, got {len(injected_rows)}"
    assert all(len(row) == 4 for row in injected_rows)
    assert [row[0] for row in injected_rows[:90]] == [row[0] for row in clean_rows]
    assert [row[0] for row in injected_rows[90:]] == ["D012", "D080"]
    assert injected_rows[90] == clean_rows[11] and injected_rows[91] == clean_rows[79]

    missing_rows = set(INJECTED_MISSING_ROWS)
    type_rows = set(INJECTED_TYPE_ERROR_ROWS)
    for pos, clean_row in enumerate(clean_rows):
        row_id = pos + 1
        injected_row = injected_rows[pos]
        if row_id in missing_rows:
            assert injected_row[3] == "", f"row {row_id} score should be missing"
            assert injected_row[:3] == clean_row[:3] and clean_row[3] != ""
        elif row_id in type_rows:
            assert injected_row[3] == "unknown", f"row {row_id} score should be 'unknown'"
            assert injected_row[:3] == clean_row[:3] and clean_row[3] != ""
        else:
            assert injected_row == clean_row, f"row {row_id} must be unchanged"
    assert len(set(tuple(row) for row in injected_rows)) == 90, "only the two appended copies repeat rows"

    baseline = evaluate_demo_rules(CLEAN_HEADER, clean_rows)
    expected = evaluate_demo_rules(INJECTED_HEADER, injected_rows)
    known_expected = {
        "missing:score": [4, 22, 38, 51, 70],
        "duplicate_row": [91, 92],
        "duplicate_key:record_id": [12, 80, 91, 92],
        "conversion_failure:score": [9, 58],
    }
    assert baseline == {key: [] for key in DEMO_RULE_KEYS}, f"clean baseline must be empty: {baseline}"
    assert expected == known_expected, f"injected expected sets: {expected}"
    assert truth["baseline_rule_row_ids"] == baseline
    assert truth["injected_rule_row_ids"] == expected
    assert truth["expected_rule_row_ids"] == expected
    assert truth["removed_baseline_rule_row_ids"] == {key: [] for key in DEMO_RULE_KEYS}

    ops = truth["operations"]
    assert len(ops) == 9, f"expected 9 operations, got {len(ops)}"
    assert [op["operation_index"] for op in ops] == list(range(9))
    assert [op["output_row_id"] for op in ops] == sorted(op["output_row_id"] for op in ops)
    assert len({op["output_row_id"] for op in ops}) == 9, "demo operations must touch distinct rows"
    cell_ops = [op for op in ops if op["action"] != "append_duplicate"]
    dup_ops = [op for op in ops if op["action"] == "append_duplicate"]
    assert len(cell_ops) == 7 and len(dup_ops) == 2
    for op in ops:
        assert op["output_row_id"] == op["output_position"] + 1
        assert op["source_record_id"] == clean_rows[op["source_row_id"] - 1][0]
        assert isinstance(op["reason"], str) and op["reason"]
        if op["action"] == "append_duplicate":
            assert op["column"] is None and op["before"] is None and op["after"] is None
            assert op["output_row_id"] >= 91
            assert op["output_row_id"] != op["source_row_id"]
            assert op["copied_row"] == dict(zip(INJECTED_HEADER, clean_rows[op["source_row_id"] - 1]))
            assert injected_rows[op["output_row_id"] - 1] == list(clean_rows[op["source_row_id"] - 1])
            assert op["copied_from_output_row_id"] == op["source_row_id"]
        else:
            assert op["output_row_id"] == op["source_row_id"], "demo cell edits keep original row positions"
            assert op["column"] == "score"
            assert injected_rows[op["output_row_id"] - 1][3] == op["after"]
            assert clean_rows[op["source_row_id"] - 1][3] == op["before"]
            assert op["after"] in {"", "unknown"}

    assert iqr_candidate_row_ids(CLEAN_HEADER, clean_rows) == []
    assert iqr_candidate_row_ids(INJECTED_HEADER, injected_rows) == []
    assert truth["iqr_candidates_not_truth"]["clean_row_ids"] == []
    assert truth["iqr_candidates_not_truth"]["injected_row_ids"] == []
    assert truth["iqr_candidates_not_truth"]["is_injection_truth"] is False
    assert "iqr_candidate" in truth["excluded_from_truth"]


# --------------------------------------------------------------------------
# Truth construction and full demo build
# --------------------------------------------------------------------------
def _build_injected_truth(
    clean_rows: Sequence[Sequence[str]],
    injected_rows: Sequence[Sequence[str]],
    operations: list[dict[str, Any]],
    clean_bytes: bytes,
    seed: int,
) -> dict[str, Any]:
    baseline = evaluate_demo_rules(CLEAN_HEADER, clean_rows)
    expected = evaluate_demo_rules(INJECTED_HEADER, injected_rows)
    injected = {key: sorted(set(expected[key]) - set(baseline[key])) for key in DEMO_RULE_KEYS}
    removed = {key: sorted(set(baseline[key]) - set(expected[key])) for key in DEMO_RULE_KEYS}
    total_before = len(clean_rows)
    total_after = len(injected_rows)
    affected_rows = len({op["output_row_id"] for op in operations})
    clean_scores = [float(_parse_finite(row[3])) for row in clean_rows]
    q1, q3, iqr = _iqr_fences(clean_scores)
    fences = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    truth: dict[str, Any] = {
        "truth_version": TRUTH_VERSION,
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "experiment_id": "demo_injected",
        "dataset": "demo_synthetic",
        "source_file": "data/demo/clean.csv",
        "source_sha256": _sha256(clean_bytes),
        "seed": seed,
        "contamination": "demo_mixed",
        "contamination_types": ["missing", "type_error", "duplicate_rows"],
        "total_rows_before": total_before,
        "total_rows_after": total_after,
        "affected_output_rows": affected_rows,
        "actual_proportion": affected_rows / total_after,
        "operations": operations,
        "baseline_rule_row_ids": baseline,
        "injected_rule_row_ids": injected,
        "expected_rule_row_ids": expected,
        "removed_baseline_rule_row_ids": removed,
        "rule_key_convention": (
            "column-scoped rules are keyed '<rule_id>:<column>' (e.g. missing:score, "
            "conversion_failure:score); the row-level duplicate_row rule has no column "
            "suffix; duplicate_key:record_id lists all participants. Lists are sorted "
            "ascending 1-based row_id values. IQR candidates are not truth."
        ),
        "row_id_convention": (
            "row_id = 1-based data record position in injected.csv (header excluded); "
            "output_position = row_id - 1. record_id is the business ID column "
            "(D001..D090) and is different from row_id."
        ),
        "excluded_from_truth": [
            "iqr_candidate",
            "category_distribution",
            "range_violation: no score bounds are configured for demo datasets",
        ],
        "iqr_candidates_not_truth": {
            "note": (
                "IQR candidates are statistical candidates, NOT injected errors. They "
                "are excluded from baseline/injected/expected rule row_id sets and from "
                "detection TP/FP/FN; the row ids below are diagnostics only."
            ),
            "is_injection_truth": False,
            "clean_row_ids": iqr_candidate_row_ids(CLEAN_HEADER, clean_rows),
            "injected_row_ids": iqr_candidate_row_ids(INJECTED_HEADER, injected_rows),
        },
        "suggested_config": dict(SUGGESTED_CONFIG),
        "notes": [
            "Synthetic demo data generated locally with fixed seed 42; no real people, no external source and no network access.",
            (
                f"clean.csv: 90 rows, 2 groups, 3 sites; pooled score IQR fences are "
                f"[{fences[0]:g}, {fences[1]:g}] (IQR={iqr:g}) and no row is outside, so "
                "clean.csv has no IQR candidates and no preset quality problems."
            ),
            (
                "injected.csv: 90 original rows keep their positions; missing cells and "
                "the illegal value 'unknown' touch only original rows that are not "
                "duplication sources; rows 91-92 are full copies of clean rows 12 and 80 "
                "(all fields including record_id) appended at the end."
            ),
            (
                "expected_rule_row_ids is the final rule result on injected.csv: "
                "missing:score=[4,22,38,51,70]; duplicate_row=[91,92] (successors only); "
                "duplicate_key:record_id=[12,80,91,92] (all participants); "
                "conversion_failure:score=[9,58]."
            ),
            (
                "baseline_rule_row_ids is evaluated on clean.csv and is empty for every "
                "tracked key; injected_rule_row_ids = expected - baseline and also equals "
                "expected here. There are no overlapping cell operations."
            ),
            (
                "IQR candidates are NOT injection truth and never appear in the three "
                "rule row_id maps; see iqr_candidates_not_truth. No range bounds are "
                "configured for demo data, so range_violation is not a tracked demo key."
            ),
            (
                "generated_at is null on purpose: no wall-clock timestamp or machine "
                "path is stored, so regenerating with the same code and seed is "
                "byte-identical."
            ),
        ],
        "generated_info": {
            "generated_at": None,
            "deterministic": True,
            "note": "No timestamp is recorded; bytes are a pure function of the script version and seed.",
        },
        "retrieved_info": {
            "retrieved_at": None,
            "note": "Synthetic data generated locally; no external source was retrieved.",
        },
    }
    return truth


def build_demo_files(seed: int = DEFAULT_SEED) -> dict[str, bytes]:
    """Build and validate all demo outputs in memory: ``{filename: bytes}``."""
    clean_rows = build_clean_rows(seed)
    _validate_clean_rows(clean_rows)

    simpson_rows = build_simpson_rows()
    _validate_simpson_rows(simpson_rows)

    outlier_rows = build_outlier_rows()
    _validate_outlier_rows(outlier_rows)

    injected_rows, operations = build_injected_rows(clean_rows)
    clean_bytes = _csv_bytes(CLEAN_HEADER, clean_rows)
    injected_bytes = _csv_bytes(INJECTED_HEADER, injected_rows)
    truth = _build_injected_truth(clean_rows, injected_rows, operations, clean_bytes, seed)
    _validate_injected(clean_rows, injected_rows, truth)

    files = {
        "clean.csv": clean_bytes,
        "injected.csv": injected_bytes,
        "injected_truth.json": _json_bytes(truth),
        "simpson.csv": _csv_bytes(SIMPSON_HEADER, simpson_rows),
        "outlier_sensitive.csv": _csv_bytes(OUTLIER_HEADER, outlier_rows),
    }
    # Guard the on-disk format contract: UTF-8, LF only (no CR), trailing LF.
    for name, data in files.items():
        assert not data.startswith(b"\xef\xbb\xbf"), f"{name} must not have a BOM"
        assert b"\r" not in data, f"{name} must use LF line endings"
        assert data.endswith(b"\n"), f"{name} must end with a newline"
        data.decode("utf-8")
    for name in files:
        assert name in DEMO_FILES, f"unexpected demo output {name}"
    return files


# --------------------------------------------------------------------------
# Reporting helpers used by the CLI (numbers computed from the generated rows)
# --------------------------------------------------------------------------
def _demo_summary(files: dict[str, bytes]) -> str:
    clean_rows = list(csv.reader(io.StringIO(files["clean.csv"].decode("utf-8"), newline="")))[1:]
    simpson_rows = list(csv.reader(io.StringIO(files["simpson.csv"].decode("utf-8"), newline="")))[1:]
    outlier_rows = list(csv.reader(io.StringIO(files["outlier_sensitive.csv"].decode("utf-8"), newline="")))[1:]
    injected_rows = list(csv.reader(io.StringIO(files["injected.csv"].decode("utf-8"), newline="")))[1:]
    truth = json.loads(files["injected_truth.json"].decode("utf-8"))

    clean_a = _mean(float(row[3]) for row in clean_rows if row[1] == "A")
    clean_b = _mean(float(row[3]) for row in clean_rows if row[1] == "B")
    simpson_a = _mean(float(row[3]) for row in simpson_rows if row[1] == "A")
    simpson_b = _mean(float(row[3]) for row in simpson_rows if row[1] == "B")
    outlier_a = _mean(float(row[2]) for row in outlier_rows if row[1] == "A")
    outlier_b = _mean(float(row[2]) for row in outlier_rows if row[1] == "B")
    all_outlier = [float(row[2]) for row in outlier_rows]
    _, _, outlier_iqr = _iqr_fences(all_outlier)
    # S2 on the merged data removes the strictly-outside IQR candidates.
    q1, q3, iqr = _iqr_fences(all_outlier)
    kept = [
        row
        for row in outlier_rows
        if q1 - 1.5 * iqr <= float(row[2]) <= q3 + 1.5 * iqr
    ]
    s2_diff = _mean(float(row[2]) for row in kept if row[1] == "A") - _mean(
        float(row[2]) for row in kept if row[1] == "B"
    )
    lines = [
        f"clean.csv: {len(clean_rows)} rows | mean A={clean_a:g}, B={clean_b:g} | "
        f"IQR candidates={len(iqr_candidate_row_ids(CLEAN_HEADER, clean_rows))}",
        f"injected.csv: {len(injected_rows)} rows | {len(truth['operations'])} operations | "
        f"missing:score={truth['expected_rule_row_ids']['missing:score']}, "
        f"conversion_failure:score={truth['expected_rule_row_ids']['conversion_failure:score']}, "
        f"duplicate_row={truth['expected_rule_row_ids']['duplicate_row']}, "
        f"duplicate_key:record_id={truth['expected_rule_row_ids']['duplicate_key:record_id']}",
        f"simpson.csv: {len(simpson_rows)} rows | overall A={simpson_a:g}, B={simpson_b:g}, "
        f"A-B={simpson_a - simpson_b:g} | within-grade A-B=-5 both grades",
        f"outlier_sensitive.csv: {len(outlier_rows)} rows | S0 A-B={outlier_a - outlier_b:.6g} | "
        f"S2 A-B={s2_diff:g} | merged IQR={outlier_iqr:g} | IQR candidates="
        f"{iqr_candidate_row_ids(OUTLIER_HEADER, outlier_rows)}",
    ]
    return "\n".join(lines)


def _compare_with_disk(output_dir: Path, files: dict[str, bytes]) -> list[str]:
    problems: list[str] = []
    for name in DEMO_FILES:
        path = output_dir / name
        if not path.is_file():
            problems.append(f"{name}: missing (expected at {path})")
            continue
        actual = path.read_bytes()
        if actual != files[name]:
            problems.append(
                f"{name}: differs from deterministic regeneration "
                f"(disk {len(actual)} bytes, expected {len(files[name])} bytes)"
            )
    return problems


def _write_files(output_dir: Path, files: dict[str, bytes]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in DEMO_FILES:
        (output_dir / name).write_bytes(files[name])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate the deterministic DataPrism synthetic demo datasets "
            "(fixed seed 42, UTF-8 LF CSV, no network)."
        )
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="directory for clean/injected/simpson/outlier files (default: data/demo under the repo root)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"random seed for clean.csv row offsets (fixed default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="do not write; verify files on disk are byte-identical to a fresh regeneration",
    )
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = Path.cwd() / output_dir
    try:
        files = build_demo_files(args.seed)
    except AssertionError as exc:
        print(f"ERROR: demo data invariants failed: {exc}", file=sys.stderr)
        return 1

    if args.check:
        problems = _compare_with_disk(output_dir, files)
        if problems:
            print("FAIL: demo files are missing or out of date:", file=sys.stderr)
            for problem in problems:
                print(f"  - {problem}", file=sys.stderr)
            return 1
        print(f"OK: {len(DEMO_FILES)} demo files match deterministic regeneration (seed={args.seed}).")
        print(_demo_summary(files))
        return 0

    _write_files(output_dir, files)
    print(f"Wrote {len(DEMO_FILES)} demo files to {output_dir} (seed={args.seed}).")
    print(_demo_summary(files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
