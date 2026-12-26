"""Tests for the deterministic synthetic demo data (scripts/generate_demo_data.py).

Every expected value below is recomputed independently from the generated CSV
bytes with the stdlib csv module (not by calling the generator's own rule
evaluator), so the test file doubles as an independent known-answer check.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import math
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "data" / "demo"
SCRIPT = ROOT / "scripts" / "generate_demo_data.py"

DEMO_FILES = {
    "clean.csv",
    "injected.csv",
    "injected_truth.json",
    "simpson.csv",
    "outlier_sensitive.csv",
}
DEMO_RULE_KEYS = (
    "missing:score",
    "conversion_failure:score",
    "duplicate_row",
    "duplicate_key:record_id",
)


def _load_script():
    name = "generate_demo_data_under_test"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


gen = _load_script()


# --------------------------------------------------------------------------
# Independent helpers (stdlib only)
# --------------------------------------------------------------------------
def _read_demo_csv(name: str) -> tuple[list[str], list[list[str]]]:
    raw = (DEMO_DIR / name).read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in raw
    assert raw.endswith(b"\n")
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8"), newline="")))
    return rows[0], rows[1:]


def _finite(raw: str) -> float | None:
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
    assert items
    return math.fsum(items) / len(items)


def _linear_quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(float(v) for v in values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _iqr_candidate_row_ids(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[int]:
    """IQR candidates for the score column, independently of the generator."""
    score_idx = header.index("score")
    pairs = []
    for pos, row in enumerate(rows):
        value = _finite(row[score_idx])
        if value is not None:
            pairs.append((value, pos + 1))
    values = [value for value, _ in pairs]
    if len(values) < 4:
        return []
    q1 = _linear_quantile(values, 0.25)
    q3 = _linear_quantile(values, 0.75)
    iqr = q3 - q1
    if iqr == 0:
        return []
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return sorted(row_id for value, row_id in pairs if value < lower or value > upper)


def _rule_sets(header: Sequence[str], rows: Sequence[Sequence[str]]) -> dict[str, list[int]]:
    """Compute the four demo rules from the raw CSV exactly as documented."""
    score_idx = header.index("score")
    record_idx = header.index("record_id")
    missing: list[int] = []
    conversion: list[int] = []
    for pos, row in enumerate(rows):
        raw = row[score_idx]
        if str(raw).strip() == "":
            missing.append(pos + 1)
        elif _finite(raw) is None:
            conversion.append(pos + 1)

    seen: set[tuple[str, ...]] = set()
    duplicate_row: list[int] = []
    for pos, row in enumerate(rows):
        key = tuple(row)
        if key in seen:
            duplicate_row.append(pos + 1)
        else:
            seen.add(key)

    counts = Counter(
        row[record_idx].strip() for row in rows if row[record_idx].strip() != ""
    )
    duplicate_key = [
        pos + 1
        for pos, row in enumerate(rows)
        if row[record_idx].strip() != "" and counts[row[record_idx].strip()] > 1
    ]
    return {
        "missing:score": missing,
        "conversion_failure:score": conversion,
        "duplicate_row": duplicate_row,
        "duplicate_key:record_id": duplicate_key,
    }


def _assert_finite_json_numbers(value: Any, path: str = "$") -> None:
    if isinstance(value, float):
        assert math.isfinite(value), f"non-finite JSON number at {path}"
    elif isinstance(value, dict):
        for key, child in value.items():
            _assert_finite_json_numbers(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_finite_json_numbers(child, f"{path}[{index}]")


def _load_truth() -> dict[str, Any]:
    text = (DEMO_DIR / "injected_truth.json").read_text(encoding="utf-8")

    def reject_constant(token: str) -> None:
        raise AssertionError(f"non-standard JSON constant in truth: {token}")

    truth = json.loads(text, parse_constant=reject_constant)
    _assert_finite_json_numbers(truth)
    json.dumps(truth, allow_nan=False)
    return truth


def _run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


# --------------------------------------------------------------------------
# Files, determinism, CLI
# --------------------------------------------------------------------------
def test_committed_demo_files_match_deterministic_regeneration():
    assert {path.name for path in DEMO_DIR.iterdir() if path.is_file()} == DEMO_FILES
    files = gen.build_demo_files()
    assert set(files) == DEMO_FILES
    assert gen.build_demo_files() == files, "two builds with seed 42 must be byte-identical"
    for name in sorted(DEMO_FILES):
        assert (DEMO_DIR / name).read_bytes() == files[name], f"{name} is stale"

    # The CLI's --check mode (used by CI) must accept the committed files.
    proc = _run_script("--check")
    assert proc.returncode == 0, proc.stderr
    assert "OK:" in proc.stdout
    assert "simpson.csv" in proc.stdout


def test_cli_writes_custom_output_dir_and_check_accepts_it(tmp_path: Path):
    out = tmp_path / "demo"
    proc = _run_script("--output-dir", str(out))
    assert proc.returncode == 0, proc.stderr
    assert {path.name for path in out.iterdir()} == DEMO_FILES
    files = gen.build_demo_files()
    for name in DEMO_FILES:
        assert (out / name).read_bytes() == files[name]
    check = _run_script("--output-dir", str(out), "--check")
    assert check.returncode == 0, check.stderr


def test_check_mode_detects_tampered_or_missing_files(tmp_path: Path):
    work = tmp_path / "demo"
    shutil.copytree(DEMO_DIR, work)

    clean = work / "clean.csv"
    original = clean.read_bytes()
    clean.write_bytes(original.replace(b",78\n", b",79\n", 1))
    proc = _run_script("--output-dir", str(work), "--check")
    assert proc.returncode != 0
    assert "clean.csv" in proc.stderr
    clean.write_bytes(original)

    (work / "simpson.csv").unlink()
    proc = _run_script("--output-dir", str(work), "--check")
    assert proc.returncode != 0
    assert "simpson.csv" in proc.stderr


def test_all_demo_csvs_are_utf8_lf_with_expected_headers():
    expected_headers = {
        "clean.csv": ["record_id", "group", "site", "score"],
        "injected.csv": ["record_id", "group", "site", "score"],
        "simpson.csv": ["record_id", "group", "grade", "score"],
        "outlier_sensitive.csv": ["record_id", "group", "score"],
    }
    for name, expected in expected_headers.items():
        raw = (DEMO_DIR / name).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf")
        assert b"\r" not in raw
        assert raw.endswith(b"\n")
        text = raw.decode("utf-8")
        header, rows = _read_demo_csv(name)
        assert header == expected
        assert header[0] == "record_id"
        assert all(len(row) == len(header) for row in rows)
        assert all(len(row) > 0 for row in rows)
        assert text.count("\n") == len(rows) + 1

    truth_raw = (DEMO_DIR / "injected_truth.json").read_bytes()
    assert not truth_raw.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in truth_raw
    assert truth_raw.endswith(b"\n")
    truth_raw.decode("utf-8")


# --------------------------------------------------------------------------
# clean.csv
# --------------------------------------------------------------------------
def test_clean_csv_is_complete_unique_two_groups_three_sites_and_no_iqr_candidates():
    header, rows = _read_demo_csv("clean.csv")
    assert header == ["record_id", "group", "site", "score"]
    assert len(rows) == 90
    record_ids = [row[0] for row in rows]
    assert record_ids == [f"D{i:03d}" for i in range(1, 91)]
    assert len(set(record_ids)) == 90
    assert all(cell.strip() != "" for row in rows for cell in row), "clean has no missing cells"
    assert Counter(row[1] for row in rows) == {"A": 45, "B": 45}
    assert Counter(row[2] for row in rows) == {"north": 30, "central": 30, "south": 30}
    combos = Counter((row[1], row[2]) for row in rows)
    assert len(combos) == 6 and set(combos.values()) == {15}

    scores = [_finite(row[3]) for row in rows]
    assert all(value is not None and value == int(value) for value in scores)
    assert all(0 <= value <= 100 for value in scores)  # type: ignore[operator]
    assert len({tuple(row) for row in rows}) == 90, "full rows must be unique"
    assert len({row[0] for row in rows}) == 90
    assert _iqr_candidate_row_ids(header, rows) == [], "clean must have no IQR candidates"
    for group in ("A", "B"):
        subset = [row for row in rows if row[1] == group]
        assert _iqr_candidate_row_ids(header, subset) == []

    # Known design means, computed from the actual generated values.
    assert _mean(float(row[3]) for row in rows if row[1] == "A") == 78.0
    assert _mean(float(row[3]) for row in rows if row[1] == "B") == 70.0
    for (group, site), expected_mean in {
        ("A", "north"): 81.0,
        ("B", "north"): 73.0,
        ("A", "central"): 78.0,
        ("B", "central"): 70.0,
        ("A", "south"): 75.0,
        ("B", "south"): 67.0,
    }.items():
        actual = _mean(
            float(row[3]) for row in rows if row[1] == group and row[2] == site
        )
        assert actual == expected_mean


# --------------------------------------------------------------------------
# simpson.csv
# --------------------------------------------------------------------------
def test_simpson_csv_has_exact_200_rows_and_known_means_and_reversal():
    header, rows = _read_demo_csv("simpson.csv")
    assert header == ["record_id", "group", "grade", "score"]
    assert len(rows) == 200
    ids = [row[0] for row in rows]
    assert ids == [f"S{i:03d}" for i in range(1, 201)]
    assert len(set(ids)) == 200
    assert all(cell.strip() != "" for row in rows for cell in row)
    assert all(_finite(row[3]) is not None for row in rows)
    assert len({tuple(row) for row in rows}) == 200, "record_id keeps repeated scores unique"
    assert _iqr_candidate_row_ids(header, rows) == [], "no IQR candidate may disturb S2 in the teaching case"

    assert Counter(row[1] for row in rows) == {"A": 100, "B": 100}
    assert Counter(row[2] for row in rows) == {"year1": 100, "year2": 100}

    def cell(grade: str, group: str) -> list[float]:
        return [float(row[3]) for row in rows if row[2] == grade and row[1] == group]

    cells = {
        ("year1", "A"): (10, 70.0),
        ("year1", "B"): (90, 75.0),
        ("year2", "A"): (90, 90.0),
        ("year2", "B"): (10, 95.0),
    }
    for (grade, group), (expected_n, expected_mean) in cells.items():
        values = cell(grade, group)
        assert len(values) == expected_n, f"cell {grade}/{group} row count"
        assert _mean(values) == expected_mean, f"cell {grade}/{group} mean"

    overall_a = _mean(float(row[3]) for row in rows if row[1] == "A")
    overall_b = _mean(float(row[3]) for row in rows if row[1] == "B")
    assert (overall_a, overall_b) == (88.0, 77.0)
    overall_diff = overall_a - overall_b
    assert overall_diff == 11.0

    within = {
        grade: _mean(cell(grade, "A")) - _mean(cell(grade, "B"))
        for grade in ("year1", "year2")
    }
    assert within == {"year1": -5.0, "year2": -5.0}
    # Complete reversal: positive overall, negative in every observed stratum.
    assert overall_diff > 0
    assert all(value < 0 for value in within.values())


# --------------------------------------------------------------------------
# outlier_sensitive.csv
# --------------------------------------------------------------------------
def test_outlier_csv_exact_values_iqr_and_s0_s2_direction_reversal():
    header, rows = _read_demo_csv("outlier_sensitive.csv")
    assert header == ["record_id", "group", "score"]
    assert len(rows) == 14
    ids = [row[0] for row in rows]
    assert ids == [f"O{i:03d}" for i in range(1, 15)]
    assert len(set(ids)) == 14, "unique IDs must keep S2 dedupe from removing repeated values"
    assert len({tuple(row) for row in rows}) == 14
    a_scores = [_finite(row[2]) for row in rows if row[1] == "A"]
    b_scores = [_finite(row[2]) for row in rows if row[1] == "B"]
    assert a_scores == [40.0] * 6 + [1000.0]
    assert b_scores == [50.0] * 7
    assert Counter(row[1] for row in rows) == {"A": 7, "B": 7}

    mean_a = _mean(a_scores)  # type: ignore[arg-type]
    mean_b = _mean(b_scores)  # type: ignore[arg-type]
    s0_diff = mean_a - mean_b
    assert math.isclose(mean_a, 1240.0 / 7.0)
    assert mean_b == 50.0
    assert s0_diff > 0, "S0: A is higher because of 1000"

    score_idx = header.index("score")
    all_scores = [float(row[score_idx]) for row in rows]
    q1 = _linear_quantile(all_scores, 0.25)
    q3 = _linear_quantile(all_scores, 0.75)
    iqr = q3 - q1
    assert (q1, q3, iqr) == (40.0, 50.0, 10.0)
    assert iqr > 0, "merged IQR must be non-zero for S2 to filter"
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    removed = [
        pos + 1
        for pos, row in enumerate(rows)
        if not (lower <= float(row[score_idx]) <= upper)
    ]
    assert removed == [7], "S2 should remove only the 1000 outlier row"
    kept = [row for row in rows if lower <= float(row[score_idx]) <= upper]
    s2_a = [float(row[2]) for row in kept if row[1] == "A"]
    s2_b = [float(row[2]) for row in kept if row[1] == "B"]
    assert s2_a == [40.0] * 6 and s2_b == [50.0] * 7
    s2_diff = _mean(s2_a) - _mean(s2_b)
    assert s2_diff == -10.0
    assert s2_diff < 0, "S2: B is higher after the 1000 outlier is filtered"
    assert s0_diff > 0 and s2_diff < 0
    assert _iqr_candidate_row_ids(header, rows) == [7]


# --------------------------------------------------------------------------
# injected.csv + injected_truth.json
# --------------------------------------------------------------------------
def test_injected_csv_applies_exactly_the_documented_operations():
    clean_header, clean_rows = _read_demo_csv("clean.csv")
    header, injected = _read_demo_csv("injected.csv")
    assert header == clean_header
    assert len(clean_rows) == 90 and len(injected) == 92

    missing_rows = {4, 22, 38, 51, 70}
    type_rows = {9, 58}
    duplicate_sources = [12, 80]
    assert missing_rows.isdisjoint(type_rows)
    assert (missing_rows | type_rows).isdisjoint(duplicate_sources)

    # Originals 1..90 keep their order; only the sampled target cells differ.
    assert [row[0] for row in injected[:90]] == [row[0] for row in clean_rows]
    for pos, clean_row in enumerate(clean_rows):
        row_id = pos + 1
        injected_row = injected[pos]
        if row_id in missing_rows:
            assert injected_row[3] == ""
            assert injected_row[:3] == clean_row[:3]
            assert clean_row[3] != ""
        elif row_id in type_rows:
            assert injected_row[3] == "unknown"
            assert injected_row[:3] == clean_row[:3]
            assert clean_row[3] != ""
        else:
            assert injected_row == clean_row

    # Full copies (including record_id) appended at the end: rows 91 and 92.
    assert injected[90] == clean_rows[11], "row 91 must copy clean row 12 in full"
    assert injected[91] == clean_rows[79], "row 92 must copy clean row 80 in full"
    assert [injected[90][0], injected[91][0]] == ["D012", "D080"]
    assert [injected[90][1], injected[91][1]] == ["A", "B"]

    # No accidental duplicate IDs among legitimate original records.
    original_ids = [row[0] for row in injected[:90]]
    assert len(set(original_ids)) == 90
    assert len({tuple(row) for row in injected}) == 90

    # Independent rule recomputation on the final output, by final row_id.
    recomputed = _rule_sets(header, injected)
    assert recomputed == {
        "missing:score": [4, 22, 38, 51, 70],
        "conversion_failure:score": [9, 58],
        "duplicate_row": [91, 92],
        "duplicate_key:record_id": [12, 80, 91, 92],
    }
    clean_rules = _rule_sets(clean_header, clean_rows)
    assert clean_rules == {key: [] for key in DEMO_RULE_KEYS}

    truth = _load_truth()
    assert truth["baseline_rule_row_ids"] == clean_rules
    assert truth["expected_rule_row_ids"] == recomputed
    assert truth["injected_rule_row_ids"] == recomputed
    assert truth["removed_baseline_rule_row_ids"] == {key: [] for key in DEMO_RULE_KEYS}
    assert set(truth["expected_rule_row_ids"]) == set(DEMO_RULE_KEYS)
    assert "range_violation:score" not in truth["expected_rule_row_ids"]
    for key in DEMO_RULE_KEYS:
        assert truth["expected_rule_row_ids"][key] == sorted(
            set(truth["baseline_rule_row_ids"][key])
            | set(truth["injected_rule_row_ids"][key])
        )


def test_injected_truth_operations_are_exact_and_non_overlapping():
    clean_header, clean_rows = _read_demo_csv("clean.csv")
    header, injected = _read_demo_csv("injected.csv")
    truth = _load_truth()
    operations = truth["operations"]
    assert len(operations) == 9
    assert [op["operation_index"] for op in operations] == list(range(9))
    output_ids = [op["output_row_id"] for op in operations]
    assert output_ids == sorted(output_ids), "operations are ordered by final position"
    assert len(set(output_ids)) == 9, "no two demo operations touch the same output row"

    cell_ops = [op for op in operations if op["action"] != "append_duplicate"]
    dup_ops = [op for op in operations if op["action"] == "append_duplicate"]
    assert len(cell_ops) == 7 and len(dup_ops) == 2
    assert {op["action"] for op in cell_ops} == {"set_missing", "set_type_error"}
    assert sum(op["action"] == "set_missing" for op in cell_ops) == 5
    assert sum(op["action"] == "set_type_error" for op in cell_ops) == 2

    cell_rows: set[int] = set()
    for op in operations:
        assert op["output_position"] == op["output_row_id"] - 1
        assert op["source_record_id"] == clean_rows[op["source_row_id"] - 1][0]
        assert isinstance(op["reason"], str) and op["reason"]
        if op["action"] == "append_duplicate":
            assert op["column"] is None and op["before"] is None and op["after"] is None
            assert op["output_row_id"] == 91 + dup_ops.index(op)
            assert op["copied_from_output_row_id"] == op["source_row_id"]
            assert op["copied_row"] == dict(zip(clean_header, clean_rows[op["source_row_id"] - 1]))
            assert injected[op["output_row_id"] - 1] == clean_rows[op["source_row_id"] - 1]
            assert op["source_record_id"] in {"D012", "D080"}
        else:
            cell_rows.add(op["output_row_id"])
            assert op["column"] == "score"
            assert op["output_row_id"] == op["source_row_id"], "cell edits keep original positions"
            assert op["before"] == clean_rows[op["source_row_id"] - 1][3]
            assert op["after"] in {"", "unknown"}
            assert injected[op["output_row_id"] - 1][3] == op["after"]
            # Everything except the target score is untouched.
            assert injected[op["output_row_id"] - 1][:3] == clean_rows[op["source_row_id"] - 1][:3]
    assert cell_rows == {4, 9, 22, 38, 51, 58, 70}
    assert {op["source_row_id"] for op in dup_ops} == {12, 80}
    assert cell_rows.isdisjoint({12, 80}), "duplication sources must stay untouched"
    assert cell_rows.isdisjoint({91, 92})


def test_injected_truth_metadata_actual_numbers_and_iqr_disclaimer():
    truth = _load_truth()
    args = truth["operations"]
    missing_ops = [op for op in args if op["action"] == "set_missing"]
    type_ops = [op for op in args if op["action"] == "set_type_error"]
    dup_ops = [op for op in args if op["action"] == "append_duplicate"]

    assert truth["truth_version"] == "1.0"
    assert truth["generator"] == "scripts/generate_demo_data.py"
    assert truth["generator_version"] == gen.GENERATOR_VERSION
    assert truth["seed"] == 42
    assert truth["experiment_id"] == "demo_injected"
    assert truth["dataset"] == "demo_synthetic"
    assert truth["contamination"] == "demo_mixed"
    assert truth["contamination_types"] == ["missing", "type_error", "duplicate_rows"]
    assert truth["source_file"] == "data/demo/clean.csv"
    assert truth["source_sha256"] == hashlib.sha256(
        (DEMO_DIR / "clean.csv").read_bytes()
    ).hexdigest()
    assert truth["total_rows_before"] == 90
    assert truth["total_rows_after"] == 92
    assert truth["affected_output_rows"] == len(missing_ops) + len(type_ops) + len(dup_ops) == 9
    assert math.isclose(truth["actual_proportion"], 9 / 92, rel_tol=0, abs_tol=1e-15)
    assert [op["before"] for op in missing_ops]  # actual raw values are recorded
    assert all(op["after"] == "" for op in missing_ops)
    assert all(op["after"] == "unknown" for op in type_ops)
    assert all("copied_row" in op for op in dup_ops)

    # IQR candidates are explicitly declared non-truth, and are actually empty
    # for both clean.csv and injected.csv (so nothing is hidden by the note).
    clean_header, clean_rows = _read_demo_csv("clean.csv")
    injected_header, injected_rows = _read_demo_csv("injected.csv")
    assert _iqr_candidate_row_ids(clean_header, clean_rows) == []
    assert _iqr_candidate_row_ids(injected_header, injected_rows) == []
    iqr_note = truth["iqr_candidates_not_truth"]
    assert iqr_note["is_injection_truth"] is False
    assert iqr_note["clean_row_ids"] == []
    assert iqr_note["injected_row_ids"] == []
    assert "iqr_candidate" in truth["excluded_from_truth"]
    assert "IQR" in iqr_note["note"]
    assert any("IQR" in note and "not" in note.lower() for note in truth["notes"])
    assert any("range" in item.lower() for item in truth["excluded_from_truth"])

    # Deterministic timestamp handling: no wall-clock generation time.
    assert truth["generated_info"]["generated_at"] is None
    assert truth["generated_info"]["deterministic"] is True
    assert truth["retrieved_info"]["retrieved_at"] is None
    assert "generated_at" not in truth
    serialised = json.dumps(truth, ensure_ascii=False, sort_keys=True)
    for forbidden in ("2026-12-", "2025-", "2024-", "T00:", "T23:"):
        assert forbidden not in serialised, f"timestamp-like value {forbidden!r} in truth"

    assert truth["suggested_config"] == {
        "group_col": "group",
        "value_col": "score",
        "group_a": "A",
        "group_b": "B",
        "stratum_col": "site",
        "iqr_multiplier": 1.5,
        "min_group_n": 5,
        "zero_tolerance": 1e-09,
    }


def test_generator_internal_validators_reject_a_broken_design(monkeypatch: pytest.MonkeyPatch):
    """The generator's own invariant checks must be real, not cosmetic."""
    monkeypatch.setattr(gen, "INJECTED_MISSING_ROWS", (4, 12))
    with pytest.raises(AssertionError):
        gen.build_demo_files()
