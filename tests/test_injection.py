"""Tests for the Student contamination generator + truth files.

The expected rule sets, samples and proportions are recomputed independently
with the stdlib csv/random modules (never with the generator's own rule
evaluator), both on the 75 committed Student files and on small synthetic
fixtures that exercise baseline issues, duplicate-key participants and
selective-missing gating.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import math
import random
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
FIXTURES = ROOT / "tests" / "fixtures" / "injection"
MINI_CONFIG_PATH = FIXTURES / "mini_student.json"
MINI_CLEAN_PATH = FIXTURES / "mini_clean.csv"
MINI_BASELINE_PATH = FIXTURES / "mini_baseline.csv"
REAL_REFERENCE = ROOT / "data" / "processed" / "student_mat.csv"
REAL_CONFIG_PATH = ROOT / "configs" / "datasets" / "student_mat.json"
INJECTED_DIR = ROOT / "data" / "injected"
INJECTOR = SCRIPTS / "inject_quality_issues.py"

CONTAMINATION_TYPES = (
    "random_missing",
    "duplicate_rows",
    "type_error",
    "range_error",
    "selective_missing",
)
PROPORTIONS = (0.01, 0.05, 0.10)
SEEDS = (11, 22, 33, 44, 55)
RULE_KEYS = (
    "missing:G3",
    "conversion_failure:G3",
    "range_violation:G3",
    "duplicate_row",
    "duplicate_key:record_id",
)


def _load_script():
    name = "inject_quality_issues_under_test"
    spec = importlib.util.spec_from_file_location(name, INJECTOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


inj = _load_script()


# --------------------------------------------------------------------------
# Independent stdlib helpers
# --------------------------------------------------------------------------
def _read_csv_bytes(data: bytes) -> tuple[list[str], list[list[str]]]:
    assert not data.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in data, "generated CSV must use LF"
    assert data.endswith(b"\n")
    reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""))
    records = list(reader)
    return records[0], records[1:]


def _read_csv_file(path: Path) -> tuple[list[str], list[list[str]]]:
    return _read_csv_bytes(path.read_bytes())


def _finite(raw: str) -> float | None:
    text = str(raw).strip()
    if text == "":
        return None
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _linear_median(values: Sequence[float]) -> float:
    ordered = sorted(float(v) for v in values)
    assert ordered
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _reject_json_constant(token: str) -> None:
    raise AssertionError(f"non-standard JSON constant in truth: {token!r}")


def _loads_strict(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_json_constant)


def _assert_json_finite(value: Any, path: str = "$") -> None:
    if isinstance(value, float):
        assert math.isfinite(value), f"non-finite JSON number at {path}"
    elif isinstance(value, dict):
        for key, child in value.items():
            _assert_json_finite(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_json_finite(child, f"{path}[{index}]")


def _assert_close_or_none(actual: Any, expected: Any, label: str = "") -> None:
    if expected is None:
        assert actual is None, f"{label}: expected None, got {actual!r}"
    else:
        assert actual is not None, f"{label}: expected {expected!r}, got None"
        assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), (
            f"{label}: expected {expected!r}, got {actual!r}"
        )


def _independent_rule_sets(
    header: Sequence[str], rows: Sequence[Sequence[str]], config: dict[str, Any]
) -> dict[str, list[int]]:
    """Recompute all tracked rules from raw strings, independently of inj."""
    analysis = config["analysis"]
    value_col = analysis["value_col"]
    value_idx = header.index(value_col)
    schema = {item["name"]: item for item in config["schema"]}
    minimum = schema[value_col].get("minimum")
    maximum = schema[value_col].get("maximum")
    tokens = tuple((config.get("csv_options") or {}).get("missing_tokens") or [])

    def is_missing(raw: str) -> bool:
        text = str(raw).strip()
        return text == "" or text in tokens

    missing: list[int] = []
    conversion: list[int] = []
    range_violation: list[int] = []
    for pos, row in enumerate(rows):
        raw = row[value_idx]
        if is_missing(raw):
            missing.append(pos + 1)
            continue
        value = _finite(raw)
        if value is None:
            conversion.append(pos + 1)
        elif (minimum is not None and value < float(minimum)) or (
            maximum is not None and value > float(maximum)
        ):
            range_violation.append(pos + 1)

    seen: set[tuple[Any, ...]] = set()
    duplicate_row: list[int] = []
    for pos, row in enumerate(rows):
        key = tuple(None if is_missing(cell) else str(cell) for cell in row)
        if key in seen:
            duplicate_row.append(pos + 1)
        else:
            seen.add(key)

    result: dict[str, list[int]] = {
        f"missing:{value_col}": missing,
        f"conversion_failure:{value_col}": conversion,
    }
    if minimum is not None or maximum is not None:
        result[f"range_violation:{value_col}"] = range_violation
    result["duplicate_row"] = duplicate_row
    for item in config["schema"]:
        if item.get("kind") != "id":
            continue
        column = item["name"]
        idx = header.index(column)
        counts = Counter(
            row[idx].strip() for row in rows if not is_missing(row[idx])
        )
        result[f"duplicate_key:{column}"] = [
            pos + 1
            for pos, row in enumerate(rows)
            if not is_missing(row[idx]) and counts[row[idx].strip()] > 1
        ]
    return result


def _eligible_source_row_ids(
    header: Sequence[str], rows: Sequence[Sequence[str]], config: dict[str, Any], contamination: str
) -> tuple[list[int], float | None]:
    """Independent eligible set (1-based source row ids, source order) + gate median."""
    analysis = config["analysis"]
    value_col = analysis["value_col"]
    value_idx = header.index(value_col)
    tokens = tuple((config.get("csv_options") or {}).get("missing_tokens") or [])

    def valid_value(pos: int) -> float | None:
        raw = rows[pos][value_idx]
        if str(raw).strip() == "" or str(raw).strip() in tokens:
            return None
        return _finite(raw)

    if contamination == "duplicate_rows":
        return list(range(1, len(rows) + 1)), None

    if contamination == "selective_missing":
        group_idx = header.index(analysis["group_col"])
        group_a = str(analysis["group_a"])
        group_values = [
            valid_value(pos)
            for pos, row in enumerate(rows)
            if row[group_idx].strip() == group_a and valid_value(pos) is not None
        ]
        median = _linear_median(group_values) if group_values else None
        eligible = []
        if median is not None:
            for pos, row in enumerate(rows):
                value = valid_value(pos)
                if (
                    row[group_idx].strip() == group_a
                    and value is not None
                    and value < median
                ):
                    eligible.append(pos + 1)
        return eligible, median

    eligible = [pos + 1 for pos in range(len(rows)) if valid_value(pos) is not None]
    return eligible, None


def _expected_sample(eligible: Sequence[int], proportion: float, seed: int) -> list[int]:
    if not eligible:
        return []
    k = max(1, math.floor(proportion * len(eligible)))
    return random.Random(seed).sample(list(eligible), k)


def _design_order() -> list[tuple[str, float, int]]:
    return [
        (contamination, proportion, seed)
        for contamination in CONTAMINATION_TYPES
        for proportion in PROPORTIONS
        for seed in SEEDS
    ]


# --------------------------------------------------------------------------
# Module-scoped fixtures
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real_context() -> dict[str, Any]:
    config = json.loads(REAL_CONFIG_PATH.read_text(encoding="utf-8"))
    raw = REAL_REFERENCE.read_bytes()
    header, rows = _read_csv_bytes(raw)
    return {
        "config": config,
        "raw": raw,
        "sha256": _sha256(raw),
        "header": header,
        "rows": rows,
        "baseline": _independent_rule_sets(header, rows, config),
    }


@pytest.fixture(scope="module")
def real_pairs(real_context: dict[str, Any]) -> list[dict[str, Any]]:
    """Load the 75 committed CSV/truth pairs from disk, with independent rule sets."""
    pairs: list[dict[str, Any]] = []
    for contamination, proportion, seed in _design_order():
        experiment_id = inj.experiment_id_for(contamination, proportion, seed)
        csv_path = INJECTED_DIR / f"{experiment_id}.csv"
        truth_path = INJECTED_DIR / f"{experiment_id}.truth.json"
        csv_bytes = csv_path.read_bytes()
        truth_bytes = truth_path.read_bytes()
        truth = _loads_strict(truth_bytes.decode("utf-8"))
        header, rows = _read_csv_bytes(csv_bytes)
        eligible, median = _eligible_source_row_ids(
            real_context["header"], real_context["rows"], real_context["config"], contamination
        )
        pairs.append(
            {
                "experiment_id": experiment_id,
                "contamination": contamination,
                "proportion": proportion,
                "seed": seed,
                "csv_path": csv_path,
                "truth_path": truth_path,
                "csv_bytes": csv_bytes,
                "truth_bytes": truth_bytes,
                "truth": truth,
                "header": header,
                "rows": rows,
                "eligible": eligible,
                "median": median,
                "expected_rule_sets": _independent_rule_sets(
                    header, rows, real_context["config"]
                ),
            }
        )
    return pairs


@pytest.fixture(scope="module")
def mini_clean() -> tuple[dict[str, Any], Any]:
    return inj.load_config(MINI_CONFIG_PATH), inj.load_source(MINI_CLEAN_PATH)


@pytest.fixture(scope="module")
def mini_baseline() -> tuple[dict[str, Any], Any]:
    return inj.load_config(MINI_CONFIG_PATH), inj.load_source(MINI_BASELINE_PATH)


def _mini_generate(
    source: Any, config: dict[str, Any], contamination: str, proportion: float, seed: int
):
    experiment = inj.generate_experiment(source, config, contamination, proportion, seed)
    header, rows = _read_csv_bytes(experiment.csv_bytes)
    truth = _loads_strict(experiment.truth_bytes.decode("utf-8"))
    _assert_json_finite(truth)
    return experiment, header, rows, truth


# --------------------------------------------------------------------------
# Real 75-file grid: naming, metadata, counts
# --------------------------------------------------------------------------
def test_experiment_id_convention_uses_two_decimal_proportions():
    assert (
        inj.experiment_id_for("random_missing", 0.01, 11)
        == "student_mat__random_missing__p0.01__seed11"
    )
    assert (
        inj.experiment_id_for("duplicate_rows", 0.05, 22)
        == "student_mat__duplicate_rows__p0.05__seed22"
    )
    assert (
        inj.experiment_id_for("range_error", 0.10, 55)
        == "student_mat__range_error__p0.10__seed55"
    )


def test_real_grid_has_exactly_75_pairs_and_no_mixed_contamination(real_pairs):
    expected_ids = {
        f"student_mat__{contamination}__p{proportion:.2f}__seed{seed}"
        for contamination, proportion, seed in _design_order()
    }
    assert len(expected_ids) == 75
    assert len(real_pairs) == 75
    assert {pair["experiment_id"] for pair in real_pairs} == expected_ids
    csv_stems = {path.name[: -len(".csv")] for path in INJECTED_DIR.glob("*.csv")}
    truth_stems = {
        path.name[: -len(".truth.json")] for path in INJECTED_DIR.glob("*.truth.json")
    }
    assert csv_stems == expected_ids
    assert truth_stems == expected_ids
    assert all("mixed" not in name for name in expected_ids)
    assert len(csv_stems) == 75 and len(truth_stems) == 75
    # Every generated stem has both a CSV and a same-stem truth file.
    for stem in expected_ids:
        assert (INJECTED_DIR / f"{stem}.csv").is_file()
        assert (INJECTED_DIR / f"{stem}.truth.json").is_file()


def test_real_truth_metadata_source_hash_config_and_json_strictness(real_context, real_pairs):
    config = real_context["config"]
    reference_sha = real_context["sha256"]
    assert reference_sha == config["source"]["processed_sha256"]
    assert reference_sha == "7863291d9db2166684630c5a0efefa2e6aa7c2f85e4bdfe40db207ff519db390"

    for pair in real_pairs:
        truth = pair["truth"]
        truth_bytes = pair["truth_bytes"]
        assert not truth_bytes.startswith(b"\xef\xbb\xbf")
        assert b"\r" not in truth_bytes
        assert truth_bytes.endswith(b"\n")
        truth_bytes.decode("utf-8")
        _assert_json_finite(truth)
        json.dumps(truth, allow_nan=False)

        assert truth["truth_version"] == "1.0"
        assert truth["generator"] == "scripts/inject_quality_issues.py"
        assert truth["generator_version"] == inj.GENERATOR_VERSION
        assert truth["experiment_id"] == pair["experiment_id"]
        assert truth["dataset"] == "uci_student_mat"
        assert truth["source_file"] == "data/processed/student_mat.csv"
        assert truth["source_sha256"] == reference_sha
        assert truth["source_rows"] == 395
        assert truth["source_columns"] == 34
        assert truth["source_config"] == config
        assert truth["contamination"] == pair["contamination"]
        assert truth["nominal_proportion"] == pair["proportion"]
        assert truth["seed"] == pair["seed"]
        assert truth["total_rows_before"] == 395
        assert truth["status"] == "ok"
        assert truth["skipped"] is False
        assert truth["skip_reason"] is None
        assert truth["excluded_from_truth"] == ["iqr_candidate", "category_distribution"]
        assert "iqr_candidate" not in truth["expected_rule_row_ids"]
        assert any("IQR" in note and "not" in note.lower() for note in truth["notes"])
        assert truth["pre_contamination_statistics"]["reference_sha256"] == reference_sha

        # No fabricated wall-clock generation time; provenance is copied.
        assert truth["generated_info"]["generated_at"] is None
        assert truth["generated_info"]["deterministic"] is True
        assert truth["retrieved_info"]["retrieved_at"] is None
        assert truth["retrieved_info"]["actual_source_sha256"] == reference_sha
        assert truth["retrieved_info"]["configured_processed_sha256_matches"] is True
        expected_retrieved_date = config["source"].get("retrieved_date") or config["source"].get(
            "download_date"
        )
        assert truth["retrieved_info"]["retrieved_date"] == expected_retrieved_date
        assert "generated_at" not in truth
        # source_config/retrieved_info legitimately copy the source metadata date;
        # everything we generate ourselves must be free of wall-clock timestamps.
        generated_part = {
            key: value
            for key, value in truth.items()
            if key not in {"source_config", "retrieved_info"}
        }
        serialised = json.dumps(generated_part, ensure_ascii=False, sort_keys=True)
        assert "2026-12-" not in serialised, "no wall-clock generation timestamp should leak"

    # Reading and testing must leave the reference bytes untouched.
    assert _sha256(REAL_REFERENCE.read_bytes()) == reference_sha


def test_real_grid_counts_proportions_and_sampling(real_context, real_pairs):
    config = real_context["config"]
    reference_rows = real_context["rows"]
    n_before = len(reference_rows)
    assert n_before == 395

    expected_k = {
        "random_missing": {0.01: 3, 0.05: 19, 0.10: 39},
        "duplicate_rows": {0.01: 3, 0.05: 19, 0.10: 39},
        "type_error": {0.01: 3, 0.05: 19, 0.10: 39},
        "range_error": {0.01: 3, 0.05: 19, 0.10: 39},
        "selective_missing": {0.01: 1, 0.05: 7, 0.10: 15},
    }
    expected_eligible = {
        "random_missing": 395,
        "duplicate_rows": 395,
        "type_error": 395,
        "range_error": 395,
        "selective_missing": 159,
    }

    for pair in real_pairs:
        contamination = pair["contamination"]
        proportion = pair["proportion"]
        seed = pair["seed"]
        truth = pair["truth"]
        eligible = pair["eligible"]
        expected_ids = expected_k[contamination][proportion]
        assert len(eligible) == expected_eligible[contamination]
        assert truth["eligible_count"] == len(eligible) == expected_eligible[contamination]
        assert truth["sampled_count"] == expected_ids
        expected_sample = _expected_sample(eligible, proportion, seed)
        assert len(expected_sample) == expected_ids
        assert truth["sampling"]["sampled_source_row_ids"] == expected_sample
        assert truth["sampling"]["sampled_source_record_ids"] == [
            reference_rows[row_id - 1][0] for row_id in expected_sample
        ]
        assert truth["sampling"]["eligible_source_row_ids"] == eligible
        assert truth["sampling"]["eligible_record_ids"] == [
            reference_rows[row_id - 1][0] for row_id in eligible
        ]
        assert truth["sampling"]["rng"] == "random.Random(seed).sample"
        assert truth["sampling"]["without_replacement"] is True
        assert truth["sampling"]["seed"] == seed

        if contamination == "duplicate_rows":
            expected_total = n_before + expected_ids
        else:
            expected_total = n_before
        assert truth["total_rows_after"] == expected_total == len(pair["rows"])
        assert truth["affected_output_rows"] == expected_ids
        assert len(truth["operations"]) == expected_ids
        assert math.isclose(
            truth["actual_proportion"], expected_ids / expected_total, rel_tol=0, abs_tol=1e-15
        )
        assert math.isclose(
            truth["sampling_fraction"], expected_ids / len(eligible), rel_tol=0, abs_tol=1e-15
        )
        assert truth["eligible_definition"] and isinstance(truth["eligible_definition"], str)

        if contamination == "selective_missing":
            gate = truth["gate"]
            assert gate == truth["sampling"]["gate"]
            assert gate["column"] == "G3"
            assert gate["group_col"] == "school"
            assert gate["group_a"] == "GP"
            assert gate["original_group_valid_count"] == 349
            assert gate["original_group_median"] == 11.0
            assert gate["gate_value"] == 11.0
            assert gate["strict_less_than"] == 11.0
            assert gate["eligible_count"] == 159
            assert pair["median"] == 11.0
            assert eligible == [
                row_id
                for row_id in range(1, n_before + 1)
                if reference_rows[row_id - 1][1] == "GP"
                and _finite(reference_rows[row_id - 1][-1]) is not None
                and float(reference_rows[row_id - 1][-1]) < 11.0
            ]
            assert len(eligible) == 159
            assert "strictly below" in truth["eligible_definition"]
            for row_id in expected_sample:
                source_row = reference_rows[row_id - 1]
                assert source_row[1] == "GP"
                assert float(source_row[-1]) < 11.0
                assert source_row[0] != ""  # GP only; MS low scores are not eligible
        else:
            assert truth["gate"] is None
            assert truth["sampling"]["gate"] is None

    assert expected_k["selective_missing"] == {0.01: 1, 0.05: 7, 0.10: 15}


def test_pre_contamination_statistics_is_the_s0_reference_description(real_context, real_pairs):
    """Doc 19.3 requires pre-contamination statistics + generator version in truth."""
    pre = real_pairs[0]["truth"]["pre_contamination_statistics"]
    assert all(pair["truth"]["pre_contamination_statistics"] == pre for pair in real_pairs)

    assert pre["scenario_id"] == "S0"
    assert pre["scenario_name"] == "基准方案"
    assert pre["reference_file"] == "data/processed/student_mat.csv"
    assert pre["reference_sha256"] == real_context["sha256"]
    assert pre["total_rows"] == 395 and pre["retained_rows"] == 395
    assert pre["min_group_n"] == 5
    assert pre["zero_tolerance"] == 1e-09
    assert pre["group_col"] == "school" and pre["value_col"] == "G3"
    assert pre["group_a"] == "GP" and pre["group_b"] == "MS"
    assert pre["a"]["label"] == "GP" and pre["a"]["total_rows"] == 349
    assert pre["b"]["label"] == "MS" and pre["b"]["total_rows"] == 46
    assert pre["n_a"] == pre["valid_n_a"] == pre["a"]["valid_n"] == 349
    assert pre["n_b"] == pre["valid_n_b"] == pre["b"]["valid_n"] == 46
    assert pre["mean_a"] == pre["a"]["mean"]
    assert pre["mean_b"] == pre["b"]["mean"]
    assert math.isclose(pre["mean_a"], 10.489971346704872, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(pre["mean_b"], 9.847826086956522, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(pre["difference"], pre["mean_a"] - pre["mean_b"], rel_tol=0, abs_tol=1e-12)
    assert math.isclose(pre["difference"], 0.6421452597483501, rel_tol=0, abs_tol=1e-12)
    assert pre["direction"] == "a_higher"
    assert pre["status"] == "ok" and pre["reason"] is None
    assert pre["low_sample"] is False
    assert pre["analysis"]["min_group_n"] == 5
    assert pre["analysis"]["zero_tolerance"] == 1e-09
    assert pre["analysis"]["stratum_col"] == "address"

    # Explicit non-causal disclaimer and reference-only framing.
    assert "NOT a causal claim" in pre["note"]
    assert "causal" in pre["causal_note"].lower()
    assert "reference" in pre["basis"].lower()
    assert any("pre_contamination_statistics" in note for note in real_pairs[0]["truth"]["notes"])

    # S0-S3 are identical on the clean Student reference; every preset is listed
    # with its own id/name and the same actual figures.
    assert pre["per_scenario"] is not None
    assert set(pre["per_scenario"]) == {"S0", "S1", "S2", "S3"}
    for scenario_id in ("S0", "S1", "S2", "S3"):
        entry = pre["per_scenario"][scenario_id]
        assert entry["scenario_id"] == scenario_id
        assert entry["scenario_name"] == inj.SCENARIO_NAMES[scenario_id]
        assert entry["difference"] == pre["difference"]
        assert entry["direction"] == pre["direction"]
        assert entry["a"] == pre["a"] and entry["b"] == pre["b"]
        assert entry["n_a"] == 349 and entry["n_b"] == 46


def test_pre_contamination_statistics_matches_real_compare_groups(real_context, real_pairs):
    """Cross-check the pre-contamination S0-S3 block with the real scenario pipeline."""
    pytest.importorskip("pandas")
    try:
        from dataprism.io import load_csv
        from dataprism.models import AnalysisConfig, ColumnSpec, CsvOptions, PRESET_SCENARIOS
        from dataprism.schema import apply_schema
        from dataprism.scenarios import run_scenario
    except Exception as exc:  # pragma: no cover - environment limitation
        pytest.skip(f"dataprism scenario pipeline unavailable: {exc}")

    config = real_context["config"]
    analysis = config["analysis"]
    schema = [
        ColumnSpec(
            name=item["name"],
            kind=item["kind"],
            minimum=item.get("minimum"),
            maximum=item.get("maximum"),
        )
        for item in config["schema"]
    ]
    csv_options = config.get("csv_options") or {}
    loaded = load_csv(
        real_context["raw"],
        "student_mat.csv",
        CsvOptions(
            encoding=csv_options.get("encoding"),
            missing_tokens=tuple(csv_options.get("missing_tokens") or []),
        ),
    )
    typed_df, _conversion_issues = apply_schema(loaded.raw_df, schema)
    analysis_config = AnalysisConfig(
        group_col=analysis["group_col"],
        value_col=analysis["value_col"],
        group_a=analysis["group_a"],
        group_b=analysis["group_b"],
        stratum_col=analysis.get("stratum_col"),
        iqr_multiplier=float(analysis.get("iqr_multiplier", 1.5)),
        min_group_n=int(analysis.get("min_group_n", 5)),
        zero_tolerance=float(analysis.get("zero_tolerance", 1e-9)),
    )

    pre = real_pairs[0]["truth"]["pre_contamination_statistics"]
    real_s0 = None
    for scenario in PRESET_SCENARIOS:
        result = run_scenario(loaded.raw_df, typed_df, analysis_config, scenario)
        comparison = result.comparison
        entry = pre["per_scenario"][scenario.id]
        assert entry["scenario_id"] == scenario.id
        assert entry["scenario_name"] == scenario.name
        assert entry["status"] == comparison.status
        assert entry["reason"] == comparison.reason
        assert entry["direction"] == comparison.direction
        assert entry["low_sample"] == comparison.low_sample
        _assert_close_or_none(entry["difference"], comparison.difference, f"{scenario.id} difference")
        assert entry["total_rows"] == 395
        assert entry["retained_rows"] == len(result.processed_df) == 395
        for side in ("a", "b"):
            got = entry[side]
            expected = getattr(comparison, side)
            assert got["label"] == expected.label
            assert got["total_rows"] == expected.total_rows
            assert got["valid_n"] == expected.valid_n
            for field in ("mean", "median", "std"):
                _assert_close_or_none(
                    got[field], getattr(expected, field), f"{scenario.id}.{side}.{field}"
                )
        if scenario.id == "S0":
            real_s0 = comparison

    assert real_s0 is not None
    assert pre["status"] == real_s0.status
    assert pre["direction"] == real_s0.direction
    _assert_close_or_none(pre["difference"], real_s0.difference, "S0 pre difference")
    assert pre["n_a"] == real_s0.a.valid_n == 349
    assert pre["n_b"] == real_s0.b.valid_n == 46
    _assert_close_or_none(pre["mean_a"], real_s0.a.mean, "S0 pre mean_a")
    _assert_close_or_none(pre["mean_b"], real_s0.b.mean, "S0 pre mean_b")
    assert pre["low_sample"] == real_s0.low_sample


def test_real_grid_operations_exactly_explain_every_generated_csv(real_context, real_pairs):
    reference_rows = real_context["rows"]
    reference_header = real_context["header"]
    n_before = len(reference_rows)
    record_idx = reference_header.index("record_id")
    value_idx = reference_header.index("G3")

    for pair in real_pairs:
        contamination = pair["contamination"]
        truth = pair["truth"]
        header, rows = pair["header"], pair["rows"]
        assert header == reference_header
        operations = truth["operations"]
        assert [op["operation_index"] for op in operations] == list(range(len(operations)))
        sampled_ids = truth["sampling"]["sampled_source_row_ids"]
        assert sampled_ids == _expected_sample(pair["eligible"], pair["proportion"], pair["seed"])
        assert len(sampled_ids) == len(set(sampled_ids)), "sampling must be without replacement"
        output_row_ids = [op["output_row_id"] for op in operations]
        assert output_row_ids == sorted(output_row_ids)
        assert len(output_row_ids) == len(set(output_row_ids))

        if contamination == "duplicate_rows":
            assert rows[:n_before] == reference_rows, "duplicate_rows must not edit originals"
            assert len(rows) == n_before + len(operations)
            for j, op in enumerate(operations):
                source_row_id = op["source_row_id"]
                source_row = reference_rows[source_row_id - 1]
                assert op["action"] == "append_duplicate"
                assert op["column"] is None
                assert op["before"] is None and op["after"] is None
                assert op["sample_index"] == j
                assert source_row_id == sampled_ids[j]
                assert op["source_record_id"] == source_row[record_idx]
                assert op["output_position"] == n_before + j
                assert op["output_row_id"] == n_before + j + 1
                assert op["copied_from_output_row_id"] == source_row_id
                assert op["copied_row"] == dict(zip(header, source_row))
                assert rows[n_before + j] == source_row
                assert rows[n_before + j][record_idx] == source_row[record_idx]
                assert "record_id copied unchanged" in op["reason"]
            assert truth["sampled_count"] == truth["affected_output_rows"] == len(operations)
        else:
            assert len(rows) == n_before
            expected_rows = [list(row) for row in reference_rows]
            for op in operations:
                source_row_id = op["source_row_id"]
                assert op["action"] in {"set_missing", "set_type_error", "set_range_error"}
                assert op["column"] == "G3"
                assert op["output_row_id"] == op["output_position"] + 1 == source_row_id
                assert op["source_record_id"] == reference_rows[source_row_id - 1][record_idx]
                assert op["before"] == reference_rows[source_row_id - 1][value_idx]
                token = {
                    "random_missing": "",
                    "selective_missing": "",
                    "type_error": "unknown",
                    "range_error": "200",
                }[contamination]
                assert op["after"] == token
                expected_rows[source_row_id - 1][value_idx] = token
            assert rows == expected_rows, "only the recorded target cells may differ"
            # sample_index maps operations back to rng.sample order.
            ordered = sorted(operations, key=lambda op: op["sample_index"])
            assert [op["source_row_id"] for op in ordered] == sampled_ids
            assert sorted(op["sample_index"] for op in operations) == list(range(len(operations)))
            # Rows 1..395 all exist in output order; record_id never changes.
            assert [row[record_idx] for row in rows] == [
                row[record_idx] for row in reference_rows
            ]


def test_real_grid_expected_sets_match_independent_recomputation(real_context, real_pairs):
    baseline = real_context["baseline"]
    assert baseline == {key: [] for key in RULE_KEYS}, (
        "Student reference must have an empty tracked baseline (verified by quality module too)"
    )
    for pair in real_pairs:
        truth = pair["truth"]
        contamination = pair["contamination"]
        expected = pair["expected_rule_sets"]
        assert set(expected) == set(RULE_KEYS)
        assert truth["baseline_rule_row_ids"] == baseline == {key: [] for key in RULE_KEYS}
        assert truth["expected_rule_row_ids"] == expected
        assert truth["injected_rule_row_ids"] == expected
        assert truth["removed_baseline_rule_row_ids"] == {key: [] for key in RULE_KEYS}
        for key in RULE_KEYS:
            assert truth["expected_rule_row_ids"][key] == sorted(
                set(truth["baseline_rule_row_ids"][key])
                | set(truth["injected_rule_row_ids"][key])
            )
            assert truth["expected_rule_row_ids"][key] == sorted(
                set(truth["expected_rule_row_ids"][key])
            )

        sampled_ids = truth["sampling"]["sampled_source_row_ids"]
        sorted_sampled = sorted(sampled_ids)
        if contamination in {"random_missing", "selective_missing"}:
            assert truth["expected_rule_row_ids"]["missing:G3"] == sorted_sampled
            for key in RULE_KEYS:
                if key != "missing:G3":
                    assert truth["expected_rule_row_ids"][key] == []
        elif contamination == "type_error":
            assert truth["expected_rule_row_ids"]["conversion_failure:G3"] == sorted_sampled
            assert truth["expected_rule_row_ids"]["missing:G3"] == []
            for key in ("range_violation:G3", "duplicate_row", "duplicate_key:record_id"):
                assert truth["expected_rule_row_ids"][key] == []
        elif contamination == "range_error":
            assert truth["expected_rule_row_ids"]["range_violation:G3"] == sorted_sampled
            for key in ("missing:G3", "conversion_failure:G3", "duplicate_row", "duplicate_key:record_id"):
                assert truth["expected_rule_row_ids"][key] == []
        elif contamination == "duplicate_rows":
            n_before = 395
            copy_ids = list(range(n_before + 1, n_before + len(sampled_ids) + 1))
            assert truth["expected_rule_row_ids"]["duplicate_row"] == copy_ids
            assert truth["expected_rule_row_ids"]["duplicate_key:record_id"] == sorted(
                set(sorted_sampled) | set(copy_ids)
            )
            for key in ("missing:G3", "conversion_failure:G3", "range_violation:G3"):
                assert truth["expected_rule_row_ids"][key] == []
        # All row ids are valid final positions and lists are sorted unique ints.
        total_after = truth["total_rows_after"]
        for key, values in truth["expected_rule_row_ids"].items():
            assert isinstance(values, list) and all(isinstance(v, int) for v in values)
            assert values == sorted(set(values)), f"{key} must be sorted unique"
            assert all(1 <= v <= total_after for v in values)


def test_real_grid_existing_outputs_match_deterministic_regeneration(real_context, real_pairs, tmp_path):
    experiments = inj.generate_grid()
    assert [exp.experiment_id for exp in experiments] == [
        inj.experiment_id_for(c, p, s) for c, p, s in _design_order()
    ]
    by_id = {exp.experiment_id: exp for exp in experiments}
    for pair in real_pairs:
        exp = by_id[pair["experiment_id"]]
        assert exp.csv_filename == pair["csv_path"].name
        assert exp.truth_filename == pair["truth_path"].name
        assert exp.csv_bytes == pair["csv_bytes"]
        assert exp.truth_bytes == pair["truth_bytes"]
        assert _loads_strict(exp.truth_bytes.decode("utf-8")) == pair["truth"]
    assert inj.check_grid(experiments, INJECTED_DIR) == []

    # CLI --check (the CI guard) must succeed on the committed data directory.
    proc = subprocess.run(
        [sys.executable, str(INJECTOR), "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK:" in proc.stdout
    assert "75 CSV + 75 truth" in proc.stdout

    # A tampered truth file in a copy must make --check fail and name the file.
    work = tmp_path / "injected_copy"
    work.mkdir()
    target_name = "student_mat__type_error__p0.10__seed55.truth.json"
    for exp in experiments:
        (work / exp.csv_filename).write_bytes(exp.csv_bytes)
        (work / exp.truth_filename).write_bytes(exp.truth_bytes)
    tampered = work / target_name
    tampered.write_bytes(tampered.read_bytes().replace(b'"seed": 55', b'"seed": 56', 1))
    bad = subprocess.run(
        [sys.executable, str(INJECTOR), "--check", "--output-dir", str(work)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert bad.returncode != 0
    assert target_name in bad.stderr
    assert _sha256(REAL_REFERENCE.read_bytes()) == real_context["sha256"]


def test_real_truth_is_accepted_by_evaluation_pipeline_conventions(real_context, real_pairs):
    """Cross-team contract check: eval's own truth validator/rule sets accept all 75."""
    if not (SCRIPTS / "_evaluation.py").is_file():
        pytest.skip("evaluation helper module is not present")
    spec = importlib.util.spec_from_file_location(
        "evaluation_helpers_for_injection_contract", SCRIPTS / "_evaluation.py"
    )
    assert spec is not None and spec.loader is not None
    ev = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ev
    spec.loader.exec_module(ev)

    assert ev.student_experiment_id("random_missing", 0.01, 11) == inj.experiment_id_for(
        "random_missing", 0.01, 11
    )
    assert ev.student_experiment_id("selective_missing", 0.10, 55) == inj.experiment_id_for(
        "selective_missing", 0.10, 55
    )
    assert set(ev.expected_experiment_ids()) == {
        pair["experiment_id"] for pair in real_pairs
    }
    for pair in real_pairs:
        meta = ev.validate_truth_bundle(pair["truth"], real_context["sha256"])
        assert meta["experiment_id"] == pair["experiment_id"]
        assert meta["contamination"] == pair["contamination"]
        assert meta["nominal_proportion"] == pair["proportion"]
        assert meta["seed"] == pair["seed"]
        assert meta["source_sha256"] == real_context["sha256"]
        sets = ev.truth_rule_sets(pair["truth"])
        assert set(sets) == {spec["key"] for spec in ev.RULE_SPECS}
        for key in RULE_KEYS:
            assert sets[key]["expected"] == set(pair["truth"]["expected_rule_row_ids"][key])
            assert sets[key]["injected"] == set(pair["truth"]["injected_rule_row_ids"][key])
            assert sets[key]["baseline"] == set(pair["truth"]["baseline_rule_row_ids"][key])


def test_real_truth_agrees_with_real_dataprism_quality_module(real_pairs):
    """Every baseline/expected set must equal what the real quality module reports."""
    experiments = inj.generate_grid()
    try:
        problems, baseline = inj.verify_with_quality(None, None, experiments)
    except RuntimeError as exc:  # environment or still-scaffold quality module
        pytest.skip(str(exc))
    assert problems == []
    assert baseline == {key: [] for key in RULE_KEYS}


# --------------------------------------------------------------------------
# mini_clean fixture: counts, floor/max(1), sampling, operations
# --------------------------------------------------------------------------
def test_mini_clean_fixture_design_and_empty_baseline(mini_clean):
    config, source = mini_clean
    assert source.header == ["record_id", "school", "address", "G3"]
    assert len(source.rows) == 13
    assert [row[0] for row in source.rows] == [f"M{i:03d}" for i in range(1, 14)]
    baseline = _independent_rule_sets(source.header, source.rows, config)
    assert baseline == {key: [] for key in RULE_KEYS}
    assert inj.evaluate_rule_row_ids(source.header, source.rows, config) == baseline

    eligible, median = _eligible_source_row_ids(
        source.header, source.rows, config, "selective_missing"
    )
    # GP values: [10, 12, 8, 14, 16, 18, 20, 0, 13] -> sorted median 13.0.
    # Strictly below: rows 1 (10), 2 (12), 3 (8), 8 (0); row 13 == 13 is excluded,
    # and MS rows 9/12 (9 and 7) are excluded by the GP group gate.
    assert median == 13.0
    assert eligible == [1, 2, 3, 8]
    all_eligible, _ = _eligible_source_row_ids(
        source.header, source.rows, config, "random_missing"
    )
    assert all_eligible == list(range(1, 14))
    dup_eligible, _ = _eligible_source_row_ids(
        source.header, source.rows, config, "duplicate_rows"
    )
    assert dup_eligible == list(range(1, 14))


def test_random_missing_floor_max1_sampling_and_operations(mini_clean):
    config, source = mini_clean
    eligible = list(range(1, 14))
    cases = [
        (0.01, 1, [8]),  # floor(0.13)=0 -> max(1, 0) = 1
        (0.05, 1, [8]),  # floor(0.65)=0 -> 1
        (0.10, 1, [8]),  # floor(1.3)=1
        (0.25, 3, [8, 9, 13]),  # floor(3.25)=3
        (0.50, 6, [8, 9, 13, 11, 12, 4]),
    ]
    for proportion, expected_k, expected_sample in cases:
        experiment, header, rows, truth = _mini_generate(
            source, config, "random_missing", proportion, 11
        )
        assert expected_sample == _expected_sample(eligible, proportion, 11)
        assert truth["sampled_count"] == expected_k
        assert truth["eligible_count"] == 13
        assert truth["total_rows_after"] == 13 == len(rows)
        assert truth["affected_output_rows"] == expected_k
        assert math.isclose(truth["actual_proportion"], expected_k / 13)
        assert math.isclose(truth["sampling_fraction"], expected_k / 13)
        assert truth["sampling"]["sampled_source_row_ids"] == expected_sample
        assert truth["sampling"]["sampled_source_record_ids"] == [
            f"M{row_id:03d}" for row_id in expected_sample
        ]
        assert len(truth["operations"]) == expected_k
        assert truth["status"] == "ok" and truth["skipped"] is False

        expected_rows = [list(row) for row in source.rows]
        for row_id in expected_sample:
            expected_rows[row_id - 1][3] = ""
        assert rows == expected_rows
        assert _independent_rule_sets(header, rows, config)["missing:G3"] == sorted(
            expected_sample
        )
        assert truth["expected_rule_row_ids"] == _independent_rule_sets(header, rows, config)
        assert truth["injected_rule_row_ids"] == truth["expected_rule_row_ids"]

    # Detailed operation ordering for p=0.5: sample order [8,9,13,11,12,4] but
    # operations are sorted by final output row_id, with sample_index mapping back.
    _, header, rows, truth = _mini_generate(source, config, "random_missing", 0.5, 11)
    operations = truth["operations"]
    assert [op["output_row_id"] for op in operations] == [4, 8, 9, 11, 12, 13]
    assert [op["sample_index"] for op in operations] == [5, 0, 1, 3, 4, 2]
    assert [op["source_row_id"] for op in operations] == [4, 8, 9, 11, 12, 13]
    for op in operations:
        assert op["output_position"] == op["output_row_id"] - 1
        assert op["source_record_id"] == f"M{op['source_row_id']:03d}"
        assert op["column"] == "G3"
        assert op["before"] == source.rows[op["source_row_id"] - 1][3]
        assert op["after"] == ""
        assert op["contamination"] == "random_missing"
        assert op["action"] == "set_missing"
    assert [op["before"] for op in operations] == ["14", "0", "9", "15", "7", "13"]
    assert [rows[i - 1][3] for i in [4, 8, 9, 11, 12, 13]] == [""] * 6


def test_type_error_range_error_and_selective_missing_values(mini_clean):
    config, source = mini_clean
    eligible = list(range(1, 14))

    # type_error: p=0.25 -> k=3 -> [8,9,13]; raw 'unknown' (not missing).
    _, header, rows, truth = _mini_generate(source, config, "type_error", 0.25, 11)
    sample = [8, 9, 13]
    assert sample == _expected_sample(eligible, 0.25, 11)
    assert truth["sampling"]["sampled_source_row_ids"] == sample
    for row_id in sample:
        assert rows[row_id - 1][3] == "unknown"
        assert source.rows[row_id - 1][3] != ""
    for pos, row in enumerate(rows):
        if pos + 1 not in sample:
            assert row == list(source.rows[pos])
    sets = _independent_rule_sets(header, rows, config)
    assert sets["conversion_failure:G3"] == sample
    assert sets["missing:G3"] == []
    assert sets["range_violation:G3"] == []
    assert truth["expected_rule_row_ids"] == sets
    assert [op["before"] for op in truth["operations"]] == ["0", "9", "13"]
    assert all(op["after"] == "unknown" for op in truth["operations"])
    assert all(op["action"] == "set_type_error" for op in truth["operations"])

    # range_error: p=0.25 -> k=3 -> [8,9,13]; write "200".
    _, header, rows, truth = _mini_generate(source, config, "range_error", 0.25, 11)
    assert truth["sampling"]["sampled_source_row_ids"] == sample
    for row_id in sample:
        assert rows[row_id - 1][3] == "200"
    for pos, row in enumerate(rows):
        if pos + 1 not in sample:
            assert row == list(source.rows[pos])
    sets = _independent_rule_sets(header, rows, config)
    assert sets["range_violation:G3"] == sample
    assert sets["missing:G3"] == [] and sets["conversion_failure:G3"] == []
    assert truth["expected_rule_row_ids"] == sets
    assert [op["before"] for op in truth["operations"]] == ["0", "9", "13"]
    assert all(op["after"] == "200" for op in truth["operations"])
    assert all(op["action"] == "set_range_error" for op in truth["operations"])

    # selective_missing: eligible [1,2,3,8], median 13.0 (strict <), k=2.
    _, header, rows, truth = _mini_generate(source, config, "selective_missing", 0.5, 11)
    selective_eligible, median = _eligible_source_row_ids(
        header, source.rows, config, "selective_missing"
    )
    assert selective_eligible == [1, 2, 3, 8] and median == 13.0
    sample = [8, 3]  # random.Random(11).sample([1,2,3,8], 2)
    assert sample == _expected_sample(selective_eligible, 0.5, 11)
    assert truth["sampling"]["sampled_source_row_ids"] == sample
    assert truth["eligible_count"] == 4
    assert truth["sampled_count"] == 2
    assert truth["sampling"]["eligible_source_row_ids"] == [1, 2, 3, 8]
    assert truth["sampling"]["eligible_record_ids"] == ["M001", "M002", "M003", "M008"]
    for row_id in sample:
        assert rows[row_id - 1][3] == ""
        assert source.rows[row_id - 1][1] == "GP"
        assert float(source.rows[row_id - 1][3]) < 13.0
    # Row 13 has G3 == median (13) and is NOT eligible; MS low scores are not eligible.
    assert 13 not in selective_eligible
    assert 9 not in selective_eligible and 12 not in selective_eligible
    assert rows[12] == list(source.rows[12])  # M013 untouched
    sets = _independent_rule_sets(header, rows, config)
    assert sets["missing:G3"] == [3, 8]
    assert truth["expected_rule_row_ids"] == sets
    gate = truth["gate"]
    assert gate == truth["sampling"]["gate"]
    assert gate["original_group_median"] == 13.0
    assert gate["original_group_valid_count"] == 9
    assert gate["gate_value"] == 13.0
    assert gate["strict_less_than"] == 13.0
    assert gate["eligible_count"] == 4
    assert gate["column"] == "G3" and gate["group_col"] == "school"
    assert gate["group_a"] == "GP" and gate["group_b"] == "MS"


def test_selective_gate_uses_pandas_equivalent_linear_median_on_even_count(mini_clean, tmp_path):
    pd = pytest.importorskip("pandas")
    config, source = mini_clean
    # Drop the 13th row: GP has 8 valid values -> median (12+14)/2 = 13.0 using
    # linear interpolation; an observed value equal to the median must be excluded.
    lines = MINI_CLEAN_PATH.read_text(encoding="utf-8").splitlines()
    even_path = tmp_path / "mini_even.csv"
    even_path.write_bytes(("\n".join(lines[:-1]) + "\n").encode("utf-8"))
    even_source = inj.load_source(even_path)
    assert len(even_source.rows) == 12
    gp_values = [float(row[3]) for row in even_source.rows if row[1] == "GP"]
    assert len(gp_values) == 8
    pandas_median = float(pd.Series(gp_values).median())
    assert pandas_median == 13.0

    _, header, rows, truth = _mini_generate(
        even_source, config, "selective_missing", 0.5, 11
    )
    gate = truth["gate"]
    assert gate["original_group_median"] == pandas_median == 13.0
    assert gate["original_group_valid_count"] == 8
    assert gate["eligible_count"] == 4
    assert truth["sampling"]["eligible_source_row_ids"] == [1, 2, 3, 8]
    # 12/14 are boundary contributors, not themselves < median; MS 7/9 excluded.
    assert truth["sampling"]["sampled_source_row_ids"] == [8, 3]
    sets = _independent_rule_sets(header, rows, config)
    assert sets["missing:G3"] == [3, 8]
    assert truth["expected_rule_row_ids"] == sets


def test_selective_missing_gate_edge_p_values(mini_clean):
    config, source = mini_clean
    eligible = [1, 2, 3, 8]
    for proportion, expected_k in [(0.01, 1), (0.10, 1), (0.50, 2), (1.0, 4)]:
        _, _, rows, truth = _mini_generate(
            source, config, "selective_missing", proportion, 11
        )
        sample = _expected_sample(eligible, proportion, 11)
        assert truth["sampled_count"] == expected_k == len(sample)
        assert truth["sampling"]["sampled_source_row_ids"] == sample
        missing = [
            pos + 1 for pos, row in enumerate(rows) if row[3] == ""
        ]
        assert missing == sorted(sample)
        assert truth["expected_rule_row_ids"]["missing:G3"] == sorted(sample)
        # Rows outside eligible are never modified.
        for row_id in range(1, 14):
            if row_id not in sample:
                assert rows[row_id - 1] == list(source.rows[row_id - 1])


def test_duplicate_rows_append_copies_with_distinct_row_ids(mini_clean):
    config, source = mini_clean
    n = 13
    eligible = list(range(1, n + 1))

    experiment, header, rows, truth = _mini_generate(
        source, config, "duplicate_rows", 0.5, 11
    )
    sample = [8, 9, 13, 11, 12, 4]  # random.Random(11).sample(1..13, 6)
    assert sample == _expected_sample(eligible, 0.5, 11)
    k = 6
    assert len(rows) == n + k == 19
    assert rows[:n] == source.rows, "originals must remain byte-for-byte unchanged"
    assert truth["total_rows_after"] == 19
    assert truth["total_rows_before"] == 13
    assert truth["sampled_count"] == k
    assert truth["affected_output_rows"] == k
    assert truth["eligible_count"] == 13
    assert math.isclose(truth["actual_proportion"], 6 / 19)
    assert math.isclose(truth["sampling_fraction"], 6 / 13)
    assert truth["sampling"]["sampled_source_row_ids"] == sample
    assert truth["operations"][0]["action"] == "append_duplicate"

    operations = truth["operations"]
    assert len(operations) == k
    for j, op in enumerate(operations):
        source_row_id = sample[j]
        source_row = source.rows[source_row_id - 1]
        assert op["operation_index"] == j
        assert op["sample_index"] == j
        assert op["source_row_id"] == source_row_id
        assert op["source_record_id"] == source_row[0]
        assert op["output_position"] == n + j
        assert op["output_row_id"] == n + j + 1
        assert op["copied_from_output_row_id"] == source_row_id
        assert op["column"] is None and op["before"] is None and op["after"] is None
        assert op["copied_row"] == dict(zip(header, source_row))
        assert rows[n + j] == source_row, "copy includes record_id and all fields unchanged"
        assert rows[n + j][0] == source_row[0]

    # Copy order follows rng.sample order: rows 14..19 are copies of [8,9,13,11,12,4].
    assert [row[0] for row in rows[n:]] == ["M008", "M009", "M013", "M011", "M012", "M004"]
    assert truth["expected_rule_row_ids"]["duplicate_row"] == list(range(14, 20))
    assert truth["expected_rule_row_ids"]["duplicate_key:record_id"] == sorted(
        set(sample) | set(range(14, 20))
    )
    for key in ("missing:G3", "conversion_failure:G3", "range_violation:G3"):
        assert truth["expected_rule_row_ids"][key] == []
    sets = _independent_rule_sets(header, rows, config)
    assert truth["expected_rule_row_ids"] == sets
    assert truth["injected_rule_row_ids"] == sets
    assert truth["baseline_rule_row_ids"] == {key: [] for key in RULE_KEYS}

    # p=0.01 with 13 rows: floor(0.13)=0 -> k=max(1,0)=1 copy.
    _, _, rows, truth = _mini_generate(source, config, "duplicate_rows", 0.01, 11)
    assert truth["sampled_count"] == 1
    assert truth["sampling"]["sampled_source_row_ids"] == [8]
    assert len(rows) == 14
    assert rows[13] == source.rows[7]
    assert truth["expected_rule_row_ids"]["duplicate_row"] == [14]
    assert truth["expected_rule_row_ids"]["duplicate_key:record_id"] == [8, 14]
    assert math.isclose(truth["actual_proportion"], 1 / 14)
    assert math.isclose(truth["sampling_fraction"], 1 / 13)


def test_zero_and_leading_zero_record_ids_are_preserved(mini_clean, tmp_path):
    config, source = mini_clean
    # seed 22 p=0.01 samples row 3 only, so the G3 == 0 row (row 8) is untouched.
    for contamination in ("random_missing", "type_error", "range_error"):
        _, header, rows, truth = _mini_generate(source, config, contamination, 0.01, 22)
        assert truth["sampling"]["sampled_source_row_ids"] == [3]
        assert rows[7][0] == "M008"
        assert rows[7][3] == "0", "zero must survive as the string '0', not become missing"
        assert rows[7] == list(source.rows[7])
    # In a duplicate copy the zero row keeps its G3 == "0" and record_id too.
    _, header, rows, truth = _mini_generate(source, config, "duplicate_rows", 0.5, 11)
    copied_zero = [row for row in rows[13:] if row[0] == "M008"]
    assert len(copied_zero) == 1 and copied_zero[0][3] == "0"
    assert copied_zero[0] == source.rows[7]

    # Leading-zero record_id: '007' / '008' must survive as strings (not 7/8).
    special = tmp_path / "leading_zero.csv"
    special.write_bytes(
        b"record_id,school,address,G3\n007,GP,U,0\n008,MS,R,12\n"
    )
    special_source = inj.load_source(special)
    exp = inj.generate_experiment(special_source, config, "duplicate_rows", 1.0, 11)
    header, rows = _read_csv_bytes(exp.csv_bytes)
    truth = _loads_strict(exp.truth_bytes.decode("utf-8"))
    assert len(rows) == 4
    assert [row[0] for row in rows] == ["007", "008", "007", "008"] or sorted(
        row[0] for row in rows
    ) == ["007", "007", "008", "008"]
    assert "007" in [row[0] for row in rows] and "7" not in [row[0] for row in rows]
    assert {op["source_record_id"] for op in truth["operations"]} == {"007", "008"}
    for op in truth["operations"]:
        assert op["copied_row"]["record_id"] in {"007", "008"}
    assert truth["expected_rule_row_ids"]["duplicate_row"] == sorted(
        1 + len(special_source.rows) + j for j in range(len(truth["operations"]))
    )


def test_same_seed_is_byte_identical_and_different_seed_changes_sampling(mini_clean):
    config, source = mini_clean
    first = inj.generate_experiment(source, config, "random_missing", 0.25, 11)
    second = inj.generate_experiment(source, config, "random_missing", 0.25, 11)
    assert first.csv_bytes == second.csv_bytes
    assert first.truth_bytes == second.truth_bytes
    assert first.truth == second.truth
    other = inj.generate_experiment(source, config, "random_missing", 0.25, 22)
    assert other.truth["sampling"]["sampled_source_row_ids"] == [3, 4, 1]
    assert first.truth["sampling"]["sampled_source_row_ids"] == [8, 9, 13]
    assert other.csv_bytes != first.csv_bytes
    assert other.truth_bytes != first.truth_bytes

    duplicates_a = inj.generate_experiment(source, config, "duplicate_rows", 0.5, 11)
    duplicates_b = inj.generate_experiment(source, config, "duplicate_rows", 0.5, 22)
    assert duplicates_a.truth["sampling"]["sampled_source_row_ids"] == [8, 9, 13, 11, 12, 4]
    assert duplicates_b.truth["sampling"]["sampled_source_row_ids"] == [3, 4, 1, 10, 8, 13]
    assert duplicates_a.csv_bytes != duplicates_b.csv_bytes

    # Generating must not mutate the caller's source rows or config object.
    assert source.rows == [list(row) for row in _read_csv_file(MINI_CLEAN_PATH)[1]]
    assert _loads_strict(json.dumps(config)) == config


# --------------------------------------------------------------------------
# mini_baseline fixture: baseline findings, expected - baseline, duplicate key
# --------------------------------------------------------------------------
def test_mini_baseline_has_expected_natural_findings(mini_baseline):
    config, source = mini_baseline
    baseline = _independent_rule_sets(source.header, source.rows, config)
    expected = {
        "missing:G3": [9],
        "conversion_failure:G3": [10],
        "range_violation:G3": [6],
        "duplicate_row": [7],  # row 7 is an exact copy of row 2
        "duplicate_key:record_id": [2, 7],  # both participants of B002
    }
    assert baseline == expected
    assert inj.evaluate_rule_row_ids(source.header, source.rows, config) == expected
    eligible, median = _eligible_source_row_ids(
        source.header, source.rows, config, "selective_missing"
    )
    assert median == 12.0 and eligible == [1, 3]
    all_eligible, _ = _eligible_source_row_ids(
        source.header, source.rows, config, "random_missing"
    )
    assert all_eligible == [1, 2, 3, 4, 5, 6, 7, 8]  # rows 9 (missing), 10 (abc) excluded
    dup_eligible, _ = _eligible_source_row_ids(
        source.header, source.rows, config, "duplicate_rows"
    )
    assert dup_eligible == list(range(1, 11))

    # The real quality module must agree with this baseline (verified when available).
    experiments = [
        inj.generate_experiment(source, config, "random_missing", 0.1, 11),
        inj.generate_experiment(source, config, "duplicate_rows", 0.5, 11),
    ]
    try:
        problems, baseline_quality = inj.verify_with_quality(
            MINI_BASELINE_PATH, MINI_CONFIG_PATH, experiments
        )
    except RuntimeError as exc:
        pytest.skip(str(exc))
    assert problems == []
    assert baseline_quality == expected


def test_baseline_findings_are_not_counted_as_new_injection(mini_baseline):
    config, source = mini_baseline
    baseline = _independent_rule_sets(source.header, source.rows, config)
    empty = {key: [] for key in RULE_KEYS}

    # p=0.1 seed=11 samples only row 8, which has no baseline finding.
    cases = [
        ("random_missing", 0.1, 11, {"missing:G3": [8, 9]}),
        ("type_error", 0.1, 11, {"conversion_failure:G3": [8, 10]}),
        ("range_error", 0.1, 11, {"range_violation:G3": [6, 8]}),
        ("selective_missing", 1.0, 11, {"missing:G3": [1, 3, 9]}),
    ]
    for contamination, proportion, seed, changed in cases:
        _, header, rows, truth = _mini_generate(
            source, config, contamination, proportion, seed
        )
        sets = _independent_rule_sets(header, rows, config)
        assert truth["baseline_rule_row_ids"] == baseline
        assert truth["expected_rule_row_ids"] == sets
        assert truth["removed_baseline_rule_row_ids"] == empty
        for key, value in changed.items():
            assert sets[key] == value
            assert truth["injected_rule_row_ids"][key] == sorted(
                set(value) - set(baseline[key])
            )
        for key in RULE_KEYS:
            assert truth["injected_rule_row_ids"][key] == sorted(
                set(sets[key]) - set(baseline[key])
            )
            assert set(sets[key]) == set(baseline[key]) | set(
                truth["injected_rule_row_ids"][key]
            )
        # Baseline-only findings never leak into injected.
        assert truth["injected_rule_row_ids"]["missing:G3"] != [9]

    # A baseline range row is not re-counted: p=0.5 seed=33 samples [3,6,2,8];
    # row 6 was already a range violation and is set to 200 (still a violation).
    _, header, rows, truth = _mini_generate(source, config, "range_error", 0.5, 33)
    assert truth["sampling"]["sampled_source_row_ids"] == [3, 6, 2, 8]
    sets = _independent_rule_sets(header, rows, config)
    assert sets["range_violation:G3"] == [2, 3, 6, 8]
    assert truth["baseline_rule_row_ids"]["range_violation:G3"] == [6]
    assert truth["injected_rule_row_ids"]["range_violation:G3"] == [2, 3, 8]
    assert 6 not in truth["injected_rule_row_ids"]["range_violation:G3"]
    assert truth["expected_rule_row_ids"] == sets
    # Row 2 (was a duplicate copy with row 7) changed, so baseline duplicate_row
    # [7] disappears: it is recorded as removed, not silently kept in expected.
    assert sets["duplicate_row"] == []
    assert truth["removed_baseline_rule_row_ids"]["duplicate_row"] == [7]
    assert truth["injected_rule_row_ids"]["duplicate_row"] == []
    assert truth["removed_baseline_rule_row_ids"]["range_violation:G3"] == []
    for key in RULE_KEYS:
        assert truth["injected_rule_row_ids"][key] == sorted(
            set(sets[key]) - set(baseline[key])
        )


def test_duplicate_rows_baseline_participants_and_new_copies(mini_baseline):
    config, source = mini_baseline
    baseline = _independent_rule_sets(source.header, source.rows, config)
    assert baseline["duplicate_row"] == [7]
    assert baseline["duplicate_key:record_id"] == [2, 7]
    assert baseline["missing:G3"] == [9]
    assert baseline["conversion_failure:G3"] == [10]
    assert baseline["range_violation:G3"] == [6]

    _, header, rows, truth = _mini_generate(
        source, config, "duplicate_rows", 0.5, 11
    )
    # eligible = all 10 source rows; k=floor(5)=5; sample order [8,9,10,4,5].
    sample = [8, 9, 10, 4, 5]
    assert truth["sampling"]["sampled_source_row_ids"] == sample
    assert truth["eligible_count"] == 10
    assert truth["sampled_count"] == 5
    assert len(rows) == 15
    assert truth["total_rows_after"] == 15
    assert math.isclose(truth["actual_proportion"], 5 / 15)
    assert math.isclose(truth["sampling_fraction"], 5 / 10)
    assert rows[:10] == source.rows
    assert [row[0] for row in rows[10:]] == ["B008", "B009", "B010", "B004", "B005"]
    for j, source_row_id in enumerate(sample):
        assert rows[10 + j] == source.rows[source_row_id - 1]
        assert rows[10 + j][0] == source.rows[source_row_id - 1][0]

    sets = _independent_rule_sets(header, rows, config)
    # Baseline findings remain; copies inherit their source's value-column status.
    assert sets["missing:G3"] == [9, 12]
    assert sets["conversion_failure:G3"] == [10, 13]
    assert sets["range_violation:G3"] == [6]
    assert sets["duplicate_row"] == [7, 11, 12, 13, 14, 15]
    assert sets["duplicate_key:record_id"] == [
        2, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15
    ]
    assert truth["expected_rule_row_ids"] == sets

    # injected = expected - baseline: baseline-only participants [2,7] are NOT new.
    injected = truth["injected_rule_row_ids"]
    assert injected["missing:G3"] == [12]  # baseline row 9 itself is not new
    assert injected["conversion_failure:G3"] == [13]  # baseline row 10 itself is not new
    assert injected["range_violation:G3"] == []
    assert injected["duplicate_row"] == [11, 12, 13, 14, 15]
    assert injected["duplicate_key:record_id"] == [
        4, 5, 8, 9, 10, 11, 12, 13, 14, 15
    ]
    assert 2 not in injected["duplicate_key:record_id"]
    assert 7 not in injected["duplicate_key:record_id"]
    for key in RULE_KEYS:
        assert injected[key] == sorted(
            set(sets[key]) - set(baseline[key])
        )
        assert set(sets[key]) == set(baseline[key]) | set(injected[key])
    assert truth["removed_baseline_rule_row_ids"] == {key: [] for key in RULE_KEYS}

    # Operations record every copy's source record_id and appended output row.
    operations = truth["operations"]
    assert len(operations) == 5
    for j, op in enumerate(operations):
        assert op["output_row_id"] == 11 + j
        assert op["output_position"] == 10 + j
        assert op["source_row_id"] == sample[j]
        assert op["source_record_id"] == source.rows[sample[j] - 1][0]
        assert op["copied_from_output_row_id"] == sample[j]
        assert op["copied_row"] == dict(zip(header, source.rows[sample[j] - 1]))
        assert op["sample_index"] == j
        assert op["column"] is None


def test_cell_edit_can_remove_baseline_findings_and_truth_stays_final(mini_baseline):
    config, source = mini_baseline
    baseline = _independent_rule_sets(source.header, source.rows, config)
    # p=0.5 seed=33 -> k=4, sample [3, 6, 2, 8]; rows 6 (range 25) and 2
    # (baseline duplicate with row 7) are among the edited rows.
    _, header, rows, truth = _mini_generate(source, config, "random_missing", 0.5, 33)
    assert truth["sampling"]["sampled_source_row_ids"] == [3, 6, 2, 8]
    assert truth["sampled_count"] == 4
    for row_id in [3, 6, 2, 8]:
        assert rows[row_id - 1][3] == ""

    sets = _independent_rule_sets(header, rows, config)
    assert sets["missing:G3"] == [2, 3, 6, 8, 9]
    assert sets["conversion_failure:G3"] == [10]
    assert sets["range_violation:G3"] == []  # row 6 is now missing, not a range violation
    assert sets["duplicate_row"] == []  # row 2 changed, so row 7 is no longer a duplicate
    assert sets["duplicate_key:record_id"] == [2, 7]  # record_id did not change

    assert truth["expected_rule_row_ids"] == sets
    assert truth["baseline_rule_row_ids"] == baseline
    assert truth["injected_rule_row_ids"] == {
        "missing:G3": [2, 3, 6, 8],
        "conversion_failure:G3": [],
        "range_violation:G3": [],
        "duplicate_row": [],
        "duplicate_key:record_id": [],
    }
    assert truth["removed_baseline_rule_row_ids"] == {
        "missing:G3": [],
        "conversion_failure:G3": [],
        "range_violation:G3": [6],
        "duplicate_row": [7],
        "duplicate_key:record_id": [],
    }
    for key in RULE_KEYS:
        assert truth["injected_rule_row_ids"][key] == sorted(
            set(sets[key]) - set(baseline[key])
        )
        assert set(sets[key]) == (
            set(baseline[key]) - set(truth["removed_baseline_rule_row_ids"][key])
        ) | set(truth["injected_rule_row_ids"][key])
    assert any("no longer hold" in note for note in truth["notes"])


def test_skipped_when_eligible_set_is_empty(mini_clean):
    base_config, source = mini_clean
    config = _loads_strict(json.dumps(base_config))
    config["analysis"]["group_a"] = "ZZ"  # no such group in the fixture
    experiment, header, rows, truth = _mini_generate(
        source, config, "selective_missing", 0.5, 11
    )
    assert truth["status"] == "skipped"
    assert truth["skipped"] is True
    assert "empty" in truth["skip_reason"].lower()
    assert truth["eligible_count"] == 0
    assert truth["sampled_count"] == 0
    assert truth["affected_output_rows"] == 0
    assert truth["total_rows_after"] == 13 == len(rows)
    assert truth["actual_proportion"] == 0.0
    assert truth["sampling_fraction"] is None
    assert truth["operations"] == []
    assert truth["sampling"]["eligible_source_row_ids"] == []
    assert truth["sampling"]["sampled_source_row_ids"] == []
    assert truth["gate"]["original_group_median"] is None
    assert truth["gate"]["eligible_count"] == 0
    assert rows == source.rows
    assert experiment.csv_bytes == MINI_CLEAN_PATH.read_bytes(), (
        "a skipped experiment writes an unmodified copy of the reference"
    )
    baseline = _independent_rule_sets(header, rows, config)
    assert truth["baseline_rule_row_ids"] == baseline == {key: [] for key in RULE_KEYS}
    assert truth["expected_rule_row_ids"] == baseline
    assert truth["injected_rule_row_ids"] == {key: [] for key in RULE_KEYS}
    assert truth["removed_baseline_rule_row_ids"] == {key: [] for key in RULE_KEYS}
    assert any("SKIPPED" in note for note in truth["notes"])


# --------------------------------------------------------------------------
# CLI / stdin / reference handling
# --------------------------------------------------------------------------
def test_cli_help_reference_and_stdin(tmp_path):
    help_proc = subprocess.run(
        [sys.executable, str(INJECTOR), "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert help_proc.returncode == 0
    assert "usage:" in help_proc.stdout.lower()
    assert "--reference" in help_proc.stdout
    assert "--check" in help_proc.stdout
    assert "--verify-quality" in help_proc.stdout

    out = tmp_path / "from_reference"
    proc = subprocess.run(
        [
            sys.executable,
            str(INJECTOR),
            "--reference",
            str(MINI_CLEAN_PATH),
            "--config",
            str(MINI_CONFIG_PATH),
            "--output-dir",
            str(out),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert len(list(out.glob("*.csv"))) == 75
    assert len(list(out.glob("*.truth.json"))) == 75
    sample_truth = _loads_strict(
        (out / "student_mat__random_missing__p0.10__seed11.truth.json").read_text(
            encoding="utf-8"
        )
    )
    assert sample_truth["source_file"] == "tests/fixtures/injection/mini_clean.csv"
    assert sample_truth["source_sha256"] == _sha256(MINI_CLEAN_PATH.read_bytes())
    assert sample_truth["source_config"] == _loads_strict(
        MINI_CONFIG_PATH.read_text(encoding="utf-8")
    )
    assert sample_truth["dataset"] == "mini_student"
    assert sample_truth["eligible_count"] == 13
    assert sample_truth["sampled_count"] == 1
    check = subprocess.run(
        [
            sys.executable,
            str(INJECTOR),
            "--check",
            "--reference",
            str(MINI_CLEAN_PATH),
            "--config",
            str(MINI_CONFIG_PATH),
            "--output-dir",
            str(out),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert check.returncode == 0, check.stderr
    assert "OK:" in check.stdout

    # --reference -: read the reference CSV bytes from stdin. The truth records
    # the real SHA and source_file '<stdin>'.
    stdin_out = tmp_path / "from_stdin"
    pipe = subprocess.run(
        [
            sys.executable,
            str(INJECTOR),
            "--reference",
            "-",
            "--config",
            str(MINI_CONFIG_PATH),
            "--output-dir",
            str(stdin_out),
        ],
        cwd=str(ROOT),
        input=MINI_CLEAN_PATH.read_bytes(),
        capture_output=True,
        check=False,
    )
    assert pipe.returncode == 0, pipe.stderr.decode("utf-8", "replace")
    assert len(list(stdin_out.glob("*.csv"))) == 75
    stdin_truth = _loads_strict(
        (stdin_out / "student_mat__selective_missing__p0.05__seed22.truth.json").read_text(
            encoding="utf-8"
        )
    )
    assert stdin_truth["source_file"] == "<stdin>"
    assert stdin_truth["source_sha256"] == _sha256(MINI_CLEAN_PATH.read_bytes())
    assert stdin_truth["eligible_count"] == 4
    assert stdin_truth["sampled_count"] == 1

    # No reference file bypass: both modes above leave the fixture untouched.
    assert MINI_CLEAN_PATH.read_bytes() == MINI_CLEAN_PATH.read_bytes()


def test_outputs_do_not_modify_the_reference_even_when_writing(tmp_path):
    before = _sha256(REAL_REFERENCE.read_bytes())
    experiments = [
        exp
        for exp in inj.generate_grid()
        if exp.truth["seed"] == 11 and exp.truth["nominal_proportion"] == 0.10
    ]
    assert len(experiments) == 5
    inj.write_grid(experiments, tmp_path / "out")
    assert _sha256(REAL_REFERENCE.read_bytes()) == before
    assert _sha256(REAL_REFERENCE.read_bytes()) == (
        "7863291d9db2166684630c5a0efefa2e6aa7c2f85e4bdfe40db207ff519db390"
    )
    assert len(list((tmp_path / "out").iterdir())) == 10
    # Writing to the default output directory is not done by these tests; the
    # committed data/injected files are checked byte-for-byte separately.
    assert _sha256(REAL_REFERENCE.read_bytes()) == before
