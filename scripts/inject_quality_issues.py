#!/usr/bin/env python3
"""Generate Student Performance contamination copies and exact truth JSON.

For the prepared UCI Student Performance (mathematics) reference
``data/processed/student_mat.csv`` this script creates, for every combination
of

* contamination type: random_missing, duplicate_rows, type_error, range_error,
  selective_missing (single-type experiments only -- no mixed contamination);
* nominal proportion p: 0.01, 0.05, 0.10;
* seed: 11, 22, 33, 44, 55;

one contaminated CSV and one same-stem ``.truth.json`` under ``data/injected``
(75 pairs).  The reference file is opened read-only and never modified.

Design highlights
-----------------
* ``row_id`` is the 1-based data record position in the **final output CSV**
  (header excluded); ``output_position = row_id - 1``.  It is not ``record_id``.
* Sampling: eligible source rows are listed in source order, then
  ``random.Random(seed).sample(eligible, k)`` is used without replacement with
  ``k = max(1, floor(p * eligible_count))``.  Empty eligibility -> skipped
  experiment (truth records the reason; CSV is an unmodified copy).
* Eligible sets: random_missing / type_error / range_error -> original records
  with parseable, finite G3; duplicate_rows -> all original records;
  selective_missing -> original records in GP whose finite G3 is strictly
  below the GP original G3 median (linear interpolation, pandas-equivalent).
* duplicate_rows copies the complete raw row (including ``record_id``) and
  appends the copies in sample order after all original rows.
* Rule row_id maps use the keys ``missing:G3``, ``conversion_failure:G3``,
  ``range_violation:G3``, ``duplicate_row``, ``duplicate_key:record_id``.
  ``duplicate_row`` lists only later duplicate rows (the appended copies);
  ``duplicate_key:record_id`` lists every participant (source row + copy).
* ``baseline_rule_row_ids`` is evaluated on the unmodified reference;
  ``expected_rule_row_ids`` is derived from the operations applied to the
  data (and cross-checked by an independent rule evaluation of the output
  CSV); ``injected_rule_row_ids = expected - baseline`` (per-key set
  difference), so pre-existing baseline findings are never counted as new
  injections.  ``removed_baseline_rule_row_ids`` records baseline findings
  that no longer hold after a cell edit (always empty for the Student
  reference, whose tracked baseline sets are all empty).
* IQR candidates and category distributions are NOT injection truth and never
  appear in any rule row_id map.

Commands
--------
    python scripts/inject_quality_issues.py
        Regenerate all 75 CSV/truth pairs under data/injected.
    python scripts/inject_quality_issues.py --check
        Verify existing outputs are byte-identical to a fresh deterministic
        regeneration (no writes).
    python scripts/inject_quality_issues.py --verify-quality
        Additionally check every expected/baseline rule row_id set against the
        real ``dataprism.quality`` module (requires pandas + implemented
        dataprism modules).
    python scripts/inject_quality_issues.py --reference PATH --config PATH \
        --output-dir DIR
        Generate from another reference/config into another directory.
        ``--reference -`` reads CSV bytes from stdin.

No wall-clock time, machine path or random state is written to the truth
files, so the same reference bytes + config + generator version always give
byte-identical CSV and truth output.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = REPO_ROOT / "data" / "processed" / "student_mat.csv"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "datasets" / "student_mat.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "injected"

GENERATOR = "scripts/inject_quality_issues.py"
GENERATOR_NAME = "dataprism-contamination-generator"
GENERATOR_VERSION = "0.1.0"
TRUTH_VERSION = "1.0"

CONTAMINATION_TYPES: tuple[str, ...] = (
    "random_missing",
    "duplicate_rows",
    "type_error",
    "range_error",
    "selective_missing",
)
NOMINAL_PROPORTIONS: tuple[float, ...] = (0.01, 0.05, 0.10)
SEEDS: tuple[int, ...] = (11, 22, 33, 44, 55)

# Student contamination experiment_id convention shared with evaluation.
EXPERIMENT_PREFIX = "student_mat"

TYPE_ERROR_TOKEN = "unknown"
RANGE_ERROR_TOKEN = "200"

SCENARIO_NAMES: dict[str, str] = {
    "S0": "基准方案",
    "S1": "缺失处理",
    "S2": "去重与过滤",
    "S3": "中位数填补",
}

_TYPE_ERROR_REASON = (
    "type_error: replace {column} with the non-numeric string 'unknown' on a "
    "sampled eligible record (raw value stays non-missing -> conversion failure)"
)
_RANGE_ERROR_REASON = (
    "range_error: replace {column} with '200' on a sampled eligible record "
    "(outside the configured bounds{bound_text})"
)
_RANDOM_MISSING_REASON = (
    "random_missing: set {column} to an empty string (raw missing) on a "
    "sampled eligible record"
)
_SELECTIVE_MISSING_REASON = (
    "selective_missing: set {column} to an empty string (raw missing) on a "
    "sampled {group_a} record whose original finite {column} was strictly "
    "below the {group_a} original {column} median"
)
_DUPLICATE_REASON = (
    "duplicate_rows: append a full-row duplicate of source record {record_id} "
    "(all fields including record_id copied unchanged) at the end of the file"
)


# --------------------------------------------------------------------------
# Data containers
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SourceData:
    """Parsed reference CSV plus its provenance."""

    display_path: str
    sha256: str
    header: list[str]
    rows: list[list[str]]
    has_bom: bool
    raw_bytes: bytes


@dataclass(frozen=True)
class Experiment:
    """One generated contamination pair (CSV bytes + truth object/bytes)."""

    experiment_id: str
    csv_filename: str
    truth_filename: str
    csv_bytes: bytes
    truth: dict[str, Any]
    truth_bytes: bytes


# --------------------------------------------------------------------------
# Small numeric helpers (stdlib only, deterministic)
# --------------------------------------------------------------------------
def _parse_finite(raw: Any) -> float | None:
    """Return a finite float, or None for missing / invalid / non-finite."""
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


def _linear_median(values: Sequence[float]) -> float:
    """Median with linear interpolation; equals ``pandas.Series.median()``."""
    ordered = sorted(float(v) for v in values)
    count = len(ordered)
    if count == 0:
        raise ValueError("median of empty sequence")
    middle = count // 2
    if count % 2 == 1:
        return float(ordered[middle])
    return (float(ordered[middle - 1]) + float(ordered[middle])) / 2.0


def _linear_quantile(values: Sequence[float], probability: float) -> float:
    """Quantile with linear interpolation (pandas/numpy default; stdlib only)."""
    ordered = sorted(float(v) for v in values)
    if not ordered:
        raise ValueError("quantile of empty sequence")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(payload: Any) -> bytes:
    """Strict JSON, UTF-8, indented, LF-terminated (allow_nan=False)."""
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    return (text + "\n").encode("utf-8")


def _csv_bytes(header: Sequence[str], rows: Sequence[Sequence[str]], has_bom: bool = False) -> bytes:
    """Write CSV rows as UTF-8 with LF line endings and minimal quoting."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(list(header))
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"row width {len(row)} != header width {len(header)}")
        writer.writerow(list(row))
    data = buffer.getvalue().encode("utf-8")
    return (b"\xef\xbb\xbf" + data) if has_bom else data


def _display_path(path: Path) -> str:
    """Repo-relative POSIX path for provenance when possible, else absolute."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


# --------------------------------------------------------------------------
# Loading / validation
# --------------------------------------------------------------------------
def _parse_source_bytes(raw_bytes: bytes, display_path: str) -> SourceData:
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    try:
        text = raw_bytes.decode("utf-8-sig" if has_bom else "utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"reference CSV is not valid UTF-8: {exc}") from exc
    try:
        records = list(csv.reader(io.StringIO(text, newline="")))
    except csv.Error as exc:
        raise ValueError(f"reference CSV could not be parsed: {exc}") from exc
    if not records:
        raise ValueError("reference CSV is empty (no header row)")
    header = list(records[0])
    rows: list[list[str]] = []
    for logical_row, row in enumerate(records[1:], start=2):
        if len(row) == 0:
            raise ValueError(f"reference CSV contains a blank data record at CSV row {logical_row}")
        rows.append(list(row))
    if not rows:
        raise ValueError("reference CSV has a header but no data records")
    return SourceData(
        display_path=display_path,
        sha256=_sha256(raw_bytes),
        header=header,
        rows=rows,
        has_bom=has_bom,
        raw_bytes=raw_bytes,
    )


def load_source(path: str | Path, *, display_path: str | None = None) -> SourceData:
    """Read the reference CSV from disk into raw string rows (no cleaning)."""
    path = Path(path)
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read reference CSV {path}: {exc}") from exc
    label = display_path if display_path is not None else _display_path(path)
    return _parse_source_bytes(raw_bytes, label)


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read config {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"config {path} is not valid JSON: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError("config root must be a JSON object")
    return config


def _missing_tokens(config: dict[str, Any]) -> tuple[str, ...]:
    raw = (config.get("csv_options") or {}).get("missing_tokens") or []
    if not isinstance(raw, (list, tuple)):
        raise ValueError("csv_options.missing_tokens must be a list of strings")
    return tuple(str(token).strip() for token in raw)


def _is_missing_value(raw: str, missing_tokens: Sequence[str] = ()) -> bool:
    text = str(raw).strip()
    return text == "" or text in missing_tokens


def _id_columns(config: dict[str, Any]) -> list[str]:
    return [str(item["name"]) for item in config["schema"] if item.get("kind") == "id"]


def _value_bounds(config: dict[str, Any]) -> tuple[float | None, float | None]:
    value_col = config["analysis"]["value_col"]
    for item in config["schema"]:
        if item["name"] == value_col:
            minimum = item.get("minimum")
            maximum = item.get("maximum")
            return (
                None if minimum is None else float(minimum),
                None if maximum is None else float(maximum),
            )
    return None, None


def _violates_bounds(value: float, bounds: tuple[float | None, float | None]) -> bool:
    minimum, maximum = bounds
    if minimum is not None and value < minimum:
        return True
    if maximum is not None and value > maximum:
        return True
    return False


def tracked_rule_keys(config: dict[str, Any]) -> list[str]:
    """Rule keys covered by truth, in stable order.

    Column-scoped rules are ``<rule_id>:<column>``; ``duplicate_row`` is the
    only row-level rule (no column suffix).  ``range_violation`` exists only
    when the value column has at least one configured bound.
    """
    value_col = config["analysis"]["value_col"]
    keys = [f"missing:{value_col}", f"conversion_failure:{value_col}"]
    minimum, maximum = _value_bounds(config)
    if minimum is not None or maximum is not None:
        keys.append(f"range_violation:{value_col}")
    keys.append("duplicate_row")
    keys.extend(f"duplicate_key:{id_col}" for id_col in _id_columns(config))
    return keys


def _validate_inputs(source: SourceData, config: dict[str, Any]) -> None:
    """Fail early with clear messages on unusable source/config combinations."""
    header = source.header
    if not header:
        raise ValueError("reference CSV has an empty header")
    if any(str(name).strip() == "" for name in header):
        raise ValueError("reference CSV has an empty column name")
    if len(set(header)) != len(header):
        raise ValueError("reference CSV has duplicate column names")
    if header[0] != "record_id":
        raise ValueError("reference CSV must have record_id as its first column")

    schema = config.get("schema")
    if not isinstance(schema, list) or not schema:
        raise ValueError("config.schema must be a non-empty list")
    schema_names: list[str] = []
    for item in schema:
        if not isinstance(item, dict) or not item.get("name") or not item.get("kind"):
            raise ValueError("config.schema entries need name and kind")
        schema_names.append(str(item["name"]))
        minimum = item.get("minimum")
        maximum = item.get("maximum")
        for bound in (minimum, maximum):
            if bound is not None:
                if isinstance(bound, bool) or not isinstance(bound, (int, float)):
                    raise ValueError(f"bound for {item['name']} must be numeric")
                if not math.isfinite(float(bound)):
                    raise ValueError(f"bound for {item['name']} must be finite")
        if minimum is not None and maximum is not None and float(minimum) > float(maximum):
            raise ValueError(f"minimum > maximum for {item['name']}")
    if len(set(schema_names)) != len(schema_names):
        raise ValueError("config.schema contains duplicate column names")
    absent = [name for name in schema_names if name not in header]
    if absent:
        raise ValueError(f"config.schema columns missing from reference CSV: {absent}")
    id_cols = _id_columns(config)
    if not id_cols:
        raise ValueError("config.schema must declare at least one column with kind 'id'")
    if "record_id" not in id_cols:
        raise ValueError("record_id must be declared with kind 'id' in config.schema")

    analysis = config.get("analysis")
    if not isinstance(analysis, dict):
        raise ValueError("config.analysis must be an object")
    for field in ("group_col", "group_a", "group_b", "value_col"):
        if analysis.get(field) in (None, ""):
            raise ValueError(f"config.analysis.{field} is required")
    for field in ("group_col", "value_col"):
        if str(analysis[field]) not in header:
            raise ValueError(f"config.analysis.{field}={analysis[field]!r} is not a CSV column")
    value_spec = next((item for item in schema if item["name"] == analysis["value_col"]), None)
    if value_spec is None or value_spec.get("kind") != "numeric":
        raise ValueError("config.analysis.value_col must be a numeric schema column")
    if analysis.get("stratum_col") not in (None, "") and str(analysis["stratum_col"]) not in header:
        raise ValueError("config.analysis.stratum_col is not a CSV column")
    for field in ("iqr_multiplier", "min_group_n", "zero_tolerance"):
        value = analysis.get(field)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"config.analysis.{field} must be a finite number")
    for field in ("min_group_n", "iqr_multiplier"):
        if analysis.get(field) is not None and float(analysis[field]) <= 0:
            raise ValueError(f"config.analysis.{field} must be > 0")
    if analysis.get("zero_tolerance") is not None and float(analysis["zero_tolerance"]) < 0:
        raise ValueError("config.analysis.zero_tolerance must be >= 0")

    for index, row in enumerate(source.rows):
        if len(row) != len(header):
            raise ValueError(
                f"reference CSV data record {index + 1} has {len(row)} cells, expected {len(header)}"
            )
    tokens = _missing_tokens(config)
    record_idx = header.index("record_id")
    for index, row in enumerate(source.rows):
        if _is_missing_value(row[record_idx], tokens):
            raise ValueError(f"reference record at source row {index + 1} has a missing record_id")
# --------------------------------------------------------------------------
# Independent rule evaluation (documented raw-string semantics)
# --------------------------------------------------------------------------
def _duplicate_row_ids(rows: Sequence[Sequence[str]], missing_tokens: Sequence[str]) -> list[int]:
    """Later exact full-row duplicates (keep first), raw fields, row_id ignored."""
    seen: set[tuple[Any, ...]] = set()
    duplicates: list[int] = []
    for pos, row in enumerate(rows):
        key = tuple(
            None if _is_missing_value(cell, missing_tokens) else str(cell) for cell in row
        )
        if key in seen:
            duplicates.append(pos + 1)
        else:
            seen.add(key)
    return duplicates


def _duplicate_key_ids(
    rows: Sequence[Sequence[str]], column_idx: int, missing_tokens: Sequence[str]
) -> list[int]:
    """All participants of any repeated non-missing key (first occurrence too)."""
    counts = Counter(
        str(row[column_idx]).strip()
        for row in rows
        if not _is_missing_value(row[column_idx], missing_tokens)
    )
    return [
        pos + 1
        for pos, row in enumerate(rows)
        if not _is_missing_value(row[column_idx], missing_tokens)
        and counts[str(row[column_idx]).strip()] > 1
    ]


def evaluate_rule_row_ids(
    header: Sequence[str], rows: Sequence[Sequence[str]], config: dict[str, Any]
) -> dict[str, list[int]]:
    """Evaluate the tracked truth rules on a raw string table.

    This is an independent implementation of the documented quality semantics
    for the five tracked rules (it does not import dataprism or pandas).  It is
    used for the baseline on the reference and to cross-check the expected
    sets that are derived directly from the operations.
    """
    tokens = _missing_tokens(config)
    value_col = config["analysis"]["value_col"]
    value_idx = header.index(value_col)
    bounds = _value_bounds(config)

    missing_ids: list[int] = []
    conversion_ids: list[int] = []
    range_ids: list[int] = []
    for pos, row in enumerate(rows):
        raw = row[value_idx]
        if _is_missing_value(raw, tokens):
            missing_ids.append(pos + 1)
            continue
        value = _parse_finite(raw)
        if value is None:
            conversion_ids.append(pos + 1)
        elif _violates_bounds(value, bounds):
            range_ids.append(pos + 1)

    result: dict[str, list[int]] = {
        f"missing:{value_col}": missing_ids,
        f"conversion_failure:{value_col}": conversion_ids,
    }
    if bounds[0] is not None or bounds[1] is not None:
        result[f"range_violation:{value_col}"] = range_ids
    result["duplicate_row"] = _duplicate_row_ids(rows, tokens)
    for id_col in _id_columns(config):
        result[f"duplicate_key:{id_col}"] = _duplicate_key_ids(
            rows, header.index(id_col), tokens
        )
    return result


# --------------------------------------------------------------------------
# Pre-contamination reference statistics (description only, not causal)
# --------------------------------------------------------------------------
def _group_summary_for(
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    config: dict[str, Any],
    label: str,
) -> tuple[dict[str, Any], list[float]]:
    """Independent stdlib equivalent of statistics.compare_groups' group summary."""
    analysis = config["analysis"]
    group_col = str(analysis["group_col"])
    value_col = str(analysis["value_col"])
    group_idx = header.index(group_col)
    value_idx = header.index(value_col)
    tokens = _missing_tokens(config)
    target = label.strip()
    group_rows = [row for row in rows if str(row[group_idx]).strip() == target]
    values: list[float] = []
    for row in group_rows:
        raw = row[value_idx]
        if _is_missing_value(raw, tokens):
            continue
        value = _parse_finite(raw)
        if value is not None:
            values.append(value)
    count = len(values)
    mean = (math.fsum(values) / count) if count else None
    median = _linear_median(values) if count else None
    if count >= 2 and mean is not None:
        variance = math.fsum((value - mean) ** 2 for value in values) / (count - 1)
        std: float | None = math.sqrt(variance)
    else:
        std = None
    summary = {
        "label": label,
        "total_rows": len(group_rows),
        "valid_n": count,
        "mean": mean,
        "median": median,
        "std": std,
    }
    return summary, values


def _direction_from_difference(difference: float, tolerance: float) -> str:
    if difference > tolerance:
        return "a_higher"
    if difference < -tolerance:
        return "b_higher"
    return "approximately_equal"


def _reference_comparison_summary(source: SourceData, config: dict[str, Any]) -> dict[str, Any]:
    """S0-style two-group description of the unmodified reference (no processing)."""
    analysis = config["analysis"]
    header = source.header
    rows = source.rows
    group_col = str(analysis["group_col"])
    value_col = str(analysis["value_col"])
    group_a = str(analysis["group_a"])
    group_b = str(analysis["group_b"])
    min_group_n = int(analysis.get("min_group_n", 5))
    zero_tolerance = float(analysis.get("zero_tolerance", 1e-9))

    a_summary, _ = _group_summary_for(header, rows, config, group_a)
    b_summary, _ = _group_summary_for(header, rows, config, group_b)
    low_sample = a_summary["valid_n"] < min_group_n or b_summary["valid_n"] < min_group_n
    if a_summary["valid_n"] == 0 or b_summary["valid_n"] == 0:
        status = "insufficient_data"
        reason: str | None = "任一组没有有效目标值"
        difference: float | None = None
        direction: str | None = None
    else:
        assert a_summary["mean"] is not None and b_summary["mean"] is not None
        candidate = float(a_summary["mean"] - b_summary["mean"])
        if not math.isfinite(candidate):
            status = "insufficient_data"
            reason = "均值差不是有限值"
            difference = None
            direction = None
        else:
            status = "ok"
            reason = None
            difference = candidate
            direction = _direction_from_difference(candidate, zero_tolerance)

    return {
        "status": status,
        "reason": reason,
        "a": a_summary,
        "b": b_summary,
        "difference": difference,
        "direction": direction,
        "low_sample": low_sample,
        "total_rows": len(rows),
        "retained_rows": a_summary["total_rows"] + b_summary["total_rows"],
        "group_col": group_col,
        "value_col": value_col,
        "group_a": group_a,
        "group_b": group_b,
        "n_a": a_summary["valid_n"],
        "n_b": b_summary["valid_n"],
        "valid_n_a": a_summary["valid_n"],
        "valid_n_b": b_summary["valid_n"],
        "mean_a": a_summary["mean"],
        "mean_b": b_summary["mean"],
        "min_group_n": min_group_n,
        "zero_tolerance": zero_tolerance,
    }


def _value_iqr_candidate_row_ids(
    header: Sequence[str], rows: Sequence[Sequence[str]], config: dict[str, Any]
) -> list[int]:
    """IQR candidates for the value column (used only for scenario-invariance checks)."""
    analysis = config["analysis"]
    value_col = str(analysis["value_col"])
    value_idx = header.index(value_col)
    multiplier = float(analysis.get("iqr_multiplier", 1.5))
    tokens = _missing_tokens(config)
    pairs: list[tuple[float, int]] = []
    for pos, row in enumerate(rows):
        raw = row[value_idx]
        if _is_missing_value(raw, tokens):
            continue
        value = _parse_finite(raw)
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
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    return sorted(row_id for value, row_id in pairs if value < lower or value > upper)


def _reference_scenarios_are_invariant(source: SourceData, config: dict[str, Any]) -> bool:
    """True when reference S0, S1, S2 and S3 all describe the same rows/stats.

    For the Student reference there is no missing/invalid target, no full-row
    duplicate and no G3 IQR candidate, and every row belongs to GP or MS.
    Therefore S1 does not drop rows, S2 does not deduplicate or filter rows and
    S3 has nothing to impute: all four presets are identical to S0.  For any
    other reference these conditions are checked explicitly and, if not met,
    per-scenario summaries are omitted (only the S0 description is emitted).
    """
    header = source.header
    rows = source.rows
    analysis = config["analysis"]
    value_col = str(analysis["value_col"])
    value_idx = header.index(value_col)
    group_idx = header.index(str(analysis["group_col"]))
    tokens = _missing_tokens(config)
    allowed_groups = {str(analysis["group_a"]).strip(), str(analysis["group_b"]).strip()}
    for row in rows:
        if str(row[group_idx]).strip() not in allowed_groups:
            return False
        raw = row[value_idx]
        if _is_missing_value(raw, tokens) or _parse_finite(raw) is None:
            return False
    if _duplicate_row_ids(rows, tokens):
        return False
    if _value_iqr_candidate_row_ids(header, rows, config):
        return False
    return True


def _pre_contamination_statistics(source: SourceData, config: dict[str, Any]) -> dict[str, Any]:
    """S0 description of the unmodified reference; explicitly not a causal claim."""
    summary = _reference_comparison_summary(source, config)
    analysis = config["analysis"]
    analysis_block = {
        "group_col": str(analysis["group_col"]),
        "value_col": str(analysis["value_col"]),
        "group_a": str(analysis["group_a"]),
        "group_b": str(analysis["group_b"]),
        "stratum_col": analysis.get("stratum_col"),
        "iqr_multiplier": float(analysis.get("iqr_multiplier", 1.5)),
        "min_group_n": int(analysis.get("min_group_n", 5)),
        "zero_tolerance": float(analysis.get("zero_tolerance", 1e-9)),
    }

    invariant = _reference_scenarios_are_invariant(source, config)
    per_scenario: dict[str, Any] | None = None
    if invariant:
        per_scenario = {}
        for scenario_id in ("S0", "S1", "S2", "S3"):
            entry: dict[str, Any] = {
                key: (dict(value) if isinstance(value, dict) else value)
                for key, value in summary.items()
            }
            entry["scenario_id"] = scenario_id
            entry["scenario_name"] = SCENARIO_NAMES[scenario_id]
            per_scenario[scenario_id] = entry
        per_scenario_note = (
            "For this reference S0-S3 are identical descriptive summaries: there are "
            "no missing/invalid target values, no full-row duplicates and no value-column "
            "IQR candidates to drop, and no missing target to impute. Each entry is the "
            "same reference comparison labelled with its preset scenario id/name; this "
            "was cross-checked against the real dataprism scenario pipeline in tests."
        )
    else:
        per_scenario_note = (
            "per_scenario is omitted for this reference because it contains baseline "
            "findings (missing/invalid targets, duplicate rows or IQR candidates) or "
            "group rows outside A/B, so S1-S3 would not equal S0. Only the S0 "
            "reference description is emitted here; per-file contaminated scenario "
            "results belong to the evaluation pipeline."
        )

    return {
        "note": (
            "Descriptive statistics of the unmodified reference data before any "
            "contamination, using scenario S0 (retain configured A/B groups only, no "
            "processing). This is a reference description, NOT a causal claim, "
            "significance test or bias conclusion; contaminated-file results are "
            "compared against this baseline separately."
        ),
        "basis": "unmodified reference data; scenario S0 (no contamination, no processing)",
        "scenario_id": "S0",
        "scenario_name": SCENARIO_NAMES["S0"],
        "reference_file": source.display_path,
        "reference_sha256": source.sha256,
        "analysis": analysis_block,
        "total_rows": summary["total_rows"],
        "total_rows_definition": (
            "all data records in the unmodified reference CSV, before any group retention"
        ),
        "retained_rows": summary["retained_rows"],
        "retained_rows_definition": (
            f"reference records whose {summary['group_col']} is one of the configured "
            f"A/B labels ({summary['group_a']!r}, {summary['group_b']!r}) and which S0 retains"
        ),
        "min_group_n": summary["min_group_n"],
        "zero_tolerance": summary["zero_tolerance"],
        "n_a": summary["n_a"],
        "n_b": summary["n_b"],
        "valid_n_a": summary["valid_n_a"],
        "valid_n_b": summary["valid_n_b"],
        "mean_a": summary["mean_a"],
        "mean_b": summary["mean_b"],
        "difference": summary["difference"],
        "direction": summary["direction"],
        "low_sample": summary["low_sample"],
        "status": summary["status"],
        "reason": summary["reason"],
        "group_col": summary["group_col"],
        "value_col": summary["value_col"],
        "group_a": summary["group_a"],
        "group_b": summary["group_b"],
        "a": summary["a"],
        "b": summary["b"],
        "per_scenario": per_scenario,
        "per_scenario_note": per_scenario_note,
        "computation": (
            "Independent stdlib equivalent of dataprism.statistics.compare_groups on "
            "reference S0 typed data: valid target = finite numeric value; mean over "
            "finite values; linear-interpolated median; std with ddof=1; direction "
            "from A-B difference using the strict zero_tolerance rule; low_sample when "
            "either valid_n < min_group_n; insufficient_data when a group has no valid "
            "value. a/b fields mirror GroupSummary (label, total_rows, valid_n, mean, "
            "median, std)."
        ),
        "causal_note": (
            "Descriptive reference only; no causal interpretation, significance claim "
            "or proof of bias is implied. A/B labels are study groups, not treatments."
        ),
    }


def _expected_from_operations(
    source: SourceData,
    config: dict[str, Any],
    contamination: str,
    operations: Sequence[dict[str, Any]],
    baseline: dict[str, list[int]],
) -> dict[str, list[int]]:
    """Derive final rule row_id sets directly from the applied operations.

    The derivation is independent of re-reading the generated CSV: it starts
    from baseline sets and applies the documented effect of every operation.
    ``generate_experiment`` compares this with a full rule evaluation of the
    output rows and fails loudly on any disagreement.

    For value-column rules the effect is exact even when the reference already
    has baseline findings:
      * random/selective missing: sampled rows become missing; a sampled
        baseline range violation stops being a range violation;
      * type error: sampled rows become conversion failures; a sampled
        baseline range violation stops being a range violation;
      * range error: sampled rows become range violations (for the Student
        config, 200 is outside 0..20);
      * duplicate rows: copies carry the source row's missing/conversion/range
        status to the appended output rows.
    Duplicate rules are derived for duplicate_rows because copying rows does
    not change any original row's duplicate status.  For cell edits duplicate
    status can in principle change (rows may gain/lose equality), so those two
    keys are taken from the full evaluation of the final rows instead.
    """
    value_col = config["analysis"]["value_col"]
    value_idx = source.header.index(value_col)
    bounds = _value_bounds(config)
    tokens = _missing_tokens(config)
    missing_key = f"missing:{value_col}"
    conversion_key = f"conversion_failure:{value_col}"
    range_key = f"range_violation:{value_col}"
    has_range = range_key in baseline

    derived: dict[str, set[int]] = {
        missing_key: set(baseline.get(missing_key, [])),
        conversion_key: set(baseline.get(conversion_key, [])),
    }
    if has_range:
        derived[range_key] = set(baseline.get(range_key, []))
    for key in baseline:
        if key == "duplicate_row" or key.startswith("duplicate_key:"):
            derived[key] = set(baseline[key])

    cell_ops = [op for op in operations if op["action"] != "append_duplicate"]
    copy_ops = [op for op in operations if op["action"] == "append_duplicate"]
    cell_rows = {int(op["output_row_id"]) for op in cell_ops}

    if contamination in ("random_missing", "selective_missing"):
        derived[missing_key].update(cell_rows)
        if has_range:
            derived[range_key].difference_update(cell_rows)
    elif contamination == "type_error":
        derived[conversion_key].update(cell_rows)
        if has_range:
            derived[range_key].difference_update(cell_rows)
    elif contamination == "range_error":
        if has_range:
            token_value = _parse_finite(RANGE_ERROR_TOKEN)
            if token_value is not None and _violates_bounds(token_value, bounds):
                derived[range_key].update(cell_rows)
            else:
                derived[range_key].difference_update(cell_rows)
    elif contamination == "duplicate_rows":
        for op in copy_ops:
            source_idx = int(op["source_row_id"]) - 1
            output_row_id = int(op["output_row_id"])
            raw = source.rows[source_idx][value_idx]
            derived["duplicate_row"].add(output_row_id)
            if _is_missing_value(raw, tokens):
                derived[missing_key].add(output_row_id)
            elif _parse_finite(raw) is None:
                derived[conversion_key].add(output_row_id)
            elif _violates_bounds(_parse_finite(raw), bounds):  # type: ignore[arg-type]
                derived[range_key].add(output_row_id)
            source_row_id = int(op["source_row_id"])
            for key in baseline:
                if key.startswith("duplicate_key:"):
                    derived[key].update((source_row_id, output_row_id))
    else:  # pragma: no cover - guarded by generate_experiment
        raise ValueError(f"unsupported contamination type {contamination!r}")

    if contamination != "duplicate_rows":
        # Cell edits can theoretically create or destroy full-row/key duplicate
        # status; those two keys are therefore checked against the full rule
        # evaluation of the final rows rather than derived here.
        for key in list(derived):
            if key == "duplicate_row" or key.startswith("duplicate_key:"):
                del derived[key]

    return {key: sorted(values) for key, values in derived.items()}


# --------------------------------------------------------------------------
# Sampling / generation
# --------------------------------------------------------------------------
def experiment_id_for(contamination: str, nominal_proportion: float, seed: int) -> str:
    """Experiment id shared with the evaluation pipeline (p has 2 decimals)."""
    return f"{EXPERIMENT_PREFIX}__{contamination}__p{nominal_proportion:.2f}__seed{seed}"


def _select_eligible(
    source: SourceData, config: dict[str, Any], contamination: str
) -> tuple[list[int], str, dict[str, Any] | None]:
    """Return (eligible source 0-based indices in source order, definition, gate)."""
    header = source.header
    rows = source.rows
    tokens = _missing_tokens(config)
    analysis = config["analysis"]
    value_col = str(analysis["value_col"])
    value_idx = header.index(value_col)

    def finite_value(row: Sequence[str]) -> float | None:
        raw = row[value_idx]
        if _is_missing_value(raw, tokens):
            return None
        return _parse_finite(raw)

    if contamination == "duplicate_rows":
        eligible = list(range(len(rows)))
        definition = (
            "all original records (every row of the source CSV); sampled rows are "
            "copied in full, including record_id, and appended at the end"
        )
        return eligible, definition, None

    if contamination == "selective_missing":
        group_col = str(analysis["group_col"])
        group_idx = header.index(group_col)
        group_a = str(analysis["group_a"])
        group_b = str(analysis["group_b"])
        group_values: list[float] = []
        for row in rows:
            if str(row[group_idx]).strip() != group_a.strip():
                continue
            value = finite_value(row)
            if value is not None:
                group_values.append(value)
        if group_values:
            median: float | None = _linear_median(group_values)
            eligible = [
                idx
                for idx, row in enumerate(rows)
                if str(row[group_idx]).strip() == group_a.strip()
                and (finite_value(row) is not None and finite_value(row) < median)  # type: ignore[operator]
            ]
            definition = (
                f"original records with {group_col} == {group_a!r} and finite "
                f"{value_col} strictly below the {group_a!r} original {value_col} "
                f"median ({median:g})"
            )
        else:
            median = None
            eligible = []
            definition = (
                f"original records with {group_col} == {group_a!r} and finite "
                f"{value_col} strictly below the {group_a!r} original {value_col} "
                f"median (undefined: no valid original values in group {group_a!r})"
            )
        gate: dict[str, Any] = {
            "column": value_col,
            "group_col": group_col,
            "group_a": group_a,
            "group_b": group_b,
            "original_group_valid_count": len(group_values),
            "original_group_median": median,
            "gate_value": median,
            "strict_less_than": median,
            "eligible_count": len(eligible),
            "condition": (
                f"{group_col} == {group_a!r} and finite {value_col} strictly less than "
                f"the {group_a!r} original {value_col} median "
                f"({median!r}; linear interpolation, pandas .median equivalent; strict <)"
                if median is not None
                else f"undefined median for group {group_a!r}; eligible set is empty"
            ),
        }
        return eligible, definition, gate

    eligible = [idx for idx, row in enumerate(rows) if finite_value(row) is not None]
    definitions = {
        "random_missing": (
            f"original records whose {value_col} is non-missing and parses to a "
            "finite number"
        ),
        "type_error": (
            f"original records whose {value_col} is non-missing and parses to a "
            "finite number"
        ),
        "range_error": (
            f"original records whose {value_col} is non-missing and parses to a "
            "finite number"
        ),
    }
    if contamination not in definitions:
        raise ValueError(f"unsupported contamination type {contamination!r}")
    return eligible, definitions[contamination], None


def _after_value(contamination: str) -> str:
    if contamination in ("random_missing", "selective_missing"):
        return ""
    if contamination == "type_error":
        return TYPE_ERROR_TOKEN
    if contamination == "range_error":
        return RANGE_ERROR_TOKEN
    raise ValueError(f"no single-cell replacement for {contamination!r}")


def _action_for(contamination: str) -> str:
    return {
        "random_missing": "set_missing",
        "selective_missing": "set_missing",
        "type_error": "set_type_error",
        "range_error": "set_range_error",
        "duplicate_rows": "append_duplicate",
    }[contamination]


def _reason_for(contamination: str, config: dict[str, Any]) -> str:
    value_col = config["analysis"]["value_col"]
    group_a = config["analysis"]["group_a"]
    if contamination == "random_missing":
        return _RANDOM_MISSING_REASON.format(column=value_col)
    if contamination == "selective_missing":
        return _SELECTIVE_MISSING_REASON.format(column=value_col, group_a=group_a)
    if contamination == "type_error":
        return _TYPE_ERROR_REASON.format(column=value_col)
    if contamination == "range_error":
        minimum, maximum = _value_bounds(config)
        if minimum is None and maximum is None:
            bound_text = " (no bounds configured)"
        else:
            low = "-inf" if minimum is None else f"{minimum:g}"
            high = "inf" if maximum is None else f"{maximum:g}"
            bound_text = f" [{low}, {high}]"
        return _RANGE_ERROR_REASON.format(column=value_col, bound_text=bound_text)
    if contamination == "duplicate_rows":
        return _DUPLICATE_REASON
    raise ValueError(f"unsupported contamination type {contamination!r}")


def _validate_operations(
    source: SourceData,
    config: dict[str, Any],
    contamination: str,
    operations: Sequence[dict[str, Any]],
    out_rows: Sequence[Sequence[str]],
    k: int,
) -> None:
    """Self-check that operations exactly explain the output rows."""
    header = source.header
    n = len(source.rows)
    value_col = config["analysis"]["value_col"]
    value_idx = header.index(value_col)
    record_idx = header.index("record_id")
    tokens = _missing_tokens(config)
    if len(operations) != k:
        raise AssertionError(f"operation count {len(operations)} != k {k}")
    if len(out_rows) != n + (k if contamination == "duplicate_rows" else 0):
        raise AssertionError("output row count does not match contamination type")
    if contamination == "duplicate_rows":
        if list(map(list, out_rows[:n])) != [list(row) for row in source.rows]:
            raise AssertionError("duplicate_rows must not modify any original row")
        for j, op in enumerate(operations):
            src_idx = op["source_row_id"] - 1
            out_pos = n + j
            if op["output_position"] != out_pos or op["output_row_id"] != out_pos + 1:
                raise AssertionError("duplicate copy output position mismatch")
            if op["source_record_id"] != source.rows[src_idx][record_idx]:
                raise AssertionError("duplicate source_record_id mismatch")
            if op["copied_row"] != dict(zip(header, source.rows[src_idx])):
                raise AssertionError("copied_row mismatch")
            if list(out_rows[out_pos]) != list(source.rows[src_idx]):
                raise AssertionError("appended copy differs from its source row")
            if op["sample_index"] != j:
                raise AssertionError("duplicate copies must follow rng.sample order")
        return

    # Cell edits: originals keep their positions; target cells hold `after`;
    # every other cell is byte-for-byte the source value.
    if list(map(list, out_rows)) != [list(row) for row in source.rows]:
        for r_idx in range(n):
            if r_idx in {op["source_row_id"] - 1 for op in operations}:
                continue
            if list(out_rows[r_idx]) != list(source.rows[r_idx]):
                raise AssertionError(f"unexpected modification of row {r_idx + 1}")
        for op in operations:
            src_idx = op["source_row_id"] - 1
            if op["output_row_id"] != op["source_row_id"] or op["output_position"] != src_idx:
                raise AssertionError("cell edit must keep the original output position")
            if op["column"] != value_col:
                raise AssertionError("cell edit must target the value column")
            if op["before"] != source.rows[src_idx][value_idx]:
                raise AssertionError("operation before value mismatch")
            if list(out_rows[src_idx]) != list(source.rows[src_idx]):
                # Only the target cell may differ from the source row.
                changed = [
                    c for c in range(len(header)) if out_rows[src_idx][c] != source.rows[src_idx][c]
                ]
                if changed != [value_idx]:
                    raise AssertionError("cell edit changed columns other than the target")
            if out_rows[src_idx][value_idx] != op["after"]:
                raise AssertionError("output target cell does not equal operation after value")
            if _is_missing_value(source.rows[src_idx][value_idx], tokens):
                raise AssertionError("sampled cell should not already be baseline missing")
    if len({op["output_row_id"] for op in operations}) != len(operations):
        raise AssertionError("cell operations overlap on the same output row")
    if len({(op["output_row_id"], op["column"]) for op in operations}) != len(operations):
        raise AssertionError("cell operations overlap on the same cell")


def generate_experiment(
    source: SourceData,
    config: dict[str, Any],
    contamination: str,
    nominal_proportion: float,
    seed: int,
) -> Experiment:
    """Generate one contamination CSV + truth object by (type, p, seed)."""
    if contamination not in CONTAMINATION_TYPES:
        raise ValueError(
            f"unsupported contamination type {contamination!r}; expected one of {CONTAMINATION_TYPES}"
        )
    proportion = float(nominal_proportion)
    if not math.isfinite(proportion) or not (0.0 < proportion <= 1.0):
        raise ValueError("nominal_proportion must be a finite number in (0, 1]")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    _validate_inputs(source, config)
    header = list(source.header)
    source_rows = [list(row) for row in source.rows]
    n_before = len(source_rows)
    analysis = config["analysis"]
    value_col = str(analysis["value_col"])
    value_idx = header.index(value_col)
    record_idx = header.index("record_id")
    tokens = _missing_tokens(config)
    bounds = _value_bounds(config)
    tracked_keys = tracked_rule_keys(config)

    eligible_indices, eligible_definition, gate = _select_eligible(
        source, config, contamination
    )
    eligible_count = len(eligible_indices)
    eligible_source_row_ids = [idx + 1 for idx in eligible_indices]
    eligible_record_ids = [source_rows[idx][record_idx] for idx in eligible_indices]

    skipped = eligible_count == 0
    if skipped:
        k = 0
        sampled_indices: list[int] = []
        skip_reason: str | None = (
            f"eligible set is empty: {eligible_definition}; no contamination applied"
        )
    else:
        k = max(1, math.floor(proportion * eligible_count))
        if k > eligible_count:
            raise AssertionError(
                f"k={k} exceeds eligible_count={eligible_count}; p must be <= 1"
            )
        rng = random.Random(seed)
        sampled_indices = rng.sample(eligible_indices, k)
        skip_reason = None

    sampled_source_row_ids = [idx + 1 for idx in sampled_indices]
    sampled_source_record_ids = [source_rows[idx][record_idx] for idx in sampled_indices]

    out_rows = [list(row) for row in source_rows]
    operations: list[dict[str, Any]] = []

    if not skipped and contamination == "duplicate_rows":
        for sample_index, src_idx in enumerate(sampled_indices):
            copied = list(source_rows[src_idx])
            out_rows.append(copied)
            position = len(out_rows) - 1
            operations.append(
                {
                    "operation_index": sample_index,
                    "contamination": contamination,
                    "action": "append_duplicate",
                    "sample_index": sample_index,
                    "source_record_id": source_rows[src_idx][record_idx],
                    "source_row_id": src_idx + 1,
                    "output_row_id": position + 1,
                    "output_position": position,
                    "column": None,
                    "before": None,
                    "after": None,
                    "copied_from_output_row_id": src_idx + 1,
                    "copied_row": dict(zip(header, copied)),
                    "reason": _DUPLICATE_REASON.format(
                        record_id=source_rows[src_idx][record_idx]
                    ),
                }
            )
    elif not skipped:
        after = _after_value(contamination)
        action = _action_for(contamination)
        reason = _reason_for(contamination, config)
        # Operations are listed by final output position (ascending row_id);
        # sample_index keeps the rng.sample return order available.
        for sample_index, src_idx in sorted(enumerate(sampled_indices), key=lambda pair: pair[1]):
            before = source_rows[src_idx][value_idx]
            out_rows[src_idx][value_idx] = after
            operations.append(
                {
                    "operation_index": len(operations),
                    "contamination": contamination,
                    "action": action,
                    "sample_index": sample_index,
                    "source_record_id": source_rows[src_idx][record_idx],
                    "source_row_id": src_idx + 1,
                    "output_row_id": src_idx + 1,
                    "output_position": src_idx,
                    "column": value_col,
                    "before": before,
                    "after": after,
                    "reason": reason,
                }
            )

    _validate_operations(source, config, contamination, operations, out_rows, k)

    baseline = evaluate_rule_row_ids(header, source_rows, config)
    expected_eval = evaluate_rule_row_ids(header, out_rows, config)
    derived = _expected_from_operations(source, config, contamination, operations, baseline)
    for key, derived_values in derived.items():
        if expected_eval.get(key) != derived_values:
            raise AssertionError(
                "operation-derived expected rule set disagrees with rule evaluation "
                f"for {key}: derived={derived_values}, evaluated={expected_eval.get(key)}"
            )

    expected = {key: list(expected_eval[key]) for key in tracked_keys}
    injected = {
        key: sorted(set(expected[key]) - set(baseline[key])) for key in tracked_keys
    }
    removed = {
        key: sorted(set(baseline[key]) - set(expected[key])) for key in tracked_keys
    }

    total_rows_after = len(out_rows)
    affected_output_rows = len({int(op["output_row_id"]) for op in operations})
    actual_proportion = (
        affected_output_rows / total_rows_after if total_rows_after else 0.0
    )
    sampling_fraction = (k / eligible_count) if eligible_count else None

    csv_bytes = _csv_bytes(header, out_rows, has_bom=source.has_bom)
    experiment_id = experiment_id_for(contamination, proportion, seed)

    sampling: dict[str, Any] = {
        "rng": "random.Random(seed).sample",
        "without_replacement": True,
        "seed": seed,
        "k_formula": "max(1, floor(nominal_proportion * eligible_count))",
        "eligible_definition": eligible_definition,
        "eligible_source_row_ids": eligible_source_row_ids,
        "eligible_record_ids": eligible_record_ids,
        "sampled_source_row_ids": sampled_source_row_ids,
        "sampled_source_record_ids": sampled_source_record_ids,
        "sample_order": (
            "sampled_* lists follow the rng.sample return order; cell-edit operations "
            "are sorted by output_row_id and carry sample_index; duplicate copies are "
            "appended in sample order"
        ),
        "gate": gate,
    }
    pre_contamination_statistics = _pre_contamination_statistics(source, config)

    config_source = config.get("source") if isinstance(config.get("source"), dict) else {}
    configured_processed = config_source.get("processed_sha256")
    configured_matches = (
        None if configured_processed is None else configured_processed == source.sha256
    )
    retrieved_info: dict[str, Any] = {
        "retrieved_at": None,
        "retrieved_date": (
            config_source.get("retrieved_date") or config_source.get("download_date")
        ),
        "retrieval_method": config_source.get("retrieval_method"),
        "note": (
            "No network access: the local reference CSV is read from disk; provenance "
            "metadata is copied from source_config.source."
        ),
        "source_dataset": config_source.get("dataset"),
        "source_url": config_source.get("url"),
        "license": config_source.get("license"),
        "download_date": config_source.get("download_date"),
        "version": config_source.get("version"),
        "raw_path": config_source.get("raw_path"),
        "raw_sha256": config_source.get("raw_sha256"),
        "raw_archive_sha256": config_source.get("raw_archive_sha256"),
        "citation": config_source.get("citation"),
        "configured_processed_sha256": configured_processed,
        "actual_source_sha256": source.sha256,
        "configured_processed_sha256_matches": configured_matches,
    }

    notes: list[str] = [
        (
            "Synthetic contamination copy of the unmodified Student Performance math "
            "reference; it is not a natural quality finding about the source data and "
            "uses no network access."
        ),
        (
            "row_id in every rule set is the 1-based data record position in the "
            "generated output CSV (header excluded; output_position = row_id - 1). "
            "It is not record_id and, for appended copies, not the source position."
        ),
        (
            "duplicate_row lists only later duplicate rows (the appended full-row "
            "copies); duplicate_key:record_id lists every participant, including an "
            "original source row that newly shares its record_id with an appended copy."
        ),
        (
            "IQR candidates are statistical candidates, NOT injected truth: they are "
            "excluded from baseline/injected/expected rule row_id maps and from "
            "detection TP/FP/FN. category_distribution is likewise not truth."
        ),
        (
            "baseline_rule_row_ids is evaluated on the unmodified reference. "
            "injected_rule_row_ids = expected - baseline (per-key set difference), so "
            "baseline findings are never counted as new injection. expected_rule_row_ids "
            "is the final rule state of the generated output, derived from the applied "
            "operations and cross-checked by a full rule evaluation. "
            "removed_baseline_rule_row_ids lists baseline findings that no longer hold "
            "after an operation (empty for Student, whose tracked baseline sets are all empty)."
        ),
        (
            "pre_contamination_statistics is the S0 descriptive summary of the "
            "unmodified reference before any contamination (A/B valid n, means, A-B "
            "difference, direction with zero_tolerance, total rows, min_group_n). It is "
            "a reference description only, not a causal claim, significance test or "
            "proof of bias; contaminated results are compared with this baseline separately."
        ),
        (
            "CSV output preserves the reference column order and raw string values; only "
            "sampled target cells or appended full-row copies differ. LF line endings; "
            "record_id remains the first column and is copied with appended duplicates."
        ),
        (
            "No wall-clock timestamp, machine path or random state is stored "
            "(generated_info.generated_at is null); identical reference bytes, config, "
            "seed and generator version produce byte-identical CSV and truth JSON."
        ),
    ]
    if contamination == "selective_missing":
        if gate is not None and gate.get("original_group_median") is not None:
            notes.append(
                "selective_missing gate: original "
                f"{gate['group_a']} {value_col} median = {gate['original_group_median']!r} "
                f"(linear interpolation, n={gate['original_group_valid_count']}); eligible "
                f"records must be strictly less than this median: eligible_count="
                f"{eligible_count}, k={k}, sampled={sampled_source_row_ids}."
            )
        else:
            notes.append(
                "selective_missing gate has an undefined median (no valid original "
                f"values in group {analysis['group_a']!r}); the eligible set is empty."
            )
    if skipped:
        notes.append(f"SKIPPED: {skip_reason}. The CSV is an unmodified copy of the reference.")
    if configured_matches is False:
        notes.append(
            "WARNING: source_config.source.processed_sha256 differs from the actual "
            f"reference SHA-256 ({source.sha256}); source_sha256 in this truth is the "
            "actual hash of the bytes this experiment was generated from."
        )
    if removed and any(removed.values()):
        notes.append(
            "Some baseline rule findings no longer hold after the operations: "
            + "; ".join(f"{key}={values}" for key, values in removed.items() if values)
            + ". expected == (baseline - removed) union injected for those keys."
        )

    truth: dict[str, Any] = {
        "truth_version": TRUTH_VERSION,
        "generator": GENERATOR,
        "generator_name": GENERATOR_NAME,
        "generator_version": GENERATOR_VERSION,
        "experiment_id": experiment_id,
        "dataset": config.get("dataset_id", EXPERIMENT_PREFIX),
        "dataset_display_name": config.get("display_name"),
        "source_label": config.get("source_label"),
        "source_file": source.display_path,
        "source_sha256": source.sha256,
        "source_rows": n_before,
        "source_columns": len(header),
        "source_config": config,
        "contamination": contamination,
        "nominal_proportion": proportion,
        "seed": seed,
        "status": "skipped" if skipped else "ok",
        "skipped": skipped,
        "skip_reason": skip_reason,
        "eligible_definition": eligible_definition,
        "eligible_count": eligible_count,
        "sampled_count": k,
        "affected_output_rows": affected_output_rows,
        "sampling_fraction": sampling_fraction,
        "actual_proportion": actual_proportion,
        "total_rows_before": n_before,
        "total_rows_after": total_rows_after,
        "actual_proportion_formula": "affected_output_rows / total_rows_after",
        "sampling_fraction_formula": (
            "sampled_count / eligible_count (null when eligible_count == 0)"
        ),
        "gate": gate,
        "sampling": sampling,
        "pre_contamination_statistics": pre_contamination_statistics,
        "operations": operations,
        "baseline_rule_row_ids": {key: list(baseline[key]) for key in tracked_keys},
        "injected_rule_row_ids": injected,
        "expected_rule_row_ids": expected,
        "removed_baseline_rule_row_ids": removed,
        "rule_key_convention": (
            "column-scoped rules are keyed '<rule_id>:<column>' (e.g. missing:G3, "
            "conversion_failure:G3, range_violation:G3, duplicate_key:record_id); the "
            "row-level duplicate_row rule has no column suffix. Lists contain sorted "
            "ascending 1-based row_ids of the final output CSV. IQR candidates are not truth."
        ),
        "row_id_convention": (
            "row_id = 1-based data record position in the generated output CSV "
            "(header excluded); output_position = row_id - 1. For duplicate_rows the "
            "appended copies get new row_ids after all original rows; record_id is "
            "copied unchanged and is not row_id."
        ),
        "excluded_from_truth": ["iqr_candidate", "category_distribution"],
        "notes": notes,
        "generated_info": {
            "generated_at": None,
            "deterministic": True,
            "note": (
                "No timestamp is recorded; bytes depend only on reference bytes, "
                "config, seed, contamination, proportion and generator version."
            ),
        },
        "retrieved_info": retrieved_info,
    }

    truth_bytes = _json_bytes(truth)
    return Experiment(
        experiment_id=experiment_id,
        csv_filename=f"{experiment_id}.csv",
        truth_filename=f"{experiment_id}.truth.json",
        csv_bytes=csv_bytes,
        truth=truth,
        truth_bytes=truth_bytes,
    )


def generate_grid(
    reference_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> list[Experiment]:
    """Generate all 75 experiments in the fixed design order."""
    reference = DEFAULT_REFERENCE if reference_path is None else Path(reference_path)
    config_file = DEFAULT_CONFIG if config_path is None else Path(config_path)
    source = load_source(reference)
    config = load_config(config_file)
    _validate_inputs(source, config)
    experiments: list[Experiment] = []
    for contamination in CONTAMINATION_TYPES:
        for proportion in NOMINAL_PROPORTIONS:
            for seed in SEEDS:
                experiments.append(
                    generate_experiment(source, config, contamination, proportion, seed)
                )
    return experiments


def write_grid(experiments: Sequence[Experiment], output_dir: str | Path) -> None:
    """Write every CSV and truth JSON to ``output_dir`` (no reference writes)."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for experiment in experiments:
        (directory / experiment.csv_filename).write_bytes(experiment.csv_bytes)
        (directory / experiment.truth_filename).write_bytes(experiment.truth_bytes)


def check_grid(experiments: Sequence[Experiment], output_dir: str | Path) -> list[str]:
    """Return human-readable problems if outputs on disk differ from regeneration."""
    directory = Path(output_dir)
    problems: list[str] = []
    for experiment in experiments:
        for filename, expected in (
            (experiment.csv_filename, experiment.csv_bytes),
            (experiment.truth_filename, experiment.truth_bytes),
        ):
            path = directory / filename
            if not path.is_file():
                problems.append(f"{filename}: missing (expected at {path})")
                continue
            actual = path.read_bytes()
            if actual != expected:
                problems.append(
                    f"{filename}: differs from deterministic regeneration "
                    f"(disk {len(actual)} bytes, expected {len(expected)} bytes)"
                )
    return problems


# --------------------------------------------------------------------------
# Optional verification against the real dataprism.quality module
# --------------------------------------------------------------------------
def _quality_rule_row_ids(
    csv_bytes: bytes, filename: str, config: dict[str, Any]
) -> dict[str, list[int]]:
    """Run the real dataprism loader/schema/quality pipeline and map issue row ids."""
    try:
        from dataprism.io import load_csv
        from dataprism.models import ColumnSpec, CsvOptions
        from dataprism.quality import inspect_dataset
        from dataprism.schema import apply_schema
    except Exception as exc:  # noqa: BLE001 - report a clear environment limitation
        raise RuntimeError(
            "cannot import dataprism.io/schema/quality; run inside the project venv"
        ) from exc

    csv_raw = config.get("csv_options") or {}
    options = CsvOptions(
        encoding=csv_raw.get("encoding"),
        missing_tokens=tuple(csv_raw.get("missing_tokens") or []),
    )
    schema = [
        ColumnSpec(
            name=item["name"],
            kind=item["kind"],
            minimum=item.get("minimum"),
            maximum=item.get("maximum"),
        )
        for item in config["schema"]
    ]
    loaded = load_csv(csv_bytes, filename, options)
    typed_df, conversion_issues = apply_schema(loaded.raw_df, schema)
    inspected = inspect_dataset(loaded.raw_df, typed_df, schema)

    tracked = tracked_rule_keys(config)
    found: dict[str, set[int]] = {key: set() for key in tracked}
    for issue in list(conversion_issues) + list(inspected):
        rule_id = str(getattr(issue, "rule_id", ""))
        column = getattr(issue, "column", None)
        key = f"{rule_id}:{column}" if column not in (None, "") else rule_id
        if key in found:
            found[key].update(int(row_id) for row_id in (getattr(issue, "row_ids", None) or []))
    return {key: sorted(values) for key, values in found.items()}


def verify_with_quality(
    reference_path: str | Path | None,
    config_path: str | Path | None,
    experiments: Sequence[Experiment],
) -> tuple[list[str], dict[str, list[int]]]:
    """Compare every truth rule set against the real dataprism quality module."""
    reference = DEFAULT_REFERENCE if reference_path is None else Path(reference_path)
    config_file = DEFAULT_CONFIG if config_path is None else Path(config_path)
    source = load_source(reference)
    config = load_config(config_file)
    baseline_from_quality = _quality_rule_row_ids(
        source.raw_bytes, Path(source.display_path).name or "reference.csv", config
    )
    problems: list[str] = []
    for experiment in experiments:
        expected_truth = experiment.truth["expected_rule_row_ids"]
        baseline_truth = experiment.truth["baseline_rule_row_ids"]
        bad_baseline = {
            key: {"quality": baseline_from_quality.get(key), "truth": baseline_truth.get(key)}
            for key in baseline_truth
            if baseline_from_quality.get(key) != baseline_truth.get(key)
        }
        if bad_baseline:
            problems.append(f"{experiment.experiment_id}: baseline mismatch {bad_baseline}")
            continue
        quality_expected = _quality_rule_row_ids(
            experiment.csv_bytes, experiment.csv_filename, config
        )
        bad_expected = {
            key: {"quality": quality_expected.get(key), "truth": expected_truth.get(key)}
            for key in expected_truth
            if quality_expected.get(key) != expected_truth.get(key)
        }
        if bad_expected:
            problems.append(f"{experiment.experiment_id}: expected mismatch {bad_expected}")
    return problems, baseline_from_quality


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _resolve_cli_path(value: str | None, default: Path) -> Path:
    if value is None:
        return default
    path = Path(value)
    return path if path.is_absolute() else (Path.cwd() / path)


def _format_grid_summary(experiments: Sequence[Experiment]) -> str:
    """Human-readable summary built from the actual generated truth objects."""
    lines: list[str] = []
    for contamination in CONTAMINATION_TYPES:
        subset = [exp for exp in experiments if exp.truth["contamination"] == contamination]
        if not subset:
            continue
        by_p: dict[float, list[Experiment]] = {}
        for exp in subset:
            by_p.setdefault(float(exp.truth["nominal_proportion"]), []).append(exp)
        parts = []
        for proportion in NOMINAL_PROPORTIONS:
            items = by_p.get(proportion, [])
            if not items:
                continue
            first = items[0].truth
            parts.append(
                f"p={proportion:g}: eligible={first['eligible_count']}, "
                f"k={first['sampled_count']}, total_after={first['total_rows_after']}, "
                f"actual={first['actual_proportion']:.6f}, "
                f"sampling_fraction={first['sampling_fraction']}"
            )
        lines.append(f"  {contamination}: " + " | ".join(parts))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate Student Performance single-type contamination copies + exact "
            "truth JSON (5 types x 3 proportions x 5 seeds = 75 pairs; no mixed "
            "contamination; deterministic; no network)."
        )
    )
    parser.add_argument(
        "--reference",
        default=None,
        help=(
            "reference CSV (default: data/processed/student_mat.csv in the repo); "
            "use '-' to read CSV bytes from stdin"
        ),
    )
    parser.add_argument(
        "--config",
        default=None,
        help="analysis config JSON (default: configs/datasets/student_mat.json in the repo)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="directory for generated CSV/truth pairs (default: data/injected in the repo)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="do not write; verify existing outputs are byte-identical to regeneration",
    )
    parser.add_argument(
        "--verify-quality",
        action="store_true",
        help=(
            "additionally compare baseline/expected rule row ids against the real "
            "dataprism.quality module (requires installed project dependencies)"
        ),
    )
    args = parser.parse_args(argv)

    reference_path = _resolve_cli_path(args.reference, DEFAULT_REFERENCE) if args.reference != "-" else None
    config_path = _resolve_cli_path(args.config, DEFAULT_CONFIG)
    output_dir = _resolve_cli_path(args.output_dir, DEFAULT_OUTPUT_DIR)
    read_stdin = args.reference == "-"
    if read_stdin and args.verify_quality:
        print(
            "ERROR: --verify-quality cannot compare a stdin reference against the "
            "default baseline; pass --reference PATH instead.",
            file=sys.stderr,
        )
        return 2

    try:
        config = load_config(config_path)
        if read_stdin:
            raw_bytes = sys.stdin.buffer.read()
            source = _parse_source_bytes(raw_bytes, "<stdin>")
        else:
            assert reference_path is not None
            source = load_source(reference_path)
        _validate_inputs(source, config)
        experiments: list[Experiment] = []
        for contamination in CONTAMINATION_TYPES:
            for proportion in NOMINAL_PROPORTIONS:
                for seed in SEEDS:
                    experiments.append(
                        generate_experiment(source, config, contamination, proportion, seed)
                    )
    except (ValueError, AssertionError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.verify_quality:
        try:
            problems, baseline_q = verify_with_quality(
                None if read_stdin else reference_path, config_path, experiments
            )
        except Exception as exc:  # noqa: BLE001 - environment/quality limitations reported plainly
            print(f"ERROR: quality verification could not run: {exc}", file=sys.stderr)
            return 2
        if problems:
            print("FAIL: truth rule sets disagree with dataprism.quality:", file=sys.stderr)
            for problem in problems[:20]:
                print(f"  - {problem}", file=sys.stderr)
            return 1
        print(
            f"Quality verification OK: baseline and expected rule row ids match "
            f"dataprism.quality for {len(experiments)} generated files."
        )
        print("  baseline from dataprism.quality: " + json.dumps(baseline_q, ensure_ascii=False))

    if args.check:
        problems = check_grid(experiments, output_dir)
        if problems:
            print("FAIL: injected outputs are missing or out of date:", file=sys.stderr)
            for problem in problems[:30]:
                print(f"  - {problem}", file=sys.stderr)
            return 1
        print(
            f"OK: {len(experiments)} CSV + {len(experiments)} truth files match "
            f"deterministic regeneration in {output_dir}."
        )
    else:
        try:
            write_grid(experiments, output_dir)
        except OSError as exc:
            print(f"ERROR: cannot write outputs to {output_dir}: {exc}", file=sys.stderr)
            return 1
        print(
            f"Wrote {len(experiments)} CSV + {len(experiments)} truth files to {output_dir}."
        )

    print(
        f"reference: {source.display_path} | {len(source.rows)} rows x "
        f"{len(source.header)} cols | sha256={source.sha256}"
    )
    print(_format_grid_summary(experiments))
    print("IQR candidates are not injection truth and are excluded from every rule row_id map.")

    if not read_stdin:
        assert reference_path is not None
        current_sha = _sha256(reference_path.read_bytes())
        if current_sha != source.sha256:
            print(
                "ERROR: reference CSV changed while generating; truth source_sha256 no "
                f"longer matches ({source.sha256} != {current_sha})",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
