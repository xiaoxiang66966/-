"""Offline acceptance tests for DataPrism's real-data preparation scripts.

The suite has two independent layers:

* tiny CSV fixtures sliced from the checked-in raw files and written under
  ``tmp_path`` -- they exercise record ids, verbatim value/``NA`` preservation,
  semicolon-to-comma conversion, G3 zero grades, both zip layouts,
  deterministic regeneration, input immutability and ``--download`` safety;
* read-only verification of the generated repository artefacts -- SHA-256,
  byte sizes, row/column counts, pandas readability, configs, ``sources.json``
  and README consistency.

No test touches the network: every ``--download`` test injects a fake opener.
Generated files under the repository are only read, never rewritten.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _data_common as common  # noqa: E402
import prepare_penguins  # noqa: E402
import prepare_students  # noqa: E402


# --------------------------------------------------------------------------- #
# Expected paths, hashes, sizes and schemas of the real repository artefacts
# --------------------------------------------------------------------------- #

PENGUINS_RAW = "data/raw/penguins.csv"
PENGUINS_PROCESSED = "data/processed/penguins.csv"
PENGUINS_CONFIG = "configs/datasets/penguins.json"
STUDENT_ARCHIVE = "data/raw/student+performance.zip"
STUDENT_INNER_ARCHIVE = "data/raw/student.zip"
STUDENT_RAW = "data/raw/student-mat.csv"
STUDENT_PROCESSED = "data/processed/student_mat.csv"
STUDENT_CONFIG = "configs/datasets/student_mat.json"
SOURCES = "data/sources.json"
README = "data/README.md"

PENGUINS_RAW_SHA = "f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93"
PENGUINS_PROCESSED_SHA = "2ab43189e0ea7dde681b2050881fa09c4963d4ac79f9d3d6fafb8a032d61d8e7"
PENGUINS_RAW_SIZE = 15241
PENGUINS_PROCESSED_SIZE = 16519

STUDENT_ARCHIVE_SHA = "82ae9d66437b9808df42e8c89d2bb179c46e9cfbcf06f38abc1d20b3b747e177"
STUDENT_NESTED_ZIP_SHA = "4f671ae4598c20bb4e64de0f65931c98a609a52e383604e2601bd8f7e3822427"
STUDENT_RAW_SHA = "e47f9ee225e1ee6e69b7564e6dac7123e80b8486677fe111f351964cef5dec80"
STUDENT_PROCESSED_SHA = "7863291d9db2166684630c5a0efefa2e6aa7c2f85e4bdfe40db207ff519db390"
STUDENT_ARCHIVE_SIZE = 40735
STUDENT_NESTED_ZIP_SIZE = 20478
STUDENT_RAW_SIZE = 56993
STUDENT_PROCESSED_SIZE = 43465

PENGUINS_SOURCE_COLUMNS = (
    "species",
    "island",
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
    "sex",
    "year",
)
PENGUINS_COLUMNS = ("record_id", *PENGUINS_SOURCE_COLUMNS)

STUDENT_SOURCE_COLUMNS = (
    "school",
    "sex",
    "age",
    "address",
    "famsize",
    "Pstatus",
    "Medu",
    "Fedu",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "traveltime",
    "studytime",
    "failures",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
    "G1",
    "G2",
    "G3",
)
STUDENT_COLUMNS = ("record_id", *STUDENT_SOURCE_COLUMNS)

STUDENT_CATEGORICAL_COLUMNS = (
    "school",
    "sex",
    "address",
    "famsize",
    "Pstatus",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
)
STUDENT_NUMERIC_COLUMNS = (
    "age",
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
    "G1",
    "G2",
    "G3",
)

PENGUINS_KINDS = {
    "record_id": "id",
    "species": "categorical",
    "island": "categorical",
    "bill_length_mm": "numeric",
    "bill_depth_mm": "numeric",
    "flipper_length_mm": "numeric",
    "body_mass_g": "numeric",
    "sex": "categorical",
    "year": "ignore",
}
PENGUINS_ANALYSIS = {
    "group_col": "sex",
    "group_a": "male",
    "group_b": "female",
    "value_col": "body_mass_g",
    "stratum_col": "species",
    "iqr_multiplier": 1.5,
    "min_group_n": 5,
    "zero_tolerance": 1e-9,
}
STUDENT_ANALYSIS = {
    "group_col": "school",
    "group_a": "GP",
    "group_b": "MS",
    "value_col": "G3",
    "stratum_col": "address",
    "iqr_multiplier": 1.5,
    "min_group_n": 5,
    "zero_tolerance": 1e-9,
}

#: Actual local receipt date of the user-provided originals.  It is a receipt
#: date, not an online download date, and is preserved across re-runs.
DELIVERY_DATE = "2026-12-26"
#: Arbitrary explicit date used by the temporary fixture runs.
FIXTURE_DATE = "2026-01-02"

REQUIRED_SOURCE_KEYS = frozenset(
    {
        "dataset_id",
        "title",
        "source_url",
        "license",
        "version",
        "retrieved_date",
        "retrieval_method",
        "retrieval_note",
        "download_url",
        "download_expected_sha256",
        "download_verified",
        "raw_file",
        "raw_sha256",
        "raw_size_bytes",
        "raw_archive_file",
        "raw_archive_sha256",
        "raw_archive_size_bytes",
        "archive_chain",
        "processed_file",
        "processed_sha256",
        "processed_size_bytes",
        "records",
        "columns",
        "config",
        "citation",
        "preparation",
    }
)


# --------------------------------------------------------------------------- #
# Fixture data structures, helpers and fake network opener
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CsvSlice:
    """A small CSV written to disk plus the parsed fields it contains."""

    path: Path
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    raw: bytes


@dataclass(frozen=True)
class StudentArchives:
    """Both zip layouts built around one small semicolon CSV fixture."""

    outer: Path
    inner: Path
    inner_bytes: bytes
    outer_bytes: bytes
    csv: CsvSlice


class FakeOpener:
    """Offline ``urllib``-style opener that records every call."""

    def __init__(
        self, payload: bytes | None = None, error: BaseException | None = None
    ) -> None:
        self.payload = payload
        self.error = error
        self.calls: list[tuple[Any, Any]] = []

    def __call__(self, request: Any, timeout: float | None = None) -> io.BytesIO:
        self.calls.append((request, timeout))
        if self.error is not None:
            raise self.error
        assert self.payload is not None, "FakeOpener needs a payload or an error"
        return io.BytesIO(self.payload)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes())


def parse_csv(data: bytes, *, delimiter: str = ",") -> list[list[str]]:
    text = data.decode("utf-8")
    return list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter))


def tree_bytes(root: Path) -> dict[str, bytes]:
    """Every file under *root* as relative-posix-path -> bytes (empty if absent)."""

    if not root.exists():
        return {}
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def assert_utf8_lf(data: bytes, label: str = "file") -> None:
    assert b"\r" not in data, f"{label}: CR byte found"
    assert data.endswith(b"\n"), f"{label}: missing trailing LF"
    assert not data.startswith(b"\xef\xbb\xbf"), f"{label}: UTF-8 BOM found"


def run_script(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / script), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )


def request_url(request: Any) -> str:
    return str(getattr(request, "full_url", request))


def write_csv(
    path: Path,
    columns: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    delimiter: str = ",",
    quote_all: bool = False,
) -> bytes:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(
            handle,
            delimiter=delimiter,
            lineterminator="\n",
            quoting=csv.QUOTE_ALL if quote_all else csv.QUOTE_MINIMAL,
        )
        writer.writerow(columns)
        writer.writerows(rows)
    return path.read_bytes()


def expected_student_table(fixture: CsvSlice) -> list[list[str]]:
    return [
        list(STUDENT_COLUMNS),
        *[
            [str(index), *row]
            for index, row in enumerate(fixture.rows, start=1)
        ],
    ]


@pytest.fixture()
def penguins_slice(tmp_path: Path) -> CsvSlice:
    """Header-preserving slice of the real raw CSV: 3 plain rows + one NA row."""

    text = (REPO_ROOT / PENGUINS_RAW).read_text(encoding="utf-8")
    parsed = list(csv.reader(io.StringIO(text, newline="")))
    columns = tuple(parsed[0])
    rows = parsed[1:]
    na_row = next(row for row in rows if "NA" in row)
    selected = [row for row in rows[:3] if "NA" not in row]
    selected.append(na_row)
    assert len(selected) == 4
    assert "NA" in selected[-1]
    path = tmp_path / "penguins_small.csv"
    raw = write_csv(path, columns, selected)
    return CsvSlice(
        path=path,
        columns=columns,
        rows=tuple(tuple(row) for row in selected),
        raw=raw,
    )


@pytest.fixture()
def student_slice(tmp_path: Path) -> CsvSlice:
    """Semicolon, fully-quoted slice of the real CSV including a G3 zero."""

    source = (REPO_ROOT / STUDENT_RAW).read_bytes()
    parsed = parse_csv(source, delimiter=";")
    columns = tuple(parsed[0])
    rows = parsed[1:]
    g3_index = columns.index("G3")
    zero_row = next(row for row in rows if row[g3_index] == "0")
    selected = [zero_row, *(row for row in rows[:3] if row is not zero_row)]
    assert len(selected) == 4
    assert selected[0][g3_index] == "0"
    path = tmp_path / "student_small.csv"
    raw = write_csv(path, columns, selected, delimiter=";", quote_all=True)
    return CsvSlice(
        path=path,
        columns=columns,
        rows=tuple(tuple(row) for row in selected),
        raw=raw,
    )


@pytest.fixture()
def student_archives(tmp_path: Path, student_slice: CsvSlice) -> StudentArchives:
    """Outer ``student+performance.zip`` -> ``student.zip`` -> CSV, plus inner zip."""

    inner_buffer = io.BytesIO()
    with zipfile.ZipFile(inner_buffer, "w", zipfile.ZIP_DEFLATED) as inner:
        inner.writestr("student-mat.csv", student_slice.raw)
    inner_bytes = inner_buffer.getvalue()

    outer_buffer = io.BytesIO()
    with zipfile.ZipFile(outer_buffer, "w", zipfile.ZIP_DEFLATED) as outer:
        outer.writestr("student.zip", inner_bytes)
    outer_bytes = outer_buffer.getvalue()

    outer_path = tmp_path / "student+performance.zip"
    outer_path.write_bytes(outer_bytes)
    inner_path = tmp_path / "student.zip"
    inner_path.write_bytes(inner_bytes)
    return StudentArchives(
        outer=outer_path,
        inner=inner_path,
        inner_bytes=inner_bytes,
        outer_bytes=outer_bytes,
        csv=student_slice,
    )


# --------------------------------------------------------------------------- #
# Small fixtures: Penguins
# --------------------------------------------------------------------------- #


def test_penguins_small_fixture_preserves_input_and_na(
    penguins_slice: CsvSlice, tmp_path: Path
) -> None:
    fixture = penguins_slice
    input_bytes = fixture.path.read_bytes()
    assert input_bytes == fixture.raw
    root = tmp_path / "penguins-root"

    entry = prepare_penguins.prepare(
        root=root, raw=fixture.path, received_date=FIXTURE_DATE
    )

    # The user input and the raw copy are untouched original bytes.
    assert fixture.path.read_bytes() == input_bytes
    assert (root / PENGUINS_RAW).read_bytes() == input_bytes
    assert entry["raw_sha256"] == sha256(input_bytes)

    processed_path = root / PENGUINS_PROCESSED
    processed_bytes = processed_path.read_bytes()
    assert_utf8_lf(processed_bytes, "penguins processed")
    table = parse_csv(processed_bytes)
    assert table[0] == list(PENGUINS_COLUMNS) == ["record_id", *fixture.columns]
    assert len(table) - 1 == len(fixture.rows) == 4
    assert [row[0] for row in table[1:]] == ["1", "2", "3", "4"]
    # Every original field value and its order is preserved verbatim.
    assert [row[1:] for row in table[1:]] == [list(row) for row in fixture.rows]

    # NA is still the literal string "NA": no pre-cleaning, no blanking.
    na_total = sum(cell == "NA" for row in table[1:] for cell in row[1:])
    assert na_total == sum(cell == "NA" for row in fixture.rows for cell in row) > 0
    assert "NA" in table[-1][1:]
    assert not any(cell == "" for row in table[1:] for cell in row[1:])

    # pandas reads the comma CSV; keep_default_na=False shows the literal NA.
    text_df = pd.read_csv(processed_path, dtype=str, keep_default_na=False)
    assert text_df.shape == (4, 9)
    assert list(text_df.columns) == list(PENGUINS_COLUMNS)
    assert text_df["record_id"].tolist() == ["1", "2", "3", "4"]
    assert text_df.iloc[3]["bill_length_mm"] == "NA"
    assert int((text_df == "NA").sum().sum()) == na_total
    default_df = pd.read_csv(processed_path)
    assert default_df.shape == (4, 9)
    assert pd.isna(default_df.iloc[3]["bill_length_mm"])

    config = load_json(root / PENGUINS_CONFIG)
    schema = config["schema"]
    assert [item["name"] for item in schema] == table[0]
    assert config["file"] == PENGUINS_PROCESSED
    assert (config["records"], config["columns"]) == (4, 9)
    assert config["csv_options"] == {"encoding": "utf-8", "missing_tokens": ["NA"]}
    assert {item["name"]: item["kind"] for item in schema} == PENGUINS_KINDS
    assert config["analysis"] == PENGUINS_ANALYSIS
    assert config["source"]["raw_sha256"] == entry["raw_sha256"]
    assert config["source"]["processed_sha256"] == entry["processed_sha256"]

    sources = load_json(root / SOURCES)
    assert sources["schema_version"] == 1
    assert [item["dataset_id"] for item in sources["datasets"]] == [
        "palmer_penguins_simplified"
    ]
    saved = sources["datasets"][0]
    assert saved == entry
    assert saved["raw_sha256"] == sha256(input_bytes)
    assert saved["processed_sha256"] == sha256(processed_bytes)
    assert (saved["records"], saved["columns"]) == (4, 9)
    assert saved["retrieved_date"] == FIXTURE_DATE
    assert saved["retrieval_method"] == "local_user_supplied_file"
    assert saved["download_verified"] is False
    assert saved["raw_archive_file"] is None
    assert saved["raw_archive_sha256"] is None
    assert "download_date" not in saved

    readme = (root / README).read_text(encoding="utf-8")
    for needle in (
        saved["raw_sha256"],
        saved["processed_sha256"],
        FIXTURE_DATE,
        "record_id",
        "未联网验证",
    ):
        assert needle in readme


# --------------------------------------------------------------------------- #
# Small fixtures: Student Performance
# --------------------------------------------------------------------------- #


def test_student_small_fixture_converts_semicolons_and_keeps_zero_grade(
    student_slice: CsvSlice, tmp_path: Path
) -> None:
    fixture = student_slice
    input_bytes = fixture.path.read_bytes()
    assert input_bytes == fixture.raw
    assert b";" in input_bytes  # source really is semicolon-separated
    assert input_bytes.startswith(b'"school";"sex";"age";')  # and quoted
    root = tmp_path / "student-root"

    entry = prepare_students.prepare(
        root=root, raw=fixture.path, received_date=FIXTURE_DATE
    )

    assert fixture.path.read_bytes() == input_bytes
    assert (root / STUDENT_RAW).read_bytes() == input_bytes
    assert not (root / STUDENT_ARCHIVE).exists()
    assert entry["raw_archive_file"] is None
    assert entry["archive_chain"] == []
    assert entry["raw_sha256"] == sha256(input_bytes)

    processed_path = root / STUDENT_PROCESSED
    processed_bytes = processed_path.read_bytes()
    assert_utf8_lf(processed_bytes, "student processed")
    first_line = processed_bytes.split(b"\n", 1)[0].decode("utf-8")
    assert ";" not in first_line
    assert first_line == ",".join(STUDENT_COLUMNS)
    assert b'"' not in processed_bytes  # quoting was parsed away
    table = parse_csv(processed_bytes)
    assert table[0] == list(STUDENT_COLUMNS) == ["record_id", *fixture.columns]
    assert len(table) - 1 == len(fixture.rows) == 4
    assert [row[0] for row in table[1:]] == ["1", "2", "3", "4"]
    # Parsed field values are identical; only delimiter/quoting changed.
    assert [row[1:] for row in table[1:]] == [list(row) for row in fixture.rows]

    g3_index = STUDENT_SOURCE_COLUMNS.index("G3")
    grades = [row[1:][g3_index] for row in table[1:]]
    assert grades[0] == "0"  # first selected row is the G3-zero record
    assert grades.count("0") == sum(
        row[g3_index] == "0" for row in fixture.rows
    ) == 1
    assert all(grade != "" for grade in grades)

    # pandas numeric reading keeps the zero grade as numeric 0.
    df = pd.read_csv(processed_path)
    assert df.shape == (4, 34)
    assert list(df.columns) == list(STUDENT_COLUMNS)
    assert df["record_id"].tolist() == [1, 2, 3, 4]
    assert pd.api.types.is_numeric_dtype(df["G3"])
    assert df["G3"].iloc[0] == 0
    assert int((df["G3"] == 0).sum()) == 1
    assert df["school"].iloc[0] == "GP"
    assert set(df["school"]) <= {"GP", "MS"}
    assert int(df.isna().sum().sum()) == 0

    config = load_json(root / STUDENT_CONFIG)
    schema = config["schema"]
    assert [item["name"] for item in schema] == table[0]
    assert (config["records"], config["columns"]) == (4, 34)
    assert config["csv_options"] == {"encoding": "utf-8", "missing_tokens": []}
    by_name = {item["name"]: item for item in schema}
    assert by_name["record_id"]["kind"] == "id"
    assert by_name["G3"] == {
        "name": "G3",
        "kind": "numeric",
        "minimum": 0,
        "maximum": 20,
    }
    for grade in ("G1", "G2", "G3"):
        assert by_name[grade]["kind"] == "numeric"
        assert by_name[grade]["minimum"] == 0
        assert by_name[grade]["maximum"] == 20
    categorical_kinds = {
        name
        for name in STUDENT_CATEGORICAL_COLUMNS
        if by_name[name]["kind"] == "categorical"
    }
    assert categorical_kinds == set(STUDENT_CATEGORICAL_COLUMNS)
    numeric_kinds = {
        name
        for name in STUDENT_NUMERIC_COLUMNS
        if by_name[name]["kind"] == "numeric"
    }
    assert numeric_kinds == set(STUDENT_NUMERIC_COLUMNS)
    assert config["analysis"] == STUDENT_ANALYSIS
    assert config["source"]["raw_sha256"] == entry["raw_sha256"]
    assert config["source"]["processed_sha256"] == entry["processed_sha256"]

    sources = load_json(root / SOURCES)
    assert [item["dataset_id"] for item in sources["datasets"]] == ["uci_student_mat"]
    saved = sources["datasets"][0]
    assert saved == entry
    assert saved["raw_sha256"] == sha256(input_bytes)
    assert saved["processed_sha256"] == sha256(processed_bytes)
    assert (saved["records"], saved["columns"]) == (4, 34)
    assert saved["retrieved_date"] == FIXTURE_DATE
    assert saved["retrieval_method"] == "local_user_supplied_file"
    assert saved["download_verified"] is False
    assert "download_date" not in saved

    readme = (root / README).read_text(encoding="utf-8")
    assert saved["raw_sha256"] in readme
    assert saved["processed_sha256"] in readme
    assert "分号" in readme and "逗号" in readme
    assert "G3" in readme and "未联网验证" in readme


# --------------------------------------------------------------------------- #
# Zip layouts: outer archive chain and direct inner zip
# --------------------------------------------------------------------------- #


def test_student_outer_zip_extracts_nested_chain(
    student_archives: StudentArchives, tmp_path: Path
) -> None:
    bundle = student_archives
    fixture = bundle.csv
    outer_before = bundle.outer.read_bytes()
    csv_before = fixture.path.read_bytes()
    root = tmp_path / "outer-root"

    entry = prepare_students.prepare(
        root=root, raw=bundle.outer, received_date=FIXTURE_DATE
    )

    # Neither the supplied outer zip nor the CSV fixture is modified.
    assert bundle.outer.read_bytes() == outer_before
    assert fixture.path.read_bytes() == csv_before
    # Original zip bytes and extracted original CSV member bytes are kept raw.
    stored_archive = root / STUDENT_ARCHIVE
    assert stored_archive.read_bytes() == outer_before
    assert (root / STUDENT_RAW).read_bytes() == csv_before

    assert entry["raw_archive_file"] == STUDENT_ARCHIVE
    assert entry["raw_archive_sha256"] == sha256(outer_before)
    assert entry["raw_archive_size_bytes"] == len(outer_before)
    assert entry["raw_sha256"] == sha256(csv_before)
    chain = entry["archive_chain"]
    assert [item["member"] for item in chain] == [
        "student.zip",
        "student.zip!/student-mat.csv",
    ]
    with zipfile.ZipFile(io.BytesIO(outer_before)) as outer:
        nested_bytes = outer.read("student.zip")
    assert chain[0]["sha256"] == sha256(nested_bytes)
    assert chain[0]["size_bytes"] == len(nested_bytes)
    assert chain[1]["sha256"] == sha256(csv_before)
    assert chain[1]["size_bytes"] == len(csv_before)

    # Independently verify the stored archive really contains those members.
    with zipfile.ZipFile(io.BytesIO(stored_archive.read_bytes())) as outer:
        nested = outer.read("student.zip")
        with zipfile.ZipFile(io.BytesIO(nested)) as inner:
            assert inner.read("student-mat.csv") == csv_before

    # Zip input and semicolon CSV input produce identical processed bytes.
    csv_root = tmp_path / "csv-root"
    prepare_students.prepare(
        root=csv_root, raw=fixture.path, received_date=FIXTURE_DATE
    )
    processed = (root / STUDENT_PROCESSED).read_bytes()
    assert processed == (csv_root / STUDENT_PROCESSED).read_bytes()
    assert parse_csv(processed) == expected_student_table(fixture)
    assert entry["processed_sha256"] == sha256(processed)

    readme = (root / README).read_text(encoding="utf-8")
    assert entry["raw_archive_sha256"] in readme
    assert entry["archive_chain"][0]["sha256"] in readme
    assert "student.zip" in readme

    config = load_json(root / STUDENT_CONFIG)
    assert config["source"]["raw_archive_path"] == STUDENT_ARCHIVE
    assert config["source"]["raw_archive_sha256"] == entry["raw_archive_sha256"]
    assert config["source"]["archive_chain"] == entry["archive_chain"]


def test_student_inner_zip_directly_containing_csv(
    student_archives: StudentArchives, tmp_path: Path
) -> None:
    bundle = student_archives
    inner_bytes = bundle.inner.read_bytes()
    csv_bytes = bundle.csv.path.read_bytes()
    root = tmp_path / "inner-root"

    entry = prepare_students.prepare(
        root=root, raw=bundle.inner, received_date=FIXTURE_DATE
    )

    assert bundle.inner.read_bytes() == inner_bytes
    assert entry["raw_archive_file"] == STUDENT_INNER_ARCHIVE
    assert entry["raw_archive_sha256"] == sha256(inner_bytes)
    assert (root / STUDENT_INNER_ARCHIVE).read_bytes() == inner_bytes
    assert entry["raw_sha256"] == sha256(csv_bytes)
    chain = entry["archive_chain"]
    assert [item["member"] for item in chain] == ["student-mat.csv"]
    assert chain[0]["sha256"] == sha256(csv_bytes)
    assert chain[0]["size_bytes"] == len(csv_bytes)

    processed = (root / STUDENT_PROCESSED).read_bytes()
    assert entry["processed_sha256"] == sha256(processed)
    assert parse_csv(processed) == expected_student_table(bundle.csv)


# --------------------------------------------------------------------------- #
# Determinism and run-order independence
# --------------------------------------------------------------------------- #


def test_generation_is_byte_deterministic_and_order_independent(
    penguins_slice: CsvSlice,
    student_archives: StudentArchives,
    tmp_path: Path,
) -> None:
    penguins_fixture = penguins_slice.path
    archive = student_archives.outer
    penguins_before = penguins_fixture.read_bytes()
    archive_before = archive.read_bytes()
    root = tmp_path / "root"

    prepare_penguins.prepare(
        root=root, raw=penguins_fixture, received_date=FIXTURE_DATE
    )
    prepare_students.prepare(
        root=root, raw=archive, received_date=FIXTURE_DATE
    )
    first = tree_bytes(root)
    assert set(first) == {
        PENGUINS_CONFIG,
        STUDENT_CONFIG,
        README,
        PENGUINS_PROCESSED,
        STUDENT_PROCESSED,
        PENGUINS_RAW,
        STUDENT_ARCHIVE,
        STUDENT_RAW,
        SOURCES,
    }

    # Second generation omits received-date: dates are preserved for the
    # same raw bytes and every output byte must still be identical.
    prepare_penguins.prepare(root=root, raw=penguins_fixture)
    prepare_students.prepare(root=root, raw=archive)
    second = tree_bytes(root)
    assert second == first
    document = json.loads(second[SOURCES].decode("utf-8"))
    assert [entry["dataset_id"] for entry in document["datasets"]] == [
        "palmer_penguins_simplified",
        "uci_student_mat",
    ]
    assert [entry["retrieved_date"] for entry in document["datasets"]] == [
        FIXTURE_DATE,
        FIXTURE_DATE,
    ]

    # Running in the opposite order in a fresh root must produce the same
    # final bytes (canonical dataset order, same README and sources).
    reversed_root = tmp_path / "reversed-root"
    prepare_students.prepare(
        root=reversed_root, raw=archive, received_date=FIXTURE_DATE
    )
    prepare_penguins.prepare(
        root=reversed_root, raw=penguins_fixture, received_date=FIXTURE_DATE
    )
    assert tree_bytes(reversed_root) == first
    assert penguins_fixture.read_bytes() == penguins_before
    assert archive.read_bytes() == archive_before


# --------------------------------------------------------------------------- #
# Explicit --download safety (offline fake openers only)
# --------------------------------------------------------------------------- #


def test_penguins_download_refuses_foreign_raw_without_network(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    dest = root / PENGUINS_RAW
    dest.parent.mkdir(parents=True)
    foreign = b"an unknown, different penguins file"
    dest.write_bytes(foreign)
    opener = FakeOpener(
        error=AssertionError("network must not be called when hashes differ")
    )
    before = tree_bytes(root)

    with pytest.raises(common.HashMismatchError):
        prepare_penguins.prepare(root=root, download=True, opener=opener)

    assert opener.calls == []
    assert tree_bytes(root) == before
    assert dest.read_bytes() == foreign
    assert not (root / PENGUINS_PROCESSED).exists()
    assert not (root / SOURCES).exists()
    assert not (root / PENGUINS_CONFIG).exists()


@pytest.mark.parametrize("relative", [STUDENT_ARCHIVE, STUDENT_RAW])
def test_student_download_refuses_foreign_raw_without_network(
    tmp_path: Path, relative: str
) -> None:
    root = tmp_path / "root"
    dest = root / relative
    dest.parent.mkdir(parents=True)
    foreign = b"an unknown, different student raw file"
    dest.write_bytes(foreign)
    opener = FakeOpener(
        error=AssertionError("network must not be called when hashes differ")
    )
    before = tree_bytes(root)

    with pytest.raises(common.HashMismatchError):
        prepare_students.prepare(root=root, download=True, opener=opener)

    assert opener.calls == []
    assert tree_bytes(root) == before
    assert dest.read_bytes() == foreign
    assert not (root / STUDENT_PROCESSED).exists()
    assert not (root / SOURCES).exists()
    assert not (root / STUDENT_CONFIG).exists()


@pytest.mark.parametrize(
    ("module", "root_name", "absent_paths"),
    [
        (
            prepare_penguins,
            "penguins",
            (PENGUINS_RAW, PENGUINS_PROCESSED, SOURCES),
        ),
        (
            prepare_students,
            "students",
            (STUDENT_ARCHIVE, STUDENT_RAW, STUDENT_PROCESSED, SOURCES),
        ),
    ],
)
def test_mismatched_download_payload_is_never_written(
    tmp_path: Path,
    module: Any,
    root_name: str,
    absent_paths: tuple[str, ...],
) -> None:
    root = tmp_path / root_name
    opener = FakeOpener(payload=b"tampered download payload")

    with pytest.raises(common.HashMismatchError):
        module.prepare(
            root=root,
            download=True,
            opener=opener,
            received_date=FIXTURE_DATE,
        )

    assert len(opener.calls) == 1
    assert tree_bytes(root) == {}
    for relative in absent_paths:
        assert not (root / relative).exists()


def test_verified_penguins_download_uses_downloaded_bytes(tmp_path: Path) -> None:
    real_bytes = (REPO_ROOT / PENGUINS_RAW).read_bytes()
    opener = FakeOpener(payload=real_bytes)
    root = tmp_path / "root"

    entry = prepare_penguins.prepare(
        root=root,
        download=True,
        opener=opener,
        received_date=FIXTURE_DATE,
    )

    assert len(opener.calls) == 1
    assert request_url(opener.calls[0][0]) == entry["download_url"]
    assert (root / PENGUINS_RAW).read_bytes() == real_bytes
    assert entry["raw_sha256"] == PENGUINS_RAW_SHA
    assert entry["processed_sha256"] == PENGUINS_PROCESSED_SHA
    assert file_sha256(root / PENGUINS_PROCESSED) == PENGUINS_PROCESSED_SHA
    assert (entry["records"], entry["columns"]) == (344, 9)
    assert entry["download_verified"] is True
    assert entry["retrieval_method"] == "explicit_download_sha256_verified"
    assert entry["retrieved_date"] == FIXTURE_DATE
    assert "--download" in entry["retrieval_note"]

    config = load_json(root / PENGUINS_CONFIG)
    assert config["source"]["download_verified"] is True
    assert config["source"]["retrieved_date"] == FIXTURE_DATE
    assert config["source"]["raw_sha256"] == PENGUINS_RAW_SHA
    readme = (root / README).read_text(encoding="utf-8")
    assert "explicit_download_sha256_verified" in readme


def test_verified_student_download_uses_downloaded_archive(tmp_path: Path) -> None:
    real_archive = (REPO_ROOT / STUDENT_ARCHIVE).read_bytes()
    real_csv = (REPO_ROOT / STUDENT_RAW).read_bytes()
    opener = FakeOpener(payload=real_archive)
    root = tmp_path / "root"

    entry = prepare_students.prepare(
        root=root,
        download=True,
        opener=opener,
        received_date=FIXTURE_DATE,
    )

    assert len(opener.calls) == 1
    assert request_url(opener.calls[0][0]) == entry["download_url"]
    assert (root / STUDENT_ARCHIVE).read_bytes() == real_archive
    assert (root / STUDENT_RAW).read_bytes() == real_csv
    assert entry["raw_sha256"] == STUDENT_RAW_SHA
    assert entry["raw_archive_sha256"] == STUDENT_ARCHIVE_SHA
    assert entry["processed_sha256"] == STUDENT_PROCESSED_SHA
    assert (entry["records"], entry["columns"]) == (395, 34)
    assert entry["download_verified"] is True
    assert entry["retrieval_method"] == "explicit_download_sha256_verified"
    assert entry["retrieved_date"] == FIXTURE_DATE
    assert [item["member"] for item in entry["archive_chain"]] == [
        "student.zip",
        "student.zip!/student-mat.csv",
    ]

    config = load_json(root / STUDENT_CONFIG)
    assert config["source"]["download_verified"] is True
    assert config["source"]["raw_archive_sha256"] == STUDENT_ARCHIVE_SHA
    readme = (root / README).read_text(encoding="utf-8")
    assert "explicit_download_sha256_verified" in readme


def test_download_network_failure_falls_back_to_local_source(
    penguins_slice: CsvSlice,
    student_archives: StudentArchives,
    tmp_path: Path,
) -> None:
    offline = FakeOpener(error=OSError("simulated offline network"))

    penguins_root = tmp_path / "penguins"
    penguins_entry = prepare_penguins.prepare(
        root=penguins_root,
        raw=penguins_slice.path,
        download=True,
        opener=offline,
        received_date=FIXTURE_DATE,
    )
    assert len(offline.calls) == 1  # tried, failed, then fell back to --raw
    assert penguins_entry["download_verified"] is False
    assert penguins_entry["retrieval_method"] == "local_user_supplied_file"
    assert (penguins_root / PENGUINS_RAW).read_bytes() == (
        penguins_slice.path.read_bytes()
    )
    assert (penguins_root / PENGUINS_PROCESSED).is_file()
    assert penguins_entry["records"] == 4

    students_root = tmp_path / "students"
    students_entry = prepare_students.prepare(
        root=students_root,
        raw=student_archives.outer,
        download=True,
        opener=offline,
        received_date=FIXTURE_DATE,
    )
    assert len(offline.calls) == 2
    assert students_entry["download_verified"] is False
    assert students_entry["retrieval_method"] == "local_user_supplied_file"
    assert (students_root / STUDENT_PROCESSED).is_file()
    assert students_entry["raw_sha256"] == sha256(
        student_archives.csv.path.read_bytes()
    )


@pytest.mark.parametrize(
    ("script", "raw_rel", "processed_rel", "config_rel"),
    [
        (
            "prepare_penguins.py",
            PENGUINS_RAW,
            PENGUINS_PROCESSED,
            PENGUINS_CONFIG,
        ),
        (
            "prepare_students.py",
            STUDENT_ARCHIVE,
            STUDENT_PROCESSED,
            STUDENT_CONFIG,
        ),
    ],
)
def test_cli_download_refusal_is_nonzero_and_keeps_foreign_raw(
    tmp_path: Path,
    script: str,
    raw_rel: str,
    processed_rel: str,
    config_rel: str,
) -> None:
    root = tmp_path / "cli-root"
    dest = root / raw_rel
    dest.parent.mkdir(parents=True)
    foreign = b"foreign bytes that must not be overwritten"
    dest.write_bytes(foreign)
    before = tree_bytes(root)

    result = run_script(script, "--root", str(root), "--download")

    assert result.returncode != 0
    assert "SHA-256" in result.stderr
    assert tree_bytes(root) == before
    assert dest.read_bytes() == foreign
    assert not (root / processed_rel).exists()
    assert not (root / SOURCES).exists()
    assert not (root / config_rel).exists()


# --------------------------------------------------------------------------- #
# CLI end-to-end on small fixtures
# --------------------------------------------------------------------------- #


def test_cli_end_to_end_on_small_fixtures(
    penguins_slice: CsvSlice,
    student_archives: StudentArchives,
    tmp_path: Path,
) -> None:
    root = tmp_path / "cli-root"
    penguins_before = penguins_slice.path.read_bytes()
    archive_before = student_archives.outer.read_bytes()

    first = run_script(
        "prepare_penguins.py",
        "--root",
        str(root),
        "--raw",
        str(penguins_slice.path),
        "--received-date",
        FIXTURE_DATE,
    )
    assert first.returncode == 0, first.stderr
    for needle in ("records=4", "columns=9", "sha256="):
        assert needle in first.stdout

    second = run_script(
        "prepare_students.py",
        "--root",
        str(root),
        "--raw",
        str(student_archives.outer),
        "--received-date",
        FIXTURE_DATE,
    )
    assert second.returncode == 0, second.stderr
    for needle in ("records=4", "columns=34", "student.zip", "sha256="):
        assert needle in second.stdout

    document = load_json(root / SOURCES)
    assert [item["dataset_id"] for item in document["datasets"]] == [
        "palmer_penguins_simplified",
        "uci_student_mat",
    ]
    assert [item["retrieved_date"] for item in document["datasets"]] == [
        FIXTURE_DATE,
        FIXTURE_DATE,
    ]
    for relative in (
        PENGUINS_RAW,
        PENGUINS_PROCESSED,
        PENGUINS_CONFIG,
        STUDENT_RAW,
        STUDENT_ARCHIVE,
        STUDENT_PROCESSED,
        STUDENT_CONFIG,
        SOURCES,
        README,
    ):
        assert (root / relative).is_file(), relative
    assert penguins_slice.path.read_bytes() == penguins_before
    assert student_archives.outer.read_bytes() == archive_before


# --------------------------------------------------------------------------- #
# Repository artefacts: raw originals
# --------------------------------------------------------------------------- #


def test_repository_penguins_raw_is_original_bytes() -> None:
    raw = (REPO_ROOT / PENGUINS_RAW).read_bytes()
    assert sha256(raw) == PENGUINS_RAW_SHA
    assert len(raw) == PENGUINS_RAW_SIZE
    assert b"\r" not in raw
    assert raw.count(b"\n") == 345  # header + 344 records
    assert raw.startswith(
        b"species,island,bill_length_mm,bill_depth_mm,flipper_length_mm,"
        b"body_mass_g,sex,year\n"
    )
    assert b"Adelie,Torgersen,NA,NA,NA,NA,NA,2007\n" in raw


def test_repository_student_raw_and_archive_are_original_bytes() -> None:
    raw = (REPO_ROOT / STUDENT_RAW).read_bytes()
    assert sha256(raw) == STUDENT_RAW_SHA
    assert len(raw) == STUDENT_RAW_SIZE
    assert b"\r" not in raw
    assert raw.count(b"\n") == 396  # header + 395 records
    header = raw.split(b"\n", 1)[0]
    assert header.startswith(b"school;sex;age;address;famsize;Pstatus;Medu;")
    assert header.endswith(b";G1;G2;G3")
    assert header.count(b";") == 32
    assert b'"GP";"F";18;"U";' in raw  # original quoting preserved

    archive = (REPO_ROOT / STUDENT_ARCHIVE).read_bytes()
    assert sha256(archive) == STUDENT_ARCHIVE_SHA
    assert len(archive) == STUDENT_ARCHIVE_SIZE
    # Independently walk the original nested archive and compare every hash.
    with zipfile.ZipFile(io.BytesIO(archive)) as outer:
        nested = outer.read("student.zip")
        assert len(nested) == STUDENT_NESTED_ZIP_SIZE
        assert sha256(nested) == STUDENT_NESTED_ZIP_SHA
        with zipfile.ZipFile(io.BytesIO(nested)) as inner:
            member = inner.read("student-mat.csv")
    assert len(member) == STUDENT_RAW_SIZE
    assert sha256(member) == STUDENT_RAW_SHA
    assert member == raw


# --------------------------------------------------------------------------- #
# Repository artefacts: processed CSVs
# --------------------------------------------------------------------------- #


def test_repository_penguins_processed_preserves_values() -> None:
    raw_rows = parse_csv((REPO_ROOT / PENGUINS_RAW).read_bytes())
    data = (REPO_ROOT / PENGUINS_PROCESSED).read_bytes()
    assert sha256(data) == PENGUINS_PROCESSED_SHA
    assert len(data) == PENGUINS_PROCESSED_SIZE
    assert_utf8_lf(data, PENGUINS_PROCESSED)
    rows = parse_csv(data)
    assert rows[0] == list(PENGUINS_COLUMNS)
    assert len(rows) - 1 == 344
    assert [row[0] for row in rows[1:]] == [str(i) for i in range(1, 345)]
    assert [row[1:] for row in rows[1:]] == raw_rows[1:]
    na_total = sum(cell == "NA" for row in rows[1:] for cell in row[1:])
    assert (
        na_total
        == sum(cell == "NA" for row in raw_rows[1:] for cell in row)
        == 19
    )
    assert na_total > 0
    # Empty cells were not introduced anywhere (only the literal NA token).
    assert not any(cell == "" for row in rows[1:] for cell in row)

    df = pd.read_csv(REPO_ROOT / PENGUINS_PROCESSED)
    assert df.shape == (344, 9)
    assert list(df.columns) == list(PENGUINS_COLUMNS)
    assert df["record_id"].tolist() == list(range(1, 345))
    assert int(df["sex"].isna().sum()) == 11
    for column in (
        "bill_length_mm",
        "bill_depth_mm",
        "flipper_length_mm",
        "body_mass_g",
    ):
        assert int(df[column].isna().sum()) == 2
    text_df = pd.read_csv(
        REPO_ROOT / PENGUINS_PROCESSED, dtype=str, keep_default_na=False
    )
    assert text_df.shape == (344, 9)
    assert int((text_df == "NA").sum().sum()) == 19
    assert not (text_df == "").any().any()


def test_repository_student_processed_preserves_values_and_zero_grades() -> None:
    raw_rows = parse_csv((REPO_ROOT / STUDENT_RAW).read_bytes(), delimiter=";")
    data = (REPO_ROOT / STUDENT_PROCESSED).read_bytes()
    assert sha256(data) == STUDENT_PROCESSED_SHA
    assert len(data) == STUDENT_PROCESSED_SIZE
    assert_utf8_lf(data, STUDENT_PROCESSED)
    assert data.split(b"\n", 1)[0] == ",".join(STUDENT_COLUMNS).encode("utf-8")
    rows = parse_csv(data)
    assert rows[0] == list(STUDENT_COLUMNS)
    assert len(rows) - 1 == 395
    assert [row[0] for row in rows[1:]] == [str(i) for i in range(1, 396)]
    assert [row[1:] for row in rows[1:]] == raw_rows[1:]
    g3_index = STUDENT_COLUMNS.index("G3")
    raw_g3 = [row[g3_index - 1] for row in raw_rows[1:]]
    processed_g3 = [row[g3_index] for row in rows[1:]]
    assert processed_g3 == raw_g3
    assert processed_g3.count("0") == 38  # zero grades are valid and preserved
    assert processed_g3[0] != ""
    assert not any(cell == "" for row in rows[1:] for cell in row)

    df = pd.read_csv(REPO_ROOT / STUDENT_PROCESSED)
    assert df.shape == (395, 34)
    assert list(df.columns) == list(STUDENT_COLUMNS)
    assert df["record_id"].tolist() == list(range(1, 396))
    assert pd.api.types.is_numeric_dtype(df["G3"])
    assert int((df["G3"] == 0).sum()) == 38
    assert int(df["G3"].min()) == 0
    assert int(df["G3"].max()) == 20
    assert int(df.isna().sum().sum()) == 0
    for column in ("G1", "G2", "G3"):
        assert pd.api.types.is_numeric_dtype(df[column])
        assert df[column].between(0, 20).all()
    assert df["school"].dtype == object
    assert set(df["school"]) == {"GP", "MS"}
    assert set(df["address"]) == {"R", "U"}


# --------------------------------------------------------------------------- #
# Repository artefacts: sources.json, configs and README
# --------------------------------------------------------------------------- #


def test_repository_sources_json_matches_actual_files() -> None:
    sources = load_json(REPO_ROOT / SOURCES)
    assert sources["schema_version"] == 1
    entries = sources["datasets"]
    assert [entry["dataset_id"] for entry in entries] == [
        "palmer_penguins_simplified",
        "uci_student_mat",
    ]
    by_id = {entry["dataset_id"]: entry for entry in entries}
    penguins = by_id["palmer_penguins_simplified"]
    student = by_id["uci_student_mat"]

    expected_files = {
        "palmer_penguins_simplified": {
            "raw_file": PENGUINS_RAW,
            "raw_sha256": PENGUINS_RAW_SHA,
            "raw_size_bytes": PENGUINS_RAW_SIZE,
            "processed_file": PENGUINS_PROCESSED,
            "processed_sha256": PENGUINS_PROCESSED_SHA,
            "processed_size_bytes": PENGUINS_PROCESSED_SIZE,
        },
        "uci_student_mat": {
            "raw_file": STUDENT_RAW,
            "raw_sha256": STUDENT_RAW_SHA,
            "raw_size_bytes": STUDENT_RAW_SIZE,
            "processed_file": STUDENT_PROCESSED,
            "processed_sha256": STUDENT_PROCESSED_SHA,
            "processed_size_bytes": STUDENT_PROCESSED_SIZE,
        },
    }
    for dataset_id, spec in expected_files.items():
        entry = by_id[dataset_id]
        for kind in ("raw", "processed"):
            relative = spec[f"{kind}_file"]
            path = REPO_ROOT / relative
            assert entry[f"{kind}_file"] == relative
            assert (
                entry[f"{kind}_sha256"]
                == spec[f"{kind}_sha256"]
                == file_sha256(path)
            )
            assert (
                entry[f"{kind}_size_bytes"]
                == spec[f"{kind}_size_bytes"]
                == path.stat().st_size
            )

    assert (penguins["records"], penguins["columns"]) == (344, 9)
    assert (student["records"], student["columns"]) == (395, 34)

    assert student["raw_archive_file"] == STUDENT_ARCHIVE
    assert (
        student["raw_archive_sha256"]
        == STUDENT_ARCHIVE_SHA
        == file_sha256(REPO_ROOT / STUDENT_ARCHIVE)
    )
    assert student["raw_archive_size_bytes"] == STUDENT_ARCHIVE_SIZE
    assert student["archive_chain"] == [
        {
            "member": "student.zip",
            "sha256": STUDENT_NESTED_ZIP_SHA,
            "size_bytes": STUDENT_NESTED_ZIP_SIZE,
        },
        {
            "member": "student.zip!/student-mat.csv",
            "sha256": STUDENT_RAW_SHA,
            "size_bytes": STUDENT_RAW_SIZE,
        },
    ]
    assert penguins["raw_archive_file"] is None
    assert penguins["raw_archive_sha256"] is None
    assert penguins["raw_archive_size_bytes"] is None
    assert penguins["archive_chain"] == []

    for entry in entries:
        assert REQUIRED_SOURCE_KEYS <= set(entry)
        assert entry["retrieved_date"] == DELIVERY_DATE
        assert entry["retrieval_method"] == "local_user_supplied_file"
        assert entry["download_verified"] is False
        assert "download_date" not in entry
        assert "未联网下载" in entry["retrieval_note"]
    dumped = json.dumps(sources, ensure_ascii=False)
    assert "download_date" not in dumped
    assert "2026-12-11" not in dumped

    assert penguins["license"] == "CC0-1.0"
    assert student["license"] == "CC-BY-4.0"
    assert penguins["source_url"] == "https://allisonhorst.github.io/palmerpenguins/"
    assert (
        student["source_url"]
        == "https://archive.ics.uci.edu/dataset/320/student+performance"
    )
    assert "Horst" in penguins["citation"]
    assert "Cortez" in student["citation"]

    optional = sources["optional_not_included"]
    assert [item["dataset_id"] for item in optional] == ["uci_adult"]
    assert optional[0]["status"] == "optional_not_included"
    assert optional[0]["included"] is False
    assert optional[0]["verified"] is False
    assert "未纳入" in optional[0]["note"]
    assert "未验证" in optional[0]["note"]
    assert "uci_adult" not in by_id


def test_repository_configs_match_sources_and_csv() -> None:
    sources = load_json(REPO_ROOT / SOURCES)
    by_id = {entry["dataset_id"]: entry for entry in sources["datasets"]}
    penguins_config = load_json(REPO_ROOT / PENGUINS_CONFIG)
    student_config = load_json(REPO_ROOT / STUDENT_CONFIG)

    pairs = (
        (
            penguins_config,
            by_id["palmer_penguins_simplified"],
            PENGUINS_COLUMNS,
        ),
        (student_config, by_id["uci_student_mat"], STUDENT_COLUMNS),
    )
    for config, entry, columns in pairs:
        assert config["file"] == entry["processed_file"]
        assert (config["records"], config["columns"]) == (
            entry["records"],
            entry["columns"],
        )
        schema_names = [item["name"] for item in config["schema"]]
        assert schema_names == list(columns)
        assert len(schema_names) == len(set(schema_names)) == entry["columns"]
        processed_header = parse_csv(
            (REPO_ROOT / entry["processed_file"]).read_bytes()
        )[0]
        assert schema_names == processed_header
        assert config["source"]["raw_sha256"] == entry["raw_sha256"]
        assert config["source"]["processed_sha256"] == entry["processed_sha256"]
        assert config["source"]["retrieved_date"] == entry["retrieved_date"]
        assert config["source"]["retrieval_method"] == entry["retrieval_method"]
        assert config["source"]["download_verified"] is False
        assert "download_date" not in json.dumps(config, ensure_ascii=False)
        assert config["csv_options"]["encoding"] == "utf-8"
        assert config["source_label"] == "real"
        assert config["dataset_id"] == entry["dataset_id"]

    penguins_schema = {
        item["name"]: item for item in penguins_config["schema"]
    }
    assert penguins_schema["record_id"]["kind"] == "id"
    for name in ("species", "island", "sex"):
        assert penguins_schema[name]["kind"] == "categorical"
    for name in (
        "bill_length_mm",
        "bill_depth_mm",
        "flipper_length_mm",
        "body_mass_g",
    ):
        assert penguins_schema[name]["kind"] == "numeric"
    assert penguins_schema["year"]["kind"] == "ignore"
    assert penguins_config["csv_options"]["missing_tokens"] == ["NA"]
    assert penguins_config["analysis"] == PENGUINS_ANALYSIS

    student_schema = {
        item["name"]: item for item in student_config["schema"]
    }
    assert student_schema["record_id"]["kind"] == "id"
    for name in STUDENT_CATEGORICAL_COLUMNS:
        assert student_schema[name]["kind"] == "categorical"
    for name in STUDENT_NUMERIC_COLUMNS:
        assert student_schema[name]["kind"] == "numeric"
    for name in ("G1", "G2", "G3"):
        assert student_schema[name]["minimum"] == 0
        assert student_schema[name]["maximum"] == 20
    assert student_config["csv_options"]["missing_tokens"] == []
    assert student_config["analysis"] == STUDENT_ANALYSIS

    # Ranges were set from the UCI codebook; the actual file stays in bounds.
    student_df = pd.read_csv(REPO_ROOT / STUDENT_PROCESSED)
    for name, item in student_schema.items():
        if name == "record_id" or "minimum" not in item:
            continue
        values = student_df[name]
        assert values.min() >= item["minimum"], name
        assert values.max() <= item["maximum"], name


def test_repository_readme_documents_actual_files() -> None:
    readme = (REPO_ROOT / README).read_text(encoding="utf-8")
    for value in (
        PENGUINS_RAW_SHA,
        PENGUINS_PROCESSED_SHA,
        STUDENT_ARCHIVE_SHA,
        STUDENT_NESTED_ZIP_SHA,
        STUDENT_RAW_SHA,
        STUDENT_PROCESSED_SHA,
    ):
        assert value in readme
    for text in (
        "344",
        "395",
        "record_id",
        "CC0-1.0",
        "CC-BY-4.0",
        "Horst",
        "Cortez",
        "https://allisonhorst.github.io/palmerpenguins/",
        "https://archive.ics.uci.edu/dataset/320/student+performance",
        "未联网验证",
        "未纳入",
        "未验证",
        "download_verified",
        "--download",
        "NA",
        "G3",
        "student.zip",
        DELIVERY_DATE,
    ):
        assert text in readme, text
    # The old hand-written download_date was fabricated; it must be gone.
    assert "download_date" not in readme
    assert "2026-12-11" not in readme


@pytest.mark.parametrize(
    "relative",
    [SOURCES, README, PENGUINS_CONFIG, STUDENT_CONFIG],
)
def test_repository_generated_text_files_are_utf8_lf(relative: str) -> None:
    content = (REPO_ROOT / relative).read_bytes()
    assert_utf8_lf(content, relative)
    content.decode("utf-8")
