"""Offline tests for the real-data preparation pipeline (task-3).

The suite has two layers:

* small, synthetic-sized fixtures derived from the checked-in raw files and
  written to ``tmp_path`` -- these exercise record ids, value preservation,
  ``NA`` handling, semicolon conversion, G3 zeros, zip extraction,
  deterministic regeneration, raw-input immutability and download safety;
* read-only checks on the actual generated repository artefacts -- actual
  SHA-256 values, record/column counts, pandas readability, config schema
  alignment and the truthfulness of ``sources.json`` / ``README.md``.

No test touches the network: ``--download`` paths always use an injected
opener.  Generated files under the repository are only read, never rewritten.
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
from pathlib import Path
from typing import Any, Iterable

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
# Expected values for the actual user-supplied originals and outputs
# --------------------------------------------------------------------------- #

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

PENGUINS_HEADER = [
    "record_id",
    "species",
    "island",
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
    "sex",
    "year",
]
STUDENT_HEADER = [
    "record_id",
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
]

#: Actual local receipt date of the user-provided originals (Asia/Shanghai
#: session date; local file creation time 2026-12-26 15:04 UTC).  This is a
#: receipt date, not an online download date.  It is preserved on re-runs.
DELIVERY_RECEIVED_DATE = "2026-12-26"


# --------------------------------------------------------------------------- #
# Helpers and small fixtures
# --------------------------------------------------------------------------- #


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path | str) -> str:
    return _sha(Path(path).read_bytes())


def _read_csv_bytes(data: bytes, *, delimiter: str = ",") -> list[list[str]]:
    text = data.decode("utf-8")
    return list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter))


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _run_script(script: str, *args: str) -> subprocess.CompletedProcess[str]:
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


@pytest.fixture()
def penguins_small(tmp_path: Path) -> tuple[Path, list[str], list[list[str]]]:
    """Header-preserving small slice of the real raw file (3 rows + NA row)."""

    with (REPO_ROOT / "data/raw/penguins.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = list(reader)
    na_row = next(row for row in rows if "NA" in row)
    selected = [row for row in rows[:3] if "NA" not in row] + [na_row]
    assert len(selected) == 4
    assert "NA" in selected[-1]
    fixture = tmp_path / "penguins_small.csv"
    with fixture.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(selected)
    return fixture, header, selected


@pytest.fixture()
def student_small(tmp_path: Path) -> tuple[Path, list[str], list[list[str]]]:
    """Header-preserving semicolon slice of the real raw file incl. G3 == 0."""

    with (REPO_ROOT / "data/raw/student-mat.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        reader = csv.reader(handle, delimiter=";")
        header = next(reader)
        rows = list(reader)
    g3_index = header.index("G3")
    zero_row = next(row for row in rows if row[g3_index] == "0")
    selected = [zero_row] + [row for row in rows[:3] if row is not zero_row]
    assert len(selected) == 4
    assert selected[0][g3_index] == "0"
    fixture = tmp_path / "student_small.csv"
    with fixture.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(
            handle, delimiter=";", lineterminator="\n", quoting=csv.QUOTE_ALL
        )
        writer.writerow(header)
        writer.writerows(selected)
    return fixture, header, selected


@pytest.fixture()
def student_small_zip(
    tmp_path: Path, student_small: tuple[Path, list[str], list[list[str]]]
) -> tuple[Path, Path, list[str], list[list[str]]]:
    """Outer zip with the official ``student.zip -> student-mat.csv`` layout."""

    fixture, header, selected = student_small
    inner_buffer = io.BytesIO()
    with zipfile.ZipFile(inner_buffer, "w", zipfile.ZIP_DEFLATED) as inner:
        inner.writestr("student-mat.csv", fixture.read_bytes())
    archive = tmp_path / "student+performance.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as outer:
        outer.writestr("student.zip", inner_buffer.getvalue())
    return archive, fixture, header, selected


# --------------------------------------------------------------------------- #
# Small fixture: Penguins
# --------------------------------------------------------------------------- #


def test_penguins_fixture_adds_record_id_and_preserves_na(
    penguins_small: tuple[Path, list[str], list[list[str]]], tmp_path: Path
) -> None:
    fixture, source_header, selected = penguins_small
    fixture_before = fixture.read_bytes()
    root = tmp_path / "root"

    entry = prepare_penguins.prepare(
        root=root, raw=fixture, received_date="2026-01-02"
    )

    # The user input and the raw copy are untouched original bytes.
    assert fixture.read_bytes() == fixture_before
    assert (root / "data/raw/penguins.csv").read_bytes() == fixture_before
    assert entry["raw_sha256"] == _sha(fixture_before)

    processed_bytes = (root / "data/processed/penguins.csv").read_bytes()
    assert b"\r" not in processed_bytes  # LF only
    assert processed_bytes.endswith(b"\n")
    assert not processed_bytes.startswith(b"\xef\xbb\xbf")  # no BOM
    parsed = _read_csv_bytes(processed_bytes)
    assert parsed[0] == ["record_id", *source_header] == PENGUINS_HEADER
    assert len(parsed) - 1 == len(selected) == 4
    assert [row[0] for row in parsed[1:]] == ["1", "2", "3", "4"]
    # Every original field value and its order is preserved verbatim.
    assert [row[1:] for row in parsed[1:]] == selected

    # NA is still the literal string "NA": no pre-cleaning, no blanking.
    assert "NA" in parsed[-1][1:]
    assert sum(cell == "NA" for row in parsed[1:] for cell in row[1:]) == sum(
        cell == "NA" for row in selected for cell in row
    )
    assert sum(cell == "" for row in parsed[1:] for cell in row[1:]) == 0

    # pandas can read the standard comma file; keep_default_na=False shows NA
    # is still textual data, while the config's missing token handles it later.
    df_text = pd.read_csv(
        root / "data/processed/penguins.csv", dtype=str, keep_default_na=False
    )
    assert df_text.shape == (4, 9)
    assert list(df_text.columns) == PENGUINS_HEADER
    assert df_text["record_id"].tolist() == ["1", "2", "3", "4"]
    assert df_text.iloc[3]["bill_length_mm"] == "NA"
    assert int((df_text == "NA").sum().sum()) == sum(
        cell == "NA" for row in selected for cell in row
    )
    df_default = pd.read_csv(root / "data/processed/penguins.csv")
    assert df_default.shape == (4, 9)
    assert pd.isna(df_default.iloc[3]["bill_length_mm"])

    config = json.loads(
        (root / "configs/datasets/penguins.json").read_text(encoding="utf-8")
    )
    schema_names = [item["name"] for item in config["schema"]]
    assert schema_names == parsed[0]  # config schema matches processed header
    assert config["file"] == "data/processed/penguins.csv"
    assert config["records"] == 4 and config["columns"] == 9
    assert config["csv_options"] == {
        "encoding": "utf-8",
        "missing_tokens": ["NA"],
    }
    kinds = {item["name"]: item["kind"] for item in config["schema"]}
    assert kinds == {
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
    assert config["analysis"] == {
        "group_col": "sex",
        "group_a": "male",
        "group_b": "female",
        "value_col": "body_mass_g",
        "stratum_col": "species",
        "iqr_multiplier": 1.5,
        "min_group_n": 5,
        "zero_tolerance": 1e-9,
    }
    assert config["source"]["raw_sha256"] == entry["raw_sha256"]
    assert config["source"]["processed_sha256"] == entry["processed_sha256"]

    sources = json.loads(
        (root / "data/sources.json").read_text(encoding="utf-8")
    )
    assert [item["dataset_id"] for item in sources["datasets"]] == [
        "palmer_penguins_simplified"
    ]
    saved = sources["datasets"][0]
    assert saved == entry
    assert saved["raw_sha256"] == _sha(fixture_before)
    assert saved["processed_sha256"] == _sha(processed_bytes)
    assert saved["records"] == 4 and saved["columns"] == 9
    assert saved["retrieved_date"] == "2026-01-02"
    assert saved["retrieval_method"] == "local_user_supplied_file"
    assert saved["download_verified"] is False
    assert saved["raw_archive_file"] is None
    assert saved["raw_archive_sha256"] is None
    assert "download_date" not in saved

    readme = (root / "data/README.md").read_text(encoding="utf-8")
    assert saved["raw_sha256"] in readme
    assert saved["processed_sha256"] in readme
    assert "2026-01-02" in readme
    assert "record_id" in readme and "未联网验证" in readme


# --------------------------------------------------------------------------- #
# Small fixture: Student Performance
# --------------------------------------------------------------------------- #


def test_students_fixture_converts_semicolons_and_keeps_g3_zero(
    student_small: tuple[Path, list[str], list[list[str]]], tmp_path: Path
) -> None:
    fixture, source_header, selected = student_small
    fixture_before = fixture.read_bytes()
    assert b";" in fixture_before  # source really is semicolon-separated
    root = tmp_path / "root"

    entry = prepare_students.prepare(
        root=root, raw=fixture, received_date="2026-01-02"
    )

    assert fixture.read_bytes() == fixture_before
    assert (root / "data/raw/student-mat.csv").read_bytes() == fixture_before
    assert not (root / "data/raw/student+performance.zip").exists()
    assert entry["raw_archive_file"] is None
    assert entry["archive_chain"] == []
    assert entry["raw_sha256"] == _sha(fixture_before)

    processed_bytes = (root / "data/processed/student_mat.csv").read_bytes()
    assert b"\r" not in processed_bytes
    assert processed_bytes.endswith(b"\n")
    assert not processed_bytes.startswith(b"\xef\xbb\xbf")
    first_line = processed_bytes.split(b"\n", 1)[0].decode("utf-8")
    assert ";" not in first_line
    assert first_line == ",".join(STUDENT_HEADER)
    parsed = _read_csv_bytes(processed_bytes)
    assert parsed[0] == ["record_id", *source_header] == STUDENT_HEADER
    assert len(parsed) - 1 == len(selected) == 4
    assert [row[0] for row in parsed[1:]] == ["1", "2", "3", "4"]
    # Parsed field values are identical; only the delimiter/quoting changed.
    assert [row[1:] for row in parsed[1:]] == selected

    g3_index = source_header.index("G3")
    g3_output = [row[1:][g3_index] for row in parsed[1:]]
    assert g3_output[0] == "0"  # first selected row is the G3-zero record
    assert g3_output.count("0") == sum(row[g3_index] == "0" for row in selected) == 1
    assert g3_output[0] != ""
    assert all(row[1:][g3_index] != "" for row in parsed[1:])

    # pandas numeric reading keeps the zero grade as numeric 0.
    df = pd.read_csv(root / "data/processed/student_mat.csv")
    assert df.shape == (4, 34)
    assert list(df.columns) == STUDENT_HEADER
    assert df["record_id"].tolist() == [1, 2, 3, 4]
    assert pd.api.types.is_numeric_dtype(df["G3"])
    assert df["G3"].iloc[0] == 0
    assert int((df["G3"] == 0).sum()) == 1
    assert df["school"].iloc[0] == "GP"
    assert set(df["school"]) <= {"GP", "MS"}
    assert int(df.isna().sum().sum()) == 0

    config = json.loads(
        (root / "configs/datasets/student_mat.json").read_text(encoding="utf-8")
    )
    schema_names = [item["name"] for item in config["schema"]]
    assert schema_names == parsed[0] == STUDENT_HEADER
    assert config["records"] == 4 and config["columns"] == 34
    assert config["csv_options"] == {"encoding": "utf-8", "missing_tokens": []}
    by_name = {item["name"]: item for item in config["schema"]}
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
    categoricals = {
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
    }
    assert {name for name in categoricals if by_name[name]["kind"] == "categorical"} == categoricals
    numerics = {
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
    }
    assert {name for name in numerics if by_name[name]["kind"] == "numeric"} == numerics
    assert config["analysis"] == {
        "group_col": "school",
        "group_a": "GP",
        "group_b": "MS",
        "value_col": "G3",
        "stratum_col": "address",
        "iqr_multiplier": 1.5,
        "min_group_n": 5,
        "zero_tolerance": 1e-9,
    }
    assert config["source"]["raw_sha256"] == entry["raw_sha256"]
    assert config["source"]["processed_sha256"] == entry["processed_sha256"]

    sources = json.loads((root / "data/sources.json").read_text(encoding="utf-8"))
    assert [item["dataset_id"] for item in sources["datasets"]] == ["uci_student_mat"]
    saved = sources["datasets"][0]
    assert saved == entry
    assert saved["raw_sha256"] == _sha(fixture_before)
    assert saved["processed_sha256"] == _sha(processed_bytes)
    assert saved["records"] == 4 and saved["columns"] == 34
    assert saved["retrieved_date"] == "2026-01-02"
    assert saved["retrieval_method"] == "local_user_supplied_file"
    assert saved["download_verified"] is False
    assert "download_date" not in saved

    readme = (root / "data/README.md").read_text(encoding="utf-8")
    assert saved["raw_sha256"] in readme
    assert saved["processed_sha256"] in readme
    assert "分号" in readme and "逗号" in readme
    assert "G3" in readme and "未联网验证" in readme


def test_students_zip_fixture_extracts_nested_student_zip(
    student_small_zip: tuple[Path, Path, list[str], list[list[str]]],
    tmp_path: Path,
) -> None:
    archive, csv_fixture, source_header, selected = student_small_zip
    archive_before = archive.read_bytes()
    csv_before = csv_fixture.read_bytes()
    root = tmp_path / "root"

    entry = prepare_students.prepare(
        root=root, raw=archive, received_date="2026-01-02"
    )

    # Neither the supplied outer zip nor the CSV fixture is modified.
    assert archive.read_bytes() == archive_before
    assert csv_fixture.read_bytes() == csv_before
    # Both original zip and extracted original CSV member bytes are kept raw.
    stored_archive = root / "data/raw/student+performance.zip"
    assert stored_archive.read_bytes() == archive_before
    assert (root / "data/raw/student-mat.csv").read_bytes() == csv_before

    assert entry["raw_archive_file"] == "data/raw/student+performance.zip"
    assert entry["raw_archive_sha256"] == _sha(archive_before)
    assert entry["raw_archive_size_bytes"] == len(archive_before)
    assert entry["raw_sha256"] == _sha(csv_before)
    assert [item["member"] for item in entry["archive_chain"]] == [
        "student.zip",
        "student.zip!/student-mat.csv",
    ]
    assert entry["archive_chain"][0]["sha256"] == _sha(
        zipfile.ZipFile(io.BytesIO(archive_before)).read("student.zip")
    )
    assert entry["archive_chain"][1]["sha256"] == _sha(csv_before)

    # Independently verify the stored archive really contains those members.
    with zipfile.ZipFile(io.BytesIO(stored_archive.read_bytes())) as outer:
        nested = outer.read("student.zip")
        with zipfile.ZipFile(io.BytesIO(nested)) as inner:
            assert inner.read("student-mat.csv") == csv_before

    # Zip input and semicolon CSV input produce identical processed bytes.
    root_csv = tmp_path / "root-csv"
    prepare_students.prepare(root=root_csv, raw=csv_fixture, received_date="2026-01-02")
    processed = (root / "data/processed/student_mat.csv").read_bytes()
    assert processed == (root_csv / "data/processed/student_mat.csv").read_bytes()
    assert _read_csv_bytes(processed) == [
        STUDENT_HEADER,
        *[[str(i), *row] for i, row in enumerate(selected, start=1)],
    ]
    assert entry["processed_sha256"] == _sha(processed)

    readme = (root / "data/README.md").read_text(encoding="utf-8")
    assert entry["raw_archive_sha256"] in readme
    assert entry["archive_chain"][0]["sha256"] in readme
    assert "student.zip" in readme

    config = json.loads(
        (root / "configs/datasets/student_mat.json").read_text(encoding="utf-8")
    )
    assert config["source"]["raw_archive_path"] == "data/raw/student+performance.zip"
    assert config["source"]["raw_archive_sha256"] == entry["raw_archive_sha256"]
    assert config["source"]["archive_chain"] == entry["archive_chain"]


def test_students_accepts_inner_student_zip(
    student_small_zip: tuple[Path, Path, list[str], list[list[str]]],
    tmp_path: Path,
) -> None:
    """A zip that directly contains student-mat.csv (inner student.zip) works."""

    archive, csv_fixture, header, selected = student_small_zip
    with zipfile.ZipFile(io.BytesIO(archive.read_bytes())) as outer:
        inner_bytes = outer.read("student.zip")
    inner_path = tmp_path / "student.zip"
    inner_path.write_bytes(inner_bytes)
    root = tmp_path / "root-inner"

    entry = prepare_students.prepare(
        root=root, raw=inner_path, received_date="2026-01-02"
    )

    assert inner_path.read_bytes() == inner_bytes
    assert entry["raw_archive_file"] == "data/raw/student.zip"
    assert entry["raw_archive_sha256"] == _sha(inner_bytes)
    assert (root / "data/raw/student.zip").read_bytes() == inner_bytes
    assert entry["raw_sha256"] == _sha(csv_fixture.read_bytes())
    assert [item["member"] for item in entry["archive_chain"]] == [
        "student-mat.csv"
    ]
    assert entry["processed_sha256"] == _sha(
        (root / "data/processed/student_mat.csv").read_bytes()
    )
    assert _read_csv_bytes(
        (root / "data/processed/student_mat.csv").read_bytes()
    ) == [STUDENT_HEADER, *[[str(i), *row] for i, row in enumerate(selected, start=1)]]


# --------------------------------------------------------------------------- #
# Determinism and run-order independence
# --------------------------------------------------------------------------- #


def test_two_generations_are_byte_identical_and_order_independent(
    penguins_small: tuple[Path, list[str], list[list[str]]],
    student_small_zip: tuple[Path, Path, list[str], list[list[str]]],
    tmp_path: Path,
) -> None:
    penguins_fixture = penguins_small[0]
    student_archive = student_small_zip[0]
    penguins_before = penguins_fixture.read_bytes()
    archive_before = student_archive.read_bytes()
    root = tmp_path / "root"

    prepare_penguins.prepare(
        root=root, raw=penguins_fixture, received_date="2026-01-02"
    )
    prepare_students.prepare(
        root=root, raw=student_archive, received_date="2026-01-02"
    )
    first = _snapshot(root)
    assert set(first) == {
        "configs/datasets/penguins.json",
        "configs/datasets/student_mat.json",
        "data/README.md",
        "data/processed/penguins.csv",
        "data/processed/student_mat.csv",
        "data/raw/penguins.csv",
        "data/raw/student+performance.zip",
        "data/raw/student-mat.csv",
        "data/sources.json",
    }

    # Second generation omits --received-date: dates are preserved for the
    # same raw bytes and every output byte must still be identical.
    prepare_penguins.prepare(root=root, raw=penguins_fixture)
    prepare_students.prepare(root=root, raw=student_archive)
    second = _snapshot(root)
    assert second == first
    document = json.loads(second["data/sources.json"].decode("utf-8"))
    assert [e["dataset_id"] for e in document["datasets"]] == [
        "palmer_penguins_simplified",
        "uci_student_mat",
    ]
    assert [e["retrieved_date"] for e in document["datasets"]] == [
        "2026-01-02",
        "2026-01-02",
    ]

    # Running the scripts in the opposite order in a fresh root must produce
    # the same final bytes (canonical dataset order, same README/sources).
    root_b = tmp_path / "root-b"
    prepare_students.prepare(
        root=root_b, raw=student_archive, received_date="2026-01-02"
    )
    prepare_penguins.prepare(
        root=root_b, raw=penguins_fixture, received_date="2026-01-02"
    )
    assert _snapshot(root_b) == first
    assert penguins_fixture.read_bytes() == penguins_before
    assert student_archive.read_bytes() == archive_before


# --------------------------------------------------------------------------- #
# Explicit --download safety and offline fallback (no real network)
# --------------------------------------------------------------------------- #


def test_penguins_download_refuses_unknown_existing_raw_without_network(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    dest = root / "data/raw/penguins.csv"
    dest.parent.mkdir(parents=True)
    foreign = b"an unknown, different penguins file"
    dest.write_bytes(foreign)
    calls: list[Any] = []

    def opener(request: Any, timeout: float | None = None) -> io.BytesIO:
        calls.append((request, timeout))
        raise AssertionError("network must not be called when hashes differ")

    with pytest.raises(common.HashMismatchError):
        prepare_penguins.prepare(root=root, download=True, opener=opener)

    assert calls == []
    assert dest.read_bytes() == foreign
    assert not (root / "data/processed/penguins.csv").exists()
    assert not (root / "data/sources.json").exists()
    assert not (root / "configs/datasets/penguins.json").exists()


@pytest.mark.parametrize(
    "relative",
    ["data/raw/student+performance.zip", "data/raw/student-mat.csv"],
)
def test_students_download_refuses_unknown_existing_raw_without_network(
    tmp_path: Path, relative: str
) -> None:
    root = tmp_path / "root"
    dest = root / relative
    dest.parent.mkdir(parents=True)
    foreign = b"an unknown, different student raw file"
    dest.write_bytes(foreign)
    calls: list[Any] = []

    def opener(request: Any, timeout: float | None = None) -> io.BytesIO:
        calls.append((request, timeout))
        raise AssertionError("network must not be called when hashes differ")

    with pytest.raises(common.HashMismatchError):
        prepare_students.prepare(root=root, download=True, opener=opener)

    assert calls == []
    assert dest.read_bytes() == foreign
    assert not (root / "data/processed/student_mat.csv").exists()
    assert not (root / "data/sources.json").exists()


def test_download_hash_mismatch_is_never_written(tmp_path: Path) -> None:
    root = tmp_path / "root"
    penguins_root = root / "penguins"

    def wrong_opener(request: Any, timeout: float | None = None) -> io.BytesIO:
        return io.BytesIO(b"tampered download payload")

    with pytest.raises(common.HashMismatchError):
        prepare_penguins.prepare(
            root=penguins_root,
            download=True,
            opener=wrong_opener,
            received_date="2026-01-02",
        )
    assert not (penguins_root / "data/raw/penguins.csv").exists()
    assert not (penguins_root / "data/processed/penguins.csv").exists()
    assert not (penguins_root / "data/sources.json").exists()

    students_root = root / "students"
    with pytest.raises(common.HashMismatchError):
        prepare_students.prepare(
            root=students_root,
            download=True,
            opener=wrong_opener,
            received_date="2026-01-02",
        )
    assert not (students_root / "data/raw/student+performance.zip").exists()
    assert not (students_root / "data/raw/student-mat.csv").exists()
    assert not (students_root / "data/processed/student_mat.csv").exists()
    assert not (students_root / "data/sources.json").exists()


def test_download_verified_penguins_uses_downloaded_bytes(tmp_path: Path) -> None:
    real_bytes = (REPO_ROOT / "data/raw/penguins.csv").read_bytes()
    calls: list[Any] = []

    def opener(request: Any, timeout: float | None = None) -> io.BytesIO:
        calls.append((request, timeout))
        return io.BytesIO(real_bytes)

    root = tmp_path / "root"
    entry = prepare_penguins.prepare(
        root=root, download=True, opener=opener, received_date="2026-01-02"
    )

    assert len(calls) == 1
    assert (root / "data/raw/penguins.csv").read_bytes() == real_bytes
    assert entry["raw_sha256"] == PENGUINS_RAW_SHA
    assert entry["processed_sha256"] == PENGUINS_PROCESSED_SHA
    assert entry["records"] == 344 and entry["columns"] == 9
    assert entry["download_verified"] is True
    assert entry["retrieval_method"] == "explicit_download_sha256_verified"
    assert entry["retrieved_date"] == "2026-01-02"
    assert "--download" in entry["retrieval_note"]

    config = json.loads(
        (root / "configs/datasets/penguins.json").read_text(encoding="utf-8")
    )
    assert config["source"]["download_verified"] is True
    assert config["source"]["retrieved_date"] == "2026-01-02"
    assert config["source"]["raw_sha256"] == PENGUINS_RAW_SHA
    readme = (root / "data/README.md").read_text(encoding="utf-8")
    assert "explicit_download_sha256_verified" in readme


def test_download_verified_students_uses_downloaded_archive(tmp_path: Path) -> None:
    real_archive = (REPO_ROOT / "data/raw/student+performance.zip").read_bytes()
    calls: list[Any] = []

    def opener(request: Any, timeout: float | None = None) -> io.BytesIO:
        calls.append((request, timeout))
        return io.BytesIO(real_archive)

    root = tmp_path / "root"
    entry = prepare_students.prepare(
        root=root, download=True, opener=opener, received_date="2026-01-02"
    )

    assert len(calls) == 1
    assert (root / "data/raw/student+performance.zip").read_bytes() == real_archive
    assert (root / "data/raw/student-mat.csv").read_bytes() == (
        REPO_ROOT / "data/raw/student-mat.csv"
    ).read_bytes()
    assert entry["raw_sha256"] == STUDENT_RAW_SHA
    assert entry["raw_archive_sha256"] == STUDENT_ARCHIVE_SHA
    assert entry["processed_sha256"] == STUDENT_PROCESSED_SHA
    assert entry["records"] == 395 and entry["columns"] == 34
    assert entry["download_verified"] is True
    assert entry["retrieval_method"] == "explicit_download_sha256_verified"
    assert entry["retrieved_date"] == "2026-01-02"
    assert [m["member"] for m in entry["archive_chain"]] == [
        "student.zip",
        "student.zip!/student-mat.csv",
    ]

    config = json.loads(
        (root / "configs/datasets/student_mat.json").read_text(encoding="utf-8")
    )
    assert config["source"]["download_verified"] is True
    assert config["source"]["raw_archive_sha256"] == STUDENT_ARCHIVE_SHA
    readme = (root / "data/README.md").read_text(encoding="utf-8")
    assert "explicit_download_sha256_verified" in readme


def test_download_network_failure_falls_back_to_local_sources(
    penguins_small: tuple[Path, list[str], list[list[str]]],
    student_small_zip: tuple[Path, Path, list[str], list[list[str]]],
    tmp_path: Path,
) -> None:
    penguins_fixture = penguins_small[0]
    student_archive = student_small_zip[0]
    calls: list[Any] = []

    def offline(request: Any, timeout: float | None = None) -> io.BytesIO:
        calls.append((request, timeout))
        raise OSError("simulated offline network")

    root = tmp_path / "penguins"
    entry = prepare_penguins.prepare(
        root=root,
        raw=penguins_fixture,
        download=True,
        opener=offline,
        received_date="2026-01-02",
    )
    assert len(calls) == 1  # tried, failed, then fell back to --raw
    assert entry["download_verified"] is False
    assert entry["retrieval_method"] == "local_user_supplied_file"
    assert (root / "data/raw/penguins.csv").read_bytes() == penguins_fixture.read_bytes()
    assert (root / "data/processed/penguins.csv").is_file()
    assert entry["records"] == 4

    root_students = tmp_path / "students"
    entry_students = prepare_students.prepare(
        root=root_students,
        raw=student_archive,
        download=True,
        opener=offline,
        received_date="2026-01-02",
    )
    assert len(calls) == 2
    assert entry_students["download_verified"] is False
    assert entry_students["retrieval_method"] == "local_user_supplied_file"
    assert (root_students / "data/processed/student_mat.csv").is_file()
    assert entry_students["raw_sha256"] == _sha(
        student_small_zip[1].read_bytes()
    )


def test_cli_download_refusal_is_nonzero_and_keeps_foreign_raw(
    tmp_path: Path,
) -> None:
    root = tmp_path / "cli-root"
    dest = root / "data/raw/penguins.csv"
    dest.parent.mkdir(parents=True)
    foreign = b"foreign penguins bytes that must not be overwritten"
    dest.write_bytes(foreign)

    result = _run_script(
        "prepare_penguins.py", "--root", str(root), "--download"
    )

    assert result.returncode != 0
    assert "SHA-256" in result.stderr
    assert dest.read_bytes() == foreign
    assert not (root / "data/processed/penguins.csv").exists()
    assert not (root / "data/sources.json").exists()


# --------------------------------------------------------------------------- #
# CLI end-to-end on small fixtures
# --------------------------------------------------------------------------- #


def test_cli_end_to_end_on_small_fixtures(
    penguins_small: tuple[Path, list[str], list[list[str]]],
    student_small_zip: tuple[Path, Path, list[str], list[list[str]]],
    tmp_path: Path,
) -> None:
    penguins_fixture = penguins_small[0]
    archive = student_small_zip[0]
    root = tmp_path / "cli-root"

    first = _run_script(
        "prepare_penguins.py",
        "--root",
        str(root),
        "--raw",
        str(penguins_fixture),
        "--received-date",
        "2026-01-02",
    )
    assert first.returncode == 0, first.stderr
    assert "records=4" in first.stdout
    assert "sha256=" in first.stdout
    assert "columns=9" in first.stdout

    second = _run_script(
        "prepare_students.py",
        "--root",
        str(root),
        "--raw",
        str(archive),
        "--received-date",
        "2026-01-02",
    )
    assert second.returncode == 0, second.stderr
    assert "records=4" in second.stdout
    assert "columns=34" in second.stdout
    assert "student.zip" in second.stdout

    document = json.loads(
        (root / "data/sources.json").read_text(encoding="utf-8")
    )
    assert [item["dataset_id"] for item in document["datasets"]] == [
        "palmer_penguins_simplified",
        "uci_student_mat",
    ]
    assert (root / "data/processed/penguins.csv").is_file()
    assert (root / "data/processed/student_mat.csv").is_file()
    assert (root / "configs/datasets/penguins.json").is_file()
    assert (root / "configs/datasets/student_mat.json").is_file()
    assert penguins_fixture.read_bytes() == penguins_small[0].read_bytes()
    assert archive.read_bytes() == student_small_zip[0].read_bytes()


# --------------------------------------------------------------------------- #
# Repository artefacts: the real sources, counts, hashes and pandas output
# --------------------------------------------------------------------------- #


def test_repository_raw_files_are_original_bytes_with_lf() -> None:
    penguins_raw = (REPO_ROOT / "data/raw/penguins.csv").read_bytes()
    assert _sha(penguins_raw) == PENGUINS_RAW_SHA
    assert len(penguins_raw) == PENGUINS_RAW_SIZE
    assert b"\r" not in penguins_raw
    assert penguins_raw.count(b"\n") == 345  # header + 344 records
    assert penguins_raw.startswith(
        b"species,island,bill_length_mm,bill_depth_mm,flipper_length_mm,"
        b"body_mass_g,sex,year\n"
    )
    assert b"Adelie,Torgersen,NA,NA,NA,NA,NA,2007\n" in penguins_raw

    student_raw = (REPO_ROOT / "data/raw/student-mat.csv").read_bytes()
    assert _sha(student_raw) == STUDENT_RAW_SHA
    assert len(student_raw) == STUDENT_RAW_SIZE
    assert b"\r" not in student_raw
    assert student_raw.count(b"\n") == 396  # header + 395 records
    header_line = student_raw.split(b"\n", 1)[0]
    assert header_line.startswith(b"school;sex;age;address;famsize;Pstatus;Medu;")
    assert header_line.endswith(b";G1;G2;G3")
    assert header_line.count(b";") == 32
    assert b'"GP";"F";18;"U";' in student_raw  # original quoting preserved

    archive = (REPO_ROOT / "data/raw/student+performance.zip").read_bytes()
    assert _sha(archive) == STUDENT_ARCHIVE_SHA
    assert len(archive) == STUDENT_ARCHIVE_SIZE
    # Independently walk the original nested archive and compare every hash.
    with zipfile.ZipFile(io.BytesIO(archive)) as outer:
        nested_bytes = outer.read("student.zip")
        assert len(nested_bytes) == STUDENT_NESTED_ZIP_SIZE
        assert _sha(nested_bytes) == STUDENT_NESTED_ZIP_SHA
        with zipfile.ZipFile(io.BytesIO(nested_bytes)) as inner:
            member_bytes = inner.read("student-mat.csv")
    assert len(member_bytes) == STUDENT_RAW_SIZE
    assert _sha(member_bytes) == STUDENT_RAW_SHA
    assert member_bytes == student_raw


def test_repository_processed_csv_structure_and_values() -> None:
    penguins_raw_rows = _read_csv_bytes(
        (REPO_ROOT / "data/raw/penguins.csv").read_bytes()
    )
    penguins_bytes = (REPO_ROOT / "data/processed/penguins.csv").read_bytes()
    assert _sha(penguins_bytes) == PENGUINS_PROCESSED_SHA
    assert len(penguins_bytes) == PENGUINS_PROCESSED_SIZE
    assert b"\r" not in penguins_bytes
    assert penguins_bytes.endswith(b"\n")
    assert not penguins_bytes.startswith(b"\xef\xbb\xbf")
    penguins_rows = _read_csv_bytes(penguins_bytes)
    assert penguins_rows[0] == PENGUINS_HEADER
    assert len(penguins_rows) - 1 == 344
    assert [row[0] for row in penguins_rows[1:]] == [
        str(i) for i in range(1, 345)
    ]
    assert [row[1:] for row in penguins_rows[1:]] == penguins_raw_rows[1:]
    assert (
        sum(cell == "NA" for row in penguins_rows[1:] for cell in row[1:])
        == sum(cell == "NA" for row in penguins_raw_rows[1:] for cell in row)
        == 19
    )
    assert (
        sum(
            cell == "NA"
            for row in penguins_rows[1:]
            for cell in row[1:]
        )
        > 0
    )
    # Empty cells were not introduced anywhere (only the literal NA token).
    assert not any(cell == "" for row in penguins_rows[1:] for cell in row)

    penguins_df = pd.read_csv(REPO_ROOT / "data/processed/penguins.csv")
    assert penguins_df.shape == (344, 9)
    assert list(penguins_df.columns) == PENGUINS_HEADER
    assert penguins_df["record_id"].tolist() == list(range(1, 345))
    assert int(penguins_df["sex"].isna().sum()) == 11
    for column in (
        "bill_length_mm",
        "bill_depth_mm",
        "flipper_length_mm",
        "body_mass_g",
    ):
        assert int(penguins_df[column].isna().sum()) == 2
    penguins_text = pd.read_csv(
        REPO_ROOT / "data/processed/penguins.csv",
        dtype=str,
        keep_default_na=False,
    )
    assert penguins_text.shape == (344, 9)
    assert int((penguins_text == "NA").sum().sum()) == 19
    assert not (penguins_text == "").any().any()

    student_raw_rows = _read_csv_bytes(
        (REPO_ROOT / "data/raw/student-mat.csv").read_bytes(), delimiter=";"
    )
    student_bytes = (REPO_ROOT / "data/processed/student_mat.csv").read_bytes()
    assert _sha(student_bytes) == STUDENT_PROCESSED_SHA
    assert len(student_bytes) == STUDENT_PROCESSED_SIZE
    assert b"\r" not in student_bytes
    assert student_bytes.endswith(b"\n")
    assert not student_bytes.startswith(b"\xef\xbb\xbf")
    student_rows = _read_csv_bytes(student_bytes)
    assert student_rows[0] == STUDENT_HEADER
    assert len(student_rows) - 1 == 395
    assert [row[0] for row in student_rows[1:]] == [
        str(i) for i in range(1, 396)
    ]
    assert [row[1:] for row in student_rows[1:]] == student_raw_rows[1:]
    g3_index = STUDENT_HEADER.index("G3")
    raw_g3 = [row[g3_index - 1] for row in student_raw_rows[1:]]
    processed_g3 = [row[g3_index] for row in student_rows[1:]]
    assert processed_g3 == raw_g3
    assert processed_g3.count("0") == 38  # zero grades are valid and preserved
    assert processed_g3[0] != ""
    assert not any(cell == "" for row in student_rows[1:] for cell in row)

    student_df = pd.read_csv(REPO_ROOT / "data/processed/student_mat.csv")
    assert student_df.shape == (395, 34)
    assert list(student_df.columns) == STUDENT_HEADER
    assert student_df["record_id"].tolist() == list(range(1, 396))
    assert pd.api.types.is_numeric_dtype(student_df["G3"])
    assert int((student_df["G3"] == 0).sum()) == 38
    assert int(student_df["G3"].min()) == 0
    assert int(student_df["G3"].max()) == 20
    assert int(student_df.isna().sum().sum()) == 0
    for column in ("G1", "G2", "G3"):
        assert pd.api.types.is_numeric_dtype(student_df[column])
        assert student_df[column].between(0, 20).all()
    assert student_df["school"].dtype == object
    assert set(student_df["school"]) == {"GP", "MS"}
    assert set(student_df["address"]) == {"R", "U"}


def test_repository_sources_configs_and_readme_match_actual_files() -> None:
    sources = json.loads(
        (REPO_ROOT / "data/sources.json").read_text(encoding="utf-8")
    )
    assert sources["schema_version"] == 1
    entries = sources["datasets"]
    assert [entry["dataset_id"] for entry in entries] == [
        "palmer_penguins_simplified",
        "uci_student_mat",
    ]
    by_id = {entry["dataset_id"]: entry for entry in entries}
    penguins = by_id["palmer_penguins_simplified"]
    student = by_id["uci_student_mat"]

    # Every hashed file in sources.json must match the bytes on disk.
    expected_files = {
        "palmer_penguins_simplified": {
            "raw": ("data/raw/penguins.csv", PENGUINS_RAW_SHA, PENGUINS_RAW_SIZE),
            "processed": (
                "data/processed/penguins.csv",
                PENGUINS_PROCESSED_SHA,
                PENGUINS_PROCESSED_SIZE,
            ),
        },
        "uci_student_mat": {
            "raw": ("data/raw/student-mat.csv", STUDENT_RAW_SHA, STUDENT_RAW_SIZE),
            "processed": (
                "data/processed/student_mat.csv",
                STUDENT_PROCESSED_SHA,
                STUDENT_PROCESSED_SIZE,
            ),
        },
    }
    for dataset_id, paths in expected_files.items():
        entry = by_id[dataset_id]
        raw_rel, raw_sha, raw_size = paths["raw"]
        proc_rel, proc_sha, proc_size = paths["processed"]
        assert entry["raw_file"] == raw_rel
        assert entry["processed_file"] == proc_rel
        assert entry["raw_sha256"] == raw_sha == _sha_file(REPO_ROOT / raw_rel)
        assert entry["processed_sha256"] == proc_sha == _sha_file(
            REPO_ROOT / proc_rel
        )
        assert entry["raw_size_bytes"] == raw_size == (REPO_ROOT / raw_rel).stat().st_size
        assert entry["processed_size_bytes"] == proc_size == (
            REPO_ROOT / proc_rel
        ).stat().st_size

    assert penguins["records"] == 344 and penguins["columns"] == 9
    assert student["records"] == 395 and student["columns"] == 34

    assert student["raw_archive_file"] == "data/raw/student+performance.zip"
    assert student["raw_archive_sha256"] == STUDENT_ARCHIVE_SHA == _sha_file(
        REPO_ROOT / "data/raw/student+performance.zip"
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
    assert penguins["archive_chain"] == []

    required_keys = {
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
    for entry in entries:
        assert required_keys <= set(entry)
        assert entry["retrieved_date"] == DELIVERY_RECEIVED_DATE
        assert entry["retrieval_method"] == "local_user_supplied_file"
        assert entry["download_verified"] is False
        assert "download_date" not in entry
        assert "未联网下载" in entry["retrieval_note"]
    assert "download_date" not in json.dumps(sources, ensure_ascii=False)
    assert "2026-12-11" not in json.dumps(sources, ensure_ascii=False)
    assert penguins["license"] == "CC0-1.0"
    assert student["license"] == "CC-BY-4.0"
    assert penguins["source_url"] == "https://allisonhorst.github.io/palmerpenguins/"
    assert (
        student["source_url"]
        == "https://archive.ics.uci.edu/dataset/320/student+performance"
    )
    assert "Horst" in penguins["citation"] and "Cortez" in student["citation"]

    optional = sources["optional_not_included"]
    assert [item["dataset_id"] for item in optional] == ["uci_adult"]
    assert optional[0]["included"] is False
    assert optional[0]["verified"] is False
    assert "未纳入" in optional[0]["note"] and "未验证" in optional[0]["note"]
    assert "uci_adult" not in by_id

    # ---- configs ---------------------------------------------------------
    penguins_config = json.loads(
        (REPO_ROOT / "configs/datasets/penguins.json").read_text(encoding="utf-8")
    )
    student_config = json.loads(
        (REPO_ROOT / "configs/datasets/student_mat.json").read_text(encoding="utf-8")
    )
    for config, entry, header in (
        (penguins_config, penguins, PENGUINS_HEADER),
        (student_config, student, STUDENT_HEADER),
    ):
        assert config["file"] == entry["processed_file"]
        assert config["records"] == entry["records"]
        assert config["columns"] == entry["columns"]
        schema_names = [item["name"] for item in config["schema"]]
        assert schema_names == header  # schema names must match CSV header
        assert len(schema_names) == len(set(schema_names)) == entry["columns"]
        processed_header = _read_csv_bytes(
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

    penguins_schema = {item["name"]: item for item in penguins_config["schema"]}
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
    assert penguins_config["analysis"] == {
        "group_col": "sex",
        "group_a": "male",
        "group_b": "female",
        "value_col": "body_mass_g",
        "stratum_col": "species",
        "iqr_multiplier": 1.5,
        "min_group_n": 5,
        "zero_tolerance": 1e-9,
    }

    student_schema = {item["name"]: item for item in student_config["schema"]}
    assert student_schema["record_id"]["kind"] == "id"
    for name in (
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
    ):
        assert student_schema[name]["kind"] == "categorical"
    for name in (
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
    ):
        assert student_schema[name]["kind"] == "numeric"
    for name in ("G1", "G2", "G3"):
        assert student_schema[name]["minimum"] == 0
        assert student_schema[name]["maximum"] == 20
    assert student_config["csv_options"]["missing_tokens"] == []
    assert student_config["analysis"] == {
        "group_col": "school",
        "group_a": "GP",
        "group_b": "MS",
        "value_col": "G3",
        "stratum_col": "address",
        "iqr_multiplier": 1.5,
        "min_group_n": 5,
        "zero_tolerance": 1e-9,
    }
    # Ranges were set from the UCI codebook; the actual file stays in bounds.
    for name, item in student_schema.items():
        if name == "record_id" or "minimum" not in item:
            continue
        values = pd.read_csv(REPO_ROOT / "data/processed/student_mat.csv", usecols=[name])[name]
        assert values.min() >= item["minimum"], name
        assert values.max() <= item["maximum"], name

    # ---- data/README.md --------------------------------------------------
    readme = (REPO_ROOT / "data/README.md").read_text(encoding="utf-8")
    hashes_in_readme = [
        PENGUINS_RAW_SHA,
        PENGUINS_PROCESSED_SHA,
        STUDENT_ARCHIVE_SHA,
        STUDENT_NESTED_ZIP_SHA,
        STUDENT_RAW_SHA,
        STUDENT_PROCESSED_SHA,
    ]
    for value in hashes_in_readme:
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
        DELIVERY_RECEIVED_DATE,
    ):
        assert text in readme, text
    # The old hand-written download_date was fabricated; it must be gone.
    assert "download_date" not in readme
    assert "2026-12-11" not in readme
    assert "download_date" not in (REPO_ROOT / "data/README.md").read_text(
        encoding="utf-8"
    )


def test_repository_generated_text_files_use_lf_only() -> None:
    for rel in (
        "data/sources.json",
        "data/README.md",
        "configs/datasets/penguins.json",
        "configs/datasets/student_mat.json",
    ):
        content = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in content, rel
        assert content.endswith(b"\n"), rel
        assert not content.startswith(b"\xef\xbb\xbf"), rel
