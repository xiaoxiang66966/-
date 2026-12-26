#!/usr/bin/env python3
"""Prepare UCI Student Performance (mathematics) for DataPrism.

Local-first workflow::

    python scripts/prepare_students.py
    python scripts/prepare_students.py --raw path/to/student+performance.zip
    python scripts/prepare_students.py --raw path/to/student-mat.csv
    python scripts/prepare_students.py --root /tmp/root --raw fixture.csv
    python scripts/prepare_students.py --download

The original ``student-mat.csv`` uses semicolons and CSV quoting.  This
script parses it as a semicolon CSV, keeps the parsed field values untouched,
prepends a 1-based ``record_id`` and writes a standard UTF-8 comma/LF CSV to
``data/processed/student_mat.csv``.  A zip source may be the original
``student+performance.zip`` (nested ``student.zip`` → ``student-mat.csv``),
the inner ``student.zip``, or a zip directly containing ``student-mat.csv``;
extraction happens in memory.  Default operation never touches the network;
``--download`` is explicit and optional.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import zipfile
from pathlib import Path
from typing import Any, Callable, Sequence

try:  # running as ``python scripts/prepare_students.py``
    from _data_common import (
        README_REL,
        REPO_ROOT,
        SOURCES_REL,
        DataPrepError,
        DownloadError,
        HashMismatchError,
        atomic_write_bytes,
        build_processed_csv,
        configure_utf8_stdio,
        describe_output,
        ensure_downloaded,
        finalize_dataset,
        find_dataset_entry,
        guard_existing_file,
        install_raw_file,
        load_sources,
        parse_delimited,
        read_source_bytes,
        resolve_retrieval,
        sha256_bytes,
        sha256_file,
    )
except ModuleNotFoundError:  # imported via importlib without scripts/ on sys.path
    _SCRIPT_DIR = Path(__file__).resolve().parent
    if str(_SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPT_DIR))
    from _data_common import (  # type: ignore[no-redef]
        README_REL,
        REPO_ROOT,
        SOURCES_REL,
        DataPrepError,
        DownloadError,
        HashMismatchError,
        atomic_write_bytes,
        build_processed_csv,
        configure_utf8_stdio,
        describe_output,
        ensure_downloaded,
        finalize_dataset,
        find_dataset_entry,
        guard_existing_file,
        install_raw_file,
        load_sources,
        parse_delimited,
        read_source_bytes,
        resolve_retrieval,
        sha256_bytes,
        sha256_file,
    )

LABEL = "students"
DATASET_ID = "uci_student_mat"
DISPLAY_NAME = "UCI Student Performance（数学）"
TITLE = "UCI Student Performance (student-mat.csv)"

RAW_CSV_REL = "data/raw/student-mat.csv"
RAW_ARCHIVE_REL = "data/raw/student+performance.zip"
RAW_INNER_ARCHIVE_REL = "data/raw/student.zip"
PROCESSED_REL = "data/processed/student_mat.csv"
CONFIG_REL = "configs/datasets/student_mat.json"

SOURCE_URL = "https://archive.ics.uci.edu/dataset/320/student+performance"
DOWNLOAD_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
LICENSE = "CC-BY-4.0"
CITATION = (
    "P. Cortez and A. Silva. Using Data Mining to Predict Secondary School Student "
    "Performance. Proceedings of 5th FUBUTEC 2008, pp. 5-12, Porto, Portugal, April 2008."
)

#: SHA-256 values of the user-supplied local originals (LF bytes).
EXPECTED_ARCHIVE_SHA256 = "82ae9d66437b9808df42e8c89d2bb179c46e9cfbcf06f38abc1d20b3b747e177"
EXPECTED_NESTED_ZIP_SHA256 = "4f671ae4598c20bb4e64de0f65931c98a609a52e383604e2601bd8f7e3822427"
EXPECTED_CSV_SHA256 = "e47f9ee225e1ee6e69b7564e6dac7123e80b8486677fe111f351964cef5dec80"
EXPECTED_ARCHIVE_SIZE = 40735
EXPECTED_NESTED_ZIP_SIZE = 20478
EXPECTED_CSV_SIZE = 56993
KNOWN_RECORDS = 395
EXPECTED_SOURCE_COLUMNS = 33

#: Original student-mat.csv columns in source order (semicolon-delimited).
SOURCE_COLUMNS: tuple[str, ...] = (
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

#: Column kinds plus codebook ranges.  Categorical codes such as school/address
#: stay categorical even though they are short alphabetic codes; ordinal
#: numeric fields are numeric.  G1/G2/G3 are 0-20 and zero is a valid grade.
SCHEMA: tuple[dict[str, Any], ...] = (
    {"name": "record_id", "kind": "id"},
    {"name": "school", "kind": "categorical"},
    {"name": "sex", "kind": "categorical"},
    {"name": "age", "kind": "numeric", "minimum": 15, "maximum": 22},
    {"name": "address", "kind": "categorical"},
    {"name": "famsize", "kind": "categorical"},
    {"name": "Pstatus", "kind": "categorical"},
    {"name": "Medu", "kind": "numeric", "minimum": 0, "maximum": 4},
    {"name": "Fedu", "kind": "numeric", "minimum": 0, "maximum": 4},
    {"name": "Mjob", "kind": "categorical"},
    {"name": "Fjob", "kind": "categorical"},
    {"name": "reason", "kind": "categorical"},
    {"name": "guardian", "kind": "categorical"},
    {"name": "traveltime", "kind": "numeric", "minimum": 1, "maximum": 4},
    {"name": "studytime", "kind": "numeric", "minimum": 1, "maximum": 4},
    {"name": "failures", "kind": "numeric", "minimum": 0, "maximum": 4},
    {"name": "schoolsup", "kind": "categorical"},
    {"name": "famsup", "kind": "categorical"},
    {"name": "paid", "kind": "categorical"},
    {"name": "activities", "kind": "categorical"},
    {"name": "nursery", "kind": "categorical"},
    {"name": "higher", "kind": "categorical"},
    {"name": "internet", "kind": "categorical"},
    {"name": "romantic", "kind": "categorical"},
    {"name": "famrel", "kind": "numeric", "minimum": 1, "maximum": 5},
    {"name": "freetime", "kind": "numeric", "minimum": 1, "maximum": 5},
    {"name": "goout", "kind": "numeric", "minimum": 1, "maximum": 5},
    {"name": "Dalc", "kind": "numeric", "minimum": 1, "maximum": 5},
    {"name": "Walc", "kind": "numeric", "minimum": 1, "maximum": 5},
    {"name": "health", "kind": "numeric", "minimum": 1, "maximum": 5},
    {"name": "absences", "kind": "numeric", "minimum": 0, "maximum": 93},
    {"name": "G1", "kind": "numeric", "minimum": 0, "maximum": 20},
    {"name": "G2", "kind": "numeric", "minimum": 0, "maximum": 20},
    {"name": "G3", "kind": "numeric", "minimum": 0, "maximum": 20},
)

ANALYSIS: dict[str, Any] = {
    "group_col": "school",
    "group_a": "GP",
    "group_b": "MS",
    "value_col": "G3",
    "stratum_col": "address",
    "iqr_multiplier": 1.5,
    "min_group_n": 5,
    "zero_tolerance": 1e-9,
}

SOURCE_NOTE = (
    "原始文件为分号分隔并带双引号；processed 文件按标准 CSV 语法解析后转换为 UTF-8、"
    "逗号分隔、LF 换行 CSV，并追加唯一 record_id 列。字段值原样保留、未提前清洗"
    "（G3 零分是合法成绩，全部保留）；未拼接 student-por.csv；record_id 不是官方学号。"
    "G1/G2/G3 数值范围 0–20，其他有序量表字段范围按 UCI 数据说明设置。"
    "原始文件来自用户本地提供，未声称在线下载。"
)


def _preparation(archive_used: bool) -> str:
    if archive_used:
        prefix = (
            "从原始 student+performance.zip（或 zip 原件）在内存中解压 student.zip 并取出 "
            "student-mat.csv；"
        )
    else:
        prefix = "读取原始分号分隔、带引号的 student-mat.csv；"
    return (
        prefix
        + "按分号分隔、双引号转义的标准 CSV 语法解析后，保持记录顺序与全部字段值不变，"
        "在首列追加从 1 开始的唯一 record_id；以 UTF-8、逗号分隔、LF 换行的 CSV 输出。"
        "不清洗、不填补、不去重；G3 零分保留；不拼接 student-por.csv。"
    )


def _version(records: int, source_columns: int, archive_used: bool) -> str:
    origin = (
        "student+performance.zip -> student.zip -> student-mat.csv"
        if archive_used
        else "semicolon-separated student-mat.csv"
    )
    return (
        f"UCI Student Performance ({origin}): {records} records, "
        f"{source_columns} source columns; no explicit release/version label in the supplied files"
    )


def _description(records: int, columns: int) -> str:
    return (
        f"葡萄牙两所学校学生数学成绩（student-mat.csv），{records} 条记录、{columns} 列"
        "（含 record_id）；官方说明原始数据无缺失值。默认分析：比较 GP/MS 两校 G3 成绩，"
        "按住址（address）分层。G1/G2/G3 为 0–20 的数值，零分是合法成绩，不自动删除；"
        "不拼接学生葡萄牙语成绩表 student-por.csv。"
    )


def _local_note(archive_used: bool) -> str:
    if archive_used:
        return (
            "原始文件由用户在本地提供（student+performance.zip 或 zip 原件，内含 student.zip → "
            "student-mat.csv）；脚本只读并在内存中解压，将原始压缩包与原始 CSV 成员字节原样"
            "保存到 data/raw/，未修改用户输入文件，本次准备未联网下载。"
        )
    return (
        "原始文件由用户在本地提供（分号分隔的 student-mat.csv）；脚本只读并原样复制到 "
        "data/raw/student-mat.csv，未修改用户输入文件，本次准备未联网下载。"
    )


DOWNLOAD_RETRIEVAL_NOTE = (
    "原始文件由准备脚本以 --download 显式下载 student+performance.zip，SHA-256 与已知期望一致后"
    "写入 data/raw/，再在内存中解压 student.zip → student-mat.csv。"
)


# --------------------------------------------------------------------------- #
# Zip extraction (memory only; the input archive is never modified)
# --------------------------------------------------------------------------- #


def _is_ignored_zip_member(name: str) -> bool:
    normalised = name.replace("\\", "/")
    if not normalised or normalised.endswith("/"):
        return True
    if normalised.startswith("__MACOSX/"):
        return True
    leaf = normalised.rsplit("/", 1)[-1]
    return leaf.startswith("._")


def _find_member(names: Sequence[str], filename: str) -> str | None:
    """Find *filename* in a zip, preferring an exact top-level match."""

    wanted = filename.lower()
    usable = [name for name in names if not _is_ignored_zip_member(name)]
    exact = [name for name in usable if name == filename]
    if exact:
        return sorted(exact)[0]
    matches = [
        name
        for name in usable
        if name.replace("\\", "/").rsplit("/", 1)[-1].lower() == wanted
    ]
    if not matches:
        return None
    return sorted(matches, key=lambda n: (n.count("/"), len(n), n))[0]


def _zip_entry_bytes(archive: zipfile.ZipFile, member: str, *, label: str) -> bytes:
    try:
        return archive.read(member)
    except (KeyError, OSError, zipfile.BadZipFile, RuntimeError) as exc:
        raise DataPrepError(f"{label}: 无法读取压缩包成员 {member!r}：{exc}") from exc


def extract_student_mat(archive_bytes: bytes, *, label: str = "student archive") -> tuple[bytes, list[dict[str, Any]]]:
    """Extract ``student-mat.csv`` from an in-memory zip.

    Supported layouts:

    * outer ``student+performance.zip`` → nested ``student.zip`` → ``student-mat.csv``
      (the official layout);
    * a zip directly containing ``student-mat.csv`` (e.g. inner ``student.zip``);
    * an outer zip with another nested zip that contains ``student-mat.csv``.

    Returns ``(csv_bytes, chain)`` where ``chain`` lists the actual member bytes
    and their hashes.  No temporary files are written.
    """

    try:
        outer = zipfile.ZipFile(io.BytesIO(archive_bytes))
    except (zipfile.BadZipFile, OSError) as exc:
        raise DataPrepError(f"{label}: 不是合法的 zip 压缩包（{exc}）。") from exc

    with outer:
        names = outer.namelist()
        csv_member = _find_member(names, "student-mat.csv")
        if csv_member is not None:
            csv_bytes = _zip_entry_bytes(outer, csv_member, label=label)
            return csv_bytes, [
                {
                    "member": csv_member,
                    "sha256": sha256_bytes(csv_bytes),
                    "size_bytes": len(csv_bytes),
                }
            ]

        nested_names = [
            name
            for name in names
            if not _is_ignored_zip_member(name)
            and name.replace("\\", "/").lower().endswith(".zip")
        ]
        nested_names.sort(
            key=lambda n: (
                0 if n.replace("\\", "/").rsplit("/", 1)[-1].lower() == "student.zip" else 1,
                n.count("/"),
                len(n),
                n,
            )
        )
        for nested_name in nested_names:
            nested_bytes = _zip_entry_bytes(outer, nested_name, label=label)
            try:
                inner = zipfile.ZipFile(io.BytesIO(nested_bytes))
            except (zipfile.BadZipFile, OSError):
                continue
            with inner:
                inner_csv = _find_member(inner.namelist(), "student-mat.csv")
                if inner_csv is None:
                    continue
                csv_bytes = _zip_entry_bytes(inner, inner_csv, label=label)
                return csv_bytes, [
                    {
                        "member": nested_name,
                        "sha256": sha256_bytes(nested_bytes),
                        "size_bytes": len(nested_bytes),
                    },
                    {
                        "member": f"{nested_name}!/{inner_csv}",
                        "sha256": sha256_bytes(csv_bytes),
                        "size_bytes": len(csv_bytes),
                    },
                ]
    raise DataPrepError(
        f"{label}: 压缩包内找不到 student-mat.csv（顶层或 student.zip 内）。"
        f"包内条目：{', '.join(names[:20])}"
    )


# --------------------------------------------------------------------------- #
# Source resolution
# --------------------------------------------------------------------------- #


def _source_dict(
    *,
    kind: str,
    csv_bytes: bytes,
    archive_bytes: bytes | None = None,
    chain: list[dict[str, Any]] | None = None,
    source_path: Path | None = None,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "csv_bytes": csv_bytes,
        "archive_bytes": archive_bytes,
        "chain": list(chain or []),
        "source_path": source_path,
    }


def _resolve_default_source(root: Path) -> dict[str, Any]:
    """Prefer the verified raw archive, then the verified raw CSV in ``root``."""

    archive_candidates: list[Path] = [root / RAW_ARCHIVE_REL]
    csv_candidates: list[Path] = [root / RAW_CSV_REL]

    mismatches: list[str] = []
    for candidate in archive_candidates:
        if not candidate.is_file():
            continue
        actual = sha256_file(candidate)
        if actual != EXPECTED_ARCHIVE_SHA256:
            mismatches.append(f"{candidate}（archive SHA-256 {actual}）")
            continue
        archive_bytes = candidate.read_bytes()
        csv_bytes, chain = extract_student_mat(archive_bytes, label=f"{LABEL} 原始压缩包")
        csv_sha = sha256_bytes(csv_bytes)
        if csv_sha != EXPECTED_CSV_SHA256:
            raise HashMismatchError(
                f"{LABEL}: 压缩包 {candidate} 的 SHA-256 匹配，但内部 student-mat.csv 的 "
                f"SHA-256 为 {csv_sha}，与已知期望 {EXPECTED_CSV_SHA256} 不一致；"
                "不会使用或覆盖任何文件。"
            )
        return _source_dict(
            kind="archive",
            csv_bytes=csv_bytes,
            archive_bytes=archive_bytes,
            chain=chain,
            source_path=candidate,
        )

    for candidate in csv_candidates:
        if not candidate.is_file():
            continue
        actual = sha256_file(candidate)
        if actual == EXPECTED_CSV_SHA256:
            return _source_dict(
                kind="csv",
                csv_bytes=candidate.read_bytes(),
                source_path=candidate,
            )
        mismatches.append(f"{candidate}（CSV SHA-256 {actual}）")

    if mismatches:
        raise HashMismatchError(
            f"{LABEL}: 已有本地原始文件与已知期望不一致："
            + "；".join(mismatches)
            + f"（期望 archive {EXPECTED_ARCHIVE_SHA256} / CSV {EXPECTED_CSV_SHA256}）。"
            "请用 --raw 指向真实原始文件；未写入或覆盖任何文件。"
        )
    searched = archive_candidates + csv_candidates
    raise DataPrepError(
        f"{LABEL}: 找不到可用的本地 Student Performance 原始文件。已查找："
        + "、".join(str(c) for c in searched)
        + "。请用 --raw 指向 student+performance.zip、student.zip 或分号分隔的 "
        "student-mat.csv，或显式追加 --download。"
    )


def _load_explicit_source(raw_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load an explicit local CSV or zip without modifying it."""

    source_path = Path(raw_path)
    data = read_source_bytes(source_path, label=f"{LABEL} 原始文件")
    looks_like_zip = source_path.suffix.lower() == ".zip" or zipfile.is_zipfile(io.BytesIO(data))
    if looks_like_zip:
        csv_bytes, chain = extract_student_mat(data, label=f"{LABEL} 原始压缩包")
        archive_sha = sha256_bytes(data)
        csv_sha = sha256_bytes(csv_bytes)
        if archive_sha == EXPECTED_ARCHIVE_SHA256 and csv_sha != EXPECTED_CSV_SHA256:
            raise HashMismatchError(
                f"{LABEL}: 提供的压缩包与已知原始压缩包 SHA-256 一致，但内部 "
                f"student-mat.csv 的 SHA-256 为 {csv_sha}，与期望 {EXPECTED_CSV_SHA256} 不一致。"
            )
        return _source_dict(
            kind="archive",
            csv_bytes=csv_bytes,
            archive_bytes=data,
            chain=chain,
            source_path=source_path,
        )
    return _source_dict(kind="csv", csv_bytes=data, source_path=source_path)


def _archive_destination(archive_bytes: bytes, chain: list[dict[str, Any]]) -> str:
    """Choose a truthful raw filename for the supplied zip."""

    archive_sha = sha256_bytes(archive_bytes)
    if archive_sha == EXPECTED_NESTED_ZIP_SHA256:
        return RAW_INNER_ARCHIVE_REL
    # A zip that directly contains student-mat.csv is the inner-style archive
    # (normally student.zip); an archive with a nested zip member is the
    # outer student+performance.zip style.
    if len(chain) <= 1:
        return RAW_INNER_ARCHIVE_REL
    return RAW_ARCHIVE_REL


def build_config(entry: dict[str, Any]) -> dict[str, Any]:
    """Build the dataset config from actual counters and source provenance."""

    records = int(entry["records"])
    columns = int(entry["columns"])
    return {
        "dataset_id": DATASET_ID,
        "display_name": DISPLAY_NAME,
        "source_label": "real",
        "file": PROCESSED_REL,
        "description": _description(records, columns),
        "records": records,
        "columns": columns,
        "csv_options": {"encoding": "utf-8", "missing_tokens": []},
        "schema": [dict(item) for item in SCHEMA],
        "analysis": dict(ANALYSIS),
        "source": {
            "dataset": TITLE,
            "url": SOURCE_URL,
            "download_url": DOWNLOAD_URL,
            "license": LICENSE,
            "version": entry["version"],
            "retrieved_date": entry["retrieved_date"],
            "retrieval_method": entry["retrieval_method"],
            "raw_path": RAW_CSV_REL,
            "raw_sha256": entry["raw_sha256"],
            "raw_size_bytes": entry["raw_size_bytes"],
            "raw_archive_path": entry["raw_archive_file"],
            "raw_archive_sha256": entry["raw_archive_sha256"],
            "raw_archive_size_bytes": entry["raw_archive_size_bytes"],
            "archive_chain": [dict(item) for item in entry["archive_chain"]],
            "processed_path": PROCESSED_REL,
            "processed_sha256": entry["processed_sha256"],
            "processed_size_bytes": entry["processed_size_bytes"],
            "records": records,
            "columns": columns,
            "citation": CITATION,
            "download_verified": entry["download_verified"],
            "note": SOURCE_NOTE,
        },
    }


def prepare(
    root: str | os.PathLike[str] | None = None,
    raw: str | os.PathLike[str] | None = None,
    *,
    download: bool = False,
    received_date: str | None = None,
    opener: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Prepare Student Performance math files under *root* and return the entry.

    Parameters mirror :func:`prepare_penguins.prepare`; *raw* accepts either
    a zip archive or a semicolon-separated ``student-mat.csv``.
    """

    root_path = (REPO_ROOT if root is None else Path(root)).resolve()
    archive_dest = root_path / RAW_ARCHIVE_REL
    csv_dest = root_path / RAW_CSV_REL
    processed_dest = root_path / PROCESSED_REL

    document = load_sources(root_path)
    existing_entry = find_dataset_entry(document, DATASET_ID)

    downloaded_now = False
    if download:
        # Refuse before any network request if a raw file this download would
        # install/extract has an unknown or different hash.
        guard_existing_file(
            archive_dest,
            EXPECTED_ARCHIVE_SHA256,
            label=f"{LABEL} 原始压缩包",
        )
        guard_existing_file(
            csv_dest,
            EXPECTED_CSV_SHA256,
            label=f"{LABEL} 原始 CSV",
        )
        try:
            outcome = ensure_downloaded(
                DOWNLOAD_URL,
                EXPECTED_ARCHIVE_SHA256,
                archive_dest,
                opener=opener,
                label=f"{LABEL} 原始压缩包",
            )
        except DownloadError as exc:
            print(
                f"[{LABEL}] 警告: {exc}；不会中断本地流程，回退到本地原始文件。",
                file=sys.stderr,
            )
        else:
            downloaded_now = outcome == "downloaded"
            print(f"[{LABEL}] --download: {outcome}（{RAW_ARCHIVE_REL}）")

    if raw is not None:
        source = _load_explicit_source(raw)
    else:
        source = _resolve_default_source(root_path)

    csv_bytes: bytes = source["csv_bytes"]
    archive_bytes: bytes | None = source["archive_bytes"]
    chain: list[dict[str, Any]] = source["chain"]
    archive_used = archive_bytes is not None

    header, rows = parse_delimited(
        csv_bytes, delimiter=";", label=f"{LABEL} 原始 CSV"
    )
    if header != list(SOURCE_COLUMNS):
        raise DataPrepError(
            f"{LABEL}: 原始 student-mat.csv 表头与已知 33 列不一致。\n"
            f"期望列：{';'.join(SOURCE_COLUMNS)}\n实际列：{';'.join(header)}"
        )

    processed_bytes, records, columns = build_processed_csv(header, rows)
    csv_sha = sha256_bytes(csv_bytes)
    processed_sha = sha256_bytes(processed_bytes)
    archive_sha = sha256_bytes(archive_bytes) if archive_bytes is not None else None

    # All validation is complete before anything under data/ is modified.
    archive_rel: str | None = None
    if archive_bytes is not None:
        archive_rel = _archive_destination(archive_bytes, chain)
        install_raw_file(
            root_path / archive_rel,
            archive_bytes,
            label=f"{LABEL} 原始压缩包",
        )
    install_raw_file(csv_dest, csv_bytes, label=f"{LABEL} 原始 CSV")
    atomic_write_bytes(processed_dest, processed_bytes)

    actual_download = downloaded_now and raw is None
    content_matches_existing = bool(
        existing_entry
        and existing_entry.get("raw_sha256") == csv_sha
        and existing_entry.get("raw_archive_sha256") == archive_sha
    )
    retrieval = resolve_retrieval(
        existing=existing_entry,
        content_matches_existing=content_matches_existing,
        downloaded_now=actual_download,
        received_date=received_date,
        local_note=_local_note(archive_used),
        download_note=DOWNLOAD_RETRIEVAL_NOTE,
    )

    entry: dict[str, Any] = {
        "dataset_id": DATASET_ID,
        "title": TITLE,
        "source_url": SOURCE_URL,
        "download_url": DOWNLOAD_URL,
        "download_expected_sha256": EXPECTED_ARCHIVE_SHA256,
        "license": LICENSE,
        "version": _version(records, len(header), archive_used),
        "retrieved_date": retrieval["retrieved_date"],
        "retrieval_method": retrieval["retrieval_method"],
        "retrieval_note": retrieval["retrieval_note"],
        "download_verified": retrieval["download_verified"],
        "raw_file": RAW_CSV_REL,
        "raw_sha256": csv_sha,
        "raw_size_bytes": len(csv_bytes),
        "raw_archive_file": archive_rel,
        "raw_archive_sha256": archive_sha,
        "raw_archive_size_bytes": len(archive_bytes) if archive_bytes is not None else None,
        "archive_chain": [dict(item) for item in chain],
        "processed_file": PROCESSED_REL,
        "processed_sha256": processed_sha,
        "processed_size_bytes": len(processed_bytes),
        "records": records,
        "columns": columns,
        "config": CONFIG_REL,
        "citation": CITATION,
        "preparation": _preparation(archive_used),
    }
    config = build_config(entry)
    finalize_dataset(root_path, entry, config)

    describe_output(
        LABEL,
        raw_rel=RAW_CSV_REL,
        raw_sha=csv_sha,
        raw_bytes=len(csv_bytes),
        raw_columns=len(header),
        processed_rel=PROCESSED_REL,
        processed_sha=processed_sha,
        processed_bytes=len(processed_bytes),
        records=records,
        columns=columns,
        archive_rel=archive_rel,
        archive_sha=archive_sha,
    )
    if archive_rel and chain:
        for item in chain:
            print(
                f"[{LABEL}] archive member: {item['member']} | size={item['size_bytes']} "
                f"sha256={item['sha256']}"
            )
    print(
        f"[{LABEL}] config: {CONFIG_REL} | sources: {SOURCES_REL} | README: {README_REL} | "
        f"retrieved_date={entry['retrieved_date']} method={entry['retrieval_method']}"
    )
    return entry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare UCI Student Performance (student-mat.csv) for DataPrism "
            "from a local zip or semicolon CSV (no network by default)."
        )
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=None,
        help=(
            "local student+performance.zip, nested student.zip, or semicolon "
            "student-mat.csv; read only, never modified"
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="output root directory (default: the repository root)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help=(
            "explicitly download the official zip and verify its SHA-256; "
            "refuses to overwrite existing raw files with different hashes; "
            "network failure falls back to a usable local source"
        ),
    )
    parser.add_argument(
        "--received-date",
        default=None,
        help=(
            "ISO date (YYYY-MM-DD) recorded as local receipt date; "
            "defaults to the existing entry's date or today"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args(argv)
    try:
        prepare(
            root=args.root,
            raw=args.raw,
            download=args.download,
            received_date=args.received_date,
        )
    except DataPrepError as exc:
        print(f"[{LABEL}] 错误: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
