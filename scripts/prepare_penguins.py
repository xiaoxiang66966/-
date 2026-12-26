#!/usr/bin/env python3
"""Prepare the Palmer Penguins (simplified table) dataset for DataPrism.

Local-first workflow::

    python scripts/prepare_penguins.py
    python scripts/prepare_penguins.py --raw path/to/penguins.csv
    python scripts/prepare_penguins.py --root /tmp/root --raw fixture.csv
    python scripts/prepare_penguins.py --download

The script reads the source CSV, copies the untouched source bytes into
``data/raw/penguins.csv``, appends a 1-based ``record_id`` column and writes a
standard UTF-8 comma/LF CSV to ``data/processed/penguins.csv``.  It then
regenerates ``configs/datasets/penguins.json``, ``data/sources.json`` and
``data/README.md`` from the actual bytes.  Default operation never touches the
network; ``--download`` is explicit and optional.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

try:  # running as ``python scripts/prepare_penguins.py``
    from _data_common import (
        README_REL,
        REPO_ROOT,
        SOURCES_REL,
        DataPrepError,
        DownloadError,
        atomic_write_bytes,
        configure_utf8_stdio,
        describe_output,
        ensure_downloaded,
        finalize_dataset,
        find_dataset_entry,
        install_raw_file,
        load_sources,
        parse_delimited,
        read_source_bytes,
        resolve_csv_source,
        resolve_retrieval,
        sha256_bytes,
        build_processed_csv,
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
        atomic_write_bytes,
        configure_utf8_stdio,
        describe_output,
        ensure_downloaded,
        finalize_dataset,
        find_dataset_entry,
        install_raw_file,
        load_sources,
        parse_delimited,
        read_source_bytes,
        resolve_csv_source,
        resolve_retrieval,
        sha256_bytes,
        build_processed_csv,
    )

LABEL = "penguins"
DATASET_ID = "palmer_penguins_simplified"
DISPLAY_NAME = "Palmer Penguins（简化表）"
TITLE = "Palmer Penguins (simplified penguins table)"

RAW_REL = "data/raw/penguins.csv"
PROCESSED_REL = "data/processed/penguins.csv"
CONFIG_REL = "configs/datasets/penguins.json"

SOURCE_URL = "https://allisonhorst.github.io/palmerpenguins/"
DOWNLOAD_URL = (
    "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv"
)
LICENSE = "CC0-1.0"
CITATION = (
    "Horst AM, Hill AP, Gorman KB (2020). palmerpenguins: Palmer Archipelago "
    "(Antarctica) penguin data. R package. doi:10.5281/zenodo.3960218"
)

#: SHA-256 of the original simplified penguins.csv supplied by the user
#: (344 records, 8 columns, LF).  Used to verify local sources and as the
#: expected value for the explicit ``--download`` path.
EXPECTED_RAW_SHA256 = "f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93"
EXPECTED_RAW_SIZE = 15241
KNOWN_RECORDS = 344

#: Original simplified penguins table, in its original column order.
SOURCE_COLUMNS: tuple[str, ...] = (
    "species",
    "island",
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
    "sex",
    "year",
)

SCHEMA: tuple[dict[str, Any], ...] = (
    {"name": "record_id", "kind": "id"},
    {"name": "species", "kind": "categorical"},
    {"name": "island", "kind": "categorical"},
    {"name": "bill_length_mm", "kind": "numeric"},
    {"name": "bill_depth_mm", "kind": "numeric"},
    {"name": "flipper_length_mm", "kind": "numeric"},
    {"name": "body_mass_g", "kind": "numeric"},
    {"name": "sex", "kind": "categorical"},
    {"name": "year", "kind": "ignore"},
)

ANALYSIS: dict[str, Any] = {
    "group_col": "sex",
    "group_a": "male",
    "group_b": "female",
    "value_col": "body_mass_g",
    "stratum_col": "species",
    "iqr_multiplier": 1.5,
    "min_group_n": 5,
    "zero_tolerance": 1e-9,
}

PREPARATION = (
    "读取原始 UTF-8 逗号 CSV；保持记录顺序与全部字段值（包括字符串 NA）不变，"
    "在首列追加从 1 开始的唯一 record_id；以 UTF-8、逗号分隔、LF 换行的 CSV 输出。"
    "不清洗、不填补、不去重；NA 仅由 configs/datasets/penguins.json 的 "
    "csv_options.missing_tokens 显式声明。"
)

LOCAL_RETRIEVAL_NOTE = (
    "原始文件由用户在本地提供；脚本只读并原样复制到 data/raw/penguins.csv，"
    "未修改用户输入文件，本次准备未联网下载。"
)
DOWNLOAD_RETRIEVAL_NOTE = (
    "原始文件由准备脚本以 --download 显式下载；SHA-256 与已知期望一致后写入 "
    "data/raw/penguins.csv。"
)
SOURCE_NOTE = (
    "processed 文件 = 原始简化表追加唯一 record_id 列，未做任何清洗；"
    "NA 由 csv_options.missing_tokens 显式声明为缺失，不修改通用导入器默认行为。"
    "使用的是 palmerpenguins 的简化 penguins 表（8 个源字段），不是原始全量测量表；"
    "原始文件来自用户本地提供，未声称在线下载。"
)


def _version(records: int, source_columns: int) -> str:
    return (
        f"palmerpenguins simplified penguins table: {records} records, "
        f"{source_columns} source columns; supplied as local CSV, "
        "no explicit release/version label in the file"
    )


def _description(records: int, columns: int) -> str:
    return (
        f"Palmer Archipelago 企鹅测量简化表，{records} 条记录、{columns} 列（含 record_id），"
        "保留源数据中的真实缺失值（NA 由专属配置声明）。默认分析：比较雌雄两组体重"
        "（body_mass_g），按物种（species）分层。这是 palmerpenguins 的简化 penguins 表"
        "（8 个源字段），不是全部原始测量字段。"
    )


def _resolve_default_source(root: Path) -> bytes:
    """Use the verified raw file in ``root/data/raw`` (or supply ``--raw``)."""

    data, _ = resolve_csv_source(
        root,
        RAW_REL,
        EXPECTED_RAW_SHA256,
        label=f"{LABEL} 原始 CSV",
    )
    return data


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
        "csv_options": {"encoding": "utf-8", "missing_tokens": ["NA"]},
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
            "raw_path": RAW_REL,
            "raw_sha256": entry["raw_sha256"],
            "raw_size_bytes": entry["raw_size_bytes"],
            "raw_archive_path": None,
            "raw_archive_sha256": None,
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
    """Prepare Penguins files under *root* and return the new sources entry.

    Parameters
    ----------
    root:
        Repository root (or a temporary root for tests).  Defaults to the
        repository containing this script.
    raw:
        Optional local source CSV.  It is read only and never modified.
    download:
        Explicit opt-in to the official URL download; defaults to ``False``.
        Network failure falls back to a usable local source.
    received_date:
        Optional ISO date for ``retrieved_date`` (local receipt date).  When
        omitted, an existing entry's date is preserved for the same raw bytes,
        otherwise today's local date is used.
    opener:
        Injectable urllib-style opener used only by offline tests.
    """

    root_path = (REPO_ROOT if root is None else Path(root)).resolve()
    raw_dest = root_path / RAW_REL
    processed_dest = root_path / PROCESSED_REL

    document = load_sources(root_path)
    existing_entry = find_dataset_entry(document, DATASET_ID)

    downloaded_now = False
    if download:
        try:
            outcome = ensure_downloaded(
                DOWNLOAD_URL,
                EXPECTED_RAW_SHA256,
                raw_dest,
                opener=opener,
                label=f"{LABEL} 原始 CSV",
            )
        except DownloadError as exc:
            print(
                f"[{LABEL}] 警告: {exc}；不会中断本地流程，回退到本地原始文件。",
                file=sys.stderr,
            )
        else:
            downloaded_now = outcome == "downloaded"
            print(f"[{LABEL}] --download: {outcome}（{RAW_REL}）")

    if raw is not None:
        source_bytes = read_source_bytes(raw, label=f"{LABEL} 原始 CSV")
    else:
        source_bytes = _resolve_default_source(root_path)

    header, rows = parse_delimited(
        source_bytes, delimiter=",", label=f"{LABEL} 原始 CSV"
    )
    if header != list(SOURCE_COLUMNS):
        raise DataPrepError(
            f"{LABEL}: 原始 CSV 表头与已知 Palmer Penguins 简化表不一致。\n"
            f"期望列：{','.join(SOURCE_COLUMNS)}\n实际列：{','.join(header)}"
        )

    processed_bytes, records, columns = build_processed_csv(header, rows)
    raw_sha = sha256_bytes(source_bytes)
    processed_sha = sha256_bytes(processed_bytes)

    # All validation is complete before anything under data/ is modified.
    install_raw_file(raw_dest, source_bytes, label=f"{LABEL} 原始 CSV")
    atomic_write_bytes(processed_dest, processed_bytes)

    content_matches_existing = bool(
        existing_entry
        and existing_entry.get("raw_sha256") == raw_sha
        and existing_entry.get("raw_archive_sha256") in (None, "")
    )
    retrieval = resolve_retrieval(
        existing=existing_entry,
        content_matches_existing=content_matches_existing,
        downloaded_now=downloaded_now,
        received_date=received_date,
        local_note=LOCAL_RETRIEVAL_NOTE,
        download_note=DOWNLOAD_RETRIEVAL_NOTE,
    )

    entry: dict[str, Any] = {
        "dataset_id": DATASET_ID,
        "title": TITLE,
        "source_url": SOURCE_URL,
        "download_url": DOWNLOAD_URL,
        "download_expected_sha256": EXPECTED_RAW_SHA256,
        "license": LICENSE,
        "version": _version(records, len(header)),
        "retrieved_date": retrieval["retrieved_date"],
        "retrieval_method": retrieval["retrieval_method"],
        "retrieval_note": retrieval["retrieval_note"],
        "download_verified": retrieval["download_verified"],
        "raw_file": RAW_REL,
        "raw_sha256": raw_sha,
        "raw_size_bytes": len(source_bytes),
        "raw_archive_file": None,
        "raw_archive_sha256": None,
        "raw_archive_size_bytes": None,
        "archive_chain": [],
        "processed_file": PROCESSED_REL,
        "processed_sha256": processed_sha,
        "processed_size_bytes": len(processed_bytes),
        "records": records,
        "columns": columns,
        "config": CONFIG_REL,
        "citation": CITATION,
        "preparation": PREPARATION,
    }
    config = build_config(entry)
    finalize_dataset(root_path, entry, config)

    describe_output(
        LABEL,
        raw_rel=RAW_REL,
        raw_sha=raw_sha,
        raw_bytes=len(source_bytes),
        raw_columns=len(header),
        processed_rel=PROCESSED_REL,
        processed_sha=processed_sha,
        processed_bytes=len(processed_bytes),
        records=records,
        columns=columns,
    )
    print(
        f"[{LABEL}] config: {CONFIG_REL} | sources: {SOURCES_REL} | README: {README_REL} | "
        f"retrieved_date={entry['retrieved_date']} method={entry['retrieval_method']}"
    )
    return entry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare Palmer Penguins for DataPrism from a local raw CSV "
            "(no network by default)."
        )
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=None,
        help="local raw penguins.csv; read only, never modified",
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
            "explicitly download the official CSV and verify its SHA-256; "
            "refuses to overwrite an existing file with a different hash; "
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
