"""Shared helpers for DataPrism's real-dataset preparation scripts.

The module uses only the Python standard library so that the preparation
scripts can run before (or without) the analysis dependencies are installed.
Network access is confined to :func:`download_verified` /
:func:`ensure_downloaded`, which are reached only through the explicit
``--download`` command-line option.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import os
import sys
import tempfile
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]

SOURCES_REL = "data/sources.json"
README_REL = "data/README.md"

SOURCE_ORDER: tuple[str, ...] = (
    "palmer_penguins_simplified",
    "uci_student_mat",
)

DISPLAY_NAMES: dict[str, str] = {
    "palmer_penguins_simplified": "Palmer Penguins（简化表）",
    "uci_student_mat": "UCI Student Performance（数学）",
}

ADULT_OPTIONAL: dict[str, Any] = {
    "dataset_id": "uci_adult",
    "title": "UCI Adult",
    "source_url": "https://archive.ics.uci.edu/dataset/2/adult",
    "status": "optional_not_included",
    "included": False,
    "verified": False,
    "note": (
        "可选数据集，第一版未纳入数据准备、演示入口或评测；"
        "本交付未下载、未验证，也不声称已支持。"
    ),
}

DEFAULT_TIMEOUT_SECONDS = 30.0


class DataPrepError(RuntimeError):
    """Base error for recoverable data-preparation failures."""


class DownloadError(DataPrepError):
    """Network/HTTP failure while explicitly downloading a source file."""


class HashMismatchError(DataPrepError):
    """A SHA-256 check failed or an existing raw file would be overwritten."""


def configure_utf8_stdio() -> None:
    """Emit UTF-8 logs even when stdout/stderr are redirected on Windows.

    Python falls back to the legacy ANSI code page for redirected streams;
    this project's status and error messages are Chinese/UTF-8.  Reconfiguring
    only happens in the CLI entry points, never at import time.
    """

    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            continue


# --------------------------------------------------------------------------- #
# Hashing and atomic writes
# --------------------------------------------------------------------------- #


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 of *data*."""

    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Return the lowercase hexadecimal SHA-256 of a file, read in chunks."""

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> None:
    """Atomically replace *path* with *data* (same-directory temp + os.replace)."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=".tmp-" + target.name + "-", dir=str(target.parent)
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, target)
    except BaseException:
        with contextlib.suppress(OSError):
            temp_path.unlink()
        raise


def write_text_lf(path: str | os.PathLike[str], text: str) -> None:
    """Write UTF-8 text with LF newlines only, atomically."""

    normalised = text.replace("\r\n", "\n").replace("\r", "\n")
    atomic_write_bytes(path, normalised.encode("utf-8"))


def write_json_lf(path: str | os.PathLike[str], payload: Any) -> None:
    """Write pretty, UTF-8, LF-only JSON (no BOM), atomically."""

    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    write_text_lf(path, text)


def read_json_file(path: str | os.PathLike[str]) -> Any:
    """Read a UTF-8 JSON document with a clear error message."""

    target = Path(path)
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DataPrepError(f"找不到 JSON 文件：{target}") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataPrepError(f"无法读取 JSON 文件 {target}：{exc}") from exc


# --------------------------------------------------------------------------- #
# CSV parsing / building
# --------------------------------------------------------------------------- #


def decode_utf8(data: bytes, *, label: str) -> str:
    """Decode UTF-8 (tolerating a BOM); reject invalid bytes and NULs clearly."""

    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DataPrepError(
            f"{label}: 不是合法的 UTF-8 文件（{exc}）。准备脚本不猜测编码，"
            "请先用原始编码确认并转为 UTF-8 再重试。"
        ) from exc
    if "\x00" in text:
        raise DataPrepError(f"{label}: 包含 NUL 字符，不能作为文本 CSV 处理。")
    return text


def validate_source_header(header: Sequence[str], *, label: str) -> None:
    """Reject empty/duplicate header names and an existing ``record_id``."""

    if not header:
        raise DataPrepError(f"{label}: 缺少表头。")
    seen: set[str] = set()
    for index, name in enumerate(header, start=1):
        if name is None or name == "" or name.strip() == "":
            raise DataPrepError(f"{label}: 第 {index} 列列名为空或仅空白。")
        if name in seen:
            raise DataPrepError(f"{label}: 表头存在重复列名 {name!r}。")
        seen.add(name)
        if name == "record_id":
            raise DataPrepError(
                f"{label}: 输入已包含 record_id 列；准备脚本必须追加唯一 record_id，"
                "不能重复。"
            )


def parse_delimited(
    data: bytes, *, delimiter: str, label: str
) -> tuple[list[str], list[list[str]]]:
    """Parse UTF-8 delimited text into ``(header, rows)`` without altering values.

    Standard CSV quoting (double quotes, doubled quote escaping, embedded
    delimiters/newlines) is honoured.  Syntactic quotes are removed by the
    parser; the parsed field values are what get written to the processed
    file.  Every record must have exactly the header's width.
    """

    text = decode_utf8(data, label=label)
    stream = io.StringIO(text, newline="")
    reader = csv.reader(
        stream,
        delimiter=delimiter,
        quotechar='"',
        doublequote=True,
        strict=True,
    )
    records: list[list[str]] = []
    try:
        for record in reader:
            records.append(record)
    except csv.Error as exc:
        raise DataPrepError(
            f"{label}: 无法按分隔符 {delimiter!r} 解析 CSV（约第 {reader.line_num} 行）：{exc}"
        ) from exc
    if not records:
        raise DataPrepError(f"{label}: 文件为空，缺少表头与数据。")
    header = records[0]
    rows = records[1:]
    validate_source_header(header, label=label)
    if not rows:
        raise DataPrepError(f"{label}: 只有表头，没有数据记录。")
    for index, row in enumerate(rows, start=1):
        if not row:
            raise DataPrepError(
                f"{label}: 第 {index} 条数据记录为空行；准备脚本不会静默跳过原始记录。"
            )
        if len(row) != len(header):
            raise DataPrepError(
                f"{label}: 第 {index} 条数据记录有 {len(row)} 个字段，"
                f"与表头的 {len(header)} 列不一致。"
            )
    return header, rows


def build_processed_csv(
    header: Sequence[str], rows: Sequence[Sequence[str]]
) -> tuple[bytes, int, int]:
    """Return ``(utf8_lf_bytes, records, columns)`` with ``record_id`` first.

    The original field values and order are preserved verbatim; only a
    1-based, append-only record identifier is prepended.  Output is UTF-8
    (no BOM), comma separated, LF terminated, with minimal quoting.
    """

    header_list = list(header)
    validate_source_header(header_list, label="processed CSV")
    output = io.StringIO(newline="")
    writer = csv.writer(
        output,
        delimiter=",",
        quotechar='"',
        doublequote=True,
        quoting=csv.QUOTE_MINIMAL,
        lineterminator="\n",
    )
    writer.writerow(["record_id", *header_list])
    for index, row in enumerate(rows, start=1):
        if len(row) != len(header_list):
            raise DataPrepError(
                f"第 {index} 条数据记录有 {len(row)} 个字段，与表头的 "
                f"{len(header_list)} 列不一致。"
            )
        writer.writerow([str(index), *row])
    data = output.getvalue().encode("utf-8")
    return data, len(rows), len(header_list) + 1


def parse_processed_csv(data: bytes, *, label: str = "processed CSV") -> tuple[list[str], list[list[str]]]:
    """Parse a processed comma CSV for verification/tests."""

    return parse_delimited(data, delimiter=",", label=label)


# --------------------------------------------------------------------------- #
# Raw source handling
# --------------------------------------------------------------------------- #


def read_source_bytes(path: str | os.PathLike[str], *, label: str) -> bytes:
    """Read a local source file without modifying it."""

    source = Path(path)
    if not source.exists():
        raise DataPrepError(f"{label}: 找不到原始文件：{source}")
    if not source.is_file():
        raise DataPrepError(f"{label}: 原始路径不是文件：{source}")
    try:
        return source.read_bytes()
    except OSError as exc:
        raise DataPrepError(f"{label}: 无法读取原始文件 {source}：{exc}") from exc


def install_raw_file(
    dest: str | os.PathLike[str], data: bytes, *, label: str
) -> str:
    """Place original bytes under ``data/raw``; return ``written``/``unchanged``.

    A stale raw file (for example the old CRLF copy) is explicitly replaced
    by the verified real source, with a notice showing both hashes.  This is
    deliberately different from the download path, which refuses to replace
    a file whose hash differs from the expected download hash.
    """

    target = Path(dest)
    new_sha = sha256_bytes(data)
    if target.exists():
        current_sha = sha256_file(target)
        if current_sha == new_sha:
            return "unchanged"
        print(
            f"[data-prep] 注意: {target} 原有 SHA-256 {current_sha} 与真实源不一致，"
            f"按已校验的本地原始源覆盖为 {new_sha}。",
            file=sys.stderr,
        )
    atomic_write_bytes(target, data)
    return "written"


def resolve_csv_source(
    root: Path,
    raw_rel: str,
    expected_sha256: str,
    *,
    label: str,
    fallback_paths: Iterable[Path] = (),
) -> tuple[bytes, Path]:
    """Resolve a known local CSV: prefer matching raw, else optional fallbacks.

    Existing files whose hash is neither the expected known hash are never
    silently used; the caller is told to supply the real source with ``--raw``.
    """

    candidates: list[Path] = [root / raw_rel, *fallback_paths]
    mismatches: list[str] = []
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if not candidate.is_file():
            continue
        actual = sha256_file(candidate)
        if actual == expected_sha256.lower():
            return candidate.read_bytes(), candidate
        mismatches.append(f"{candidate}（SHA-256 {actual}）")
    if mismatches:
        raise HashMismatchError(
            f"{label}: 已有本地原始文件与已知期望 SHA-256 {expected_sha256} 不一致："
            + "；".join(mismatches)
            + "。请用 --raw 指向真实原始文件；未写入或覆盖任何文件。"
        )
    raise DataPrepError(
        f"{label}: 找不到可用的本地原始文件。已查找："
        + "、".join(str(c) for c in seen)
        + "。请用 --raw 指向本地原始文件，或显式追加 --download。"
    )


# --------------------------------------------------------------------------- #
# Optional, explicit download
# --------------------------------------------------------------------------- #


def _default_opener(request: urllib.request.Request, timeout: float) -> Any:
    return urllib.request.urlopen(request, timeout=timeout)


def download_verified(
    url: str,
    expected_sha256: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    opener: Callable[..., Any] | None = None,
    label: str = "download",
) -> bytes:
    """Download *url* and return bytes only if their SHA-256 matches expected.

    ``opener`` is injectable so that offline tests can exercise both the
    success and failure paths without touching the network.  No file is
    written here.
    """

    fetch = opener or _default_opener
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "DataPrism-data-prep/0.1 (+local course project)"},
    )
    try:
        with fetch(request, timeout=timeout) as response:
            data = response.read()
    except Exception as exc:  # network, HTTP, TLS or malformed fake response
        raise DownloadError(f"{label}: 下载失败（{url}）：{exc}") from exc
    if not isinstance(data, (bytes, bytearray)):
        raise DownloadError(f"{label}: 下载响应不是字节内容。")
    payload = bytes(data)
    actual = sha256_bytes(payload)
    working = expected_sha256.strip().lower()
    if actual != working:
        raise HashMismatchError(
            f"{label}: 下载内容 SHA-256 与期望不一致（期望 {working}，实际 {actual}）；"
            "未写入任何文件。"
        )
    return payload


def ensure_downloaded(
    url: str,
    expected_sha256: str,
    dest: str | os.PathLike[str],
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    opener: Callable[..., Any] | None = None,
    label: str = "download",
) -> str:
    """Download into *dest* only when it is absent or already hash-verified.

    Returns ``"downloaded"`` after a fresh verified download or
    ``"existing_verified"`` when the destination already has the expected
    hash.  If *dest* exists with any other hash, a :class:`HashMismatchError`
    is raised **before** any network request is attempted.
    """

    target = Path(dest)
    working = expected_sha256.strip().lower()
    if target.exists():
        if not target.is_file():
            raise HashMismatchError(f"{label}: 目标路径不是普通文件：{target}；拒绝覆盖。")
        actual = sha256_file(target)
        if actual == working:
            return "existing_verified"
        raise HashMismatchError(
            f"{label}: 已存在 {target}，SHA-256 为 {actual}，与已知期望 {working} 不同；"
            "拒绝覆盖未知或不同版本的文件，未发起下载。"
        )
    payload = download_verified(
        url,
        working,
        timeout=timeout,
        opener=opener,
        label=label,
    )
    atomic_write_bytes(target, payload)
    return "downloaded"


def guard_existing_file(
    path: str | os.PathLike[str], expected_sha256: str, *, label: str
) -> None:
    """Refuse a download when a related raw file exists with another hash."""

    target = Path(path)
    if not target.exists():
        return
    if not target.is_file():
        raise HashMismatchError(f"{label}: 路径不是普通文件：{target}；拒绝覆盖。")
    actual = sha256_file(target)
    if actual != expected_sha256.strip().lower():
        raise HashMismatchError(
            f"{label}: 已存在 {target}，SHA-256 为 {actual}，与已知期望 "
            f"{expected_sha256} 不同；拒绝覆盖未知或不同版本的文件，未发起下载。"
        )


# --------------------------------------------------------------------------- #
# Retrieval provenance (truthful, deterministic)
# --------------------------------------------------------------------------- #


def normalise_date(value: str | None) -> str | None:
    """Validate an optional ISO ``YYYY-MM-DD`` date string."""

    if value is None:
        return None
    try:
        parsed = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise DataPrepError(f"--received-date 需要 ISO 日期 YYYY-MM-DD，收到 {value!r}。") from exc
    if parsed.isoformat() != value:
        raise DataPrepError(f"--received-date 需要规范 ISO 日期 YYYY-MM-DD，收到 {value!r}。")
    return value


def resolve_retrieval(
    *,
    existing: dict[str, Any] | None,
    content_matches_existing: bool,
    downloaded_now: bool,
    received_date: str | None,
    local_note: str,
    download_note: str,
) -> dict[str, Any]:
    """Choose truthful provenance fields without fabricating download dates.

    * A fresh verified ``--download`` records today's date and marks the
      download as verified.
    * Re-running on the same raw bytes preserves the earlier ``retrieved_date``
      and retrieval method, making repeated runs byte-for-byte deterministic
      and avoiding a local delivery being relabelled as a download.
    * Otherwise the local, user-supplied file is recorded; ``retrieved_date``
      is the local receipt date (today unless ``--received-date`` is given).
    """

    explicit_date = normalise_date(received_date)
    if downloaded_now:
        return {
            "retrieved_date": explicit_date or date.today().isoformat(),
            "retrieval_method": "explicit_download_sha256_verified",
            "retrieval_note": download_note,
            "download_verified": True,
        }
    if existing and content_matches_existing and existing.get("retrieval_method"):
        method = str(existing["retrieval_method"])
        is_download = bool(existing.get("download_verified", False)) or method == "explicit_download_sha256_verified"
        return {
            "retrieved_date": explicit_date
            or str(existing.get("retrieved_date") or date.today().isoformat()),
            "retrieval_method": method,
            "retrieval_note": str(
                existing.get("retrieval_note")
                or (download_note if is_download else local_note)
            ),
            "download_verified": bool(existing.get("download_verified", False)),
        }
    return {
        "retrieved_date": explicit_date or date.today().isoformat(),
        "retrieval_method": "local_user_supplied_file",
        "retrieval_note": local_note,
        "download_verified": False,
    }


# --------------------------------------------------------------------------- #
# sources.json / README bookkeeping
# --------------------------------------------------------------------------- #


def load_sources(root: str | os.PathLike[str]) -> dict[str, Any]:
    """Load ``data/sources.json``; return an empty skeleton when absent."""

    path = Path(root) / SOURCES_REL
    if not path.exists():
        return {
            "schema_version": 1,
            "datasets": [],
            "optional_not_included": [dict(ADULT_OPTIONAL)],
        }
    document = read_json_file(path)
    if not isinstance(document, dict) or not isinstance(document.get("datasets", []), list):
        raise DataPrepError(f"{path} 结构不符合预期：需要带 datasets 数组的 JSON 对象。")
    return document


def find_dataset_entry(
    document: dict[str, Any] | None, dataset_id: str
) -> dict[str, Any] | None:
    """Return this dataset's existing sources entry, if any."""

    if not document:
        return None
    for entry in document.get("datasets", []):
        if isinstance(entry, dict) and entry.get("dataset_id") == dataset_id:
            return entry
    return None


def _entry_files_consistent(root: Path, entry: dict[str, Any]) -> bool:
    """True only when every file hash recorded by another entry still holds."""

    try:
        for file_key, hash_key in (
            ("raw_file", "raw_sha256"),
            ("processed_file", "processed_sha256"),
        ):
            rel = entry.get(file_key)
            expected = entry.get(hash_key)
            if not isinstance(rel, str) or not isinstance(expected, str):
                return False
            path = root / rel
            if not path.is_file() or sha256_file(path) != expected:
                return False
        archive_rel = entry.get("raw_archive_file")
        if archive_rel:
            archive_hash = entry.get("raw_archive_sha256")
            if not isinstance(archive_hash, str):
                return False
            archive_path = root / str(archive_rel)
            if not archive_path.is_file() or sha256_file(archive_path) != archive_hash:
                return False
        return True
    except OSError:
        return False


def _ordered_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def key(pair: tuple[int, dict[str, Any]]) -> tuple[int, str]:
        position, entry = pair
        dataset_id = str(entry.get("dataset_id", ""))
        if dataset_id in SOURCE_ORDER:
            return (SOURCE_ORDER.index(dataset_id), "")
        return (len(SOURCE_ORDER), dataset_id)

    return [entry for _, entry in sorted(enumerate(entries), key=key)]


def finalize_dataset(
    root: str | os.PathLike[str],
    entry: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Merge one dataset entry, write its config, ``sources.json`` and README.

    Other dataset entries are kept only while their recorded file hashes
    still match disk, so a half-regenerated directory cannot advertise stale
    hashes.  All three writes are atomic (temp file + ``os.replace``).
    """

    root_path = Path(root)
    document = load_sources(root_path)
    dataset_id = str(entry["dataset_id"])
    kept: list[dict[str, Any]] = []
    for other in document.get("datasets", []):
        if not isinstance(other, dict):
            continue
        other_id = other.get("dataset_id")
        if other_id == dataset_id:
            continue
        if _entry_files_consistent(root_path, other):
            kept.append(other)
    kept.append(entry)
    new_document = {
        "schema_version": 1,
        "datasets": _ordered_entries(kept),
        "optional_not_included": [dict(ADULT_OPTIONAL)],
    }
    write_json_lf(root_path / str(entry["config"]), config)
    write_json_lf(root_path / SOURCES_REL, new_document)
    write_text_lf(root_path / README_REL, render_readme(new_document))
    return new_document


# --------------------------------------------------------------------------- #
# README rendering (generated from the actual sources document)
# --------------------------------------------------------------------------- #


def _fmt_bytes(value: Any) -> str:
    return f"{value:,} bytes" if isinstance(value, int) else "大小未记录"


def _fmt_date(value: Any) -> str:
    return str(value) if value else "未记录"


def render_readme(document: dict[str, Any]) -> str:
    """Render ``data/README.md`` from verified source records (LF, UTF-8)."""

    entries = [e for e in document.get("datasets", []) if isinstance(e, dict)]
    lines: list[str] = []
    add = lines.append

    add("# data/ 目录说明")
    add("")
    add("本目录保存 DataPrism 的真实数据准备产物（`raw/`、`processed/`、`sources.json`、本文件），")
    add("以及分开维护的合成演示数据（`demo/`）与人工污染副本（`injected/`）。真实数据均为公开发布的")
    add("研究/课程数据集，不包含真实个人隐私数据；合成演示数据由 `scripts/generate_demo_data.py`")
    add("使用固定种子 42 生成，人工污染副本由 `scripts/inject_quality_issues.py` 生成，")
    add("二者均不代表真实采集过程。")
    add("")
    add("## 来源与下载声明")
    add("")
    dates = sorted({str(e["retrieved_date"]) for e in entries if e.get("retrieved_date")})
    date_text = "、".join(dates) if dates else "未记录"
    local_entries = [e for e in entries if e.get("retrieval_method") == "local_user_supplied_file"]
    downloaded_entries = [
        e for e in entries if e.get("retrieval_method") == "explicit_download_sha256_verified"
    ]
    if entries and not downloaded_entries:
        add(f"- 本交付中已准备数据集的原始文件均由**用户在本地提供**（接收日期：{date_text}）。")
        add("  `retrieved_date` 是本地接收日期，**不是在线下载日期**；准备脚本在本次交付中没有联网下载。")
    elif downloaded_entries and not local_entries:
        add(f"- 本交付中已准备数据集的原始文件由 `--download` 显式下载并经 SHA-256 校验后写入。")
        add(f"  下载/接收日期：{date_text}。")
    elif entries:
        add(f"- 部分数据集原始文件由用户本地提供，部分由 `--download` 显式下载并校验；")
        add(f"  具体以各数据集来源记录和 `data/sources.json` 为准（接收日期：{date_text}）。")
    else:
        add("- 当前尚无已准备的数据集；请运行准备脚本。")
    add("- 原始来源文件已按字节保存在 `data/raw/`；如需从外部原件重建，可用 `--raw PATH`")
    add("  指定本地原始文件（Penguins CSV，或内含 `student.zip` → `student-mat.csv` 的")
    add("  Student Performance 压缩包/分号 CSV）。准备脚本只读取输入文件，不修改它们。")
    add("- 准备脚本的 `--download` 是**显式可选**操作，默认关闭，应用启动与测试都不访问网络。")
    add("  官方下载 URL 与期望 SHA-256 记录在 `data/sources.json` 与本文档；")
    if downloaded_entries:
        add("  本次来源记录包含经 SHA-256 校验的显式下载，详见各数据集的 `retrieval_method` /")
        add("  `download_verified`；未执行下载的数据集不作在线下载声明。")
    else:
        add("  **本交付未联网验证在线下载路径**，本地来源记录的 `download_verified` 为 `false`。")
    add("")
    add("## 目录结构")
    add("")
    add("- `raw/`：第三方原始来源文件，逐字节保留（不修改、不清洗、不转换）。")
    add("- `processed/`：由 `scripts/prepare_penguins.py`、`scripts/prepare_students.py`")
    add("  从 `raw/` 重新生成的标准 UTF-8 逗号 CSV（LF 换行），可供 DataPrism 加载/上传。")
    add("- `sources.json`：机器可读的来源、版本、接收日期、许可、引用与 SHA-256 记录。")
    add("- `demo/`、`injected/`：合成演示数据与人工污染副本（由其他脚本生成），不属于本准备流程。")
    add("- `README.md`：本文件，由准备脚本根据实际生成的文件哈希重新渲染。")
    add("")
    add("## 当前已准备的数据集")
    add("")
    if entries:
        add("| 数据集 | 记录数 | 列数 | 许可 | 原始文件 SHA-256 | 处理后文件 SHA-256 |")
        add("| --- | ---: | ---: | --- | --- | --- |")
        for entry in entries:
            add(
                f"| {DISPLAY_NAMES.get(str(entry.get('dataset_id')), entry.get('title', '数据集'))} "
                f"| {entry.get('records')} | {entry.get('columns')} "
                f"| {entry.get('license', '未记录')} "
                f"| `{entry.get('raw_sha256', '未记录')}` "
                f"| `{entry.get('processed_sha256', '未记录')}` |"
            )
        add("")
        add("列数包含追加的 `record_id` 列（即源列数 + 1）。")
    else:
        add("（暂无；运行准备脚本后会在此列出。）")
    add("")
    add("## 数据集详情")
    add("")
    for entry in entries:
        dataset_id = str(entry.get("dataset_id", ""))
        display = DISPLAY_NAMES.get(dataset_id, str(entry.get("title", dataset_id)))
        add(f"### {display}")
        add("")
        add(f"- 数据集 ID：`{dataset_id}`")
        add(f"- 来源页面：<{entry.get('source_url', '')}>")
        add(f"- 许可：{entry.get('license', '未记录')}。项目代码的 MIT 许可**不覆盖**第三方数据；")
        add("  再分发时请保留引用与许可说明，具体以来源页面为准。")
        add(f"- 版本说明：{entry.get('version', '未记录')}")
        add(
            f"- 接收日期：{_fmt_date(entry.get('retrieved_date'))}；"
            f"`retrieval_method = {entry.get('retrieval_method', '未记录')}`；"
            f"`download_verified = {str(bool(entry.get('download_verified'))).lower()}`"
        )
        add(f"- 获取说明：{entry.get('retrieval_note', '未记录')}")
        add(f"- 引用：{entry.get('citation', '未记录')}")
        add(
            f"- 原始文件：`{entry.get('raw_file', '')}`"
            f"（{_fmt_bytes(entry.get('raw_size_bytes'))}，SHA-256 `{entry.get('raw_sha256', '')}`）"
        )
        archive_file = entry.get("raw_archive_file")
        if archive_file:
            add(
                f"- 原始压缩包：`{archive_file}`"
                f"（{_fmt_bytes(entry.get('raw_archive_size_bytes'))}，"
                f"SHA-256 `{entry.get('raw_archive_sha256', '')}`）"
            )
            chain = entry.get("archive_chain") or []
            if chain:
                add("  - 内存中解压的原始成员链（中间压缩包不另落盘）：")
                for item in chain:
                    add(
                        f"    - `{item.get('member', '')}`："
                        f"{_fmt_bytes(item.get('size_bytes'))}，"
                        f"SHA-256 `{item.get('sha256', '')}`"
                    )
        add(
            f"- 处理后文件：`{entry.get('processed_file', '')}`"
            f"（{_fmt_bytes(entry.get('processed_size_bytes'))}，"
            f"SHA-256 `{entry.get('processed_sha256', '')}`）"
        )
        add(f"- 字段配置：`{entry.get('config', '')}`")
        add(f"- 转换说明：{entry.get('preparation', '')}")
        add("")
    add("## 转换与不提前清洗的约定")
    add("")
    add("1. **原样保留**：两个准备脚本只读原始文件；`data/raw/` 中的文件是用户所给源文件的原字节")
    add("   （Student 的 `student-mat.csv` 是从 `student+performance.zip` → `student.zip` 在内存中")
    add("   原样取出的成员字节）。不修改用户输入文件，不对缺失、异常值、重复记录或零分做任何清洗。")
    add("2. **record_id**：处理后在首列追加从 1 开始、按原始记录顺序递增的唯一 `record_id`；")
    add("   其余字段名、顺序和值保持原样。`record_id` 仅用于追溯及污染实验中的整行复制，")
    add("   不是官方学生编号，也不等同于通用导入器按最终输入记录重新分配的 `row_id`。")
    add("3. **Penguins 的 `NA`**：`data/processed/penguins.csv` 中的 `NA` 仍是字符串，不提前转空或删除；")
    add("   `configs/datasets/penguins.json` 的 `csv_options.missing_tokens` 显式声明 `[\"NA\"]`，")
    add("   由导入器在体检阶段按缺失处理，不改变通用导入器的默认行为。`year` 为 `ignore`；")
    add("   `sex`/`species`/`island` 为类别；四项体型测量为数值。")
    add("4. **Student 的分号转逗号**：原始 `student-mat.csv` 以分号分隔并大量使用双引号；")
    add("   脚本按标准 CSV 语法（分号分隔、双引号转义）解析后重写为 UTF-8 逗号 CSV，")
    add("   解析后的字段值不变（例如 `\"GP\"` 写成 `GP`，带引号的数字写成数字）。只使用")
    add("   `student-mat.csv`，不拼接 `student-por.csv`；`G3` 的零分是合法成绩，全部保留。")
    add("   `school`、`address` 等代码字段为类别；`G1`/`G2`/`G3` 为数值且范围 0–20；")
    add("   其他有序量表字段按数值类型，并附 UCI 数据说明中的取值范围；范围仅用于质量检查提示，")
    add("   不在准备阶段删除或改写任何数值。")
    add("5. **输出格式**：`data/processed/` 均为 UTF-8（无 BOM）、逗号分隔、LF 换行、首行表头，")
    add("   不含索引列，可由 `pandas.read_csv` 读取。")
    add("6. **确定性**：相同原始字节与接收日期下重复运行，脚本输出（raw/processed/config/")
    add("   sources/README）字节一致；脚本先校验并构造全部内容，再用临时文件 + `os.replace` 原子写入。")
    add("")
    add("## 复现方法")
    add("")
    add("在仓库根目录、已按 README 安装 Python 3.11 依赖后运行：")
    add("")
    add("```powershell")
    add(".\\.venv\\Scripts\\python.exe scripts\\prepare_penguins.py")
    add(".\\.venv\\Scripts\\python.exe scripts\\prepare_students.py")
    add("```")
    add("")
    add("- 默认只使用本地文件，**不访问网络**。默认来源优先使用 `data/raw/` 中 SHA-256 与已知")
    add("  期望一致的原始文件；若 `data/raw/` 缺失，请用 `--raw PATH` 指定本地原始文件。若 `data/raw/`")
    add("  已有文件哈希与期望不一致，脚本不会静默沿用，而会要求用 `--raw` 提供真实原件。")
    add("- `--raw PATH`：指定本地原始文件。Penguins 为逗号 CSV；Student 可为分号 CSV，也可为")
    add("  压缩包（`student+performance.zip`、其中的 `student.zip`，或直接含 `student-mat.csv` 的 zip）。")
    add("  脚本只读该文件，不修改输入文件。")
    add("- `--root ROOT`：把输出根目录改到指定位置，用于临时目录中的小型 fixture 测试")
    add("  （默认是仓库根）；不会改动 `--raw` 指向的输入文件。")
    add("- 重复运行是幂等的：相同原始字节与接收日期得到相同输出；脚本会打印实际 SHA-256、")
    add("  记录数与列数。")
    add("- 自动化测试（不依赖网络；使用临时小型 fixture 与仓库现有原始文件校验）：")
    add("")
    add("```powershell")
    add(".\\.venv\\Scripts\\python.exe -m pytest tests\\test_preparation.py -q")
    add("```")
    add("")
    add("## 显式可选的在线下载（本交付未验证）")
    add("")
    add("`--download` 是唯一会访问网络的入口，默认关闭，应用启动与测试都不依赖网络：")
    add("")
    add("- 下载前若目标 `data/raw/` 文件已存在且 SHA-256 与已知期望不同，立即拒绝覆盖（不发送网络请求）；")
    add("- 下载内容先校验 SHA-256，一致后才原子写入；不一致则不写入任何文件；")
    add("- 网络失败不影响本地流程：若仍有可用的本地原始文件（含 `--raw`），脚本打印警告后继续；")
    add("  没有可用本地文件时以非零状态明确失败。")
    add("")
    add("| 数据集 | 下载 URL | 期望 SHA-256 |")
    add("| --- | --- | --- |")
    for entry in entries:
        add(
            f"| {DISPLAY_NAMES.get(str(entry.get('dataset_id')), entry.get('title', '数据集'))} "
            f"| <{entry.get('download_url', '')}> | `{entry.get('download_expected_sha256', '')}` |"
        )
    add("")
    add("上表的期望值来自已知官方来源信息及本地接收文件的实测 SHA-256；")
    if downloaded_entries:
        add("**本次来源记录中包含经 SHA-256 校验的显式下载**；未执行下载的数据集，其 URL 与")
        add("`--download` 路径仍未验证。")
    else:
        add("**本次交付没有运行真实联网下载**，因此这些下载 URL 与 `--download` 路径未经验证。")
    add("离线测试只以注入的假 opener 验证哈希校验与不覆盖未知哈希等逻辑。")
    add("")
    add("## 许可与引用")
    add("")
    add("- 项目代码采用 MIT 许可证；该许可证**不覆盖** `data/raw/` 与 `data/processed/` 中的第三方数据。")
    for entry in entries:
        display = DISPLAY_NAMES.get(str(entry.get("dataset_id")), str(entry.get("title", "")))
        add(f"- **{display}**：{entry.get('license', '未记录')}。{entry.get('citation', '')}")
        add(f"  来源：<{entry.get('source_url', '')}>")
    add("- 许可以来源页面为准；再分发时请保留相应署名与许可说明。`data/sources.json` 保存机器可读版本。")
    add("")
    add("## 未纳入、未验证与使用限制")
    add("")
    add("- **Adult**：UCI Adult 为可选扩展，第一版**未纳入**数据准备、UI 或评测；本交付**未下载、未验证**，")
    add("  仅作为可选条目列在 `data/sources.json` 的 `optional_not_included` 中。")
    if downloaded_entries:
        add("- **在线下载路径**：本次来源记录中由 `--download` 获取的文件已通过 SHA-256 校验；")
        add("  其他下载 URL、其他时间的可用性及未执行下载的数据集仍未验证。")
    else:
        add("- **在线下载路径未验证**：本交付的原始文件来自用户本地提供；")
        add("  未运行真实联网的 `--download`，下载 URL 与期望 SHA-256 已记录，但不声称已联网验证。")
    add("- **不保证方向反转**：真实数据用于真实缺失值演示与污染实验；是否出现方向变化只由实际运行结果决定。")
    add("- **“参考数据”不是绝对真值**：`data/processed/student_mat.csv` 只是未注入人工错误的版本，")
    add("  不代表现实世界绝对准确无偏。")
    add("- **不做提前清洗**：原始缺失、异常值、重复行、类型错误等留给通用导入器与方案阶段识别处理；")
    add("  本目录不把 `NA` 置空，不删除零分，不去重，不填补。")
    add("")
    add("## 相关文件")
    add("")
    add("- `scripts/prepare_penguins.py`、`scripts/prepare_students.py`、`scripts/_data_common.py`")
    add("- `configs/datasets/penguins.json`、`configs/datasets/student_mat.json`")
    add("- `data/sources.json`、`data/README.md`")
    add("- `tests/test_preparation.py`（不联网；临时小型 fixture + 仓库文件校验）")
    add("")
    return "\n".join(lines)


def describe_output(
    label: str,
    *,
    raw_rel: str,
    raw_sha: str,
    raw_bytes: int,
    raw_columns: int,
    processed_rel: str,
    processed_sha: str,
    processed_bytes: int,
    records: int,
    columns: int,
    archive_rel: str | None = None,
    archive_sha: str | None = None,
) -> None:
    """Print the actual hashes/counts of the files that were just written."""

    print(
        f"[{label}] raw: {raw_rel} | records={records} source_columns={raw_columns} "
        f"size={raw_bytes} sha256={raw_sha}"
    )
    if archive_rel and archive_sha:
        print(f"[{label}] raw archive: {archive_rel} | sha256={archive_sha}")
    print(
        f"[{label}] processed: {processed_rel} | records={records} columns={columns} "
        f"size={processed_bytes} sha256={processed_sha}"
    )
