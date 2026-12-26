"""CSV loading with encoding detection, limits and raw-header validation.

The loader is deliberately independent of pandas' header auto-renaming: the
original header record is parsed first and checked (empty / duplicate names)
before any DataFrame is built.  ``raw_df`` keeps the original cell strings
except for missing-value normalisation (blank strings and configured missing
tokens become ``pd.NA``).  ``row_id`` is the generated index: 1-based record
number after the CSV header, not a physical text line number.
"""
from __future__ import annotations

import codecs
import csv
import hashlib
import io as _io
import re

import pandas as pd

from .models import CsvOptions, DatasetValidationError, LoadedDataset

__all__ = ["load_csv"]

_RESERVED_INDEX_COLUMN = "row_id"
_AUTO_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "gb18030")
_UTF8_BOM = codecs.BOM_UTF8
_UTF16_UTF32_BOMS: tuple[bytes, ...] = (
    codecs.BOM_UTF32_LE,
    codecs.BOM_UTF32_BE,
    codecs.BOM_UTF16_LE,
    codecs.BOM_UTF16_BE,
)

_ENCODING_ALIASES: dict[str, str] = {
    "utf-8-sig": "utf-8-sig",
    "utf8-sig": "utf-8-sig",
    "utf-8-bom": "utf-8-sig",
    "utf8-bom": "utf-8-sig",
    "utf-8 bom": "utf-8-sig",
    "utf8 bom": "utf-8-sig",
    "utf-8": "utf-8",
    "utf8": "utf-8",
    "gb18030": "gb18030",
    "gb-18030": "gb18030",
    "gbk": "gb18030",
    "gb2312": "gb18030",
}


def _normalise_encoding_label(label: str) -> str:
    """Return a canonical codec name for a user supplied encoding label."""
    key = re.sub(r"\s+", " ", label.strip().lower().replace("_", "-"))
    if key in _ENCODING_ALIASES:
        return _ENCODING_ALIASES[key]
    try:
        info = codecs.lookup(key)
    except LookupError:
        raise DatasetValidationError(
            f"不支持的编码「{label}」。请选择 UTF-8 BOM、UTF-8 或 GB18030。"
        ) from None
    return info.name


def _validate_options(options: CsvOptions) -> tuple[set[str], int, int, int]:
    """Validate option values and return normalised limits / missing tokens."""
    if not isinstance(options, CsvOptions):
        raise DatasetValidationError("options 必须是 CsvOptions 实例。")

    limits: list[int] = []
    for field_name in ("max_bytes", "max_rows", "max_columns"):
        value = getattr(options, field_name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise DatasetValidationError(
                f"CsvOptions.{field_name} 必须是正整数，当前值为 {value!r}。"
            )
        limits.append(value)

    raw_tokens = options.missing_tokens
    if raw_tokens is None:
        tokens: set[str] = set()
    elif isinstance(raw_tokens, str):
        # A single token is tolerated instead of iterating over characters.
        tokens = {raw_tokens.strip()} if raw_tokens.strip() else set()
    else:
        try:
            token_list = list(raw_tokens)
        except TypeError:
            raise DatasetValidationError(
                "CsvOptions.missing_tokens 必须是字符串序列。"
            ) from None
        tokens = set()
        for token in token_list:
            if not isinstance(token, str):
                raise DatasetValidationError(
                    "CsvOptions.missing_tokens 只能包含字符串。"
                )
            cleaned = token.strip()
            if cleaned:
                tokens.add(cleaned)

    return tokens, limits[0], limits[1], limits[2]


def _decode_content(raw: bytes, encoding: str | None) -> tuple[str, str]:
    """Decode ``raw`` and return ``(text, effective_encoding)``.

    Automatic mode follows the documented order: UTF-8 BOM -> UTF-8 -> GB18030.
    A manual encoding is used as chosen; a UTF-8 BOM is still stripped when the
    user selects plain UTF-8 so the BOM never becomes part of the first header.
    """
    manual: str | None = None
    if encoding is not None:
        if not isinstance(encoding, str):
            raise DatasetValidationError("options.encoding 必须是字符串或 None。")
        if encoding.strip():
            manual = _normalise_encoding_label(encoding)

    if manual is not None:
        effective = manual
        if manual == "utf-8" and raw.startswith(_UTF8_BOM):
            effective = "utf-8-sig"
        try:
            text = raw.decode(effective)
        except (UnicodeDecodeError, LookupError):
            raise DatasetValidationError(
                f"无法使用所选编码「{manual}」解码 CSV 文件。"
                "请确认文件实际编码，或改选 UTF-8 BOM / UTF-8 / GB18030。"
            ) from None
        if not isinstance(text, str):
            raise DatasetValidationError(
                f"所选编码「{manual}」不是文本编码，无法读取 CSV。"
            )
        return text, effective

    if raw.startswith(_UTF8_BOM):
        try:
            return raw.decode("utf-8-sig"), "utf-8-sig"
        except UnicodeDecodeError:
            raise DatasetValidationError(
                "文件以 UTF-8 BOM 开头，但内容不是有效的 UTF-8 编码。"
                "请确认文件是否损坏，或手动选择正确编码后重试。"
            ) from None

    if raw.startswith(_UTF16_UTF32_BOMS):
        raise DatasetValidationError(
            "文件看起来是 UTF-16/UTF-32 编码，但当前仅支持 UTF-8 BOM、UTF-8 与 "
            "GB18030。请先将文件转换为受支持的编码。"
        )

    for candidate in ("utf-8", "gb18030"):
        try:
            text = raw.decode(candidate)
        except UnicodeDecodeError:
            continue
        return text, candidate

    raise DatasetValidationError(
        "无法识别文件编码：已依次尝试 UTF-8 BOM、UTF-8、GB18030 均失败。"
        "请确认文件是否为文本 CSV，或手动选择正确编码。"
    )


def _display_bytes(limit: int) -> str:
    if limit >= 1024 * 1024 and limit % (1024 * 1024) == 0:
        return f"{limit // (1024 * 1024)} MiB"
    if limit >= 1024 and limit % 1024 == 0:
        return f"{limit // 1024} KiB"
    return f"{limit} 字节"


def _check_header(
    raw_header: list[str],
    max_columns: int,
) -> list[str]:
    """Validate the original header record and return raw column names.

    Empty / duplicate checks use the trimmed header text, but the returned
    column names keep the user's original header text untouched (apart from the
    BOM already removed by decoding).  A lone ``" a "`` therefore stays
    ``" a "`` while ``" a "`` together with ``"a"`` is rejected as duplicate.
    """
    if len(raw_header) > max_columns:
        raise DatasetValidationError(
            f"表头包含 {len(raw_header)} 列，超过上限 {max_columns} 列，已拒绝导入。"
        )

    validated: list[str] = []
    for index, cell in enumerate(raw_header):
        name = cell.lstrip("\ufeff") if index == 0 else cell
        validated.append(name.strip())

    empty_positions = [
        str(index) for index, name in enumerate(validated, start=1) if name == ""
    ]
    if empty_positions:
        raise DatasetValidationError(
            "原始表头存在空列名（第 "
            + "、".join(empty_positions)
            + " 列）。请为每个字段提供非空名称后重新上传。"
        )

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(validated, start=1):
        positions.setdefault(name, []).append(index)
    duplicates = [
        (name, indexes) for name, indexes in positions.items() if len(indexes) > 1
    ]
    if duplicates:
        detail = "；".join(
            f"「{name}」（第 {'、'.join(str(i) for i in indexes)} 列）"
            for name, indexes in duplicates
        )
        raise DatasetValidationError(
            f"原始表头存在重复列名：{detail}。请为每个字段使用唯一名称后重新上传。"
        )

    if _RESERVED_INDEX_COLUMN in validated:
        raise DatasetValidationError(
            "原始表头包含保留列名「row_id」：row_id 是 DataPrism 自动生成的记录索引名"
            "（从 1 开始，不属于原始字段），不能作为普通数据列。请重命名该列后重新上传。"
        )

    return list(raw_header)


def _load_records(
    text: str,
    missing_tokens: set[str],
    max_rows: int,
    max_columns: int,
) -> tuple[list[str], list[list[object]]]:
    """Parse decoded CSV text into a validated header and column-wise records."""
    reader = csv.reader(
        _io.StringIO(text, newline=""),
        delimiter=",",
        quotechar='"',
        doublequote=True,
        skipinitialspace=False,
        strict=True,
    )

    header: list[str] | None = None
    columns: list[list[object]] | None = None
    record_count = 0

    try:
        for row in reader:
            # A physically empty line yields [] and is ignored; it is not a
            # record and does not consume a row_id.
            if not row:
                continue

            if header is None:
                raw_header = list(row)
                if raw_header and raw_header[0].startswith("\ufeff"):
                    raw_header[0] = raw_header[0].lstrip("\ufeff")
                header = _check_header(raw_header, max_columns)
                columns = [[] for _ in header]
                continue

            # Tolerate whitespace-only separator lines in multi-column files.
            # In a single-column file such a line is a (missing) data value and
            # therefore remains a record.
            if len(row) == 1 and row[0].strip() == "" and len(header) > 1:
                continue

            record_count += 1
            if record_count > max_rows:
                raise DatasetValidationError(
                    f"数据记录数超过上限 {max_rows} 行（在读取第 {record_count} 条"
                    f"数据记录时停止），已拒绝导入。"
                )
            if len(row) != len(header):
                raise DatasetValidationError(
                    f"CSV 解析失败：第 {record_count} 条数据记录"
                    f"（物理第 {reader.line_num} 行）有 {len(row)} 个字段，"
                    f"与表头 {len(header)} 列不一致。请检查逗号、引号是否成对，"
                    "或单元格内是否含有未加引号的逗号/换行。"
                )

            for index, cell in enumerate(row):
                stripped = cell.strip()
                if stripped == "" or stripped in missing_tokens:
                    columns[index].append(pd.NA)
                else:
                    columns[index].append(cell)
    except csv.Error as exc:
        raise DatasetValidationError(
            f"CSV 解析失败（物理第 {reader.line_num} 行附近）：{exc}。"
            "请检查引号是否成对、是否含有非法字符。"
        ) from None

    if header is None or columns is None:
        raise DatasetValidationError(
            "CSV 文件为空：没有找到表头。请上传至少包含表头和一条数据记录的 CSV。"
        )
    if record_count == 0:
        raise DatasetValidationError(
            "CSV 文件只有表头、没有数据记录，无法进行分析。请至少提供一条数据记录。"
        )
    return header, columns


def load_csv(
    content: bytes,
    filename: str,
    options: CsvOptions = CsvOptions(),
) -> LoadedDataset:
    """Load CSV bytes into a :class:`LoadedDataset`.

    Parameters
    ----------
    content:
        Raw file bytes.  The SHA-256 fingerprint is computed on these bytes.
    filename:
        Original upload name, kept for display/traceability only.
    options:
        Encoding, missing tokens and size limits.

    Raises
    ------
    DatasetValidationError
        For unreadable/empty files, unsupported encodings, limit violations,
        blank or duplicate raw headers, malformed CSV or a header-only file.
    """
    if isinstance(content, str) or not isinstance(content, (bytes, bytearray, memoryview)):
        raise DatasetValidationError(
            "CSV 内容必须是 bytes（原始文件字节），不能是 str 或其他类型。"
        )
    raw = bytes(content)

    missing_tokens, max_bytes, max_rows, max_columns = _validate_options(options)

    if len(raw) > max_bytes:
        raise DatasetValidationError(
            f"文件大小 {len(raw)} 字节超过上限 {max_bytes} 字节"
            f"（{_display_bytes(max_bytes)}），已拒绝导入。"
        )
    if not raw:
        raise DatasetValidationError(
            "CSV 文件为空（0 字节），无法读取表头和数据记录。"
        )

    text, effective_encoding = _decode_content(raw, options.encoding)

    if "\x00" in text:
        raise DatasetValidationError(
            "CSV 内容包含空字节（NUL），不是受支持的文本 CSV，或所选择的编码不正确。"
        )
    # Decoders such as utf-8-sig already remove a leading BOM; be defensive for
    # manually selected codecs that leave it behind.
    if text.startswith("\ufeff"):
        text = text.lstrip("\ufeff")
    if not text.strip():
        raise DatasetValidationError(
            "CSV 文件为空或仅包含空白字符，没有可读取的表头。"
        )

    header, columns = _load_records(text, missing_tokens, max_rows, max_columns)

    data = {name: columns[index] for index, name in enumerate(header)}
    raw_df = pd.DataFrame(data, columns=header, dtype=object)
    raw_df.index = pd.Index(
        range(1, len(raw_df) + 1), name=_RESERVED_INDEX_COLUMN, dtype="int64"
    )

    digest = hashlib.sha256(raw).hexdigest()
    return LoadedDataset(
        filename=filename if isinstance(filename, str) else str(filename),
        sha256=digest,
        encoding=effective_encoding,
        raw_df=raw_df,
    )
