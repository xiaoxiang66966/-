"""CSV 导入：编码探测、限额校验、原始表头检查、解析与缺失归一化。

设计要点：
- 先按原始表头记录校验（空列名 / 去空白后重名 / 保留列名 ``row_id``），
  再交给 pandas 建表，不依赖 pandas 自动改名。
- ``raw_df`` 保留原始字符串（仅把空白和配置的缺失标记归一为 ``pd.NA``），
  索引是从 1 开始的 ``int64`` ``row_id``，按逻辑记录编号而非物理行号。
- 所有可预期的失败统一抛出 :class:`DatasetValidationError`。
"""
from __future__ import annotations

import codecs
import csv
import hashlib
import io
from typing import NamedTuple

import pandas as pd

from .models import CsvOptions, DatasetValidationError, LoadedDataset

__all__ = ["load_csv"]

_ROW_ID = "row_id"
_UTF8_BOM = codecs.BOM_UTF8
_WIDE_BOMS = (
    codecs.BOM_UTF32_LE,
    codecs.BOM_UTF32_BE,
    codecs.BOM_UTF16_LE,
    codecs.BOM_UTF16_BE,
)

# 用户可见的编码标签 -> 实际解码用的 Python 编码名。
_CODEC_ALIASES = {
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
_GB_FAMILY = frozenset({"gbk", "gb2312", "gb18030", "cp936"})


class _Settings(NamedTuple):
    missing: frozenset[str]
    max_bytes: int
    max_rows: int
    max_columns: int


def _parse_missing_tokens(raw: object) -> frozenset[str]:
    """把 missing_tokens 归一为去首尾空白后的非空标记集合。"""
    if raw is None:
        return frozenset()
    if isinstance(raw, str):
        raw = (raw,)
    try:
        items = list(raw)  # type: ignore[arg-type]
    except TypeError:
        raise DatasetValidationError(
            "CsvOptions.missing_tokens 必须是字符串序列。"
        ) from None
    tokens: set[str] = set()
    for item in items:
        if not isinstance(item, str):
            raise DatasetValidationError(
                "CsvOptions.missing_tokens 只能包含字符串。"
            )
        token = item.strip()
        if token:
            tokens.add(token)
    return frozenset(tokens)


def _parse_options(options: object) -> _Settings:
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
    return _Settings(
        missing=_parse_missing_tokens(options.missing_tokens),
        max_bytes=limits[0],
        max_rows=limits[1],
        max_columns=limits[2],
    )


def _format_size(limit: int) -> str:
    for unit, size in (("MiB", 1024 * 1024), ("KiB", 1024)):
        if limit >= size and limit % size == 0:
            return f"{limit // size} {unit}"
    return f"{limit} 字节"


def _codec_for_label(label: str) -> str:
    """把用户传入的编码标签解析成 Python 编码名。"""
    key = " ".join(label.strip().lower().split())
    for candidate in (key, key.replace("_", "-")):
        if candidate in _CODEC_ALIASES:
            return _CODEC_ALIASES[candidate]
    try:
        info = codecs.lookup(label.strip())
    except LookupError:
        raise DatasetValidationError(
            f"不支持的编码「{label}」。请选择 UTF-8 BOM、UTF-8 或 GB18030。"
        ) from None
    resolved = info.name.lower()
    if resolved in _GB_FAMILY:
        return "gb18030"
    return resolved


def _decode(raw: bytes, encoding: object) -> tuple[str, str]:
    """解码原始字节，返回 (文本, 实际使用的编码名)。"""
    if encoding is not None and not isinstance(encoding, str):
        raise DatasetValidationError("options.encoding 必须是字符串或 None。")

    if raw.startswith(_WIDE_BOMS):
        raise DatasetValidationError(
            "文件是 UTF-16/UTF-32 编码，但当前仅支持 UTF-8 BOM、UTF-8 与 GB18030。"
            "请先将文件转换为受支持的编码。"
        )

    manual: str | None = None
    if isinstance(encoding, str) and encoding.strip():
        manual = _codec_for_label(encoding)

    if manual is not None:
        effective = manual
        if manual == "utf-8" and raw.startswith(_UTF8_BOM):
            effective = "utf-8-sig"
        try:
            text = raw.decode(effective)
        except (UnicodeError, LookupError):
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

    for candidate in ("utf-8", "gb18030"):
        try:
            return raw.decode(candidate), candidate
        except UnicodeDecodeError:
            continue
    raise DatasetValidationError(
        "无法识别文件编码：已依次尝试 UTF-8 BOM、UTF-8、GB18030 均失败。"
        "请确认文件是否为文本 CSV，或手动选择正确编码。"
    )


def _validate_header(cells: list[str], max_columns: int) -> list[str]:
    """校验原始表头，返回去掉 BOM 但保留首尾空白的列名列表。"""
    if len(cells) > max_columns:
        raise DatasetValidationError(
            f"原始表头包含 {len(cells)} 列，超过上限 {max_columns} 列，已拒绝导入。"
        )

    names = list(cells)
    names[0] = names[0].lstrip("\ufeff")
    trimmed = [name.strip() for name in names]

    blank = [str(pos) for pos, name in enumerate(trimmed, start=1) if name == ""]
    if blank:
        raise DatasetValidationError(
            "原始表头存在空列名（第 " + "、".join(blank) + " 列）。"
            "请为每个字段提供非空名称后重新上传。"
        )

    positions: dict[str, list[int]] = {}
    for pos, name in enumerate(trimmed, start=1):
        positions.setdefault(name, []).append(pos)
    repeated = [(name, idx) for name, idx in positions.items() if len(idx) > 1]
    if repeated:
        detail = "；".join(
            f"「{name}」（第 {'、'.join(str(i) for i in idx)} 列）"
            for name, idx in repeated
        )
        raise DatasetValidationError(
            f"原始表头存在重复列名：{detail}。请为每个字段使用唯一名称后重新上传。"
        )

    if _ROW_ID in trimmed:
        raise DatasetValidationError(
            "原始表头包含保留列名「row_id」：row_id 是 DataPrism 自动生成的记录索引"
            "（从 1 开始，不属于原始字段），不能作为普通数据列。请重命名该列后重新上传。"
        )
    return names


def _parse_table(text: str, settings: _Settings) -> tuple[list[str], list[list[object]]]:
    """解析已解码文本，返回 (表头, 按列组织的单元格)。"""
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=",",
        quotechar='"',
        doublequote=True,
        skipinitialspace=False,
        strict=True,
    )
    header: list[str] | None = None
    columns: list[list[object]] = []
    record_count = 0

    try:
        for cells in reader:
            # 物理空行：不构成记录，也不消耗 row_id。
            if not cells:
                continue

            if header is None:
                header = _validate_header(list(cells), settings.max_columns)
                columns = [[] for _ in header]
                continue

            # 多列文件中的纯空白分隔行忽略；单列文件中它是一条缺失记录。
            if len(header) > 1 and len(cells) == 1 and cells[0].strip() == "":
                continue

            record_count += 1
            if record_count > settings.max_rows:
                raise DatasetValidationError(
                    f"数据记录数超过上限 {settings.max_rows} 行（在读取第 {record_count} 条"
                    f"数据记录时停止），已拒绝导入。"
                )
            if len(cells) != len(header):
                raise DatasetValidationError(
                    f"CSV 解析失败：第 {record_count} 条数据记录"
                    f"（物理第 {reader.line_num} 行）有 {len(cells)} 个字段，"
                    f"与表头 {len(header)} 列不一致。请检查逗号、引号是否成对，"
                    "或单元格内是否含有未加引号的逗号/换行。"
                )

            for pos, cell in enumerate(cells):
                stripped = cell.strip()
                if stripped == "" or stripped in settings.missing:
                    columns[pos].append(pd.NA)
                else:
                    columns[pos].append(cell)
    except csv.Error as exc:
        raise DatasetValidationError(
            f"CSV 解析失败（物理第 {reader.line_num} 行附近）：{exc}。"
            "请检查引号是否成对、是否含有非法字符。"
        ) from None

    if header is None:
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
    """把 CSV 原始字节载入为 :class:`LoadedDataset`。

    ``content`` 只接受 bytes / bytearray / memoryview；SHA-256 基于原始字节计算。
    所有输入校验失败都抛出 :class:`DatasetValidationError`。
    """
    if isinstance(content, str) or not isinstance(
        content, (bytes, bytearray, memoryview)
    ):
        raise DatasetValidationError(
            "CSV 内容必须是 bytes（原始文件字节），不能是 str 或其他类型。"
        )
    raw = bytes(content)
    settings = _parse_options(options)

    if len(raw) > settings.max_bytes:
        raise DatasetValidationError(
            f"文件大小 {len(raw)} 字节超过上限 {settings.max_bytes} 字节"
            f"（{_format_size(settings.max_bytes)}），已拒绝导入。"
        )
    if not raw:
        raise DatasetValidationError(
            "CSV 文件为空（0 字节），无法读取表头和数据记录。"
        )

    text, effective_encoding = _decode(raw, options.encoding)
    if "\x00" in text:
        raise DatasetValidationError(
            "CSV 内容包含空字节（NUL），不是受支持的文本 CSV，或所选择的编码不正确。"
        )
    text = text.lstrip("\ufeff")
    if not text.strip():
        raise DatasetValidationError(
            "CSV 文件为空或仅包含空白字符，没有可读取的表头。"
        )

    header, columns = _parse_table(text, settings)

    raw_df = pd.DataFrame(
        {name: values for name, values in zip(header, columns)},
        columns=header,
        dtype=object,
    )
    raw_df.index = pd.Index(
        range(1, len(raw_df) + 1), name=_ROW_ID, dtype="int64"
    )

    return LoadedDataset(
        filename=filename if isinstance(filename, str) else str(filename),
        sha256=hashlib.sha256(raw).hexdigest(),
        encoding=effective_encoding,
        raw_df=raw_df,
    )
