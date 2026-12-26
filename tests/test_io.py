"""dataprism.io.load_csv 的契约测试。

按行为分组：输入与结果结构、编码、表头、CSV 语法、限额。
只断言公开契约（返回值、异常类型与关键文案），不依赖内部实现细节。
"""
from __future__ import annotations

import hashlib
import unittest

import pandas as pd

from dataprism.io import __all__ as io_all
from dataprism.io import load_csv
from dataprism.models import CsvOptions, DatasetValidationError, LoadedDataset


def _load(content, filename="sample.csv", **options):
    """调用 load_csv 的便捷封装；options 为空时使用默认 CsvOptions。"""
    return load_csv(content, filename, CsvOptions(**options))


def _raises(content, **options):
    """断言调用抛出 DatasetValidationError，返回异常对象。"""
    try:
        _load(content, **options)
    except DatasetValidationError as exc:
        return exc
    raise AssertionError(f"expected DatasetValidationError for {content!r}")


class PublicContractTests(unittest.TestCase):
    def test_module_exports_only_load_csv(self):
        self.assertEqual(io_all, ["load_csv"])

    def test_basic_load_returns_loaded_dataset_with_expected_fields(self):
        content = b"group,score,note\nA,10,hello\nB,20, world \n"
        loaded = _load(content, filename="scores.csv")

        self.assertIsInstance(loaded, LoadedDataset)
        self.assertEqual(loaded.filename, "scores.csv")
        self.assertEqual(loaded.encoding, "utf-8")
        self.assertEqual(loaded.sha256, hashlib.sha256(content).hexdigest())
        self.assertEqual(len(loaded.sha256), 64)

        df = loaded.raw_df
        self.assertEqual(df.columns.tolist(), ["group", "score", "note"])
        self.assertEqual(df["group"].tolist(), ["A", "B"])
        self.assertEqual(df["score"].tolist(), ["10", "20"])
        self.assertEqual(df["note"].tolist(), ["hello", " world "])
        self.assertTrue(all(dtype == object for dtype in df.dtypes))

    def test_row_id_index_is_generated_one_based_int64(self):
        loaded = _load(b"a,b\n1,2\n3,4\n5,6\n")
        df = loaded.raw_df
        self.assertNotIn("row_id", df.columns)
        self.assertEqual(df.index.name, "row_id")
        self.assertEqual(df.index.tolist(), [1, 2, 3])
        self.assertEqual(str(df.index.dtype), "int64")
        self.assertEqual(df.loc[1, "a"], "1")
        self.assertEqual(df.loc[3, "b"], "6")

    def test_numeric_looking_cells_and_leading_zeros_stay_strings(self):
        loaded = _load(b"id,value,flag\n001,10,1.50\n010,20,007\n")
        df = loaded.raw_df
        self.assertEqual(df["id"].tolist(), ["001", "010"])
        self.assertEqual(df["value"].tolist(), ["10", "20"])
        self.assertEqual(df["flag"].tolist(), ["1.50", "007"])
        for column in df.columns:
            self.assertIsInstance(df.loc[1, column], str)

    def test_filename_is_kept_and_coerced_to_str(self):
        self.assertEqual(_load(b"a\n1\n", filename="中文名.csv").filename, "中文名.csv")
        self.assertEqual(_load(b"a\n1\n", filename=123).filename, "123")

    def test_sha256_covers_original_bytes_including_bom(self):
        payload = "名称,分数\n甲,1\n".encode("utf-8")
        content = b"\xef\xbb\xbf" + payload
        loaded = _load(content)
        self.assertEqual(loaded.sha256, hashlib.sha256(content).hexdigest())

    def test_bytes_like_variants_are_accepted(self):
        content = b"a,b\n1,2\n"
        for variant in (content, bytearray(content), memoryview(content)):
            with self.subTest(variant=type(variant).__name__):
                loaded = _load(variant)
                self.assertEqual(loaded.sha256, hashlib.sha256(content).hexdigest())
                self.assertEqual(loaded.raw_df["b"].tolist(), ["2"])

    def test_non_bytes_content_is_rejected(self):
        for bad in ("a,b\n1,2\n", None, 123, ["a"], {"a": 1}):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(DatasetValidationError) as ctx:
                    load_csv(bad, "x.csv")  # type: ignore[arg-type]
                self.assertIn("字节", str(ctx.exception))


class MissingValueTests(unittest.TestCase):
    def test_blank_and_whitespace_only_cells_become_pd_na(self):
        content = (
            b"name,note,score\n"
            b"A,,10\n"
            b"B,   ,20\n"
            b'E,"",30\n'
        )
        df = _load(content).raw_df
        for row_id in (1, 2, 3):
            self.assertIs(df.loc[row_id, "note"], pd.NA)
        self.assertEqual(df["score"].tolist(), ["10", "20", "30"])

    def test_na_is_not_missing_by_default(self):
        df = _load(b"name,note\nA,NA\nB, NA \nC,na\nD,N/A\n").raw_df
        self.assertEqual(df.loc[1, "note"], "NA")
        self.assertEqual(df.loc[2, "note"], " NA ")
        self.assertEqual(df.loc[3, "note"], "na")
        self.assertEqual(df.loc[4, "note"], "N/A")

    def test_other_cells_keep_original_text_with_spaces(self):
        df = _load(b'name,score\n" D ", 40 \n').raw_df
        self.assertEqual(df.loc[1, "name"], " D ")
        self.assertEqual(df.loc[1, "score"], " 40 ")

    def test_configured_missing_tokens_are_trimmed_and_matched_exactly(self):
        content = (
            "name,note,score\n"
            "A,?,10\n"
            "B, NA ,20\n"
            "C,na,30\n"
            "D,N/A,40\n"
            "E,??,50\n"
            "F,  ?,60\n"
        ).encode("utf-8")
        df = _load(content, missing_tokens=(" NA ", "?")).raw_df

        for row_id in (1, 2, 6):
            self.assertIs(df.loc[row_id, "note"], pd.NA)
        self.assertEqual(df.loc[3, "note"], "na")
        self.assertEqual(df.loc[4, "note"], "N/A")
        self.assertEqual(df.loc[5, "note"], "??")
        # 未命中的单元格不被改写。
        self.assertEqual(df.loc[3, "score"], "30")

    def test_blank_is_always_missing_even_with_custom_tokens(self):
        df = _load(b"a,b\n,1\n2, \n", missing_tokens=("X",)).raw_df
        self.assertIs(df.loc[1, "a"], pd.NA)
        self.assertIs(df.loc[2, "b"], pd.NA)


class EncodingTests(unittest.TestCase):
    def test_auto_prefers_utf8_bom_then_utf8_then_gb18030(self):
        payload = "姓名,成绩\n张三,90\n".encode("utf-8")
        bom = _load(b"\xef\xbb\xbf" + payload)
        self.assertEqual(bom.encoding, "utf-8-sig")
        self.assertEqual(bom.raw_df.columns.tolist(), ["姓名", "成绩"])
        self.assertEqual(bom.raw_df.loc[1, "姓名"], "张三")

        plain = _load(payload)
        self.assertEqual(plain.encoding, "utf-8")
        self.assertEqual(plain.raw_df.loc[1, "成绩"], "90")

        gb = _load("姓名,成绩\n张三,90\n李四,85\n".encode("gb18030"))
        self.assertEqual(gb.encoding, "gb18030")
        self.assertEqual(gb.raw_df["姓名"].tolist(), ["张三", "李四"])

    def test_manual_utf8_on_bom_file_strips_bom(self):
        content = b"\xef\xbb\xbfname,score\nA,1\n"
        loaded = _load(content, encoding="utf-8")
        self.assertEqual(loaded.encoding, "utf-8-sig")
        self.assertEqual(loaded.raw_df.columns.tolist(), ["name", "score"])

    def test_manual_utf8_sig_without_bom_still_loads(self):
        loaded = _load(b"name,score\nA,1\n", encoding="utf-8-sig")
        self.assertEqual(loaded.encoding, "utf-8-sig")
        self.assertEqual(loaded.raw_df.columns.tolist(), ["name", "score"])

    def test_manual_encoding_is_case_insensitive_and_strips_spaces(self):
        content = "姓名,成绩\n张三,90\n".encode("gb18030")
        for label in ("GB18030", " gb18030 ", "gbk", "GBK", "gb2312"):
            with self.subTest(label=label):
                loaded = _load(content, encoding=label)
                self.assertEqual(loaded.encoding, "gb18030")
                self.assertEqual(loaded.raw_df.columns.tolist(), ["姓名", "成绩"])
                self.assertEqual(loaded.raw_df.loc[1, "成绩"], "90")

    def test_manual_utf8_on_gb18030_bytes_reports_encoding_error(self):
        content = "姓名,成绩\n张三,90\n".encode("gb18030")
        exc = _raises(content, encoding="utf-8")
        message = str(exc)
        self.assertIn("编码", message)
        self.assertIn("utf-8", message)

    def test_unknown_encoding_is_rejected(self):
        exc = _raises(b"a,b\n1,2\n", encoding="not-a-real-codec")
        self.assertIn("编码", str(exc))

    def test_undecodable_bytes_fail_auto_detection(self):
        for content in (b"a,b\n1,\xff\xff\n", b"a,b\n1,\x81\n"):
            with self.subTest(content=content):
                exc = _raises(content)
                self.assertIn("编码", str(exc))

    def test_utf16_and_utf32_boms_are_rejected(self):
        cases = {
            "utf-16": "a,b\n1,2\n".encode("utf-16"),
            "utf-16-le bom": b"\xff\xfe" + "a,b\n1,2\n".encode("utf-16-le"),
            "utf-16-be bom": b"\xfe\xff" + "a,b\n1,2\n".encode("utf-16-be"),
            "utf-32": "a,b\n1,2\n".encode("utf-32"),
        }
        for label, content in cases.items():
            with self.subTest(label=label):
                exc = _raises(content)
                self.assertIn("编码", str(exc))

    def test_nul_byte_is_rejected(self):
        exc = _raises(b"a,b\n1,\x00\n")
        self.assertIn("空", str(exc))


class HeaderTests(unittest.TestCase):
    def test_empty_column_names_are_rejected(self):
        cases = {
            "leading": b",b\n1,2\n",
            "trailing": b"a,\n1,2\n",
            "middle": b"a,,c\n1,2,3\n",
            "whitespace only name": b"a,  \n1,2\n",
            "only whitespace header": b"   \n1\n",
        }
        for label, content in cases.items():
            with self.subTest(label=label):
                exc = _raises(content)
                self.assertIn("空列名", str(exc))

    def test_duplicate_headers_are_rejected(self):
        for content in (b"a,a\n1,2\n", b"a,b,a\n1,2,3\n", b"row_id,row_id\n1,2\n"):
            with self.subTest(content=content):
                exc = _raises(content)
                self.assertIn("重复列名", str(exc))
        self.assertIn("a", str(_raises(b"a,a\n1,2\n")))

    def test_duplicate_detection_uses_trimmed_text_but_keeps_original_names(self):
        for content in (b" a ,a\n1,2\n", b"a, a \n1,2\n"):
            with self.subTest(content=content):
                self.assertIn("重复列名", str(_raises(content)))

        loaded = _load(b" a , b \n1,2\n")
        self.assertEqual(loaded.raw_df.columns.tolist(), [" a ", " b "])
        self.assertEqual(loaded.raw_df.loc[1, " a "], "1")
        self.assertEqual(loaded.raw_df.loc[1, " b "], "2")

    def test_header_names_are_case_sensitive(self):
        loaded = _load(b"a,A\n1,2\n")
        self.assertEqual(loaded.raw_df.columns.tolist(), ["a", "A"])

    def test_reserved_row_id_column_is_rejected(self):
        for content in (b"row_id,score\n1,10\n", b"score, row_id \n10,1\n"):
            with self.subTest(content=content):
                message = str(_raises(content))
                self.assertIn("row_id", message)
                self.assertIn("保留列名", message)
                self.assertIn("索引", message)

    def test_empty_blank_only_and_header_only_files_are_rejected(self):
        cases = {
            "zero bytes": b"",
            "newlines only": b"\n\n",
            "spaces only": b"   \n  \n",
            "bom only": b"\xef\xbb\xbf",
            "header only": b"a,b\n",
            "header plus blank lines": b"a,b\n\n\n",
        }
        for label, content in cases.items():
            with self.subTest(label=label):
                message = str(_raises(content))
                self.assertTrue("空" in message or "表头" in message, message)


class CsvSyntaxTests(unittest.TestCase):
    def test_quoted_commas_newlines_and_doubled_quotes(self):
        content = (
            "name,note,score\n"
            'Alice,"hello, world",10\n'
            'Bob,"line1\nline2",20\n'
            'Carol,"said ""hi""",30\n'
        ).encode("utf-8")
        df = _load(content).raw_df

        self.assertEqual(len(df), 3)
        self.assertEqual(df.index.tolist(), [1, 2, 3])
        self.assertEqual(df.loc[1, "note"], "hello, world")
        self.assertEqual(df.loc[2, "note"], "line1\nline2")
        self.assertEqual(df.loc[3, "note"], 'said "hi"')
        self.assertEqual(df["score"].tolist(), ["10", "20", "30"])

    def test_crlf_and_quoted_newlines_stay_inside_one_record(self):
        content = (
            'name,note\r\n'
            'A,"line1\r\nline2"\r\n'
            'B,"first\n\nthird"\r\n'
            'C,plain\r\n'
        ).encode("utf-8")
        df = _load(content).raw_df
        self.assertEqual(df.index.tolist(), [1, 2, 3])
        self.assertEqual(df.loc[1, "note"], "line1\r\nline2")
        self.assertEqual(df.loc[2, "note"], "first\n\nthird")
        self.assertEqual(df.loc[3, "note"], "plain")

    def test_physical_blank_lines_are_ignored_and_do_not_consume_row_ids(self):
        content = b"a,b\n1,2\n\n3,4\n   \n\n5,6\n"
        df = _load(content).raw_df
        self.assertEqual(df.index.tolist(), [1, 2, 3])
        self.assertEqual(df["a"].tolist(), ["1", "3", "5"])
        self.assertEqual(df["b"].tolist(), ["2", "4", "6"])

    def test_leading_blank_lines_before_header_are_ignored(self):
        df = _load(b"\n\na,b\n1,2\n").raw_df
        self.assertEqual(df.columns.tolist(), ["a", "b"])
        self.assertEqual(df.index.tolist(), [1])
        self.assertEqual(df.loc[1, "a"], "1")

    def test_single_column_whitespace_line_is_a_missing_record(self):
        df = _load(b"name\nAlice\n   \nBob\n").raw_df
        self.assertEqual(df.index.tolist(), [1, 2, 3])
        self.assertEqual(df.loc[1, "name"], "Alice")
        self.assertIs(df.loc[2, "name"], pd.NA)
        self.assertEqual(df.loc[3, "name"], "Bob")

    def test_unterminated_quote_is_a_parse_failure(self):
        exc = _raises(b'a,b\n"unterminated,2\n')
        self.assertIn("CSV 解析失败", str(exc))

    def test_quote_followed_by_text_is_a_parse_failure(self):
        for content in (b'a,b\n1,"x"y\n', b'a,b\n1,"x" \n'):
            with self.subTest(content=content):
                exc = _raises(content)
                self.assertIn("CSV 解析失败", str(exc))

    def test_field_count_mismatch_is_a_parse_failure(self):
        for content in (b"a,b\n1,2,3\n", b"a,b\n1\n", b"a,b\n1,2\n3\n"):
            with self.subTest(content=content):
                message = str(_raises(content))
                self.assertIn("CSV 解析失败", message)
                self.assertIn("字段", message)


class LimitTests(unittest.TestCase):
    def test_csv_options_defaults(self):
        options = CsvOptions()
        self.assertIsNone(options.encoding)
        self.assertEqual(options.missing_tokens, ())
        self.assertEqual(options.max_bytes, 20 * 1024 * 1024)
        self.assertEqual(options.max_rows, 100_000)
        self.assertEqual(options.max_columns, 100)

    def test_byte_limit_is_inclusive(self):
        content = b"a,b\n1,2\n"
        self.assertEqual(
            len(_load(content, max_bytes=len(content)).raw_df), 1
        )
        exc = _raises(content, max_bytes=len(content) - 1)
        message = str(exc)
        self.assertIn("上限", message)
        self.assertIn("字节", message)

    def test_byte_limit_uses_raw_bytes_not_character_count(self):
        content = "名字\n张三\n".encode("utf-8")
        self.assertGreater(len(content), len(content.decode("utf-8")))
        _raises(content, max_bytes=len(content) - 1)
        self.assertEqual(
            len(_load(content, max_bytes=len(content)).raw_df), 1
        )

    def test_row_limit_is_inclusive_and_ignores_blank_lines(self):
        content = b"a,b\n1,2\n3,4\n\n5,6\n   \n"
        self.assertEqual(len(_load(content, max_rows=3).raw_df), 3)
        exc = _raises(content, max_rows=2)
        message = str(exc)
        self.assertIn("上限", message)
        self.assertIn("行", message)

    def test_column_limit_is_inclusive_and_counts_header_columns(self):
        content = b"a,b\n1,2\n"
        self.assertEqual(_load(content, max_columns=2).raw_df.columns.tolist(), ["a", "b"])
        exc = _raises(content, max_columns=1)
        message = str(exc)
        self.assertIn("上限", message)
        self.assertIn("列", message)

    def test_default_column_limit_allows_100_and_rejects_101(self):
        def make(count):
            header = ",".join(f"c{i}" for i in range(count))
            row = ",".join("1" for _ in range(count))
            return f"{header}\n{row}\n".encode("utf-8")

        self.assertEqual(len(_load(make(100)).raw_df.columns), 100)
        self.assertIn("上限", str(_raises(make(101))))

    def test_default_row_limit_allows_100000_and_rejects_100001(self):
        loaded = _load(b"v\n" + b"1\n" * 100_000)
        self.assertEqual(len(loaded.raw_df), 100_000)
        self.assertEqual(loaded.raw_df.index[-1], 100_000)
        self.assertIn("上限", str(_raises(b"v\n" + b"1\n" * 100_001)))

    def test_default_byte_limit_rejects_more_than_20_mib(self):
        over = b"a\n" + b"1" * (20 * 1024 * 1024 + 1)
        self.assertGreater(len(over), 20 * 1024 * 1024)
        message = str(_raises(over))
        self.assertIn("上限", message)
        self.assertIn("字节", message)

    def test_invalid_option_values_are_rejected(self):
        bad_options = [
            {"max_bytes": 0},
            {"max_bytes": -1},
            {"max_bytes": True},
            {"max_rows": 0},
            {"max_rows": "10"},
            {"max_rows": 1.5},
            {"max_columns": 0},
            {"missing_tokens": ("OK", 1)},
            {"missing_tokens": 123},
        ]
        for options in bad_options:
            with self.subTest(options=options):
                with self.assertRaises(DatasetValidationError):
                    _load(b"a,b\n1,2\n", **options)

    def test_options_must_be_csv_options_instance(self):
        for bad in (None, {"max_rows": 1}, "default"):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(DatasetValidationError):
                    load_csv(b"a,b\n1,2\n", "x.csv", options=bad)  # type: ignore[arg-type]

    def test_encoding_option_must_be_string_or_none(self):
        with self.assertRaises(DatasetValidationError):
            _load(b"a,b\n1,2\n", encoding=123)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
