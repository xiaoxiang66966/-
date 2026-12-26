"""Tests for dataprism.io.load_csv: encodings, limits, headers, row_id and raw values."""
from __future__ import annotations

import hashlib
import unittest

import pandas as pd

from dataprism.io import load_csv
from dataprism.models import CsvOptions, DatasetValidationError, LoadedDataset


def _calls(content, filename="test.csv", options=None):
    return load_csv(content, filename, CsvOptions() if options is None else options)


class LoadCsvBasicsTests(unittest.TestCase):
    def test_load_utf8_preserves_raw_strings_and_generates_row_id_index(self):
        content = b"group,score,note\nA,10,hello\nB,20, world \n"
        loaded = _calls(content, "scores.csv")

        self.assertIsInstance(loaded, LoadedDataset)
        self.assertEqual(loaded.filename, "scores.csv")
        self.assertEqual(loaded.encoding, "utf-8")
        self.assertEqual(loaded.raw_df.columns.tolist(), ["group", "score", "note"])
        # raw values stay strings, including numeric-looking cells and spaces;
        # only missing normalisation may change a cell.
        self.assertEqual(loaded.raw_df["group"].tolist(), ["A", "B"])
        self.assertEqual(loaded.raw_df["score"].tolist(), ["10", "20"])
        self.assertEqual(loaded.raw_df["note"].tolist(), ["hello", " world "])
        self.assertTrue(all(dtype == object for dtype in loaded.raw_df.dtypes))
        # row_id is the generated index, not an ordinary column.
        self.assertNotIn("row_id", loaded.raw_df.columns)
        self.assertEqual(loaded.raw_df.index.name, "row_id")
        self.assertEqual(loaded.raw_df.index.tolist(), [1, 2])
        self.assertEqual(loaded.raw_df.index.dtype, "int64")
        self.assertEqual(loaded.raw_df.loc[1, "score"], "10")

    def test_sha256_and_filename_use_the_original_bytes(self):
        content = "名称,分数\n甲,1\n".encode("utf-8")
        loaded = _calls(content, "中文文件名.csv")
        self.assertEqual(loaded.filename, "中文文件名.csv")
        self.assertEqual(loaded.sha256, hashlib.sha256(content).hexdigest())
        self.assertEqual(len(loaded.sha256), 64)

    def test_leading_zero_ids_stay_strings(self):
        loaded = _calls(b"id,value\n001,10\n002,20\n010,30\n")
        self.assertEqual(loaded.raw_df["id"].tolist(), ["001", "002", "010"])
        self.assertEqual(loaded.raw_df["value"].tolist(), ["10", "20", "30"])
        self.assertEqual(loaded.raw_df.loc[1, "id"], "001")
        self.assertIsInstance(loaded.raw_df.loc[1, "id"], str)

    def test_default_missing_blank_and_whitespace_only_but_not_NA(self):
        content = (
            b"name,note,score\n"
            b"A,,10\n"
            b"B,   ,20\n"
            b"C,NA,30\n"
            b'" D "," NA ",40\n'
            b'E,"",50\n'
        )
        loaded = _calls(content)
        raw = loaded.raw_df

        self.assertTrue(pd.isna(raw.loc[1, "note"]))
        self.assertTrue(pd.isna(raw.loc[2, "note"]))
        # "NA" is an ordinary string by default and must not be dropped.
        self.assertEqual(raw.loc[3, "note"], "NA")
        self.assertEqual(raw.loc[4, "note"], " NA ")
        self.assertTrue(pd.isna(raw.loc[5, "note"]))
        # Raw text is preserved otherwise, including leading/trailing spaces.
        self.assertEqual(raw.loc[4, "name"], " D ")
        self.assertEqual(raw.loc[4, "score"], "40")
        self.assertEqual(raw["score"].tolist(), ["10", "20", "30", "40", "50"])

        # missing cells are pd.NA, not empty strings.
        self.assertIs(raw.loc[1, "note"], pd.NA)
        self.assertIs(raw.loc[5, "note"], pd.NA)

    def test_custom_missing_tokens_trimmed_and_exact(self):
        content = (
            "name,note,score\n"
            "A,?,10\n"
            "B, NA ,20\n"
            "C,na,30\n"
            "D,N/A,40\n"
            "E,??,50\n"
            "F,  ?,60\n"
        ).encode("utf-8")
        loaded = _calls(content, options=CsvOptions(missing_tokens=(" NA ", "?")))
        raw = loaded.raw_df

        self.assertTrue(pd.isna(raw.loc[1, "note"]))
        self.assertTrue(pd.isna(raw.loc[2, "note"]))
        # token matching is exact (after trimming) and case-sensitive.
        self.assertEqual(raw.loc[3, "note"], "na")
        self.assertEqual(raw.loc[4, "note"], "N/A")
        self.assertEqual(raw.loc[5, "note"], "??")
        self.assertTrue(pd.isna(raw.loc[6, "note"]))
        # non-missing raw cells are not rewritten/stripped.
        self.assertEqual(raw.loc[3, "score"], "30")

    def test_bytearray_and_memoryview_are_accepted_as_bytes_like(self):
        content = b"a,b\n1,2\n"
        for variant in (bytearray(content), memoryview(content)):
            with self.subTest(variant=type(variant).__name__):
                loaded = _calls(variant)
                self.assertEqual(loaded.sha256, hashlib.sha256(content).hexdigest())
                self.assertEqual(loaded.raw_df["b"].tolist(), ["2"])

    def test_str_or_none_content_is_rejected(self):
        for bad in ("a,b\n1,2\n", None, 123, ["a"]):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(DatasetValidationError):
                    load_csv(bad, "x.csv")  # type: ignore[arg-type]


class EncodingTests(unittest.TestCase):
    def test_utf8_bom_is_detected_and_removed_from_first_header(self):
        payload = "姓名,成绩\n张三,90\n".encode("utf-8")
        loaded = _calls(b"\xef\xbb\xbf" + payload)

        self.assertEqual(loaded.encoding, "utf-8-sig")
        self.assertEqual(loaded.raw_df.columns.tolist(), ["姓名", "成绩"])
        self.assertEqual(loaded.raw_df.loc[1, "姓名"], "张三")
        self.assertEqual(loaded.raw_df.loc[1, "成绩"], "90")
        # the fingerprint covers the original bytes including the BOM.
        self.assertEqual(loaded.sha256, hashlib.sha256(b"\xef\xbb\xbf" + payload).hexdigest())

    def test_manual_utf8_on_bom_file_also_strips_bom(self):
        content = b"\xef\xbb\xbfname,score\nA,1\n"
        loaded = _calls(content, options=CsvOptions(encoding="utf-8"))
        self.assertEqual(loaded.encoding, "utf-8-sig")
        self.assertEqual(loaded.raw_df.columns.tolist(), ["name", "score"])

    def test_manual_utf8_sig_without_bom_still_loads(self):
        loaded = _calls(
            b"name,score\nA,1\n", options=CsvOptions(encoding="utf-8-sig")
        )
        self.assertEqual(loaded.encoding, "utf-8-sig")
        self.assertEqual(loaded.raw_df.columns.tolist(), ["name", "score"])

    def test_gb18030_auto_detection_and_manual_selection(self):
        content = "姓名,成绩\n张三,90\n李四,85\n".encode("gb18030")
        auto = _calls(content)
        self.assertEqual(auto.encoding, "gb18030")
        self.assertEqual(auto.raw_df.columns.tolist(), ["姓名", "成绩"])
        self.assertEqual(auto.raw_df["姓名"].tolist(), ["张三", "李四"])

        manual = _calls(content, options=CsvOptions(encoding="GB18030"))
        self.assertEqual(manual.encoding, "gb18030")
        self.assertEqual(manual.raw_df["成绩"].tolist(), ["90", "85"])
        # case-insensitive alias
        alias = _calls(content, options=CsvOptions(encoding="gbk"))
        self.assertEqual(alias.encoding, "gb18030")
        self.assertEqual(alias.raw_df.columns.tolist(), ["姓名", "成绩"])

    def test_utf8_is_tried_before_gb18030(self):
        content = "姓名,成绩\n张三,90\n".encode("utf-8")
        loaded = _calls(content)
        self.assertEqual(loaded.encoding, "utf-8")
        self.assertEqual(loaded.raw_df.loc[1, "姓名"], "张三")

    def test_manual_utf8_on_gb18030_bytes_raises_clear_error(self):
        content = "姓名,成绩\n张三,90\n".encode("gb18030")
        with self.assertRaises(DatasetValidationError) as ctx:
            _calls(content, options=CsvOptions(encoding="utf-8"))
        message = str(ctx.exception)
        self.assertIn("编码", message)
        self.assertIn("utf-8", message)

    def test_unknown_encoding_or_undecodable_bytes_raise(self):
        with self.assertRaises(DatasetValidationError) as ctx:
            _calls(b"a,b\n1,2\n", options=CsvOptions(encoding="not-a-real-codec"))
        self.assertIn("编码", str(ctx.exception))

        # invalid in UTF-8 and invalid in GB18030 -> auto detection fails clearly.
        for content in (b"a,b\n1,\xff\xff\n", b"a,b\n1,\x81\n"):
            with self.subTest(content=content):
                with self.assertRaises(DatasetValidationError) as ctx:
                    _calls(content)
                self.assertIn("编码", str(ctx.exception))

    def test_utf16_bom_is_rejected_as_unsupported(self):
        content = "a,b\n1,2\n".encode("utf-16")
        with self.assertRaises(DatasetValidationError) as ctx:
            _calls(content)
        self.assertIn("编码", str(ctx.exception))


class HeaderTests(unittest.TestCase):
    def test_empty_column_names_are_rejected(self):
        cases = {
            "leading empty": b",b\n1,2\n",
            "trailing empty": b"a,\n1,2\n",
            "middle empty": b"a,,c\n1,2,3\n",
            "whitespace-only name": b"a,  \n1,2\n",
            "only whitespace header": b"   \n1\n",
        }
        for label, content in cases.items():
            with self.subTest(label=label):
                with self.assertRaises(DatasetValidationError) as ctx:
                    _calls(content)
                self.assertIn("空列名", str(ctx.exception))

    def test_duplicate_headers_rejected_before_pandas_renaming(self):
        with self.assertRaises(DatasetValidationError) as ctx:
            _calls(b"a,a\n1,2\n")
        message = str(ctx.exception)
        self.assertIn("重复列名", message)
        self.assertIn("a", message)

        with self.assertRaises(DatasetValidationError):
            _calls(b"a,b,a\n1,2,3\n")
        # row_id can never silently become a duplicate column named row_id.
        with self.assertRaises(DatasetValidationError):
            _calls(b"row_id,row_id\n1,2\n")

    def test_trimmed_names_detect_duplicates_but_unique_original_text_is_kept(self):
        with self.assertRaises(DatasetValidationError) as ctx:
            _calls(b" a ,a\n1,2\n")
        self.assertIn("重复列名", str(ctx.exception))
        with self.assertRaises(DatasetValidationError):
            _calls(b"a, a \n1,2\n")

        loaded = _calls(b" a , b \n1,2\n")
        # Original header text is preserved when it is unique after trimming.
        self.assertEqual(loaded.raw_df.columns.tolist(), [" a ", " b "])
        self.assertEqual(loaded.raw_df.loc[1, " a "], "1")
        self.assertEqual(loaded.raw_df.loc[1, " b "], "2")

    def test_header_names_are_case_sensitive(self):
        loaded = _calls(b"a,A\n1,2\n")
        self.assertEqual(loaded.raw_df.columns.tolist(), ["a", "A"])

    def test_reserved_row_id_header_is_rejected_with_clear_message(self):
        with self.assertRaises(DatasetValidationError) as ctx:
            _calls(b"row_id,score\n1,10\n")
        message = str(ctx.exception)
        self.assertIn("row_id", message)
        self.assertIn("保留列名", message)
        self.assertIn("索引", message)

    def test_empty_blank_only_and_header_only_files_are_rejected(self):
        for label, content in {
            "zero bytes": b"",
            "newlines only": b"\n\n",
            "spaces only": b"   \n  \n",
            "BOM only": b"\xef\xbb\xbf",
            "header only": b"a,b\n",
            "header plus blank lines": b"a,b\n\n\n",
        }.items():
            with self.subTest(label=label):
                with self.assertRaises(DatasetValidationError) as ctx:
                    _calls(content)
                message = str(ctx.exception)
                self.assertTrue("空" in message or "表头" in message, message)


class CsvSyntaxTests(unittest.TestCase):
    def test_quoted_commas_newlines_and_doubled_quotes(self):
        content = (
            'name,note,score\n'
            'Alice,"hello, world",10\n'
            'Bob,"line1\nline2",20\n'
            'Carol,"said ""hi""",30\n'
        ).encode("utf-8")
        loaded = _calls(content)
        raw = loaded.raw_df

        self.assertEqual(len(raw), 3)
        self.assertEqual(raw.index.tolist(), [1, 2, 3])
        self.assertEqual(raw.loc[1, "note"], "hello, world")
        self.assertEqual(raw.loc[2, "note"], "line1\nline2")
        self.assertEqual(raw.loc[3, "note"], 'said "hi"')
        self.assertEqual(raw["score"].tolist(), ["10", "20", "30"])
        # row_id follows logical records, not physical text lines: Bob's record
        # starts on physical line 4 but is the second data record.
        self.assertEqual(raw.index.name, "row_id")

    def test_quoted_crlf_newlines_and_physical_blank_line_inside_cell(self):
        content = (
            'name,note\r\n'
            'A,"line1\r\nline2"\r\n'
            'B,"first\n\nthird"\r\n'
            'C,plain\r\n'
        ).encode("utf-8")
        raw = _calls(content).raw_df
        self.assertEqual(raw.index.tolist(), [1, 2, 3])
        self.assertEqual(raw.loc[1, "note"], "line1\r\nline2")
        self.assertEqual(raw.loc[2, "note"], "first\n\nthird")
        self.assertEqual(raw.loc[3, "note"], "plain")

    def test_blank_lines_are_ignored_and_do_not_consume_row_ids(self):
        content = b"a,b\n1,2\n\n3,4\n   \n\n5,6\n"
        loaded = _calls(content)
        raw = loaded.raw_df
        self.assertEqual(raw.index.tolist(), [1, 2, 3])
        self.assertEqual(raw["a"].tolist(), ["1", "3", "5"])
        self.assertEqual(raw["b"].tolist(), ["2", "4", "6"])

    def test_leading_blank_lines_are_ignored_before_header(self):
        loaded = _calls(b"\n\na,b\n1,2\n")
        self.assertEqual(loaded.raw_df.columns.tolist(), ["a", "b"])
        self.assertEqual(loaded.raw_df.index.tolist(), [1])
        self.assertEqual(loaded.raw_df.loc[1, "a"], "1")

    def test_single_column_whitespace_line_is_a_missing_record(self):
        loaded = _calls(b"name\nAlice\n   \nBob\n")
        raw = loaded.raw_df
        self.assertEqual(raw.index.tolist(), [1, 2, 3])
        self.assertEqual(raw.loc[1, "name"], "Alice")
        self.assertTrue(pd.isna(raw.loc[2, "name"]))
        self.assertEqual(raw.loc[3, "name"], "Bob")

    def test_malformed_quotes_and_wrong_field_counts_are_rejected(self):
        with self.assertRaises(DatasetValidationError) as ctx:
            _calls(b'a,b\n"unterminated,2\n')
        self.assertIn("CSV 解析失败", str(ctx.exception))

        for content in (b"a,b\n1,2,3\n", b"a,b\n1\n", b"a,b\n1,2\n3\n"):
            with self.subTest(content=content):
                with self.assertRaises(DatasetValidationError) as ctx:
                    _calls(content)
                message = str(ctx.exception)
                self.assertIn("字段", message)

    def test_null_byte_in_text_is_rejected(self):
        with self.assertRaises(DatasetValidationError):
            _calls(b"a,b\n1,\x00\n")


class LimitTests(unittest.TestCase):
    def test_default_limits_match_the_documented_values(self):
        options = CsvOptions()
        self.assertIsNone(options.encoding)
        self.assertEqual(options.missing_tokens, ())
        self.assertEqual(options.max_bytes, 20 * 1024 * 1024)
        self.assertEqual(options.max_rows, 100_000)
        self.assertEqual(options.max_columns, 100)

    def test_byte_limit_is_inclusive_and_reported(self):
        content = b"a,b\n1,2\n"
        loaded = _calls(content, options=CsvOptions(max_bytes=len(content)))
        self.assertEqual(len(loaded.raw_df), 1)
        with self.assertRaises(DatasetValidationError) as ctx:
            _calls(content, options=CsvOptions(max_bytes=len(content) - 1))
        message = str(ctx.exception)
        self.assertIn("上限", message)
        self.assertIn("字节", message)

    def test_row_limit_is_inclusive_and_blank_lines_do_not_count(self):
        content = b"a,b\n1,2\n3,4\n\n5,6\n   \n"
        loaded = _calls(content, options=CsvOptions(max_rows=3))
        self.assertEqual(len(loaded.raw_df), 3)
        with self.assertRaises(DatasetValidationError) as ctx:
            _calls(content, options=CsvOptions(max_rows=2))
        message = str(ctx.exception)
        self.assertIn("上限", message)
        self.assertIn("行", message)

    def test_column_limit_is_inclusive_and_counts_header_only(self):
        content = b"a,b\n1,2\n"
        loaded = _calls(content, options=CsvOptions(max_columns=2))
        self.assertEqual(loaded.raw_df.columns.tolist(), ["a", "b"])
        with self.assertRaises(DatasetValidationError) as ctx:
            _calls(content, options=CsvOptions(max_columns=1))
        self.assertIn("列", str(ctx.exception))

    def test_default_column_limit_allows_100_and_rejects_101(self):
        def csv_with_columns(count):
            header = ",".join(f"c{i}" for i in range(count))
            row = ",".join("1" for _ in range(count))
            return (header + "\n" + row + "\n").encode("utf-8")

        loaded = _calls(csv_with_columns(100))
        self.assertEqual(len(loaded.raw_df.columns), 100)
        with self.assertRaises(DatasetValidationError):
            _calls(csv_with_columns(101))

    def test_default_row_limit_allows_100000_and_rejects_100001(self):
        allowed = b"v\n" + b"1\n" * 100_000
        loaded = _calls(allowed)
        self.assertEqual(len(loaded.raw_df), 100_000)
        self.assertEqual(loaded.raw_df.index[-1], 100_000)

        with self.assertRaises(DatasetValidationError) as ctx:
            _calls(b"v\n" + b"1\n" * 100_001)
        self.assertIn("上限", str(ctx.exception))

    def test_default_byte_limit_rejects_more_than_20_mib_before_parsing(self):
        over = b"a\n" + b"1" * (20 * 1024 * 1024 + 1)
        self.assertGreater(len(over), 20 * 1024 * 1024)
        with self.assertRaises(DatasetValidationError) as ctx:
            _calls(over)
        message = str(ctx.exception)
        self.assertIn("上限", message)
        self.assertIn("字节", message)

    def test_invalid_option_values_are_rejected(self):
        bad_options = [
            {"max_bytes": 0},
            {"max_bytes": -1},
            {"max_bytes": True},
            {"max_rows": 0},
            {"max_rows": "10"},
            {"max_columns": 0},
            {"missing_tokens": ("OK", 1)},
        ]
        for keyword in bad_options:
            with self.subTest(keyword=keyword):
                with self.assertRaises(DatasetValidationError):
                    _calls(b"a,b\n1,2\n", options=CsvOptions(**keyword))

        with self.assertRaises(DatasetValidationError):
            load_csv(b"a,b\n1,2\n", "x.csv", options={"max_rows": 1})  # type: ignore[arg-type]

    def test_limits_apply_to_uploaded_bytes_not_decoded_text(self):
        # Multi-byte UTF-8 characters: byte size exceeds the limit, decoded
        # character count does not.  The limit must use the raw bytes.
        content = "名字\n张三\n".encode("utf-8")
        with self.assertRaises(DatasetValidationError):
            _calls(content, options=CsvOptions(max_bytes=len(content) - 1))
        self.assertEqual(len(_calls(content, options=CsvOptions(max_bytes=len(content))).raw_df), 1)


if __name__ == "__main__":
    unittest.main()
