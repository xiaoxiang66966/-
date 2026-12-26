# data_prep fixtures

This directory intentionally contains no copied CSV data. `tests/test_preparation.py`
builds small header-preserving fixtures inside pytest's `tmp_path` from the checked-in
raw files:

- `penguins_small`: three real rows plus the first row containing `NA`;
- `student_small`: a semicolon-separated slice with the real quoting and a `G3 == 0` row;
- `student_small_zip`: the same CSV nested as `student.zip -> student-mat.csv`.

The tests exercise the real schema and values without duplicating the dataset, and
every fixture is removed with the temporary directory when the test finishes.
