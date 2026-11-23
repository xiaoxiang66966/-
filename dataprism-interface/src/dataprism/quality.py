"""Interface scaffold; implement according to the shared contract."""
from __future__ import annotations
import pandas as pd
from .models import *


def inspect_dataset(raw_df: pd.DataFrame, typed_df: pd.DataFrame, schema: list[ColumnSpec]) -> list[QualityIssue]:
    raise NotImplementedError("Interface scaffold: implement this function")
