"""Interface scaffold; implement according to the shared contract."""
from __future__ import annotations
import pandas as pd
from .models import *


def infer_schema(raw_df: pd.DataFrame) -> list[ColumnSpec]:
    raise NotImplementedError("Interface scaffold: implement this function")

def apply_schema(raw_df: pd.DataFrame, schema: list[ColumnSpec]) -> tuple[pd.DataFrame, list[QualityIssue]]:
    raise NotImplementedError("Interface scaffold: implement this function")

def validate_config(typed_df: pd.DataFrame, schema: list[ColumnSpec], config: AnalysisConfig) -> None:
    raise NotImplementedError("Interface scaffold: implement this function")
