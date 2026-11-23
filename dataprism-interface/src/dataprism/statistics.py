"""Interface scaffold; implement according to the shared contract."""
from __future__ import annotations
import pandas as pd
from .models import *


def compare_groups(df: pd.DataFrame, config: AnalysisConfig) -> GroupComparison:
    raise NotImplementedError("Interface scaffold: implement this function")
