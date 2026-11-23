"""Interface scaffold; implement according to the shared contract."""
from __future__ import annotations
import pandas as pd
from .models import *


def run_scenario(raw_df: pd.DataFrame, typed_df: pd.DataFrame, config: AnalysisConfig, scenario: ScenarioSpec) -> ScenarioResult:
    raise NotImplementedError("Interface scaffold: implement this function")
