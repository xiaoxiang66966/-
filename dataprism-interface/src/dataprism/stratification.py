"""Interface scaffold; implement according to the shared contract."""
from __future__ import annotations
import pandas as pd
from .models import *


def analyze_strata(df: pd.DataFrame, config: AnalysisConfig, scenario_id: ScenarioId) -> StratifiedResult:
    raise NotImplementedError("Interface scaffold: implement this function")
