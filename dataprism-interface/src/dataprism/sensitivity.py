"""Interface scaffold; implement according to the shared contract."""
from __future__ import annotations
import pandas as pd
from .models import *


def summarize_sensitivity(results: list[ScenarioResult], tolerance: float) -> SensitivitySummary:
    raise NotImplementedError("Interface scaffold: implement this function")
