"""Interface scaffold; implement according to the shared contract."""
from __future__ import annotations
import pandas as pd
from .models import *


def export_json(bundle: AnalysisBundle, include_row_audit: bool = False) -> str:
    raise NotImplementedError("Interface scaffold: implement this function")

def export_statistics_csv(bundle: AnalysisBundle) -> bytes:
    raise NotImplementedError("Interface scaffold: implement this function")
