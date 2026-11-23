"""Interface scaffold; implement according to the shared contract."""
from __future__ import annotations
import pandas as pd
from .models import *
import plotly.graph_objects as go


def build_charts(bundle: AnalysisBundle) -> dict[str, go.Figure]:
    raise NotImplementedError("Interface scaffold: implement this function")
