"""Interface scaffold; implement according to the shared contract."""
from __future__ import annotations
import pandas as pd
from .models import *
import plotly.graph_objects as go


def render_html(bundle: AnalysisBundle, charts: dict[str, go.Figure]) -> str:
    raise NotImplementedError("Interface scaffold: implement this function")
