"""Interface scaffold; implement according to the shared contract."""
from __future__ import annotations
import pandas as pd
from .models import *


def load_csv(content: bytes, filename: str, options: CsvOptions = CsvOptions()) -> LoadedDataset:
    raise NotImplementedError("Interface scaffold: implement this function")
