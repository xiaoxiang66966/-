from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from dataprism.models import (
    AnalysisConfig,
    ColumnSpec,
    ConfigurationError,
    DatasetValidationError,
    PRESET_SCENARIOS,
)


def test_preset_scenarios_have_documented_order_and_names():
    assert [item.id for item in PRESET_SCENARIOS] == ["S0", "S1", "S2", "S3"]
    assert [item.name for item in PRESET_SCENARIOS] == [
        "基准方案",
        "缺失处理",
        "去重与过滤",
        "中位数填补",
    ]


def test_domain_exceptions_are_value_errors():
    assert issubclass(DatasetValidationError, ValueError)
    assert issubclass(ConfigurationError, ValueError)


def test_schema_and_config_are_frozen():
    spec = ColumnSpec("score", "numeric", 0.0, 100.0)
    config = AnalysisConfig("group", "score", "A", "B")
    with pytest.raises(FrozenInstanceError):
        spec.minimum = 1.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        config.min_group_n = 2  # type: ignore[misc]


def test_config_defaults_match_document():
    config = AnalysisConfig("group", "score", "A", "B")
    assert config.stratum_col is None
    assert config.iqr_multiplier == 1.5
    assert config.min_group_n == 5
    assert config.zero_tolerance == 1e-9
