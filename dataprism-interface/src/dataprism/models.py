"""DataPrism v0.1 shared contracts. Requires Python 3.11 and pandas."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, TypeAlias
import pandas as pd

JsonValue: TypeAlias = None | bool | int | float | str | list['JsonValue'] | dict[str, 'JsonValue']
ColumnKind: TypeAlias = Literal['numeric', 'categorical', 'datetime', 'id', 'ignore']
Direction: TypeAlias = Literal['a_higher', 'b_higher', 'approximately_equal']
Status: TypeAlias = Literal['ok', 'insufficient_data']
ScenarioId: TypeAlias = Literal['S0', 'S1', 'S2', 'S3']


class DatasetValidationError(ValueError):
    """Unreadable or invalid input dataset."""


class ConfigurationError(ValueError):
    """Invalid schema or analysis configuration."""


@dataclass(frozen=True)
class CsvOptions:
    encoding: str | None = None
    missing_tokens: tuple[str, ...] = ()
    max_bytes: int = 20 * 1024 * 1024
    max_rows: int = 100_000
    max_columns: int = 100


@dataclass
class LoadedDataset:
    filename: str
    sha256: str
    encoding: str
    raw_df: pd.DataFrame


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    kind: ColumnKind
    minimum: float | None = None
    maximum: float | None = None


@dataclass(frozen=True)
class AnalysisConfig:
    group_col: str
    value_col: str
    group_a: str
    group_b: str
    stratum_col: str | None = None
    iqr_multiplier: float = 1.5
    min_group_n: int = 5
    zero_tolerance: float = 1e-9


@dataclass
class QualityIssue:
    rule_id: str
    column: str | None
    severity: Literal['info', 'warning', 'error']
    count: int
    denominator: int
    row_ids: list[int]
    message: str
    parameters: dict[str, JsonValue] = field(default_factory=dict)


@dataclass
class CellChange:
    row_id: int
    column: str
    before: JsonValue
    after: JsonValue
    reason: str


@dataclass
class AuditStep:
    operation: str
    status: Literal['applied', 'skipped']
    rows_before: int
    rows_after: int
    removed_row_ids: list[int]
    changes: list[CellChange]
    message: str
    parameters: dict[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True)
class ScenarioSpec:
    id: ScenarioId
    name: str


PRESET_SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec('S0', '基准方案'),
    ScenarioSpec('S1', '删除目标缺失'),
    ScenarioSpec('S2', '去重与过滤'),
    ScenarioSpec('S3', '中位数填补'),
)


@dataclass
class GroupSummary:
    label: str
    total_rows: int
    valid_n: int
    mean: float | None
    median: float | None
    std: float | None


@dataclass
class GroupComparison:
    status: Status
    reason: str | None
    a: GroupSummary
    b: GroupSummary
    difference: float | None
    direction: Direction | None
    low_sample: bool


@dataclass
class ScenarioResult:
    scenario: ScenarioSpec
    processed_df: pd.DataFrame
    audit: list[AuditStep]
    comparison: GroupComparison


@dataclass
class SensitivitySummary:
    calculable_ids: list[ScenarioId]
    incalculable_ids: list[ScenarioId]
    low_sample_ids: list[ScenarioId]
    direction_reversed: bool
    reversed_vs_baseline_ids: list[ScenarioId]
    difference_min: float | None
    difference_max: float | None
    message: str


@dataclass
class StratumResult:
    label: str
    comparison: GroupComparison
    a_share: float | None
    b_share: float | None


@dataclass
class StratifiedResult:
    scenario_id: ScenarioId
    stratum_col: str
    overall: GroupComparison
    matched_overall: GroupComparison
    excluded_missing_row_ids: list[int]
    strata: list[StratumResult]
    complete_reversal: bool
    message: str


@dataclass
class AnalysisBundle:
    project_version: str
    generated_at: str
    filename: str
    file_sha256: str
    raw_row_count: int
    raw_column_count: int
    csv_options: CsvOptions
    schema: list[ColumnSpec]
    config: AnalysisConfig
    issues: list[QualityIssue]
    scenarios: list[ScenarioResult]
    sensitivity: SensitivitySummary
    stratified: StratifiedResult | None
