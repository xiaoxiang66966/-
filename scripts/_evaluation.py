"""DataPrism 评测流水线的共享辅助函数（纯函数优先）。

本模块被 ``scripts/run_evaluation.py``、``tests/test_evaluation.py`` 与
``notebooks/evaluation.ipynb`` 复用，集中定义评测口径，避免三处各写一套：

* ``absolute_deviation = abs(difference_processed - difference_reference)``。
  仅当同一方案的参考差值与污染文件差值均为有限数时计算，否则为 ``None``。
* ``direction_changed`` 仅当两侧 direction 都非空时比较；direction 本身由
  ``compare_groups`` 使用配置中的 ``zero_tolerance`` 得出，不在评测层另设阈值。
* ``removed_count`` = 方案审计中除 ``retain_groups`` 外各步骤
  ``removed_row_ids`` 数量之和；``imputed_count`` = 审计中 ``CellChange`` 总数
  （当前仅 S3 的中位数填补会产生）；``iqr_removed_count`` = ``filter_iqr``
  步骤删除的行数；``iqr_candidate_count`` = 体检 ``iqr_candidate`` 针对
  ``G3`` 的候选数（信息项，不参与 precision/recall）。
* 检测真值只采用注入增量 ``injected_rule_row_ids``；``baseline_rule_row_ids``
  中已有问题不计 FP，也不计入 precision 的预测分母。没有预测（TP+FP=0）时
  precision 为 ``None``，没有真值（TP+FN=0）时 recall 为 ``None``。
* 计时只覆盖端到端核心步骤；合成表与 CSV 字节的准备在计时之外完成。

模块导入时不会导入 ``dataprism``（有一个延迟导入函数），以便纯指标单元测试
可以在包尚未安装时运行；实际管线调用的是已安装的真实 ``dataprism`` 函数。
"""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata as importlib_metadata
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------
# 实验设计（与 scripts/inject_quality_issues.py / data/injected 的 truth 对齐）
# ---------------------------------------------------------------------------
DATASET_ID = "uci_student_mat"
VALUE_COL = "G3"
ID_COL = "record_id"
CONTAMINATION_TYPES: tuple[str, ...] = (
    "random_missing",
    "duplicate_rows",
    "type_error",
    "range_error",
    "selective_missing",
)
NOMINAL_PROPORTIONS: tuple[float, ...] = (0.01, 0.05, 0.10)
SEEDS: tuple[int, ...] = (11, 22, 33, 44, 55)
SCENARIO_IDS: tuple[str, ...] = ("S0", "S1", "S2", "S3")

REFERENCE_CONTAMINATION = "reference"
REFERENCE_NOMINAL_PROPORTION = 0.0
REFERENCE_ACTUAL_PROPORTION = 0.0
REFERENCE_EXPERIMENT_ID = "student_mat__reference"
REFERENCE_FILE = "data/processed/student_mat.csv"

# 评测使用的规则键：有列名时用 ``rule_id:column``，无列名时只用 rule_id。
# 顺序固定，便于输出与 Notebook 稳定展示。
def build_rule_specs(
    value_col: str = VALUE_COL,
    id_col: str = ID_COL,
) -> tuple[dict[str, Any], ...]:
    return (
        {"key": f"missing:{value_col}", "rule_id": "missing", "column": value_col},
        {
            "key": f"conversion_failure:{value_col}",
            "rule_id": "conversion_failure",
            "column": value_col,
        },
        {
            "key": f"range_violation:{value_col}",
            "rule_id": "range_violation",
            "column": value_col,
        },
        {"key": "duplicate_row", "rule_id": "duplicate_row", "column": None},
        {
            "key": f"duplicate_key:{id_col}",
            "rule_id": "duplicate_key",
            "column": id_col,
        },
    )


RULE_SPECS: tuple[dict[str, Any], ...] = build_rule_specs()
RULE_KEYS: tuple[str, ...] = tuple(spec["key"] for spec in RULE_SPECS)


def student_experiment_id(contamination: str, nominal_proportion: float, seed: int) -> str:
    """与 scripts/inject_quality_issues.py 约定的 experiment_id。"""
    return f"student_mat__{contamination}__p{nominal_proportion:.2f}__seed{seed}"


def expected_experiment_ids() -> list[str]:
    """按固定设计顺序列出 75 个预期 experiment_id。"""
    return [
        student_experiment_id(contamination, proportion, seed)
        for contamination in CONTAMINATION_TYPES
        for proportion in NOMINAL_PROPORTIONS
        for seed in SEEDS
    ]

BASELINE_HANDLING = "baseline_excluded_from_fp"

# 结果表与检测表的稳定列顺序。可选附加列放在必需列之后。
RESULT_COLUMNS: tuple[str, ...] = (
    "experiment_id",
    "result_id",
    "dataset",
    "contamination",
    "nominal_proportion",
    "actual_proportion",
    "seed",
    "file",
    "scenario_id",
    "scenario_name",
    "status",
    "low_sample",
    "n_a",
    "n_b",
    "mean_a",
    "mean_b",
    "difference",
    "reference_difference",
    "absolute_deviation",
    "direction",
    "reference_direction",
    "direction_changed",
    "removed_count",
    "imputed_count",
    "iqr_removed_count",
    "iqr_candidate_count",
    "source_sha256",
    # 以下为可追溯的附加列（不改变上面的约定口径）。
    "reference_file_sha256",
    "group_excluded_count",
    "duplicate_removed_count",
    "invalid_target_removed_count",
    "iqr_filter_status",
    "imputed_median",
    "audit_operations",
    "stratum_complete_reversal",
    "stratum_matched_difference",
    "stratum_matched_direction",
    "stratum_excluded_missing_count",
    "stratum_message",
    # summarize_sensitivity 的真实输出（同一文件四行重复记录，便于按文件核对）。
    "sensitivity_calculable_ids",
    "sensitivity_incalculable_ids",
    "sensitivity_low_sample_ids",
    "sensitivity_direction_reversed",
    "sensitivity_reversed_vs_baseline_ids",
    "sensitivity_difference_min",
    "sensitivity_difference_max",
    "sensitivity_message",
)

DETECTION_COLUMNS: tuple[str, ...] = (
    "experiment_id",
    "dataset",
    "contamination",
    "nominal_proportion",
    "actual_proportion",
    "seed",
    "file",
    "rule_key",
    "rule_id",
    "column",
    "predicted_count",
    "truth_count",
    "tp",
    "fp",
    "fn",
    "precision",
    "recall",
    "baseline_count",
    "baseline_excluded_count",
    "raw_predicted_count",
    "baseline_handling",
    "notes",
)

IQR_COLUMNS: tuple[str, ...] = (
    "experiment_id",
    "dataset",
    "contamination",
    "nominal_proportion",
    "actual_proportion",
    "seed",
    "file",
    "value_col",
    "iqr_candidate_count",
    "baseline_iqr_candidate_count",
    "candidate_delta_vs_reference",
    "iqr_skipped",
    "iqr_skip_reason",
    "iqr_q1",
    "iqr_q3",
    "iqr_lower",
    "iqr_upper",
    "iqr_multiplier",
    "iqr_candidate_row_ids",
    "notes",
)

TIMING_COLUMNS: tuple[str, ...] = (
    "size_rows",
    "repeat",
    "repeat_count",
    "elapsed_seconds",
    "median_seconds",
    "min_seconds",
    "max_seconds",
    "csv_bytes",
    "csv_mib",
    "column_count",
    "rows_loaded",
    "verified",
    "scenario_statuses",
    "strata_complete_reversal",
    "input_seed",
    "pipeline",
    "timed_steps",
    "csv_prep_timed",
    "notes",
)

# 计时使用的合成表与步骤（写入 metadata，Notebook 与 timings.csv 引用同一串）。
SYNTHETIC_COLUMNS: tuple[str, ...] = ("record_id", "group", "site", "score")
SYNTHETIC_SEED = 42
TIMING_SIZES: tuple[int, ...] = (1000, 10000, 100000)
TIMING_REPEATS = 3
TIMING_PIPELINE = (
    "load_csv > apply_schema > validate_config > inspect_dataset > "
    "4x run_scenario(S0-S3) > summarize_sensitivity > analyze_strata(S0)"
)
TIMING_TIMED_STEPS: tuple[str, ...] = (
    "load_csv",
    "apply_schema",
    "validate_config",
    "inspect_dataset",
    "run_scenario x4 (S0, S1, S2, S3)",
    "summarize_sensitivity",
    "analyze_strata (S0 processed_df)",
)
TIMING_EXCLUDED_FROM_TIMER = (
    "synthetic DataFrame generation (numpy default_rng(42))",
    "DataFrame.to_csv(index=False).encode('utf-8') (csv bytes preparation)",
    "dataprism module import (pre-imported before timing)",
    "correctness verification of returned results",
    "gc.collect() calls (if any)",
)


# ---------------------------------------------------------------------------
# 基础值处理
# ---------------------------------------------------------------------------
def utc_now_iso() -> str:
    """返回真实的 UTC 时间（秒精度，Z 后缀）。"""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def is_missing(value: Any) -> bool:
    """把 CSV 空串 / None / NaN 视为缺失（不把 0、False 当缺失）。"""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == "" or value.strip().lower() in {"nan", "none", "null"}
    if isinstance(value, float):
        return math.isnan(value)
    try:
        return bool(math.isnan(value))
    except (TypeError, ValueError):
        return False


def finite_float(value: Any) -> float | None:
    """转为有限 float；缺失、布尔、非有限值一律返回 None。"""
    if is_missing(value) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def as_bool(value: Any) -> bool | None:
    """解析布尔值，兼容 CSV 读入的字符串 / numpy.bool_ / 缺失。"""
    if is_missing(value):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "yes"}:
            return True
        if text in {"false", "0", "no"}:
            return False
        return None
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    # numpy.bool_ 等带 .item() 的标量
    if hasattr(value, "item"):
        try:
            item = value.item()
        except Exception:  # pragma: no cover - 极端标量类型
            return None
        if isinstance(item, bool):
            return item
        if isinstance(item, (int, float)) and item in (0, 1):
            return bool(item)
    return None


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """同时支持 dataclass 对象与 mapping 的字段读取。"""
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


# ---------------------------------------------------------------------------
# 场景结果：偏移、方向变化、审计计数
# ---------------------------------------------------------------------------
def absolute_deviation(
    processed_difference: Any,
    reference_difference: Any,
) -> float | None:
    """``abs(processed - reference)``；任一侧不可计算/非有限时返回 None。"""
    processed = finite_float(processed_difference)
    reference = finite_float(reference_difference)
    if processed is None or reference is None:
        return None
    result = abs(processed - reference)
    return result if math.isfinite(result) else None


def direction_changed(
    processed_direction: Any,
    reference_direction: Any,
) -> bool | None:
    """两侧方向均可计算才比较；direction 已由 compare_groups 按容差判定。"""
    if is_missing(processed_direction) or is_missing(reference_direction):
        return None
    return str(processed_direction) != str(reference_direction)


def comparison_fields(comparison: Any, reference_comparison: Any | None) -> dict[str, Any]:
    """把 GroupComparison 展平为 results.csv 的统计列。

    ``reference_comparison`` 应是**同一方案**在未污染参考文件上的比较结果。
    对参考行本身传入同一个 comparison，于是 absolute_deviation 为 0.0、
    direction_changed 为 False（若参考本身不可计算则两者仍为 None）。
    """
    a = _field(comparison, "a")
    b = _field(comparison, "b")
    processed_difference = finite_float(_field(comparison, "difference"))
    reference_difference = (
        finite_float(_field(reference_comparison, "difference"))
        if reference_comparison is not None
        else None
    )
    processed_direction = _field(comparison, "direction")
    reference_direction = (
        _field(reference_comparison, "direction")
        if reference_comparison is not None
        else None
    )
    return {
        "status": _field(comparison, "status"),
        "low_sample": bool(_field(comparison, "low_sample", False)),
        "n_a": int(_field(a, "valid_n", 0) or 0),
        "n_b": int(_field(b, "valid_n", 0) or 0),
        "mean_a": finite_float(_field(a, "mean")),
        "mean_b": finite_float(_field(b, "mean")),
        "difference": processed_difference,
        "reference_difference": reference_difference,
        "absolute_deviation": absolute_deviation(
            processed_difference, reference_difference
        ),
        "direction": processed_direction,
        "reference_direction": reference_direction,
        "direction_changed": direction_changed(
            processed_direction, reference_direction
        ),
    }


def audit_metrics(result: Any) -> dict[str, Any]:
    """按约定口径从 ScenarioResult.audit 统计删除、填补与 IQR 信息。

    * removed_count: 除 retain_groups 外所有步骤 removed_row_ids 的并集大小
      （当前步骤之间行集合不重叠；这里用并集确保重复计数不会发生）。
    * imputed_count: 所有步骤 CellChange 的总数（S3 中位数填补）。
    * iqr_removed_count: filter_iqr 步骤删除的行数（跳过时为 0）。
    """
    steps = list(_field(result, "audit", []) or [])
    removed_ids: set[int] = set()
    group_excluded = 0
    duplicate_removed = 0
    invalid_removed = 0
    iqr_removed = 0
    imputed = 0
    iqr_status: str | None = None
    iqr_parameters: Mapping[str, Any] = {}
    imputed_median: float | None = None
    operations: list[str] = []

    for step in steps:
        operation = str(_field(step, "operation", ""))
        status = _field(step, "status")
        operations.append(f"{operation}:{status}")
        removed = [int(row_id) for row_id in (_field(step, "removed_row_ids", []) or [])]
        changes = list(_field(step, "changes", []) or [])
        imputed += len(changes)

        if operation == "retain_groups":
            group_excluded += len(removed)
        else:
            removed_ids.update(removed)

        if operation == "drop_duplicate_rows":
            duplicate_removed = len(set(removed))
        elif operation == "drop_invalid_target":
            invalid_removed = len(set(removed))
        elif operation == "filter_iqr":
            iqr_removed = len(set(removed))
            iqr_status = status
            iqr_parameters = dict(_field(step, "parameters", {}) or {})
        elif operation == "impute_median":
            imputed_median = finite_float(
                (_field(step, "parameters", {}) or {}).get("value")
            )

    return {
        "removed_count": len(removed_ids),
        "imputed_count": imputed,
        "iqr_removed_count": iqr_removed,
        "group_excluded_count": group_excluded,
        "duplicate_removed_count": duplicate_removed,
        "invalid_target_removed_count": invalid_removed,
        "iqr_filter_status": iqr_status,
        "imputed_median": imputed_median,
        "iqr_lower": finite_float(iqr_parameters.get("lower")),
        "iqr_upper": finite_float(iqr_parameters.get("upper")),
        "audit_operations": ">".join(operations),
    }


def stratum_fields(stratified: Any | None) -> dict[str, Any]:
    """把 analyze_strata 的结果压成 results.csv 的附加列。"""
    if stratified is None:
        return {
            "stratum_complete_reversal": None,
            "stratum_matched_difference": None,
            "stratum_matched_direction": None,
            "stratum_excluded_missing_count": None,
            "stratum_message": None,
        }
    matched = _field(stratified, "matched_overall")
    return {
        "stratum_complete_reversal": bool(
            _field(stratified, "complete_reversal", False)
        ),
        "stratum_matched_difference": finite_float(_field(matched, "difference")),
        "stratum_matched_direction": _field(matched, "direction"),
        "stratum_excluded_missing_count": len(
            _field(stratified, "excluded_missing_row_ids", []) or []
        ),
        "stratum_message": _field(stratified, "message"),
    }


def sensitivity_fields(sensitivity: Any | None) -> dict[str, Any]:
    """把 summarize_sensitivity 的结果压成 results.csv 的附加列。"""
    if sensitivity is None:
        return {
            "sensitivity_calculable_ids": None,
            "sensitivity_incalculable_ids": None,
            "sensitivity_low_sample_ids": None,
            "sensitivity_direction_reversed": None,
            "sensitivity_reversed_vs_baseline_ids": None,
            "sensitivity_difference_min": None,
            "sensitivity_difference_max": None,
            "sensitivity_message": None,
        }

    def _join(values: Any) -> str:
        return ";".join(str(value) for value in (values or []))

    return {
        "sensitivity_calculable_ids": _join(_field(sensitivity, "calculable_ids", [])),
        "sensitivity_incalculable_ids": _join(_field(sensitivity, "incalculable_ids", [])),
        "sensitivity_low_sample_ids": _join(_field(sensitivity, "low_sample_ids", [])),
        "sensitivity_direction_reversed": bool(
            _field(sensitivity, "direction_reversed", False)
        ),
        "sensitivity_reversed_vs_baseline_ids": _join(
            _field(sensitivity, "reversed_vs_baseline_ids", [])
        ),
        "sensitivity_difference_min": finite_float(
            _field(sensitivity, "difference_min")
        ),
        "sensitivity_difference_max": finite_float(
            _field(sensitivity, "difference_max")
        ),
        "sensitivity_message": _field(sensitivity, "message"),
    }


# ---------------------------------------------------------------------------
# 质量问题 → 预测集合；注入 truth → 真值集合
# ---------------------------------------------------------------------------
def issue_row_ids(
    issues: Iterable[Any],
    rule_id: str,
    column: str | None,
) -> set[int]:
    """收集某规则（必要时含指定列）命中的 row_id 并集；跳过 skipped 项。"""
    result: set[int] = set()
    for issue in issues:
        if _field(issue, "rule_id") != rule_id:
            continue
        if _field(issue, "column") != column:
            continue
        parameters = _field(issue, "parameters", {}) or {}
        if isinstance(parameters, Mapping) and parameters.get("skipped") is True:
            continue
        for row_id in _field(issue, "row_ids", []) or []:
            result.add(int(row_id))
    return result


def prediction_sets(
    issues: Iterable[Any],
    rule_specs: Sequence[Mapping[str, Any]] = RULE_SPECS,
) -> dict[str, set[int]]:
    """按评估规则键返回质量检查预测的 row_id 集合（不包含 IQR）。"""
    issue_list = list(issues)
    return {
        str(spec["key"]): issue_row_ids(
            issue_list, str(spec["rule_id"]), spec["column"]
        )
        for spec in rule_specs
    }


def iqr_candidate_info(
    issues: Iterable[Any],
    value_col: str = VALUE_COL,
) -> dict[str, Any]:
    """读取体检 iqr_candidate（G3）的候选 row_id 与跳过/边界信息。"""
    issue_list = list(issues)
    matched = [
        issue
        for issue in issue_list
        if _field(issue, "rule_id") == "iqr_candidate"
        and _field(issue, "column") == value_col
    ]
    row_ids: set[int] = set()
    skipped = False
    skip_reason: str | None = None
    q1 = q3 = lower = upper = None
    multiplier = None
    for issue in matched:
        parameters = dict(_field(issue, "parameters", {}) or {})
        if parameters.get("skipped") is True:
            skipped = True
            skip_reason = parameters.get("reason") or _field(issue, "message")
        else:
            for row_id in _field(issue, "row_ids", []) or []:
                row_ids.add(int(row_id))
        if parameters.get("q1") is not None:
            q1 = finite_float(parameters.get("q1"))
        if parameters.get("q3") is not None:
            q3 = finite_float(parameters.get("q3"))
        if parameters.get("lower") is not None:
            lower = finite_float(parameters.get("lower"))
        if parameters.get("upper") is not None:
            upper = finite_float(parameters.get("upper"))
        if parameters.get("multiplier") is not None:
            multiplier = finite_float(parameters.get("multiplier"))
        elif parameters.get("iqr_multiplier") is not None:
            multiplier = finite_float(parameters.get("iqr_multiplier"))
    return {
        "row_ids": row_ids,
        "count": len(row_ids),
        "skipped": skipped,
        "skip_reason": skip_reason,
        "q1": q1,
        "q3": q3,
        "lower": lower,
        "upper": upper,
        "multiplier": multiplier,
    }


_TRUTH_CATEGORY_KEYS = {
    "baseline": ("baseline", "baseline_rule_row_ids", "baseline_row_ids", "baseline_rules"),
    "injected": ("injected", "injected_rule_row_ids", "injected_row_ids", "injected_rules"),
    "expected": ("expected", "expected_rule_row_ids", "expected_row_ids", "expected_rules"),
}


def _as_row_id_set(values: Any) -> set[int]:
    result: set[int] = set()
    for value in values or []:
        if isinstance(value, bool):
            continue
        try:
            result.add(int(value))
        except (TypeError, ValueError):
            continue
    return result


def truth_rule_sets(truth: Mapping[str, Any]) -> dict[str, dict[str, set[int]]]:
    """把 truth.json 归一化为 ``{rule_key: {baseline, injected, expected}}``。

    兼容两种主要布局（以 scripts/inject_quality_issues.py 实际输出为准）：

    1. 顶层 ``baseline_rule_row_ids`` / ``injected_rule_row_ids`` /
       ``expected_rule_row_ids``，各为 ``{rule_key: [row_id, ...]}``；
    2. ``rule_sets`` / ``rule_truth`` / ``truth`` 下按 rule_key 组织，每个值含
       baseline/injected/expected 子键。

    仅注入增量 ``injected`` 作为 TP/FN 真值；``baseline`` 用于排除误报。
    """
    result: dict[str, dict[str, set[int]]] = {}

    def ensure(rule_key: str) -> dict[str, set[int]]:
        return result.setdefault(
            str(rule_key), {"baseline": set(), "injected": set(), "expected": set()}
        )

    # 布局 1：顶层三类映射
    for category, aliases in _TRUTH_CATEGORY_KEYS.items():
        for alias in aliases:
            raw = truth.get(alias)
            if isinstance(raw, Mapping) and not (
                category == "injected" and raw.get("row_ids") is not None
            ):
                # 只接受 {rule_key: [...]} 形式的 mapping；若值是 dict 则跳过由布局 2 处理。
                for rule_key, values in raw.items():
                    if isinstance(values, (list, tuple, set)):
                        ensure(rule_key)[category] = _as_row_id_set(values)
                break

    # 布局 2：嵌套在 rule_sets / rule_truth / truth / rules 下
    for container_key in ("rule_sets", "rule_truth", "truth", "rules", "rule_row_ids"):
        container = truth.get(container_key)
        if not isinstance(container, Mapping):
            continue
        for rule_key, payload in container.items():
            if not isinstance(payload, Mapping):
                continue
            for category, aliases in _TRUTH_CATEGORY_KEYS.items():
                for alias in aliases:
                    values = payload.get(alias)
                    if isinstance(values, (list, tuple, set)):
                        ensure(rule_key)[category] = _as_row_id_set(values)
                    elif isinstance(values, Mapping) and "row_ids" in values:
                        ensure(rule_key)[category] = _as_row_id_set(values["row_ids"])

    if not result:
        raise ValueError(
            "truth.json 中未找到可识别的规则 row_id 集合（期望 "
            "baseline_rule_row_ids / injected_rule_row_ids / expected_rule_row_ids）"
        )

    # 若 truth 只给了 expected 与 baseline，则把 expected - baseline 视为增量。
    for rule_key, sets in result.items():
        if not sets["injected"] and sets["expected"]:
            sets["injected"] = sets["expected"] - sets["baseline"]

    return result


def truth_meta(truth: Mapping[str, Any]) -> dict[str, Any]:
    """从 truth.json 读取实验元数据（兼容常见键名）。"""

    def pick(*names: str) -> Any:
        for name in names:
            if name in truth and truth[name] is not None:
                return truth[name]
        return None

    contamination = pick(
        "contamination", "contamination_type", "issue_type", "corruption_type", "type"
    )
    nominal = pick("nominal_proportion", "nominal_p", "proportion", "p")
    actual = pick(
        "actual_proportion",
        "actual_proportion_of_rows",
        "actual_p",
        "realized_proportion",
    )
    seed = pick("seed", "random_seed", "rng_seed")
    experiment_id = pick("experiment_id")
    source_sha = pick("source_sha256", "source_file_sha256", "reference_sha256")
    if source_sha is None and isinstance(truth.get("source"), Mapping):
        source_sha = truth["source"].get("sha256") or truth["source"].get("source_sha256")
    if nominal is not None:
        nominal = float(nominal)
    if actual is not None:
        actual = float(actual)
    if seed is not None:
        seed = int(seed)
    return {
        "experiment_id": None if experiment_id is None else str(experiment_id),
        "contamination": None if contamination is None else str(contamination),
        "nominal_proportion": nominal,
        "actual_proportion": actual,
        "seed": seed,
        "source_sha256": None if source_sha is None else str(source_sha),
    }


def validate_truth_bundle(
    truth: Mapping[str, Any],
    reference_sha256: str,
) -> dict[str, Any]:
    """校验单份 truth 的集合自洽性并返回元数据；不一致时抛 ValueError。"""
    meta = truth_meta(truth)
    if meta["contamination"] is None or meta["nominal_proportion"] is None:
        raise ValueError(f"truth 缺少污染类型/名义比例: {meta}")
    if meta["seed"] is None:
        raise ValueError(f"truth 缺少随机种子: {meta}")
    if meta["source_sha256"] is not None and meta["source_sha256"] != reference_sha256:
        raise ValueError(
            "truth.source_sha256 与当前参考文件不一致（注入结果过期）: "
            f"{meta['source_sha256']} != {reference_sha256}"
        )
    sets = truth_rule_sets(truth)
    mismatches: dict[str, list[int]] = {}
    for rule_key, group in sets.items():
        if group["expected"]:
            expected = group["baseline"] | group["injected"]
            if expected != group["expected"]:
                mismatches[rule_key] = sorted(expected ^ group["expected"])
    if mismatches:
        raise ValueError(f"truth 集合不自洽（expected != baseline ∪ injected）: {mismatches}")
    return meta


# ---------------------------------------------------------------------------
# 检测指标
# ---------------------------------------------------------------------------
def build_detection_row(
    *,
    experiment_id: str,
    dataset: str,
    contamination: str,
    nominal_proportion: float | None,
    actual_proportion: float | None,
    seed: int | None,
    file: str,
    rule_key: str,
    rule_id: str,
    column: str | None,
    predicted: Iterable[int],
    truth_injected: Iterable[int],
    truth_baseline: Iterable[int] = (),
    baseline_handling: str = BASELINE_HANDLING,
    notes: str = "",
) -> dict[str, Any]:
    """计算单文件 × 单规则的检测指标。

    计分预测集合 ``scored = predicted - (baseline_only)``，其中
    ``baseline_only = (predicted ∩ baseline) - truth_injected``。
    于是 ``predicted_count = TP + FP``，``truth_count = TP + FN``；
    precision 分母为 0 → None，recall 分母为 0 → None。
    基线问题既不算 FP，也不进入 precision 的预测分母；若某 row_id 同时在
    注入真值与基线中，以注入真值优先（不制造 FN）。
    """
    predicted_set = {int(value) for value in predicted}
    truth_set = {int(value) for value in truth_injected}
    baseline_set = {int(value) for value in truth_baseline}
    baseline_only = (predicted_set & baseline_set) - truth_set
    scored = predicted_set - baseline_only

    tp = len(scored & truth_set)
    fp = len(scored - truth_set)
    fn = len(truth_set - scored)
    predicted_count = len(scored)
    truth_count = len(truth_set)
    precision = (tp / predicted_count) if predicted_count > 0 else None
    recall = (tp / truth_count) if truth_count > 0 else None

    return {
        "experiment_id": experiment_id,
        "dataset": dataset,
        "contamination": contamination,
        "nominal_proportion": nominal_proportion,
        "actual_proportion": actual_proportion,
        "seed": seed,
        "file": file,
        "rule_key": rule_key,
        "rule_id": rule_id,
        "column": column,
        "predicted_count": predicted_count,
        "truth_count": truth_count,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "baseline_count": len(baseline_set),
        "baseline_excluded_count": len(baseline_only),
        "raw_predicted_count": len(predicted_set),
        "baseline_handling": baseline_handling,
        "notes": notes,
    }


def aggregate_detection(
    rows: Sequence[Mapping[str, Any]],
    group_cols: Sequence[str],
) -> list[dict[str, Any]]:
    """按 group_cols 合并 TP/FP/FN（micro 口径），空分母仍为 None。"""
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(column) for column in group_cols)
        groups.setdefault(key, []).append(row)

    count_cols = (
        "predicted_count",
        "truth_count",
        "tp",
        "fp",
        "fn",
        "baseline_count",
        "baseline_excluded_count",
        "raw_predicted_count",
    )
    output: list[dict[str, Any]] = []
    for key, group in groups.items():
        item: dict[str, Any] = dict(zip(group_cols, key))
        for column in count_cols:
            item[column] = sum(int(row.get(column) or 0) for row in group)
        item["n_files"] = len(group)
        item["n_files_precision_null"] = sum(
            1 for row in group if int(row.get("predicted_count") or 0) == 0
        )
        item["n_files_recall_null"] = sum(
            1 for row in group if int(row.get("truth_count") or 0) == 0
        )
        item["n_files_with_fp"] = sum(
            1 for row in group if int(row.get("fp") or 0) > 0
        )
        item["n_files_with_fn"] = sum(
            1 for row in group if int(row.get("fn") or 0) > 0
        )
        item["precision"] = (
            item["tp"] / item["predicted_count"] if item["predicted_count"] > 0 else None
        )
        item["recall"] = (
            item["tp"] / item["truth_count"] if item["truth_count"] > 0 else None
        )
        output.append(item)
    return output


# ---------------------------------------------------------------------------
# 多种子汇总（不静默丢 null；样本标准差 ddof=1）
# ---------------------------------------------------------------------------
def _mean_std_min_max(
    values: Sequence[float],
) -> tuple[float | None, float | None, float | None, float | None]:
    if not values:
        return None, None, None, None
    mean = sum(values) / len(values)
    std = statistics.stdev(values) if len(values) >= 2 else None
    return mean, std, min(values), max(values)


def aggregate_run_metrics(
    rows: Sequence[Mapping[str, Any]],
    group_cols: Sequence[str],
) -> list[dict[str, Any]]:
    """按组汇总 S0–S3 的绝对偏移与方向变化。

    * 均值/样本标准差（ddof=1）只在非空值上计算，同时记录可用/缺失数量；
    * 状态名与数量（含 ``insufficient_data``、``low_sample``）始终保留；
    * 方向变化率分母为两侧均可比较的运行数，无法比较时率也是 None。
    """
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(column) for column in group_cols)
        groups.setdefault(key, []).append(row)

    output: list[dict[str, Any]] = []
    for key, group in groups.items():
        n_runs = len(group)
        status_counts: dict[str, int] = {}
        for row in group:
            status = row.get("status")
            status_key = "missing" if is_missing(status) else str(status)
            status_counts[status_key] = status_counts.get(status_key, 0) + 1

        abs_devs = [
            value
            for row in group
            if (value := finite_float(row.get("absolute_deviation"))) is not None
        ]
        differences = [
            value
            for row in group
            if (value := finite_float(row.get("difference"))) is not None
        ]
        reference_values = [
            value
            for row in group
            if (value := finite_float(row.get("reference_difference"))) is not None
        ]
        direction_values = [as_bool(row.get("direction_changed")) for row in group]
        comparable = [value for value in direction_values if value is not None]
        changed = sum(1 for value in comparable if value)
        low_sample_count = sum(
            1 for row in group if as_bool(row.get("low_sample")) is True
        )

        abs_mean, abs_std, abs_min, abs_max = _mean_std_min_max(abs_devs)
        diff_mean, diff_std, diff_min, diff_max = _mean_std_min_max(differences)

        item: dict[str, Any] = dict(zip(group_cols, key))
        item.update(
            {
                "n_runs": n_runs,
                "status_counts": "; ".join(
                    f"{name}={count}" for name, count in sorted(status_counts.items())
                ),
                "n_ok": status_counts.get("ok", 0),
                "n_insufficient_data": status_counts.get("insufficient_data", 0),
                "n_other_status": sum(
                    count
                    for name, count in status_counts.items()
                    if name not in {"ok", "insufficient_data"}
                ),
                "n_low_sample": low_sample_count,
                "n_abs_dev_available": len(abs_devs),
                "n_abs_dev_null": n_runs - len(abs_devs),
                "mean_absolute_deviation": abs_mean,
                "std_absolute_deviation": abs_std,
                "min_absolute_deviation": abs_min,
                "max_absolute_deviation": abs_max,
                "mean_difference": diff_mean,
                "std_difference": diff_std,
                "min_difference": diff_min,
                "max_difference": diff_max,
                "reference_difference": reference_values[0] if reference_values else None,
                "n_reference_difference_available": len(reference_values),
                "n_reference_difference_distinct": len(
                    {round(value, 12) for value in reference_values}
                ),
                "n_direction_comparable": len(comparable),
                "n_direction_changed": changed,
                "n_direction_changed_null": n_runs - len(comparable),
                "direction_changed_rate": (
                    changed / len(comparable) if comparable else None
                ),
            }
        )
        output.append(item)
    return output


def summarize_timings(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """按规模汇总 timings.csv 的每次耗时（中位数、最小、最大）。"""
    groups: dict[int, list[float]] = {}
    for row in rows:
        elapsed = finite_float(row.get("elapsed_seconds"))
        if elapsed is None:
            continue
        groups.setdefault(int(row["size_rows"]), []).append(elapsed)
    output: list[dict[str, Any]] = []
    for size in sorted(groups):
        values = groups[size]
        output.append(
            {
                "size_rows": size,
                "n_timed_runs": len(values),
                "median_seconds": statistics.median(values),
                "mean_seconds": sum(values) / len(values),
                "min_seconds": min(values),
                "max_seconds": max(values),
                "all_seconds": sorted(values),
            }
        )
    return output


# ---------------------------------------------------------------------------
# CSV / JSON 写出（None 写为空字符串，不写 nan/None 文本）
# ---------------------------------------------------------------------------
def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            converted = value.item()
        except Exception:  # pragma: no cover
            converted = value
        value = converted
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        return repr(value) if math.isfinite(value) else ""
    return value


def write_csv(
    path: Path | str,
    rows: Iterable[Mapping[str, Any]],
    columns: Sequence[str],
) -> int:
    """写出 UTF-8（无 BOM）CSV；缺失值写成空字段，布尔为 True/False。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(columns),
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _csv_cell(row.get(column)) for column in columns})
            count += 1
    return count


def write_json(path: Path | str, payload: Mapping[str, Any]) -> None:
    """写出严格的 UTF-8 JSON（allow_nan=False，缩进 2，末尾换行）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# 真实 dataprism 批处理管线（延迟导入；不修改输入）
# ---------------------------------------------------------------------------
def import_dataprism() -> dict[str, Any]:
    """导入真实 dataprism 公共函数并返回对象表（供计时前预热）。"""
    from dataprism.io import load_csv
    from dataprism.models import CsvOptions, PRESET_SCENARIOS
    from dataprism.quality import inspect_dataset
    from dataprism.scenarios import run_scenario
    from dataprism.schema import apply_schema, validate_config
    from dataprism.sensitivity import summarize_sensitivity
    from dataprism.stratification import analyze_strata

    return {
        "load_csv": load_csv,
        "CsvOptions": CsvOptions,
        "PRESET_SCENARIOS": PRESET_SCENARIOS,
        "inspect_dataset": inspect_dataset,
        "run_scenario": run_scenario,
        "apply_schema": apply_schema,
        "validate_config": validate_config,
        "summarize_sensitivity": summarize_sensitivity,
        "analyze_strata": analyze_strata,
    }


def execute_pipeline(
    csv_bytes: bytes,
    filename: str,
    schema: Sequence[Any],
    config: Any,
    *,
    options: Any | None = None,
    strata_scenarios: Sequence[str] = ("S0",),
) -> dict[str, Any]:
    """单文件端到端核心管线（真实 dataprism 函数）：

    ``load_csv → apply_schema → validate_config → inspect_dataset →
    4×run_scenario → summarize_sensitivity → analyze_strata``。

    返回 loaded/typed_df/issues/results/sensitivity/strata；processed_df 保留在
    results 中供后续审计与分层使用。``strata_scenarios`` 指定对哪些方案运行
    分层分析（主实验对 S0–S3 都运行；计时按约定只对 S0 运行）。
    """
    api = import_dataprism()
    loaded = api["load_csv"](csv_bytes, filename, options or api["CsvOptions"]())
    typed_df, conversion_issues = api["apply_schema"](loaded.raw_df, schema)
    api["validate_config"](typed_df, schema, config)
    quality_issues = api["inspect_dataset"](loaded.raw_df, typed_df, schema)
    issues = list(conversion_issues) + list(quality_issues)
    results = [
        api["run_scenario"](loaded.raw_df, typed_df, config, scenario)
        for scenario in api["PRESET_SCENARIOS"]
    ]
    sensitivity = api["summarize_sensitivity"](results, config.zero_tolerance)
    strata: dict[str, Any] = {}
    wanted = set(strata_scenarios)
    for result in results:
        scenario_id = result.scenario.id
        if scenario_id in wanted:
            strata[scenario_id] = api["analyze_strata"](
                result.processed_df, config, scenario_id
            )
    return {
        "loaded": loaded,
        "typed_df": typed_df,
        "issues": issues,
        "results": results,
        "sensitivity": sensitivity,
        "strata": strata,
    }


# ---------------------------------------------------------------------------
# 复现校验用的规范化摘要（覆盖 issues / 审计 / 统计 / 分层 / 处理后数据）
# ---------------------------------------------------------------------------
def _json_safe(value: Any) -> Any:
    """把 dataclass/numpy/tuple 等转成严格 JSON 可序列化值。"""
    import dataclasses

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _json_safe(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            item = value.item()
        except Exception:  # pragma: no cover
            item = value
        if item is not value:
            return _json_safe(item)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        _json_safe(payload),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _dataframe_digest(frame: Any) -> str:
    payload = frame.to_csv(index=True, lineterminator="\n").encode("utf-8")
    return sha256_bytes(payload)


def pipeline_digest(pipeline: Mapping[str, Any]) -> str:
    """对一次管线运行的全部结果做规范化 SHA-256（复现校验用）。"""
    loaded = pipeline["loaded"]
    summary: dict[str, Any] = {
        "input_sha256": loaded.sha256,
        "raw_shape": list(loaded.raw_df.shape),
        "raw_columns": [str(column) for column in loaded.raw_df.columns],
        "issues": list(pipeline["issues"]),
        "results": [],
        "sensitivity": pipeline["sensitivity"],
        "strata": dict(pipeline["strata"]),
    }
    for result in pipeline["results"]:
        summary["results"].append(
            {
                "scenario": result.scenario,
                "comparison": result.comparison,
                "audit": list(result.audit),
                "processed_sha256": _dataframe_digest(result.processed_df),
            }
        )
    return sha256_bytes(_canonical_json(summary).encode("utf-8"))


def run_reproducibility_check(
    csv_bytes: bytes,
    filename: str,
    schema: Sequence[Any],
    config: Any,
    *,
    options: Any | None = None,
    runs: int = 2,
    strata_scenarios: Sequence[str] = SCENARIO_IDS,
) -> dict[str, Any]:
    """对同一输入字节与配置独立运行多次，比较规范化摘要是否完全一致。"""
    digests: list[str] = []
    for _ in range(runs):
        pipeline = execute_pipeline(
            csv_bytes,
            filename,
            schema,
            config,
            options=options,
            strata_scenarios=strata_scenarios,
        )
        digests.append(pipeline_digest(pipeline))
    return {
        "runs": runs,
        "input_sha256": sha256_bytes(csv_bytes),
        "digests": digests,
        "identical": len(set(digests)) == 1,
    }


# ---------------------------------------------------------------------------
# 合成数据与计时
# ---------------------------------------------------------------------------
def synthetic_schema() -> list[Any]:
    """计时合成表的固定字段配置：4 列，score 数值无缺失、无范围限制。"""
    from dataprism.models import ColumnSpec

    return [
        ColumnSpec("record_id", "id"),
        ColumnSpec("group", "categorical"),
        ColumnSpec("site", "categorical"),
        ColumnSpec("score", "numeric"),
    ]


def synthetic_config() -> Any:
    """计时合成表的固定分析配置（A/B 两组，按 site 分层）。"""
    from dataprism.models import AnalysisConfig

    return AnalysisConfig(
        group_col="group",
        value_col="score",
        group_a="A",
        group_b="B",
        stratum_col="site",
        iqr_multiplier=1.5,
        min_group_n=5,
        zero_tolerance=1e-9,
    )


def generate_synthetic_frame(n_rows: int, seed: int = SYNTHETIC_SEED) -> Any:
    """生成固定种子 42 的合成内存表：record_id, group, site, score（无缺失）。"""
    import numpy as np
    import pandas as pd

    if n_rows < 20:
        raise ValueError("n_rows 至少为 20，才能覆盖 A/B 两组及分层")
    rng = np.random.default_rng(seed)
    group_values = np.resize(np.array(["A", "B"], dtype=object), n_rows).copy()
    site_values = np.resize(np.array(["site1", "site2", "site3"], dtype=object), n_rows).copy()
    rng.shuffle(group_values)
    rng.shuffle(site_values)
    scores = np.round(rng.normal(loc=70.0, scale=10.0, size=n_rows), 3)
    return pd.DataFrame(
        {
            "record_id": np.arange(1, n_rows + 1, dtype="int64"),
            "group": group_values,
            "site": site_values,
            "score": scores,
        }
    )


def prepare_synthetic_csv(
    n_rows: int,
    seed: int = SYNTHETIC_SEED,
    *,
    max_bytes: int = 20 * 1024 * 1024,
    max_columns: int = 100,
) -> tuple[Any, bytes]:
    """构造合成表并生成 CSV bytes；此函数不在计时范围内。

    返回 ``(frame, csv_bytes)``，并断言满足上传限制（<20 MiB、<=100 列、
    行数不超过 100,000）。
    """
    if n_rows > 100_000:
        raise ValueError("合成表行数不得超过上传上限 100,000")
    frame = generate_synthetic_frame(n_rows, seed)
    if frame.shape[1] > max_columns:
        raise ValueError("合成表列数超过上限")
    csv_bytes = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    if len(csv_bytes) >= max_bytes:
        raise ValueError(
            f"合成 CSV 为 {len(csv_bytes)} bytes，超过上传上限 {max_bytes} bytes"
        )
    return frame, csv_bytes


def timed_pipeline(
    csv_bytes: bytes,
    filename: str,
    schema: Sequence[Any],
    config: Any,
    *,
    options: Any | None = None,
    strata_scenarios: Sequence[str] = ("S0",),
) -> tuple[float, dict[str, Any]]:
    """仅对核心管线计时（time.perf_counter）；CSV bytes 在调用前已准备好。"""
    started = time.perf_counter()
    pipeline = execute_pipeline(
        csv_bytes,
        filename,
        schema,
        config,
        options=options,
        strata_scenarios=strata_scenarios,
    )
    elapsed = time.perf_counter() - started
    return elapsed, pipeline


# ---------------------------------------------------------------------------
# 环境、Git 与内存信息（真实采集，缺失则如实省略）
# ---------------------------------------------------------------------------
def _memory_info() -> dict[str, Any] | None:
    memory = None
    try:
        import psutil  # type: ignore

        memory = psutil.virtual_memory()
        return {
            "total_bytes": int(memory.total),
            "available_bytes": int(memory.available),
            "source": "psutil.virtual_memory",
        }
    except Exception:
        memory = None

    if sys.platform == "win32":
        try:
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return {
                    "total_bytes": int(status.ullTotalPhys),
                    "available_bytes": int(status.ullAvailPhys),
                    "source": "ctypes.windll.kernel32.GlobalMemoryStatusEx",
                }
        except Exception:
            return None
    return None


def collect_git_info(root: Path | str | None = None) -> dict[str, Any] | None:
    """收集真实 Git 提交信息；无 git 或失败时返回 None（metadata 中省略）。"""
    if shutil.which("git") is None:
        return None
    cwd = str(root) if root is not None else None
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        if commit.returncode != 0 or not commit.stdout.strip():
            return None
        info: dict[str, Any] = {"commit": commit.stdout.strip()}
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        if branch.returncode == 0 and branch.stdout.strip():
            info["branch"] = branch.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        if status.returncode == 0:
            info["dirty"] = bool(status.stdout.strip())
        return info
    except Exception:
        return None


def collect_environment(root: Path | str | None = None) -> dict[str, Any]:
    """采集真实的 Python/依赖/平台/CPU/内存/Git 环境信息。"""
    packages: dict[str, str] = {}
    for distribution in (
        "dataprism",
        "pandas",
        "numpy",
        "plotly",
        "nbformat",
        "nbclient",
        "ipykernel",
        "jupyter-core",
        "pytest",
        "Jinja2",
        "streamlit",
        "icontract",
    ):
        try:
            packages[distribution] = importlib_metadata.version(distribution)
        except importlib_metadata.PackageNotFoundError:
            continue
    try:
        import dataprism as _dataprism

        packages["dataprism"] = getattr(_dataprism, "__version__", packages.get("dataprism", "unknown"))
    except Exception:
        packages.setdefault("dataprism", "unavailable")

    environment: dict[str, Any] = {
        "captured_at_utc": utc_now_iso(),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
            "compiler": platform.python_compiler(),
        },
        "platform": {
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor() or None,
        },
        "cpu_count": os.cpu_count(),
        "memory": _memory_info(),
        "packages": packages,
    }
    git_info = collect_git_info(root)
    if git_info is not None:
        environment["git"] = git_info
    return environment
