#!/usr/bin/env python
"""DataPrism 真实污染实验评测流水线（Student Performance 数学数据）。

运行（仓库根目录）::

    .\\.venv\\Scripts\\python.exe scripts\\run_evaluation.py

产物写入 ``evaluation/``（可用 ``--output-dir`` 改写）：

* ``results.csv``：参考 4 行 + 75 个污染文件 × S0–S3 = 304 行；
* ``detection_metrics.csv``：76 个文件（含参考）× 5 个评估规则键 = 380 行；
* ``iqr_candidates.csv``：76 个文件的 IQR 候选信息（不参与 precision/recall）；
* ``timings.csv``：1,000 / 10,000 / 100,000 行合成数据的每次计时与中位数；
* ``run_metadata.json``：真实 UTC 时间、环境、步骤定义、输入规模与复现摘要。

口径（与 docs/assumptions.md 第 7–8 节、scripts/_evaluation.py 一致）：

* 参考 = ``data/processed/student_mat.csv``（未污染）；每个污染文件都与**同一方案**
  的参考结果比较：``absolute_deviation = abs(diff_processed - diff_reference)``，
  两侧差值任一侧不可计算/非有限则为空；``direction_changed`` 仅在两侧 direction
  均非空时比较（direction 由 compare_groups 按 ``zero_tolerance`` 判定）。
* ``removed_count`` = 审计中除 ``retain_groups`` 外各步骤 ``removed_row_ids`` 的并集
  大小；``imputed_count`` = 审计中全部 ``CellChange`` 数（S3 中位数填补）；
  ``iqr_removed_count`` = ``filter_iqr`` 删除数；``iqr_candidate_count`` = 体检
  G3 的 iqr_candidate 数（仅信息项，不参与检测真值）。
* 检测真值只取 truth ``injected_rule_row_ids``；``baseline_rule_row_ids`` 中已有
  问题不计 FP，也不进 precision 的预测分母；TP/FP/FN 为整数；空分母时
  precision/recall 写空字符串（CSV null），绝不写 100%。IQR 候选不是真值。
* 计时仅覆盖 ``load_csv → apply_schema → validate_config → inspect_dataset →
  4×run_scenario → summarize_sensitivity → analyze_strata(S0)``；合成表与 CSV
  bytes 的准备在计时之外（固定种子 42，4 列、数值无缺失）。
* ``data/injected`` 缺失/过期时调用 ``scripts/inject_quality_issues.py`` 重生成
  （不改动其代码）；``--no-inject`` 可禁止自动重生成并直接报错。
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
for _path in (SCRIPT_DIR, ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import _evaluation as ev  # noqa: E402  (scripts 目录在 sys.path 中)

CONFIG_PATH = ROOT / "configs" / "datasets" / "student_mat.json"
INJECTOR_PATH = ROOT / "scripts" / "inject_quality_issues.py"
INJECTED_DIR = ROOT / "data" / "injected"

OUTPUT_FILES = {
    "results": "results.csv",
    "detection": "detection_metrics.csv",
    "iqr": "iqr_candidates.csv",
    "timings": "timings.csv",
    "metadata": "run_metadata.json",
}

CONTAMINATION_LABELS = {
    "random_missing": "随机缺失",
    "duplicate_rows": "完全重复",
    "type_error": "类型错误",
    "range_error": "范围错误",
    "selective_missing": "选择性缺失",
}


# ---------------------------------------------------------------------------
# 路径 / 配置 / 注入状态
# ---------------------------------------------------------------------------
def _rel(path: Path, root: Path = ROOT) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _json_sha256(payload: Any) -> str:
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def load_student_inputs(config_path: Path = CONFIG_PATH) -> tuple[dict[str, Any], list[Any], Any, Any]:
    """读取 student_mat 配置并构造真实 dataprism 的 schema / config / CsvOptions。"""
    from dataprism.models import AnalysisConfig, ColumnSpec, CsvOptions

    config_doc = json.loads(config_path.read_text(encoding="utf-8"))
    schema = [
        ColumnSpec(
            name=item["name"],
            kind=item["kind"],
            minimum=item.get("minimum"),
            maximum=item.get("maximum"),
        )
        for item in config_doc["schema"]
    ]
    analysis = config_doc["analysis"]
    analysis_config = AnalysisConfig(
        group_col=analysis["group_col"],
        value_col=analysis["value_col"],
        group_a=analysis["group_a"],
        group_b=analysis["group_b"],
        stratum_col=analysis.get("stratum_col"),
        iqr_multiplier=float(analysis.get("iqr_multiplier", 1.5)),
        min_group_n=int(analysis.get("min_group_n", 5)),
        zero_tolerance=float(analysis.get("zero_tolerance", 1e-9)),
    )
    csv_raw = config_doc.get("csv_options", {}) or {}
    csv_options = CsvOptions(
        encoding=csv_raw.get("encoding"),
        missing_tokens=tuple(csv_raw.get("missing_tokens", []) or []),
    )
    return config_doc, schema, analysis_config, csv_options


def _inspect_injection(
    reference_sha: str,
    dataset_id: str,
    config_sha: str,
    rule_keys: Sequence[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """校验 data/injected 的完整性、新鲜度与 truth 自洽性；返回按设计排序的条目。"""
    injected_dir = INJECTED_DIR
    if not injected_dir.exists():
        return [], [f"目录不存在: {_rel(injected_dir)}"]

    expected: list[tuple[str, str, float, int]] = []
    for contamination in ev.CONTAMINATION_TYPES:
        for proportion in ev.NOMINAL_PROPORTIONS:
            for seed in ev.SEEDS:
                expected.append(
                    (
                        ev.student_experiment_id(contamination, proportion, seed),
                        contamination,
                        proportion,
                        seed,
                    )
                )

    items: list[dict[str, Any]] = []
    errors: list[str] = []
    for experiment_id, contamination, proportion, seed in expected:
        truth_path = injected_dir / f"{experiment_id}.truth.json"
        csv_path = injected_dir / f"{experiment_id}.csv"
        if not truth_path.exists() or not csv_path.exists():
            errors.append(f"{experiment_id}: CSV 或 truth 文件缺失")
            continue
        try:
            truth = json.loads(truth_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - 校验失败需要汇总报告
            errors.append(f"{experiment_id}: truth JSON 解析失败: {exc}")
            continue
        try:
            meta = ev.validate_truth_bundle(truth, reference_sha)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{experiment_id}: {exc}")
            continue
        if meta["experiment_id"] != experiment_id:
            errors.append(
                f"{experiment_id}: truth.experiment_id={meta['experiment_id']!r} 与文件名不一致"
            )
            continue
        if meta["contamination"] != contamination:
            errors.append(
                f"{experiment_id}: truth.contamination={meta['contamination']!r} 与设计不一致"
            )
            continue
        if not math.isclose(meta["nominal_proportion"], proportion, rel_tol=1e-12, abs_tol=1e-15):
            errors.append(
                f"{experiment_id}: truth.nominal_proportion={meta['nominal_proportion']!r} 与设计不一致"
            )
            continue
        if meta["seed"] != seed:
            errors.append(f"{experiment_id}: truth.seed={meta['seed']!r} 与设计不一致")
            continue
        if meta["source_sha256"] is None:
            errors.append(f"{experiment_id}: truth 缺少 source_sha256")
            continue
        if meta["actual_proportion"] is None:
            errors.append(f"{experiment_id}: truth 缺少 actual_proportion")
            continue
        if truth.get("dataset") not in (None, dataset_id):
            errors.append(
                f"{experiment_id}: truth.dataset={truth.get('dataset')!r} 与配置 {dataset_id!r} 不一致"
            )
            continue
        if truth.get("source_config") is not None:
            if _json_sha256(truth["source_config"]) != config_sha:
                errors.append(
                    f"{experiment_id}: truth.source_config 与当前 configs/datasets/student_mat.json 不一致（过期）"
                )
                continue
        try:
            sets = ev.truth_rule_sets(truth)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{experiment_id}: {exc}")
            continue
        missing_keys = [key for key in rule_keys if key not in sets]
        if missing_keys:
            errors.append(f"{experiment_id}: truth 缺少规则键 {missing_keys}")
            continue
        items.append(
            {
                "experiment_id": experiment_id,
                "truth": truth,
                "truth_path": truth_path,
                "csv_path": csv_path,
                "meta": meta,
                "contamination": contamination,
                "nominal_proportion": proportion,
                "seed": seed,
            }
        )

    if not errors and len(items) != len(expected):
        errors.append(f"期望 {len(expected)} 个注入文件，实际 {len(items)} 个")
    return items, errors


def run_injector() -> None:
    """调用 demo-inject 的生成器（不修改其代码），把 stdout/stderr 如实打印。"""
    if not INJECTOR_PATH.exists():
        raise FileNotFoundError(
            f"缺少注入器 {INJECTOR_PATH}，无法生成 data/injected；请先完成 demo-inject 任务。"
        )
    completed = subprocess.run(
        [sys.executable, str(INJECTOR_PATH)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.stdout.strip():
        print(completed.stdout.rstrip(), flush=True)
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(
            f"scripts/inject_quality_issues.py 退出码 {completed.returncode}: {detail[-2000:]}"
        )


def ensure_injection(
    reference_sha: str,
    dataset_id: str,
    config_doc: dict[str, Any],
    rule_keys: Sequence[str],
    *,
    auto_generate: bool = True,
) -> tuple[list[dict[str, Any]], str, float]:
    """返回 (truth 条目, action, 耗时秒)。过期/缺失时自动调用注入器重生成。"""
    config_sha = _json_sha256(config_doc)
    started = time.perf_counter()
    items, errors = _inspect_injection(reference_sha, dataset_id, config_sha, rule_keys)
    action = "reused"
    if errors:
        preview = "; ".join(errors[:5])
        if not auto_generate:
            raise RuntimeError(
                f"data/injected 缺失或过期（{len(errors)} 项），且已指定 --no-inject: {preview}"
            )
        print(
            f"[evaluation] data/injected 缺失或过期（{len(errors)} 项: {preview}），"
            "调用 scripts/inject_quality_issues.py 重新生成 ...",
            flush=True,
        )
        run_injector()
        action = "regenerated"
        items, errors = _inspect_injection(reference_sha, dataset_id, config_sha, rule_keys)
    if errors:
        raise RuntimeError(
            "data/injected 校验失败（自动重生成后仍不通过）: " + "; ".join(errors[:10])
        )
    return items, action, round(time.perf_counter() - started, 3)


# ---------------------------------------------------------------------------
# 计时基准
# ---------------------------------------------------------------------------
def run_timing_benchmark(repeats: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """对 1k/10k/100k 行合成表测量约定端到端核心管线；返回每次与中位数汇总。"""
    if repeats < 1:
        raise ValueError("--timing-repeats 必须 >= 1")
    # 模块导入发生在计时之外（dataprism 公共函数已真实可用后才会走到这里）。
    ev.import_dataprism()
    schema = ev.synthetic_schema()
    config = ev.synthetic_config()

    all_rows: list[dict[str, Any]] = []
    for size_rows in ev.TIMING_SIZES:
        # 构造合成表 + 生成 CSV bytes 均在计时之外（仅计管线本身）。
        frame, csv_bytes = ev.prepare_synthetic_csv(size_rows, seed=ev.SYNTHETIC_SEED)
        per_size: list[dict[str, Any]] = []
        for repeat in range(1, repeats + 1):
            gc.collect()  # 计时外
            elapsed, pipeline = ev.timed_pipeline(
                csv_bytes,
                f"synthetic_{size_rows}.csv",
                schema,
                config,
                options=None,
                strata_scenarios=("S0",),
            )
            loaded = pipeline["loaded"]
            results = pipeline["results"]
            strata = pipeline["strata"].get("S0")
            statuses = [result.comparison.status for result in results]
            if strata is None:
                raise RuntimeError("计时管线未返回 S0 分层结果")
            verified = (
                len(loaded.raw_df) == size_rows
                and len(pipeline["typed_df"]) == size_rows
                and list(loaded.raw_df.columns) == list(ev.SYNTHETIC_COLUMNS)
                and len(results) == 4
                and all(status == "ok" for status in statuses)
                and len(pipeline["sensitivity"].calculable_ids) == 4
                and len(strata.strata) == 3
                and all(not result.comparison.low_sample for result in results)
            )
            if not verified:
                raise RuntimeError(
                    f"计时合成数据管线校验失败: size={size_rows}, repeat={repeat}, "
                    f"statuses={statuses}, rows={len(loaded.raw_df)}, strata={len(strata.strata)}"
                )
            per_size.append(
                {
                    "size_rows": size_rows,
                    "repeat": repeat,
                    "repeat_count": repeats,
                    "elapsed_seconds": elapsed,
                    "csv_bytes": len(csv_bytes),
                    "csv_mib": len(csv_bytes) / (1024 * 1024),
                    "column_count": int(frame.shape[1]),
                    "rows_loaded": int(len(loaded.raw_df)),
                    "verified": bool(verified),
                    "scenario_statuses": "|".join(statuses),
                    "strata_complete_reversal": bool(strata.complete_reversal),
                    "input_seed": ev.SYNTHETIC_SEED,
                    "pipeline": ev.TIMING_PIPELINE,
                    "timed_steps": " > ".join(ev.TIMING_TIMED_STEPS),
                    "csv_prep_timed": False,
                    "notes": (
                        "elapsed_seconds = one repeat, time.perf_counter around core pipeline only; "
                        "synthetic frame and CSV bytes prepared before timer; verification after timer; "
                        "gc.collect() outside timer"
                    ),
                }
            )
        elapsed_values = [row["elapsed_seconds"] for row in per_size]
        median_seconds = statistics.median(elapsed_values)
        for row in per_size:
            row["median_seconds"] = median_seconds
            row["min_seconds"] = min(elapsed_values)
            row["max_seconds"] = max(elapsed_values)
        all_rows.extend(per_size)

    summary = ev.summarize_timings(all_rows)
    by_size: dict[int, list[dict[str, Any]]] = {}
    for row in all_rows:
        by_size.setdefault(int(row["size_rows"]), []).append(row)
    for entry in summary:
        rows = by_size[int(entry["size_rows"])]
        entry["csv_bytes"] = rows[0]["csv_bytes"]
        entry["csv_mib"] = rows[0]["csv_mib"]
        entry["column_count"] = rows[0]["column_count"]
        entry["all_verified"] = all(bool(row["verified"]) for row in rows)
    return all_rows, summary


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _reference_iqr_row(
    reference_sha: str,
    reference_rel: str,
    iqr_info: dict[str, Any],
    value_col: str,
    multiplier: float,
    dataset_id: str,
) -> dict[str, Any]:
    return {
        "experiment_id": ev.REFERENCE_EXPERIMENT_ID,
        "dataset": dataset_id,
        "contamination": ev.REFERENCE_CONTAMINATION,
        "nominal_proportion": ev.REFERENCE_NOMINAL_PROPORTION,
        "actual_proportion": ev.REFERENCE_ACTUAL_PROPORTION,
        "seed": None,
        "file": reference_rel,
        "value_col": value_col,
        "iqr_candidate_count": iqr_info["count"],
        "baseline_iqr_candidate_count": iqr_info["count"],
        "candidate_delta_vs_reference": 0,
        "iqr_skipped": bool(iqr_info["skipped"]),
        "iqr_skip_reason": iqr_info["skip_reason"],
        "iqr_q1": iqr_info["q1"],
        "iqr_q3": iqr_info["q3"],
        "iqr_lower": iqr_info["lower"],
        "iqr_upper": iqr_info["upper"],
        "iqr_multiplier": (
            iqr_info["multiplier"] if iqr_info["multiplier"] is not None else multiplier
        ),
        "iqr_candidate_row_ids": ";".join(str(row_id) for row_id in sorted(iqr_info["row_ids"])),
        "notes": (
            "reference: IQR candidates are informational only; not ground truth; "
            "excluded from precision/recall"
        ),
    }


def _injected_iqr_row(
    *,
    meta: dict[str, Any],
    dataset_id: str,
    file_rel: str,
    value_col: str,
    iqr_info: dict[str, Any],
    reference_count: int,
    multiplier: float,
) -> dict[str, Any]:
    return {
        "experiment_id": meta["experiment_id"],
        "dataset": dataset_id,
        "contamination": meta["contamination"],
        "nominal_proportion": meta["nominal_proportion"],
        "actual_proportion": meta["actual_proportion"],
        "seed": meta["seed"],
        "file": file_rel,
        "value_col": value_col,
        "iqr_candidate_count": iqr_info["count"],
        "baseline_iqr_candidate_count": reference_count,
        "candidate_delta_vs_reference": iqr_info["count"] - reference_count,
        "iqr_skipped": bool(iqr_info["skipped"]),
        "iqr_skip_reason": iqr_info["skip_reason"],
        "iqr_q1": iqr_info["q1"],
        "iqr_q3": iqr_info["q3"],
        "iqr_lower": iqr_info["lower"],
        "iqr_upper": iqr_info["upper"],
        "iqr_multiplier": (
            iqr_info["multiplier"] if iqr_info["multiplier"] is not None else multiplier
        ),
        "iqr_candidate_row_ids": ";".join(str(row_id) for row_id in sorted(iqr_info["row_ids"])),
        "notes": (
            "IQR candidates are informational only; not ground truth; "
            "excluded from precision/recall; delta vs reference is descriptive only"
        ),
    }


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    """执行完整评测并写出全部产物；返回元数据 dict（也已写入 metadata JSON）。"""
    started_utc = ev.utc_now_iso()
    started_perf = time.perf_counter()

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    config_doc, schema, analysis_config, csv_options = load_student_inputs(CONFIG_PATH)
    dataset_id = str(config_doc.get("dataset_id", ev.DATASET_ID))
    value_col = analysis_config.value_col
    id_col = next((column.name for column in schema if column.kind == "id"), ev.ID_COL)
    rule_specs = ev.build_rule_specs(value_col=value_col, id_col=id_col)
    rule_keys = tuple(str(spec["key"]) for spec in rule_specs)

    reference_file = ROOT / config_doc["file"]
    reference_bytes = reference_file.read_bytes()
    reference_sha = ev.sha256_bytes(reference_bytes)
    reference_rel = _rel(reference_file)

    # --- 1) 注入文件可用性（缺失/过期则调用注入器） ---
    truths, injection_action, injection_seconds = ensure_injection(
        reference_sha,
        dataset_id,
        config_doc,
        rule_keys,
        auto_generate=not bool(args.no_inject),
    )
    print(
        f"[evaluation] 注入文件 {len(truths)} 个（action={injection_action}），"
        f"参考 SHA-256={reference_sha[:12]}...",
        flush=True,
    )

    # --- 2) 参考文件：只运行一次，每个方案的结果作为同方案比较基准 ---
    print("[evaluation] 运行参考文件核心管线 ...", flush=True)
    ref_pipeline = ev.execute_pipeline(
        reference_bytes,
        reference_file.name,
        schema,
        analysis_config,
        options=csv_options,
        strata_scenarios=ev.SCENARIO_IDS,
    )
    reference_digest = ev.pipeline_digest(ref_pipeline)
    ref_results = {result.scenario.id: result for result in ref_pipeline["results"]}
    ref_comparisons = {sid: result.comparison for sid, result in ref_results.items()}
    ref_pred_sets = ev.prediction_sets(ref_pipeline["issues"], rule_specs)
    ref_iqr = ev.iqr_candidate_info(ref_pipeline["issues"], value_col)
    reference_row_count = int(len(ref_pipeline["loaded"].raw_df))
    reference_column_count = int(len(ref_pipeline["loaded"].raw_df.columns))

    result_rows: list[dict[str, Any]] = []
    detection_rows: list[dict[str, Any]] = []
    iqr_rows: list[dict[str, Any]] = []
    file_records: list[dict[str, Any]] = []

    reference_base: dict[str, Any] = {
        "experiment_id": ev.REFERENCE_EXPERIMENT_ID,
        "dataset": dataset_id,
        "contamination": ev.REFERENCE_CONTAMINATION,
        "nominal_proportion": ev.REFERENCE_NOMINAL_PROPORTION,
        "actual_proportion": ev.REFERENCE_ACTUAL_PROPORTION,
        "seed": None,
        "file": reference_rel,
        "source_sha256": reference_sha,
        "reference_file_sha256": reference_sha,
        "iqr_candidate_count": ref_iqr["count"],
    }
    reference_base.update(ev.sensitivity_fields(ref_pipeline["sensitivity"]))
    for scenario_id in ev.SCENARIO_IDS:
        result = ref_results[scenario_id]
        row = dict(reference_base)
        row.update(
            {
                "result_id": f"{ev.REFERENCE_EXPERIMENT_ID}__{scenario_id}",
                "scenario_id": scenario_id,
                "scenario_name": result.scenario.name,
            }
        )
        row.update(ev.comparison_fields(result.comparison, ref_comparisons[scenario_id]))
        row.update(ev.audit_metrics(result))
        row.update(ev.stratum_fields(ref_pipeline["strata"].get(scenario_id)))
        result_rows.append(row)

    iqr_rows.append(
        _reference_iqr_row(
            reference_sha, reference_rel, ref_iqr, value_col,
            analysis_config.iqr_multiplier, dataset_id,
        )
    )
    for spec in rule_specs:
        key = str(spec["key"])
        ref_predicted = set(ref_pred_sets[key])
        detection_rows.append(
            ev.build_detection_row(
                experiment_id=ev.REFERENCE_EXPERIMENT_ID,
                dataset=dataset_id,
                contamination=ev.REFERENCE_CONTAMINATION,
                nominal_proportion=ev.REFERENCE_NOMINAL_PROPORTION,
                actual_proportion=ev.REFERENCE_ACTUAL_PROPORTION,
                seed=None,
                file=reference_rel,
                rule_key=key,
                rule_id=str(spec["rule_id"]),
                column=spec["column"],
                predicted=ref_predicted,
                truth_injected=set(),
                truth_baseline=ref_predicted,
                notes=(
                    "reference: no injected truth; reference baseline predictions are "
                    "excluded from FP and from scored predicted_count"
                ),
            )
        )

    # --- 3) 75 个污染文件：真实管线 + truth 增量真值 ---
    total_files = len(truths)
    baseline_mismatch_ids: list[str] = []
    truth_baseline_counts: dict[str, int] | None = None
    truth_sets_by_file: list[dict[str, dict[str, set[int]]]] = []
    for index, item in enumerate(truths, start=1):
        truth = item["truth"]
        meta = item["meta"]
        experiment_id = str(meta["experiment_id"])
        contamination = str(meta["contamination"])
        nominal = float(meta["nominal_proportion"])
        actual = float(meta["actual_proportion"])
        seed = int(meta["seed"])
        csv_path = item["csv_path"]
        truth_path = item["truth_path"]
        csv_bytes = csv_path.read_bytes()
        file_sha = ev.sha256_bytes(csv_bytes)
        file_rel = _rel(csv_path)

        pipeline = ev.execute_pipeline(
            csv_bytes,
            csv_path.name,
            schema,
            analysis_config,
            options=csv_options,
            strata_scenarios=ev.SCENARIO_IDS,
        )
        loaded = pipeline["loaded"]
        if truth.get("total_rows_after") is not None and int(
            truth["total_rows_after"]
        ) != len(loaded.raw_df):
            raise ValueError(
                f"{experiment_id}: truth.total_rows_after={truth['total_rows_after']} "
                f"与 CSV 实际行数 {len(loaded.raw_df)} 不一致"
            )
        if truth.get("status") == "skipped":
            print(f"[evaluation] 注意: {experiment_id} 的 truth.status=skipped", flush=True)

        truth_sets = ev.truth_rule_sets(truth)
        truth_sets_by_file.append(truth_sets)
        if truth_baseline_counts is None:
            truth_baseline_counts = {
                key: len(truth_sets[key]["baseline"]) for key in rule_keys
            }
        for key in rule_keys:
            if truth_sets[key]["baseline"] != ref_pred_sets.get(key, set()):
                baseline_mismatch_ids.append(experiment_id)
                break

        pred_sets = ev.prediction_sets(pipeline["issues"], rule_specs)
        iqr_info = ev.iqr_candidate_info(pipeline["issues"], value_col)
        file_digest = ev.pipeline_digest(pipeline)

        base_row: dict[str, Any] = {
            "experiment_id": experiment_id,
            "dataset": dataset_id,
            "contamination": contamination,
            "nominal_proportion": nominal,
            "actual_proportion": actual,
            "seed": seed,
            "file": file_rel,
            "source_sha256": file_sha,
            "reference_file_sha256": reference_sha,
            "iqr_candidate_count": iqr_info["count"],
        }
        base_row.update(ev.sensitivity_fields(pipeline["sensitivity"]))
        for result in pipeline["results"]:
            scenario_id = result.scenario.id
            row = dict(base_row)
            row.update(
                {
                    "result_id": f"{experiment_id}__{scenario_id}",
                    "scenario_id": scenario_id,
                    "scenario_name": result.scenario.name,
                }
            )
            row.update(
                ev.comparison_fields(result.comparison, ref_comparisons[scenario_id])
            )
            row.update(ev.audit_metrics(result))
            row.update(ev.stratum_fields(pipeline["strata"].get(scenario_id)))
            result_rows.append(row)

        for spec in rule_specs:
            key = str(spec["key"])
            sets = truth_sets[key]
            detection_rows.append(
                ev.build_detection_row(
                    experiment_id=experiment_id,
                    dataset=dataset_id,
                    contamination=contamination,
                    nominal_proportion=nominal,
                    actual_proportion=actual,
                    seed=seed,
                    file=file_rel,
                    rule_key=key,
                    rule_id=str(spec["rule_id"]),
                    column=spec["column"],
                    predicted=pred_sets[key],
                    truth_injected=sets["injected"],
                    truth_baseline=sets["baseline"],
                    notes=(
                        "TP/FN from injected increment; baseline excluded from FP and "
                        "from scored predicted_count; IQR not used as truth"
                    ),
                )
            )

        iqr_rows.append(
            _injected_iqr_row(
                meta=meta,
                dataset_id=dataset_id,
                file_rel=file_rel,
                value_col=value_col,
                iqr_info=iqr_info,
                reference_count=ref_iqr["count"],
                multiplier=analysis_config.iqr_multiplier,
            )
        )
        file_records.append(
            {
                "experiment_id": experiment_id,
                "contamination": contamination,
                "nominal_proportion": nominal,
                "actual_proportion": actual,
                "seed": seed,
                "file": file_rel,
                "truth_file": _rel(truth_path),
                "source_sha256": file_sha,
                "csv_bytes": len(csv_bytes),
                "rows": int(len(loaded.raw_df)),
                "truth_status": truth.get("status", "ok"),
                "truth_total_rows_after": truth.get("total_rows_after"),
                "sampled_count": truth.get("sampled_count"),
                "eligible_count": truth.get("eligible_count"),
                "pipeline_digest": file_digest,
            }
        )
        if index % 15 == 0 or index == total_files:
            print(f"[evaluation] 已处理 {index}/{total_files} 个污染文件", flush=True)

    # --- 4) 一致性断言与写出 ---
    expected_result_rows = len(ev.SCENARIO_IDS) + total_files * len(ev.SCENARIO_IDS)
    expected_detection_rows = (1 + total_files) * len(rule_specs)
    expected_iqr_rows = 1 + total_files
    if len(result_rows) != expected_result_rows:
        raise AssertionError(
            f"results 行数 {len(result_rows)} != {expected_result_rows}"
        )
    if len(detection_rows) != expected_detection_rows:
        raise AssertionError(
            f"detection 行数 {len(detection_rows)} != {expected_detection_rows}"
        )
    if len(iqr_rows) != expected_iqr_rows:
        raise AssertionError(f"iqr 行数 {len(iqr_rows)} != {expected_iqr_rows}")

    results_count = ev.write_csv(
        out_dir / OUTPUT_FILES["results"], result_rows, ev.RESULT_COLUMNS
    )
    detection_count = ev.write_csv(
        out_dir / OUTPUT_FILES["detection"], detection_rows, ev.DETECTION_COLUMNS
    )
    iqr_count = ev.write_csv(
        out_dir / OUTPUT_FILES["iqr"], iqr_rows, ev.IQR_COLUMNS
    )

    artifacts: list[dict[str, Any]] = []

    def _artifact(key: str, rows_count: int) -> dict[str, Any]:
        path = out_dir / OUTPUT_FILES[key]
        record = {
            "artifact": key,
            "file": _rel(path),
            "rows": rows_count,
            "bytes": path.stat().st_size,
            "sha256": ev.sha256_file(path),
        }
        artifacts.append(record)
        return record

    _artifact("results", results_count)
    _artifact("detection", detection_count)
    _artifact("iqr", iqr_count)

    # --- 5) 计时（1k/10k/100k，默认 3 次重复） ---
    timing_performed = not bool(args.skip_timing)
    timing_rows: list[dict[str, Any]] = []
    timing_summary: list[dict[str, Any]] = []
    timing_count = 0
    timing_wall_seconds: float | None = None
    if timing_performed:
        print(
            f"[evaluation] 计时开始：sizes={list(ev.TIMING_SIZES)}，"
            f"repeats={args.timing_repeats}，seed={ev.SYNTHETIC_SEED} ...",
            flush=True,
        )
        timing_started = time.perf_counter()
        timing_rows, timing_summary = run_timing_benchmark(args.timing_repeats)
        timing_wall_seconds = round(time.perf_counter() - timing_started, 3)
        timing_count = ev.write_csv(
            out_dir / OUTPUT_FILES["timings"], timing_rows, ev.TIMING_COLUMNS
        )
        _artifact("timings", timing_count)
        for entry in timing_summary:
            print(
                f"[evaluation] 计时 {entry['size_rows']:,} 行: "
                f"median={entry['median_seconds']:.4f}s "
                f"(min={entry['min_seconds']:.4f}s, max={entry['max_seconds']:.4f}s, "
                f"n={entry['n_timed_runs']}, csv={entry['csv_mib']:.2f} MiB)",
                flush=True,
            )
    else:
        print("[evaluation] --skip-timing: 未运行计时基准，不写 timings.csv", flush=True)

    # --- 6) 统计复现校验：参考 + 首个污染文件，各自独立再跑两次并比较规范化摘要 ---
    print("[evaluation] 复现校验：相同输入配置独立重复运行 ...", flush=True)
    reproducibility_entries: list[dict[str, Any]] = []
    reference_repro = ev.run_reproducibility_check(
        reference_bytes,
        reference_file.name,
        schema,
        analysis_config,
        options=csv_options,
        runs=2,
        strata_scenarios=ev.SCENARIO_IDS,
    )
    reference_all_digests = [*reference_repro["digests"], reference_digest]
    reproducibility_entries.append(
        {
            "role": "reference",
            "experiment_id": ev.REFERENCE_EXPERIMENT_ID,
            "file": reference_rel,
            "input_sha256": reference_repro["input_sha256"],
            "runs": reference_repro["runs"],
            "digests": reference_repro["digests"],
            "main_run_digest": reference_digest,
            "identical": reference_repro["identical"],
            "all_identical": len(set(reference_all_digests)) == 1,
        }
    )
    first_file = file_records[0]
    first_csv_path = ROOT / first_file["file"]
    first_bytes = first_csv_path.read_bytes()
    injected_repro = ev.run_reproducibility_check(
        first_bytes,
        first_csv_path.name,
        schema,
        analysis_config,
        options=csv_options,
        runs=2,
        strata_scenarios=ev.SCENARIO_IDS,
    )
    injected_all_digests = [*injected_repro["digests"], first_file["pipeline_digest"]]
    reproducibility_entries.append(
        {
            "role": "injected",
            "experiment_id": first_file["experiment_id"],
            "file": first_file["file"],
            "input_sha256": injected_repro["input_sha256"],
            "runs": injected_repro["runs"],
            "digests": injected_repro["digests"],
            "main_run_digest": first_file["pipeline_digest"],
            "identical": injected_repro["identical"],
            "all_identical": len(set(injected_all_digests)) == 1,
        }
    )
    reproducibility = {
        "method": (
            "同一 CSV bytes + 同一 schema/AnalysisConfig/CsvOptions 独立执行完整核心管线 "
            "(含 S0-S3 分层)；对 issues、全部 comparison、审计步骤、sensitivity、strata 与 "
            "每个 processed_df 的 CSV 规范化 SHA-256 后做 SHA-256 摘要比较"
        ),
        "runs_per_file": 2,
        "files_checked": len(reproducibility_entries),
        "results": reproducibility_entries,
        "all_identical": all(entry["all_identical"] for entry in reproducibility_entries),
    }
    print(
        "[evaluation] 复现校验: "
        + "; ".join(
            f"{entry['role']}={entry['all_identical']} ({entry['main_run_digest'][:12]}...)"
            for entry in reproducibility_entries
        ),
        flush=True,
    )

    # --- 7) 汇总与 metadata ---
    status_counter = Counter(str(row.get("status")) for row in result_rows)
    direction_changed_values = [ev.as_bool(row.get("direction_changed")) for row in result_rows]
    baseline_consistency = {
        "reference_prediction_counts": {
            key: len(ref_pred_sets[key]) for key in rule_keys
        },
        "truth_baseline_counts": truth_baseline_counts or {},
        "matches_reference_predictions": len(baseline_mismatch_ids) == 0,
        "mismatch_experiment_ids": baseline_mismatch_ids,
        "note": (
            "truth.baseline_rule_row_ids 与参考文件真实体检预测逐规则比较；"
            "检测评分中基线已有问题不计 FP，也不进 precision 的预测分母"
        ),
    }

    environment = ev.collect_environment(ROOT)
    finished_utc = ev.utc_now_iso()
    duration_seconds = round(time.perf_counter() - started_perf, 3)
    command = " ".join([str(Path(sys.executable)), *(sys.argv or [])])

    timing_meta: dict[str, Any] = {
        "performed": timing_performed,
        "clock": "time.perf_counter",
        "unit": "seconds",
        "repeat_count_requested": int(args.timing_repeats),
        "repeat_count_met": bool(timing_performed and args.timing_repeats >= 3),
        "sizes_rows": list(ev.TIMING_SIZES),
        "synthetic_seed": ev.SYNTHETIC_SEED,
        "synthetic_columns": list(ev.SYNTHETIC_COLUMNS),
        "synthetic_generation": (
            "numpy.random.default_rng(42); group A/B 平衡排布后 rng.shuffle；"
            "site1/site2/site3 平衡排布后 rng.shuffle；"
            "score = round(rng.normal(70, 10, n), 3)，无缺失值"
        ),
        "synthetic_schema": [asdict(column) for column in ev.synthetic_schema()],
        "synthetic_config": asdict(ev.synthetic_config()),
        "pipeline": ev.TIMING_PIPELINE,
        "timed_steps": list(ev.TIMING_TIMED_STEPS),
        "excluded_from_timer": list(ev.TIMING_EXCLUDED_FROM_TIMER),
        "csv_bytes_included_in_timer": False,
        "warmup": False,
        "gc": "gc.collect() called outside timer before each timed repeat",
        "imports": "dataprism modules imported before timing; imports excluded from timer",
        "verification": (
            "after timer: rows_loaded == size_rows, 4 scenarios status ok, "
            "sensitivity calculable_ids == 4, analyze_strata(S0) has 3 strata, no low_sample"
        ),
        "artifact": _rel(out_dir / OUTPUT_FILES["timings"]) if timing_performed else None,
        "summary": timing_summary,
        "wall_seconds_for_benchmark": timing_wall_seconds,
        "notes": (
            "elapsed_seconds records each timed repeat; median/min/max are repeated on each "
            "timings.csv row. Absolute seconds are environment-dependent; no cross-machine "
            "hard threshold is asserted."
        ),
    }

    counts = {
        "injected_files": total_files,
        "reference_result_rows": len(ev.SCENARIO_IDS),
        "contaminated_result_rows": total_files * len(ev.SCENARIO_IDS),
        "results_rows": results_count,
        "detection_rows": detection_count,
        "iqr_candidate_rows": iqr_count,
        "timings_rows": timing_count,
        "rule_keys_per_file": len(rule_specs),
        "expected_results_rows": expected_result_rows,
        "expected_detection_rows": expected_detection_rows,
        "expected_iqr_rows": expected_iqr_rows,
    }
    summary = {
        "results_rows": results_count,
        "reference_result_rows": len(ev.SCENARIO_IDS),
        "contaminated_result_rows": total_files * len(ev.SCENARIO_IDS),
        "detection_rows": detection_count,
        "iqr_candidate_rows": iqr_count,
        "timings_rows": timing_count,
        "injected_files": total_files,
        "status_counts": dict(sorted(status_counter.items())),
        "low_sample_rows": sum(
            1 for row in result_rows if ev.as_bool(row.get("low_sample")) is True
        ),
        "absolute_deviation_available_rows": sum(
            1
            for row in result_rows
            if ev.finite_float(row.get("absolute_deviation")) is not None
        ),
        "absolute_deviation_null_rows": sum(
            1
            for row in result_rows
            if ev.finite_float(row.get("absolute_deviation")) is None
        ),
        "direction_changed_true_rows": sum(
            1 for value in direction_changed_values if value is True
        ),
        "direction_changed_false_rows": sum(
            1 for value in direction_changed_values if value is False
        ),
        "direction_changed_null_rows": sum(
            1 for value in direction_changed_values if value is None
        ),
        "direction_reversed_files": sum(
            1
            for value in {
                row["experiment_id"]: ev.as_bool(row.get("sensitivity_direction_reversed"))
                for row in result_rows
            }.values()
            if value is True
        ),
        "direction_reversed_vs_baseline_files": sum(
            1
            for value in {
                row["experiment_id"]: bool(row.get("sensitivity_reversed_vs_baseline_ids"))
                for row in result_rows
            }.values()
            if value
        ),
        "baseline_mismatch_file_count": len(baseline_mismatch_ids),
    }

    definitions = {
        "reference": (
            "参考 = data/processed/student_mat.csv（未注入人工错误，但不声称现实世界无偏）；"
            "每个污染文件与同一方案、同一配置的参考 comparison 比较"
        ),
        "absolute_deviation": (
            "abs(difference_processed - difference_reference)；仅当两侧 difference 均为有限数时"
            "计算，否则 CSV 空字段（null）。参考行自身为 0.0（两侧同为参考）"
        ),
        "direction": (
            "compare_groups 按 config.zero_tolerance 判定：difference > tol → a_higher；"
            "difference < -tol → b_higher；否则 approximately_equal；不可计算为 None"
        ),
        "direction_changed": (
            "两侧 direction 均非空时比较是否不同（复用 compare_groups 的零容忍方向，"
            "不另设阈值）；任一侧不可计算则为 null；参考行自身为 False"
        ),
        "removed_count": (
            "方案审计中除 retain_groups 外各步骤 removed_row_ids 的并集大小（当前步骤不重叠）："
            "drop_duplicate_rows + drop_invalid_target + filter_iqr"
        ),
        "imputed_count": (
            "方案审计中全部 CellChange 数量（当前仅 S3 impute_median 产生；S0-S2 为 0）"
        ),
        "iqr_removed_count": "filter_iqr 步骤删除的行数；步骤 skipped 时为 0",
        "iqr_candidate_count": (
            "体检 inspect_dataset 对 G3 的 iqr_candidate 候选 row_id 数；信息项，"
            "不是人工错误真值，不参与 precision/recall"
        ),
        "low_sample": (
            "compare_groups 的低样本标记：任一组有效目标样本数 < config.min_group_n；"
            "低样本仍可计算描述性统计"
        ),
        "status": "compare_groups.status：ok 或 insufficient_data；不可计算行保留，不删除",
        "reference_row": (
            "contamination=reference, nominal_proportion=0.0, actual_proportion=0.0, seed 为空；"
            "每方案一行；source_sha256=参考文件 SHA-256"
        ),
        "source_sha256": (
            "该行 file 列指向的 CSV 字节的 SHA-256；reference_file_sha256 为未污染参考"
            "文件的 SHA-256（应等于 truth.source_sha256）"
        ),
        "actual_proportion": (
            "来自 truth.json 的 actual_proportion（受影响最终输出记录数 / 最终总记录数；"
            "重复类型为追加副本数/(原行数+副本数)）；不按名义比例重算"
        ),
        "detection_truth": (
            "TP/FN 只用 truth.injected_rule_row_ids（注入增量）；"
            "truth.expected_rule_row_ids 用于校验 expected == baseline ∪ injected"
        ),
        "detection_prediction": (
            "按规则键收集质量检查 row_id 并集：missing:G3、conversion_failure:G3、"
            "range_violation:G3、duplicate_row、duplicate_key:record_id；"
            "conversion_failure 来自 apply_schema，其余来自 inspect_dataset；"
            "IQR 候选不进入任何预测集合"
        ),
        "baseline_handling": (
            "baseline_rule_row_ids 中已有问题不计 FP；baseline-only 预测从预测计数与 "
            "precision 分母中剔除；若 row_id 同时在 baseline 与注入真值中，以注入真值为准"
        ),
        "precision": "TP/(TP+FP)，其中 FP 已排除 baseline-only 预测；TP+FP=0 时为 null（空字段）",
        "recall": "TP/(TP+FN)；TP+FN=0 时为 null（空字段）；不使用 100% 填充空分母",
        "count_invariants": (
            "predicted_count = tp + fp = raw_predicted_count - baseline_excluded_count；"
            "truth_count = tp + fn；baseline_count 为 truth baseline 行集合大小"
        ),
        "iqr": (
            "IQR 候选写入 iqr_candidates.csv；候选可能包含真实极端值，不等同于人工错误；"
            "不参与任何 precision/recall/TP/FP/FN"
        ),
        "timing_steps": list(ev.TIMING_TIMED_STEPS),
        "timing_csv_bytes": (
            "计时器只包住核心管线；合成 DataFrame 生成与 CSV bytes 编码在计时之外完成，"
            "不计入 elapsed_seconds"
        ),
        "sensitivity": (
            "对每个文件的 S0-S3 结果调用 summarize_sensitivity(results, zero_tolerance)："
            "direction_reversed 表示可计算方案中同时存在严格正差与严格负差；"
            "reversed_vs_baseline_ids 是基于 S0 的反转列表；同文件四行重复记录这些列。"
        ),
    }

    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": finished_utc,
        "started_at_utc": started_utc,
        "finished_at_utc": finished_utc,
        "duration_seconds": duration_seconds,
        "command": command,
        "argv": list(sys.argv or []),
        "working_directory": str(Path.cwd()),
        "repository_root": str(ROOT),
        "script": _rel(Path(__file__)),
        "python_version": environment["python"]["version"],
        "python_implementation": environment["python"]["implementation"],
        "python_executable": environment["python"]["executable"],
        "packages": environment["packages"],
        "platform": environment["platform"],
        "cpu_count": environment["cpu_count"],
        "memory": environment["memory"],
        "environment": environment,
        "config": {
            "config_file": _rel(CONFIG_PATH),
            "config_sha256": _json_sha256(config_doc),
            "dataset_id": dataset_id,
            "display_name": config_doc.get("display_name"),
            "reference_file": reference_rel,
            "reference_sha256": reference_sha,
            "reference_rows": reference_row_count,
            "reference_columns": reference_column_count,
            "reference_column_names": [str(c) for c in ref_pipeline["loaded"].raw_df.columns],
            "schema": [asdict(column) for column in schema],
            "analysis": asdict(analysis_config),
            "csv_options": {
                "encoding": csv_options.encoding,
                "missing_tokens": list(csv_options.missing_tokens),
                "max_bytes": csv_options.max_bytes,
                "max_rows": csv_options.max_rows,
                "max_columns": csv_options.max_columns,
            },
        },
        "injection": {
            "generator": "scripts/inject_quality_issues.py",
            "action": injection_action,
            "seconds": injection_seconds,
            "truth_schema_fields_used": [
                "experiment_id",
                "contamination",
                "nominal_proportion",
                "actual_proportion",
                "seed",
                "source_sha256",
                "source_config",
                "dataset",
                "baseline_rule_row_ids",
                "injected_rule_row_ids",
                "expected_rule_row_ids",
            ],
        },
        "design": {
            "dataset_id": dataset_id,
            "contamination_types": list(ev.CONTAMINATION_TYPES),
            "contamination_labels": dict(CONTAMINATION_LABELS),
            "nominal_proportions": list(ev.NOMINAL_PROPORTIONS),
            "seeds": list(ev.SEEDS),
            "scenarios": [
                {"id": result.scenario.id, "name": result.scenario.name}
                for result in ref_pipeline["results"]
            ],
            "reference": {
                "experiment_id": ev.REFERENCE_EXPERIMENT_ID,
                "contamination": ev.REFERENCE_CONTAMINATION,
                "nominal_proportion": ev.REFERENCE_NOMINAL_PROPORTION,
                "seed": None,
            },
            "experiment_ids": [item["experiment_id"] for item in truths],
            "single_contamination_only": True,
            "mixed_contamination_implemented": False,
            "adult_dataset_included": False,
        },
        "inputs": {
            "reference": {
                "file": reference_rel,
                "sha256": reference_sha,
                "rows": reference_row_count,
                "columns": reference_column_count,
                "bytes": len(reference_bytes),
            },
            "injected_files": file_records,
            "injected_file_count": len(file_records),
            "rule_keys": list(rule_keys),
        },
        "counts": counts,
        "summary": summary,
        "definitions": definitions,
        "detection": {
            "rule_specs": [
                {
                    "rule_key": str(spec["key"]),
                    "rule_id": str(spec["rule_id"]),
                    "column": spec["column"],
                }
                for spec in rule_specs
            ],
            "truth_scope": "injected_rule_row_ids only (truth increment)",
            "baseline_handling": ev.BASELINE_HANDLING,
            "precision_null_when": "tp + fp == 0",
            "recall_null_when": "tp + fn == 0",
            "aggregation": "per-file rows; micro TP/FP/FN aggregation is done in the notebook",
            "baseline_consistency": baseline_consistency,
            "iqr_excluded_from_truth": True,
            "reference_rows_in_artifact": (
                "reference file included with empty injected truth; reference baseline "
                "predictions are excluded from FP/scored predictions and show as null metrics"
            ),
        },
        "timing": timing_meta,
        "reproducibility": reproducibility,
        "artifacts": artifacts,
        "limitations": [
            "人工污染实验不等于自然发现：随机抽样只代表固定种子/比例/机制，不能说明现实中该类问题出现的概率或机制。",
            "仅使用 UCI Student Performance 数学数据（student_mat.csv，395 行）；未做混合污染；Adult 数据集与 Penguins 的污染实验未纳入本评测。",
            "IQR 候选只是质量体检信息，不是错误真值，不参与 precision/recall；IQR 也可能标出真实但极端的数值。",
            "仅做描述性统计与方向变化，不做显著性检验、因果推断或综合可信度评分；参考数据只是未注入人工错误的版本，不表示现实无偏。",
            "范围错误只检查、不自动修复；S0/S1/S3 无范围修复步骤，S2 的 IQR 过滤可能偶然移除部分超范围值，不能当作范围修复。",
            "检测 precision/recall 以注入增量真值为准；非基线且不在注入真值中的预测记 FP（可能来自算法差异或额外发现）；baseline 已有问题不计 FP。",
            "计时为单机合成数据（4 列，数值无缺失）的约定核心管线；绝对秒数依赖环境与负载，不设跨机器硬阈值；真实数据解析/缺失/IQR 开销不同。",
            "未验证事项：在线数据下载、其他机器上的耗时分布、未实现的混合污染与 Adult 扩展。",
        ],
        "notes": [
            "results.csv、detection_metrics.csv、iqr_candidates.csv 空值一律写为空字符串（CSV null），不写 None/nan/100%。",
            "所有实验数字由本脚本实际运行生成，不手填；Notebook 只从这些产物与真实 dataprism 函数读取/计算。",
            "reference 行的 absolute_deviation=0.0、direction_changed=False（同方案参考与自身比较）；若参考本身不可计算则为空。",
        ],
    }

    # 全部 CSV 已写出后，把其 sha256 记入 artifacts（metadata 自身省略）。
    metadata["artifacts"] = artifacts
    ev.write_json(out_dir / OUTPUT_FILES["metadata"], metadata)

    print(
        f"[evaluation] 完成: results={results_count}, detection={detection_count}, "
        f"iqr={iqr_count}, timings={timing_count}; "
        f"status={summary['status_counts']}; "
        f"direction_changed={summary['direction_changed_true_rows']}; "
        f"elapsed={duration_seconds}s; output={out_dir}",
        flush=True,
    )
    return metadata


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "DataPrism Student Performance 污染实验评测：参考 + 75 个污染文件 × S0–S3，"
            "检测指标、IQR 候选、计时、复现校验与 run_metadata。"
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "evaluation",
        help="产物输出目录（默认仓库根 evaluation/）",
    )
    parser.add_argument(
        "--skip-timing",
        action="store_true",
        help="跳过 1k/10k/100k 行计时（不写 timings.csv；其余产物照常生成）",
    )
    parser.add_argument(
        "--timing-repeats",
        type=int,
        default=ev.TIMING_REPEATS,
        help=f"每种规模的计时重复次数（默认 {ev.TIMING_REPEATS}；正式结果至少 3 次）",
    )
    parser.add_argument(
        "--no-inject",
        action="store_true",
        help="data/injected 缺失或过期时不自动调用注入器，直接报错",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.timing_repeats < 1:
        raise SystemExit("--timing-repeats 必须 >= 1")
    run_evaluation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
