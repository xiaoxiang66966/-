"""Tests for the self-contained, escaped DataPrism HTML report (member E)."""
from __future__ import annotations

import dataclasses
import json
import re
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import pytest
from plotly.offline import get_plotlyjs

from dataprism import reporting
from dataprism.models import (
    AnalysisBundle,
    AnalysisConfig,
    AuditStep,
    CellChange,
    ColumnSpec,
    CsvOptions,
    GroupComparison,
    GroupSummary,
    QualityIssue,
    ScenarioResult,
    ScenarioSpec,
    SensitivitySummary,
    StratifiedResult,
    StratumResult,
)
from dataprism.reporting import render_html

RAW_SENTINEL = "RAW_TABLE_SENTINEL_REPORT_NEVER_SHOW_e41c"

_CHART_DATA_RE = re.compile(
    r'<script[^>]*\bclass="dataprism-chart-data"[^>]*>(.*?)</script\s*>',
    re.IGNORECASE | re.DOTALL,
)
_SCRIPT_OPEN_RE = re.compile(r"<script\b([^>]*)>", re.IGNORECASE)
_SCRIPT_CLOSE_RE = re.compile(r"</script\s*>", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Fixture builders
# --------------------------------------------------------------------------- #
def _summary(
    label: str,
    valid_n: int,
    mean: float | None,
    median: float | None,
    std: float | None,
    total_rows: int | None = None,
) -> GroupSummary:
    return GroupSummary(
        label=label,
        total_rows=valid_n if total_rows is None else total_rows,
        valid_n=valid_n,
        mean=mean,
        median=median,
        std=std,
    )


def _comparison(
    *,
    a: GroupSummary | None = None,
    b: GroupSummary | None = None,
    difference: float | None = -5.0,
    direction: str | None = "b_higher",
    low_sample: bool = False,
    status: str = "ok",
    reason: str | None = None,
) -> GroupComparison:
    if a is None:
        a = _summary("甲组", 8, 70.0, 70.0, 5.0)
    if b is None:
        b = _summary("乙组", 6, 75.0, 75.0, 4.0)
    return GroupComparison(
        status=status,  # type: ignore[arg-type]
        reason=reason,
        a=a,
        b=b,
        difference=difference,
        direction=direction,
        low_sample=low_sample,
    )


def _processed_df() -> pd.DataFrame:
    return pd.DataFrame(
        {"组别": ["甲组", "乙组"], "成绩": [70.0, 75.0], "备注": [RAW_SENTINEL, RAW_SENTINEL]},
        index=pd.Index([999001, 999002], name="row_id"),
    )


def _scenario(
    sid: str,
    name: str,
    comparison: GroupComparison,
    audit: list[AuditStep] | None = None,
) -> ScenarioResult:
    return ScenarioResult(
        scenario=ScenarioSpec(sid, name),  # type: ignore[arg-type]
        processed_df=_processed_df(),
        audit=list(audit or []),
        comparison=comparison,
    )


def make_base_bundle() -> AnalysisBundle:
    issues = [
        QualityIssue(
            rule_id="missing",
            column="成绩",
            severity="warning",
            count=2,
            denominator=42,
            row_ids=[970001, 970002],
            message="成绩存在 2 条原始缺失",
            parameters={"tokens": ["NA"], "missing_count": 2},
        ),
        QualityIssue(
            rule_id="iqr_candidate",
            column="成绩",
            severity="info",
            count=0,
            denominator=0,
            row_ids=[],
            message="有效样本少于 4，跳过 IQR 检查",
            parameters={"skipped": True, "reason": "insufficient_n"},
        ),
        QualityIssue(
            rule_id="range_violation",
            column="成绩",
            severity="error",
            count=1,
            denominator=41,
            row_ids=[970003],
            message="1 个值超出闭区间 [0, 100]",
            parameters={"minimum": 0, "maximum": 100},
        ),
        QualityIssue(
            rule_id="category_distribution",
            column="组别",
            severity="info",
            count=42,
            denominator=42,
            row_ids=[],
            message="类别分布：甲组 20 条，乙组 22 条",
            parameters={"counts": {"甲组": 20, "乙组": 22}},
        ),
    ]

    retain_s0 = AuditStep(
        "retain_groups",
        "applied",
        42,
        14,
        list(range(880001, 880029)),
        [],
        "仅保留 A/B 两组记录；其他组与分组缺失记录不参与比较",
        {"group_a": "甲组", "group_b": "乙组"},
    )
    retain_s1 = AuditStep(
        "retain_groups",
        "applied",
        42,
        14,
        list(range(880001, 880029)),
        [],
        "仅保留 A/B 两组记录；其他组与分组缺失记录不参与比较",
        {"group_a": "甲组", "group_b": "乙组"},
    )
    retain_s2 = AuditStep(
        "retain_groups",
        "applied",
        42,
        14,
        list(range(880001, 880029)),
        [],
        "仅保留 A/B 两组记录；其他组与分组缺失记录不参与比较",
        {"group_a": "甲组", "group_b": "乙组"},
    )
    retain_s3 = AuditStep(
        "retain_groups",
        "applied",
        42,
        14,
        list(range(880001, 880029)),
        [],
        "仅保留 A/B 两组记录；其他组与分组缺失记录不参与比较",
        {"group_a": "甲组", "group_b": "乙组"},
    )

    s0_cmp = _comparison(
        a=_summary("甲组", 8, 70.0, 70.0, 5.0),
        b=_summary("乙组", 6, 75.0, 75.0, 4.0),
        difference=-5.0,
        direction="b_higher",
        low_sample=False,
    )
    s1_cmp = _comparison(
        a=_summary("甲组", 8, 70.0, 70.0, 5.0),
        b=_summary("乙组", 3, 72.0, 72.0, 1.0),
        difference=-2.0,
        direction="b_higher",
        low_sample=True,
    )
    s2_cmp = _comparison(
        a=_summary("甲组", 7, 74.0, 74.0, 4.5),
        b=_summary("乙组", 4, 71.5, 71.5, 3.0),
        difference=2.5,
        direction="a_higher",
        low_sample=True,
    )
    s3_cmp = _comparison(
        a=_summary("甲组", 0, None, None, None),
        b=_summary("乙组", 0, None, None, None),
        difference=None,
        direction=None,
        low_sample=False,
        status="insufficient_data",
        reason="任一组没有有效目标值",
    )

    s1_audit = [
        retain_s1,
        AuditStep(
            "drop_invalid_target",
            "applied",
            14,
            11,
            [881001, 881002, 881003],
            [],
            "删除目标列缺失、转换失败或非有限值的记录",
            {"count": 3},
        ),
    ]
    s2_audit = [
        retain_s2,
        AuditStep(
            "drop_duplicate_rows",
            "applied",
            14,
            13,
            [883001],
            [],
            "按原始全部输入字段判完全重复，保留首次出现的记录",
            {"count": 1},
        ),
        AuditStep(
            "drop_invalid_target",
            "applied",
            13,
            11,
            [883002, 883003],
            [],
            "删除目标列缺失、转换失败或非有限值的记录",
            {"count": 2},
        ),
        AuditStep(
            "filter_iqr",
            "applied",
            11,
            10,
            [883004],
            [],
            "过滤合并 A/B 目标列的 IQR 候选异常（闭区间内保留）",
            {
                "n": 11,
                "q1": 62.5,
                "q3": 82.5,
                "iqr": 20.0,
                "lower": 32.5,
                "upper": 112.5,
                "multiplier": 1.5,
                "reason": "applied",
            },
        ),
    ]
    s3_audit = [
        retain_s3,
        AuditStep(
            "drop_duplicate_rows",
            "applied",
            14,
            13,
            [884001],
            [],
            "按原始全部输入字段判完全重复，保留首次出现的记录",
            {"count": 1},
        ),
        AuditStep(
            "impute_median",
            "skipped",
            13,
            13,
            [],
            [],
            "目标列无有效数值，无法计算中位数，方案不可计算",
            {"count": 0, "value": None, "reason": "no_valid_targets"},
        ),
    ]

    sensitivity = SensitivitySummary(
        calculable_ids=["S0", "S1", "S2"],  # type: ignore[list-item]
        incalculable_ids=["S3"],  # type: ignore[list-item]
        low_sample_ids=["S1", "S2"],  # type: ignore[list-item]
        direction_reversed=True,
        reversed_vs_baseline_ids=["S2"],  # type: ignore[list-item]
        difference_min=-5.0,
        difference_max=2.5,
        message=(
            "4 个方案中，3 个可计算；可计算方案的均值差同时出现严格正差和严格负差，"
            "结果对当前处理方案敏感。相对 S0 方向相反的方案：S2。"
            "低样本方案 2 个，不可计算方案 1 个。该提示仅覆盖已运行方案。"
        ),
    )

    east = StratumResult(
        label="东区",
        comparison=_comparison(
            a=_summary("甲组", 4, 80.0, 80.0, 3.0),
            b=_summary("乙组", 2, 78.0, 78.0, 1.0),
            difference=2.0,
            direction="a_higher",
            low_sample=True,
        ),
        a_share=4 / 7,
        b_share=2 / 5,
    )
    west = StratumResult(
        label="西区",
        comparison=_comparison(
            a=_summary("甲组", 3, 66.0, 66.0, 2.0),
            b=_summary("乙组", 3, 68.0, 68.0, 2.0),
            difference=-2.0,
            direction="b_higher",
            low_sample=True,
        ),
        a_share=3 / 7,
        b_share=3 / 5,
    )
    matched = _comparison(
        a=_summary("甲组", 7, 74.0, 74.0, 4.0),
        b=_summary("乙组", 5, 72.0, 72.0, 3.0),
        difference=2.0,
        direction="a_higher",
        low_sample=False,
    )
    stratified = StratifiedResult(
        scenario_id="S0",  # type: ignore[arg-type]
        stratum_col="地区",
        overall=s0_cmp,
        matched_overall=matched,
        excluded_missing_row_ids=[890001, 890002],
        strata=[east, west],
        complete_reversal=False,
        message=(
            "未满足完整方向反转条件。存在低样本层：东区、西区。"
            "各层方向：东区 A 较高；西区 B 较高。"
            "完整反转需匹配总体差值严格偏离 0（超出容差），且所有观察层均可比较、"
            "达到最小样本量并严格与总体方向相反。"
        ),
    )

    return AnalysisBundle(
        project_version="0.1.0",
        generated_at="2026-12-26T15:30:00+00:00",
        filename="demo_clean.csv",
        file_sha256="fedcba9876543210" * 4,
        raw_row_count=42,
        raw_column_count=5,
        csv_options=CsvOptions(
            encoding="utf-8",
            missing_tokens=("NA",),
            max_bytes=20 * 1024 * 1024,
            max_rows=100_000,
            max_columns=100,
        ),
        schema=[
            ColumnSpec("学号", "id"),
            ColumnSpec("组别", "categorical"),
            ColumnSpec("成绩", "numeric", 0.0, 100.0),
            ColumnSpec("地区", "categorical"),
            ColumnSpec("日期", "datetime"),
        ],
        config=AnalysisConfig(
            group_col="组别",
            value_col="成绩",
            group_a="甲组",
            group_b="乙组",
            stratum_col="地区",
            iqr_multiplier=1.5,
            min_group_n=5,
            zero_tolerance=1e-9,
        ),
        issues=issues,
        scenarios=[
            _scenario("S0", "基准方案", s0_cmp, [retain_s0]),
            _scenario("S1", "缺失处理", s1_cmp, s1_audit),
            _scenario("S2", "去重与过滤", s2_cmp, s2_audit),
            _scenario("S3", "中位数填补", s3_cmp, s3_audit),
        ],
        sensitivity=sensitivity,
        stratified=stratified,
    )


def make_base_charts() -> dict[str, go.Figure]:
    missing = go.Figure(
        go.Bar(
            x=[4.76, 0.0],
            y=["成绩", "组别"],
            orientation="h",
            hovertemplate="%{y}<br>缺失率 %{x}%<extra></extra>",
        )
    )
    missing.update_layout(
        title="各列缺失率（原始表，分母为总记录数）",
        xaxis_title="缺失率（%）",
        yaxis_title="字段",
    )

    scenario = go.Figure(
        go.Scatter(
            x=["S0 基准方案", "S1 缺失处理", "S2 去重与过滤"],
            y=[-5.0, -2.0, 2.5],
            mode="markers+text",
            text=["-5.000", "-2.000", "2.500"],
        )
    )
    scenario.add_hline(y=0)
    scenario.update_layout(title="各方案组间均值差（A − B）", yaxis_title="均值差（A − B）")

    strata_difference = go.Figure(
        go.Bar(x=["东区", "西区"], y=[2.0, -2.0], text=["2.000", "-2.000"])
    )
    strata_difference.update_layout(title="分层均值差（分层字段：地区）")

    strata_composition = go.Figure()
    strata_composition.add_trace(
        go.Bar(x=["A：甲组", "B：乙组"], y=[57.14, 40.0], name="东区")
    )
    strata_composition.add_trace(
        go.Bar(x=["A：甲组", "B：乙组"], y=[42.86, 60.0], name="西区")
    )
    strata_composition.update_layout(
        title="A/B 有效样本的层级构成（%，分层字段：地区）", barmode="stack"
    )

    category = go.Figure(go.Bar(x=["甲组", "乙组"], y=[20, 22]))
    category.update_layout(title="组别 类别分布（前 20 类，其余合并为其他）")

    # target_distribution is intentionally missing so the placeholder path is
    # exercised in the main fixture; the category chart is an extra chart key.
    return {
        "missing_rate": missing,
        "scenario_difference": scenario,
        "strata_difference": strata_difference,
        "strata_composition": strata_composition,
        "category_distribution__组别": category,
    }


@pytest.fixture(scope="module")
def base_bundle() -> AnalysisBundle:
    return make_base_bundle()


@pytest.fixture(scope="module")
def base_charts(base_bundle: AnalysisBundle) -> dict[str, go.Figure]:
    return make_base_charts()


@pytest.fixture(scope="module")
def base_html(base_bundle: AnalysisBundle, base_charts: dict[str, go.Figure]) -> str:
    return render_html(base_bundle, base_charts)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _chart_payloads(html: str) -> list[str]:
    return _CHART_DATA_RE.findall(html)


def _all_strings(node: Any):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for key, value in node.items():
            if isinstance(key, str):
                yield key
            yield from _all_strings(value)
    elif isinstance(node, list):
        for item in node:
            yield from _all_strings(item)


def _flatten_strings(payloads: list[str]) -> set[str]:
    strings: set[str] = set()
    for raw in payloads:
        parsed = json.loads(raw)
        strings.update(_all_strings(parsed))
    return strings


# --------------------------------------------------------------------------- #
# Required report content
# --------------------------------------------------------------------------- #
def test_report_contains_required_sections_and_values(base_html: str) -> None:
    html = base_html
    assert html.startswith("<!doctype html>")
    assert '<meta charset="utf-8">' in html
    assert "<title>DataPrism 分析报告" in html

    # Identity, fingerprint, size, generation time.
    for needle in (
        "项目版本",
        "0.1.0",
        "生成时间（UTC）",
        "2026-12-26T15:30:00+00:00",
        "文件 SHA-256",
        "fedcba9876543210" * 4,
        "demo_clean.csv",
        "42 行 × 5 列",
        "输入与配置",
    ):
        assert needle in html, needle

    # CSV options.
    for needle in ("CSV 导入选项", "utf-8", "20.00 MiB", "20971520", "100000", "100 列", "NA"):
        assert needle in html, needle

    # Field configuration and analysis configuration summary.
    for needle in (
        "字段配置",
        "学号",
        "组别",
        "成绩",
        "地区",
        "日期",
        "数值",
        "类别",
        "ID",
        "日期",
        "100.0",
        "分析配置摘要",
        "group_col",
        "value_col",
        "group_a",
        "group_b",
        "stratum_col",
        "甲组",
        "乙组",
        "iqr_multiplier",
        "1.5",
        "min_group_n",
        "zero_tolerance",
        "1e-09",
    ):
        assert needle in html, needle

    # Quality summary: records / rules / counts / uncountable ratio / skip.
    for needle in (
        "数据质量摘要",
        "质量记录数",
        "覆盖规则数",
        "错误 error",
        "警告 warning",
        "提示 info",
        "原始缺失",
        "IQR 候选异常值",
        "范围违反",
        "类别分布",
        "成绩存在 2 条原始缺失",
        "有效样本少于 4，跳过 IQR 检查",
        "1 个值超出闭区间 [0, 100]",
        "类别分布：甲组 20 条，乙组 22 条",
        "4.76%",
        "2.44%",
        "100.00%",
        "不可计算",
        "跳过",
        "insufficient_n",
        "denominator",
        "比例",
    ):
        assert needle in html, needle
    # skipped issue has denominator 0 -> ratio is literally 不可计算
    assert re.search(r"<td class=\"num\">0</td>\s*<td class=\"num\">不可计算</td>", html)

    # Charts section and chart cards.
    for needle in ("图表", "各列缺失率", "各方案组间均值差", "分层均值差", "A/B 层级构成", "类别分布：组别"):
        assert needle in html, needle
    assert "本次未提供该图表（图表模块未生成或因错误跳过）。" in html

    # Per-scenario statistics.
    for needle in (
        "方案处理与统计",
        "基准方案",
        "缺失处理",
        "去重与过滤",
        "中位数填补",
        "有效样本 n",
        "中位数",
        "标准差（ddof=1）",
        "均值差（A − B）",
        "70.0",
        "75.0",
        "72.0",
        "74.0",
        "71.5",
        "80.0",
        "78.0",
        "66.0",
        "68.0",
        "-5.0",
        "-2.0",
        "2.5",
        "B 较高",
        "A 较高",
        "是（任一组有效样本 &lt; 5）",
        "任一组没有有效目标值",
        "不可计算",
        "S0",
        "S1",
        "S2",
        "S3",
    ):
        assert needle in html, needle

    # Audit steps: operation/status/rows/counts/parameters/message.
    for needle in (
        "操作审计",
        "retain_groups",
        "仅保留 A/B 两组",
        "drop_invalid_target",
        "drop_duplicate_rows",
        "filter_iqr",
        "impute_median",
        "中位数填补",
        "已执行",
        "已跳过",
        "前行数",
        "后行数",
        "删除数",
        "修改数",
        "参数",
        "说明",
        "q1",
        "62.5",
        "82.5",
        "32.5",
        "112.5",
        "no_valid_targets",
        "目标列无有效数值，无法计算中位数，方案不可计算",
    ):
        assert needle in html, needle

    # Sensitivity.
    for needle in (
        "结论敏感性",
        "方向反转：是",
        "可计算方案",
        "不可计算方案",
        "低样本方案",
        "S1、S2",
        "相对基准（S0）方向相反的方案",
        "S2",
        "-5.0 ～ 2.5",
        "该提示仅覆盖已运行方案",
    ):
        assert needle in html, needle

    # Stratified result: overall, matched overall, strata, composition,
    # excluded-missing count and the complete-reversal hint.
    for needle in (
        "分层结果",
        "完整方向反转：否",
        "未满足完整方向反转条件",
        "分层方案",
        "S0 基准方案",
        "因分层字段缺失而排除的记录数",
        "2 条",
        "不可比较层 / 低样本层",
        "无 / 东区、西区",
        "① 方案全部记录的总体比较",
        "② 仅分层字段非缺失记录的匹配总体比较",
        "③ 各层比较与 A/B 层级构成",
        "东区",
        "西区",
        "A 层内占比",
        "B 层内占比",
        "57.14%",
        "42.86%",
        "40.00%",
        "60.00%",
        "匹配样本总体差值",
        "不混用①的样本范围",
    ):
        assert needle in html, needle

    # Methods, limitations, offline/audit notes and honest source-label wording.
    for needle in (
        "方法与口径",
        "已知限制",
        "不进行显著性检验",
        "不作因果推断",
        "未发现质量规则命中不等于数据完全可靠",
        "离线自包含报告",
        "Plotly.js 从本地已安装的 plotly 包内联一次",
        "自动转义",
        "include_row_audit=True",
        "数据来源标签",
        "来源标签见应用页面",
        "真实数据 / 合成数据 / 人工污染副本",
        "data/sources.json",
    ):
        assert needle in html, needle
    assert "按文件名推断" not in html
    assert "数据来源标签：真实数据" not in html
    assert "数据来源标签：合成数据" not in html

    # Default HTML must not leak row-level ids or the processed table.
    sentinel_ids = (
        [970001, 970002, 970003]
        + list(range(880001, 880029))
        + [881001, 881002, 881003, 883001, 883002, 883003, 883004, 884001, 890001, 890002]
        + [999001, 999002]
    )
    for row_id in sentinel_ids:
        assert str(row_id) not in html, f"row id {row_id} leaked into HTML"
    assert RAW_SENTINEL not in html
    assert "processed_df" not in html


def test_report_is_offline_self_contained_and_inlines_plotly_once(
    base_html: str, base_charts: dict[str, go.Figure]
) -> None:
    html = base_html
    plotly_js = get_plotlyjs()
    assert isinstance(plotly_js, str) and len(plotly_js) > 100_000

    # Installed Plotly.js is inlined exactly once.
    assert plotly_js in html
    assert html.count(plotly_js) == 1
    assert html.count("<!-- dataprism:plotly-inline:start") == 1
    assert html.count("<!-- dataprism:plotly-inline:end -->") == 1

    # Every <script> is inline (no src=) and the tag count is balanced.
    tags = _SCRIPT_OPEN_RE.findall(html)
    assert len(tags) == 2 + len(base_charts)  # Plotly.js + init + one JSON block per chart
    for attrs in tags:
        assert not re.search(r"\bsrc\s*=", attrs, re.IGNORECASE), attrs
    assert len(_SCRIPT_CLOSE_RE.findall(html)) == len(tags)
    assert "JSON.parse" in html
    assert "window.Plotly.newPlot" in html
    assert "Plotly.newPlot" in html

    # No stylesheet / iframe / embedded external resource in the visible document.
    visible = re.sub(r"<script\b.*?</script\s*>", "", html, flags=re.IGNORECASE | re.DOTALL)
    assert not re.search(r"<link\b", visible, re.IGNORECASE)
    assert "@import" not in visible
    assert "url(" not in visible
    assert "http://" not in visible
    assert "https://" not in visible
    assert not re.search(r"<(iframe|object|embed)\b", visible, re.IGNORECASE)

    # All requested figures were embedded as strict JSON with data + layout.
    raw_blocks = _chart_payloads(html)
    assert len(raw_blocks) == len(base_charts) == 5
    titles: list[str] = []
    for raw in raw_blocks:
        assert "<" not in raw and ">" not in raw
        assert "</script" not in raw.lower()
        spec = json.loads(raw)
        assert isinstance(spec, dict)
        assert isinstance(spec.get("data"), list)
        assert isinstance(spec.get("layout"), dict)
        layout_title = spec["layout"].get("title")
        if isinstance(layout_title, dict):
            titles.append(str(layout_title.get("text")))
        else:
            titles.append(str(layout_title))
    assert any("各列缺失率" in title for title in titles)
    assert any("各方案组间均值差" in title for title in titles)
    assert any("分层均值差" in title for title in titles)
    assert any("A/B 有效样本的层级构成" in title for title in titles)
    assert any("类别分布" in title for title in titles)

    # Each chart container is addressed by its numeric data-target.
    targets = re.findall(r'data-target="([^"]+)"', html)
    assert len(targets) == 5
    for target in targets:
        assert re.search(r'id="' + re.escape(target) + r'"', html)
    assert all(re.fullmatch(r"dataprism-chart-\d+", target) for target in targets)

    # Missing target_distribution is degraded to a placeholder, not an error.
    assert html.count("本次未提供该图表（图表模块未生成或因错误跳过）。") == 1
    assert "chart-unavailable" in html


# --------------------------------------------------------------------------- #
# XSS / escaping
# --------------------------------------------------------------------------- #
XSS_SCRIPT = '</script><script>window.__xss = "pwned";</script>'
XSS_IMG = '<img src=x onerror="window.__xss=1">'
XSS_SVG = '"><svg onload="window.__xss=2">'
XSS_ATTR = 'x" autofocus onfocus="window.__xss=3'


def _malicious_bundle() -> AnalysisBundle:
    a = _summary(XSS_IMG, 4, 10.0, 10.0, 1.0)
    b = _summary(XSS_SVG, 3, 12.0, 12.0, 1.0)
    s0_cmp = GroupComparison(
        status="ok",
        reason=None,
        a=a,
        b=b,
        difference=-2.0,
        direction="b_higher",
        low_sample=True,
    )
    s1_cmp = GroupComparison(
        status="insufficient_data",
        reason=XSS_ATTR,
        a=_summary("A", 0, None, None, None),
        b=_summary("B", 0, None, None, None),
        difference=None,
        direction=None,
        low_sample=False,
    )
    audit = [
        AuditStep(
            "retain_groups",
            "applied",
            10,
            8,
            [991002, 991003],
            [CellChange(991004, XSS_SCRIPT, XSS_IMG, XSS_SVG, XSS_ATTR)],
            XSS_IMG,
            {"label": XSS_SVG, "note": XSS_SCRIPT, "value": None, "n": 8},
        ),
        AuditStep(
            "filter_iqr",
            "skipped",
            8,
            8,
            [],
            [],
            XSS_SCRIPT,
            {"reason": XSS_ATTR},
        ),
    ]
    issue = QualityIssue(
        rule_id="missing",
        column=XSS_SCRIPT,
        severity="warning",
        count=1,
        denominator=10,
        row_ids=[991001],
        message=XSS_IMG,
        parameters={"column": XSS_SCRIPT, "note": XSS_SVG, "nested": [XSS_ATTR]},
    )
    sensitivity = SensitivitySummary(
        calculable_ids=["S0"],  # type: ignore[list-item]
        incalculable_ids=["S1"],  # type: ignore[list-item]
        low_sample_ids=["S0"],  # type: ignore[list-item]
        direction_reversed=False,
        reversed_vs_baseline_ids=[],
        difference_min=-2.0,
        difference_max=-2.0,
        message=XSS_IMG,
    )
    stratified = StratifiedResult(
        scenario_id="S0",  # type: ignore[arg-type]
        stratum_col=XSS_SVG,
        overall=s0_cmp,
        matched_overall=_comparison(
            a=_summary(XSS_IMG, 3, 10.0, 10.0, 1.0),
            b=_summary(XSS_SVG, 2, 9.0, 9.0, 1.0),
            difference=1.0,
            direction="a_higher",
            low_sample=True,
        ),
        excluded_missing_row_ids=[992001, 992002],
        strata=[
            StratumResult(
                label=XSS_SCRIPT,
                comparison=_comparison(
                    a=_summary(XSS_IMG, 2, 11.0, 11.0, 1.0),
                    b=_summary(XSS_SVG, 1, 8.0, 8.0, None),
                    difference=3.0,
                    direction="a_higher",
                    low_sample=True,
                ),
                a_share=0.5,
                b_share=0.5,
            ),
            StratumResult(
                label=XSS_IMG,
                comparison=_comparison(
                    a=_summary(XSS_IMG, 1, 8.0, 8.0, None),
                    b=_summary(XSS_SVG, 1, 10.0, 10.0, None),
                    difference=-2.0,
                    direction="b_higher",
                    low_sample=True,
                ),
                a_share=0.5,
                b_share=0.5,
            ),
        ],
        complete_reversal=True,
        message=XSS_SVG,
    )
    return AnalysisBundle(
        project_version="0.1.0",
        generated_at="2026-12-26T15:30:00+00:00",
        filename=f"report-{XSS_IMG}.csv",
        file_sha256="c" * 64,
        raw_row_count=10,
        raw_column_count=4,
        csv_options=CsvOptions(
            encoding="utf-8", missing_tokens=(XSS_SCRIPT,), max_bytes=1024, max_rows=10, max_columns=4
        ),
        schema=[
            ColumnSpec(XSS_SCRIPT, "id"),
            ColumnSpec(XSS_IMG, "numeric"),
            ColumnSpec(XSS_SVG, "categorical"),
            ColumnSpec(XSS_ATTR, "categorical"),
        ],
        config=AnalysisConfig(
            group_col=XSS_SVG,
            value_col="成绩",
            group_a=XSS_IMG,
            group_b=XSS_SCRIPT,
            stratum_col=XSS_ATTR,
            iqr_multiplier=1.5,
            min_group_n=5,
            zero_tolerance=1e-9,
        ),
        issues=[issue],
        scenarios=[
            ScenarioResult(
                ScenarioSpec("S0", XSS_SCRIPT),  # type: ignore[arg-type]
                _processed_df(),
                audit,
                s0_cmp,
            ),
            ScenarioResult(
                ScenarioSpec("S1", "正常方案"),  # type: ignore[arg-type]
                _processed_df(),
                [],
                s1_cmp,
            ),
        ],
        sensitivity=sensitivity,
        stratified=stratified,
    )


def _malicious_charts() -> dict[str, Any]:
    missing = go.Figure(
        go.Bar(
            x=[XSS_SCRIPT, XSS_IMG],
            y=[XSS_SVG, XSS_ATTR],
            name=XSS_SCRIPT,
            hovertemplate="%{x}<br>" + XSS_IMG + "<extra></extra>",
        )
    )
    missing.update_layout(title=XSS_SVG, xaxis_title=XSS_ATTR)
    missing.add_annotation(text=XSS_SCRIPT, x=0.5, y=0.5, showarrow=False)

    scenario = go.Figure(
        go.Scatter(
            x=[XSS_SCRIPT, XSS_IMG],
            y=[-2.0, 2.0],
            text=[XSS_SVG, XSS_ATTR],
            name=XSS_SCRIPT,
            hovertemplate="%{x}<br>" + XSS_SVG + "<extra></extra>",
        )
    )
    scenario.update_layout(title=XSS_IMG)

    extra = go.Figure(go.Bar(x=[XSS_SCRIPT], y=[1]))
    extra.update_layout(title=XSS_ATTR)

    return {
        "missing_rate": missing,
        "scenario_difference": scenario,
        f"category_distribution__{XSS_IMG}": extra,
        XSS_SCRIPT: go.Figure(go.Bar(x=[XSS_IMG], y=[1])),
    }


def test_malicious_uploaded_text_is_escaped_and_chart_json_cannot_break_out() -> None:
    assert reporting._ENVIRONMENT.autoescape is True

    bundle = _malicious_bundle()
    charts = _malicious_charts()
    html = render_html(bundle, charts)

    # No raw uploaded payload survives in any HTML text or attribute context.
    for payload in (XSS_SCRIPT, XSS_IMG, XSS_SVG, XSS_ATTR):
        assert payload not in html, payload
    assert "</script><script>" not in html
    assert "<img src=x onerror" not in html
    assert "<svg onload" not in html.lower()
    assert 'onfocus="window.__xss' not in html
    assert "&lt;/script&gt;&lt;script&gt;window.__xss" in html
    assert "&lt;img src=x onerror=" in html
    assert "&lt;svg onload=" in html
    assert "autofocus onfocus=&#34;window.__xss=3" in html

    # The payloads did not create extra <script> elements: still exactly
    # Plotly.js + init + one application/json block per chart.
    assert len(_SCRIPT_OPEN_RE.findall(html)) == 2 + len(charts)
    assert len(_SCRIPT_CLOSE_RE.findall(html)) == 2 + len(charts)
    for attrs in _SCRIPT_OPEN_RE.findall(html):
        assert not re.search(r"\bsrc\s*=", attrs, re.IGNORECASE), attrs
        assert "onerror" not in attrs.lower()
        assert "onload" not in attrs.lower()
        assert "onfocus" not in attrs.lower()

    # Every chart JSON block is free of raw angle brackets and parses strictly.
    raw_blocks = _chart_payloads(html)
    assert len(raw_blocks) == len(charts) == 4
    for raw in raw_blocks:
        assert "<" not in raw and ">" not in raw
        assert "&" not in raw
        assert "</script" not in raw.lower()
        parsed = json.loads(raw)
        assert isinstance(parsed, dict)
        assert isinstance(parsed.get("data"), list)
        assert isinstance(parsed.get("layout"), dict)

    # Malicious labels round-trip as data (not markup) in the chart payloads.
    decoded_strings = _flatten_strings(raw_blocks)
    for payload in (XSS_SCRIPT, XSS_IMG, XSS_SVG, XSS_ATTR):
        assert payload in decoded_strings, payload

    # Static chart titles are escaped rather than treated as HTML.
    assert "类别分布：&lt;img src=x onerror=" in html
    assert "&lt;/script&gt;&lt;script&gt;window.__xss" in html

    # Sanity: ordinary report content is still present.
    assert "数据质量摘要" in html
    assert "方案处理与统计" in html
    assert "完整方向反转：是" in html


# --------------------------------------------------------------------------- #
# Graceful degradation for missing / malformed charts and empty data
# --------------------------------------------------------------------------- #
class _BoomFigure:
    def to_json(self) -> str:  # pragma: no cover - invoked through render_html
        raise RuntimeError("boom")

    def to_plotly_json(self) -> dict[str, Any]:  # pragma: no cover
        raise RuntimeError("boom")


def test_missing_and_broken_charts_degrade_gracefully(
    base_bundle: AnalysisBundle, base_charts: dict[str, go.Figure]
) -> None:
    # Empty dict: no chart cards, no error; tables still complete; Plotly.js still inlined.
    html_empty = render_html(base_bundle, {})
    assert "本次报告未附带图表" in html_empty
    assert "数据质量摘要" in html_empty
    assert "方案处理与统计" in html_empty
    assert _chart_payloads(html_empty) == []
    assert get_plotlyjs() in html_empty
    assert html_empty.count(get_plotlyjs()) == 1
    assert 'class="chart-unavailable"' not in html_empty

    # None and non-mapping inputs are also tolerated.
    html_none = render_html(base_bundle, None)
    assert "本次报告未附带图表" in html_none
    assert "方案处理与统计" in html_none
    html_list = render_html(base_bundle, ["not", "a", "mapping"])  # type: ignore[arg-type]
    assert "本次报告未附带图表" in html_list

    charts: dict[str, Any] = {
        "missing_rate": _BoomFigure(),
        "scenario_difference": base_charts["scenario_difference"],
        "target_distribution": {
            "data": [{"type": "scatter", "x": [1, 2], "y": [float("nan"), float("inf")]}],
            "layout": {"title": "非有限图表测试"},
        },
        "strata_difference": {"nonsense": True},
        "weird": {"data": [], "layout": {}},
    }
    html_broken = render_html(base_bundle, charts)
    assert "数据质量摘要" in html_broken
    assert "方案处理与统计" in html_broken

    # valid payloads: scenario_difference, target_distribution (NaN/Inf -> null), weird
    blocks = _chart_payloads(html_broken)
    assert len(blocks) == 3
    parsed = [json.loads(raw) for raw in blocks]
    assert all(isinstance(item, dict) for item in parsed)
    nan_chart = next(item for item in parsed if item["layout"].get("title") == "非有限图表测试")
    assert nan_chart["data"][0]["y"] == [None, None]
    for raw in blocks:
        assert "NaN" not in raw
        assert "Infinity" not in raw

    # placeholders: missing_rate (boom), strata_difference (no data/layout),
    # strata_composition (not supplied)
    assert html_broken.count('class="chart-unavailable"') == 3
    assert "图表数据无法安全解析" in html_broken
    assert "本次未提供该图表（图表模块未生成或因错误跳过）。" in html_broken


def test_complete_reversal_banner_and_no_stratified_state(base_bundle: AnalysisBundle) -> None:
    html = render_html(base_bundle, {})
    assert "完整方向反转：否" in html
    assert "完整方向反转：是" not in html

    stratified = dataclasses.replace(
        base_bundle.stratified,
        complete_reversal=True,
        message=(
            "完整方向反转：匹配样本范围总体差值为 2（A 较高），全部 2 个观察层均达到最小样本量，"
            "且各层方向均与匹配总体严格相反。该提示仅描述当前方案与分层，不作因果解释。"
        ),
    )
    revised = dataclasses.replace(base_bundle, stratified=stratified)
    html_true = render_html(revised, {})
    assert "完整方向反转：是" in html_true
    assert "完整方向反转：匹配样本范围总体差值为 2" in html_true
    assert "该提示仅描述当前方案与分层，不作因果解释" in html_true

    no_stratum_config = dataclasses.replace(base_bundle.config, stratum_col=None)
    no_strat = dataclasses.replace(
        base_bundle, stratified=None, config=no_stratum_config
    )
    html_no_strat = render_html(no_strat, {})
    assert "本次未生成分层结果（未设置分层字段或未运行分层分析）" in html_no_strat
    assert "未设置（不进行分层分析）" in html_no_strat
    assert "完整方向反转：是" not in html_no_strat
    # The method note still explains reversal conditions.
    assert "完整方向反转只以匹配总体为基准" in html_no_strat


def test_no_issues_and_no_scenarios_render_gracefully(base_bundle: AnalysisBundle) -> None:
    empty_sensitivity = SensitivitySummary(
        calculable_ids=[],
        incalculable_ids=[],
        low_sample_ids=[],
        direction_reversed=False,
        reversed_vs_baseline_ids=[],
        difference_min=None,
        difference_max=None,
        message="没有运行任何方案，无法判断方向变化。该提示仅覆盖已运行方案。",
    )
    empty = dataclasses.replace(
        base_bundle,
        issues=[],
        scenarios=[],
        sensitivity=empty_sensitivity,
        stratified=None,
    )
    html = render_html(empty, {})
    assert "本次未返回质量问题记录" in html
    assert "未运行任何处理方案" in html
    assert "没有运行任何方案，无法判断方向变化" in html
    assert "方向反转：否" in html
    assert "本次报告未附带图表" in html
    assert "本次未生成分层结果" in html
    assert "数据质量摘要" in html
    assert "方法与口径" in html
