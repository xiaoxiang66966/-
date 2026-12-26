"""Plotly charts for DataPrism pages and the HTML report (member D).

Public contract: build_charts(bundle) -> dict[str, go.Figure] with at least
``missing_rate`` and ``scenario_difference``; ``strata_difference`` and
``strata_composition`` are added when a stratified result exists.  Charts are
built only from result objects, never from Streamlit state.
"""
from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go

from .models import (
    AnalysisBundle,
    AnalysisConfig,
    QualityIssue,
    ScenarioResult,
    StratifiedResult,
)
from .statistics import direction_from_difference

DIRECTION_LABELS = {
    "a_higher": "A 较高",
    "b_higher": "B 较高",
    "approximately_equal": "近似相同",
}

_MISSING_COLOR = "#d9822b"
_MISSING_ZERO_COLOR = "#9fc3e8"
_UNAVAILABLE_COLOR = "#9e9e9e"
_POSITIVE_COLOR = "#2f6db4"
_NEGATIVE_COLOR = "#d9822b"
_EQUAL_COLOR = "#7f8c8d"

_LAYOUT = dict(template="plotly_white", margin=dict(l=10, r=10, t=56, b=10))


def _empty_figure(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=14, color="#777777"),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(**_LAYOUT)
    return fig


def _finite_numeric(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    mask = numeric.map(lambda value: pd.notna(value) and math.isfinite(float(value)))
    return numeric.loc[mask]


def _direction_of(difference: float | None, tolerance: float) -> str | None:
    if difference is None or not math.isfinite(float(difference)):
        return None
    return direction_from_difference(float(difference), float(tolerance))


def missing_rate_figure(issues: list[QualityIssue]) -> go.Figure:
    rows = [
        issue
        for issue in issues
        if issue.rule_id == "missing" and issue.column is not None
    ]
    if not rows:
        return _empty_figure("暂无缺失率数据：请先在「数据体检」中执行检查")

    records = []
    for issue in rows:
        rate = (issue.count / issue.denominator * 100) if issue.denominator > 0 else None
        records.append((issue.column, issue.count, issue.denominator, rate))
    records.sort(key=lambda item: (item[3] is None, item[3] if item[3] is not None else 0.0))

    columns = [item[0] for item in records]
    rates = [item[3] if item[3] is not None else 0.0 for item in records]
    colors = [
        _UNAVAILABLE_COLOR
        if item[3] is None
        else (_MISSING_COLOR if item[3] > 0 else _MISSING_ZERO_COLOR)
        for item in records
    ]
    customdata = [
        [item[1], item[2], "不可计算（分母为 0）" if item[3] is None else f"{item[3]:.2f}%"]
        for item in records
    ]

    fig = go.Figure(
        go.Bar(
            x=rates,
            y=columns,
            orientation="h",
            marker=dict(color=colors),
            customdata=customdata,
            hovertemplate=(
                "%{y}<br>缺失 %{customdata[0]} / 总记录 %{customdata[1]}"
                "<br>缺失率 %{customdata[2]}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title="各列缺失率（原始表，分母为总记录数）",
        xaxis_title="缺失率（%）",
        yaxis_title="字段",
        height=max(280, 40 * len(records) + 120),
        **_LAYOUT,
    )
    return fig


def scenario_difference_figure(
    results: list[ScenarioResult],
    tolerance: float,
) -> go.Figure:
    if not results:
        return _empty_figure("暂无方案结果：请先执行方案分析")

    labels = [f"{item.scenario.id} {item.scenario.name}" for item in results]
    calculable = [
        item
        for item in results
        if item.comparison.status == "ok"
        and item.comparison.difference is not None
        and math.isfinite(float(item.comparison.difference))
    ]
    insufficient = [item for item in results if item not in calculable]

    fig = go.Figure()
    for direction, color in (
        ("a_higher", _POSITIVE_COLOR),
        ("b_higher", _NEGATIVE_COLOR),
        ("approximately_equal", _EQUAL_COLOR),
    ):
        points = [
            item
            for item in calculable
            if _direction_of(float(item.comparison.difference), tolerance) == direction
        ]
        if not points:
            continue
        fig.add_trace(
            go.Scatter(
                x=[f"{item.scenario.id} {item.scenario.name}" for item in points],
                y=[float(item.comparison.difference) for item in points],
                mode="markers+text",
                name=DIRECTION_LABELS[direction],
                marker=dict(size=13, color=color),
                text=[f"{float(item.comparison.difference):.3f}" for item in points],
                textposition="top center",
                hovertemplate="%{x}<br>A − B = %{y:.4f}<extra></extra>",
            )
        )

    low_sample = [item for item in calculable if item.comparison.low_sample]
    if low_sample:
        fig.add_trace(
            go.Scatter(
                x=[f"{item.scenario.id} {item.scenario.name}" for item in low_sample],
                y=[float(item.comparison.difference) for item in low_sample],
                mode="markers",
                name="低样本提示",
                marker=dict(
                    size=22,
                    color="rgba(0,0,0,0)",
                    line=dict(color="#333333", width=2),
                    symbol="diamond",
                ),
                hovertemplate="%{x}<br>存在低样本组（仍显示描述性统计）<extra></extra>",
            )
        )

    if insufficient:
        fig.add_trace(
            go.Scatter(
                x=[f"{item.scenario.id} {item.scenario.name}" for item in insufficient],
                y=[0.0] * len(insufficient),
                mode="markers+text",
                name="不可计算",
                marker=dict(size=12, color=_UNAVAILABLE_COLOR, symbol="x"),
                text=["不可计算"] * len(insufficient),
                textposition="bottom center",
                customdata=[
                    [item.comparison.reason or ""] for item in insufficient
                ],
                hovertemplate="%{x}<br>不可计算：%{customdata[0]}<extra></extra>",
            )
        )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="#555555",
        annotation_text="零参考线（A − B = 0）",
        annotation_position="top left",
    )
    categories = sorted(set(labels))
    fig.update_layout(
        title="各方案组间均值差（A − B）",
        xaxis=dict(categoryorder="array", categoryarray=categories, title="处理方案"),
        yaxis_title="均值差（A − B）",
        **_LAYOUT,
    )
    return fig


def category_distribution_figure(issue: QualityIssue) -> go.Figure:
    """Plot one categorical column's non-missing distribution.

    Quality inspection stores the complete category counts in ``parameters``.
    For display, at most 20 categories are shown and any remainder is aggregated
    into one neutral "其他" bar; the complete counts are never discarded from
    the underlying issue object.
    """
    if issue.rule_id != "category_distribution":
        return _empty_figure("该问题对象不是类别分布检查结果")
    parameters = issue.parameters if isinstance(issue.parameters, dict) else {}
    chart_items = parameters.get("chart_categories")
    if not isinstance(chart_items, list):
        raw_items = parameters.get("categories")
        if isinstance(raw_items, list) and len(raw_items) > 20:
            chart_items = list(raw_items[:20]) + [
                {
                    "value": "其他",
                    "count": sum(
                        int(item.get("count", 0))
                        for item in raw_items[20:]
                        if isinstance(item, dict)
                    ),
                }
            ]
        elif isinstance(raw_items, list):
            chart_items = raw_items
        else:
            chart_items = []

    rows: list[tuple[str, int]] = []
    for item in chart_items:
        if not isinstance(item, dict):
            continue
        try:
            count = int(item.get("count", 0))
        except (TypeError, ValueError):
            continue
        rows.append((str(item.get("value", "")), count))
    if not rows:
        return _empty_figure(
            f"字段「{issue.column or '未知'}」没有可显示的类别分布"
        )

    labels = [row[0] for row in rows]
    counts = [row[1] for row in rows]
    missing_count = parameters.get("missing_count", 0)
    total_categories = parameters.get("total_categories", len(rows))
    truncated = bool(parameters.get("truncated", False))
    title = (
        f"类别分布 · {issue.column or '未知字段'}"
        f"（非缺失 {issue.count}/{issue.denominator}；"
        f"共 {total_categories} 类"
        + ("，仅显示前 20 类，其余合并为其他" if truncated else "")
        + "）"
    )
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=counts,
            marker=dict(color="#2f6db4"),
            text=[str(count) for count in counts],
            textposition="outside",
            customdata=[
                [
                    count,
                    (count / issue.count * 100) if issue.count > 0 else None,
                ]
                for count in counts
            ],
            hovertemplate=(
                "%{x}<br>记录数 %{customdata[0]}"
                "<br>占非缺失 %{customdata[1]:.2f}%<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="类别",
        yaxis_title="记录数",
        height=420,
        **_LAYOUT,
    )
    fig.add_annotation(
        text=f"缺失 {missing_count} 条（不计入类别计数）",
        x=1,
        y=1.08,
        xref="paper",
        yref="paper",
        showarrow=False,
        xanchor="right",
        font=dict(size=11, color="#666666"),
    )
    return fig


def target_distribution_figure(
    df: pd.DataFrame,
    config: AnalysisConfig,
    scenario_id: str,
    scenario_name: str,
) -> go.Figure:
    if df is None or config.group_col not in df.columns or config.value_col not in df.columns:
        return _empty_figure("当前数据不含分组列或目标列，无法绘制分布图")

    fig = go.Figure()
    found = 0
    for label in (config.group_a, config.group_b):
        values = _finite_numeric(df.loc[df[config.group_col].eq(label), config.value_col])
        if len(values) == 0:
            continue
        found += 1
        fig.add_trace(
            go.Box(
                y=values,
                name=f"{label}（n={len(values)}）",
                boxpoints="outliers",
                marker=dict(size=4),
                hovertemplate=f"{label}<br>值 %{{y}}<extra></extra>",
            )
        )
    if found == 0:
        return _empty_figure("A/B 两组均无有效目标值，无法绘制分布图")

    fig.update_layout(
        title=(
            f"{config.value_col} 分布（方案 {scenario_id} {scenario_name}；"
            "仅 A/B 有效目标值）"
        ),
        yaxis_title=config.value_col,
        **_LAYOUT,
    )
    return fig


def strata_difference_figure(
    stratified: StratifiedResult,
    tolerance: float = 1e-9,
) -> go.Figure:
    if not stratified.strata:
        return _empty_figure("没有可用的分层结果")

    labels: list[str] = []
    values: list[float | None] = []
    texts: list[str] = []
    colors: list[str] = []
    for stratum in stratified.strata:
        comparison = stratum.comparison
        labels.append(stratum.label)
        difference = comparison.difference
        if comparison.status != "ok" or difference is None or not math.isfinite(float(difference)):
            values.append(None)
            texts.append("不可比较")
            colors.append(_UNAVAILABLE_COLOR)
            continue
        values.append(float(difference))
        texts.append(f"{float(difference):.3f}")
        direction = _direction_of(float(difference), tolerance)
        colors.append(
            _POSITIVE_COLOR
            if direction == "a_higher"
            else _NEGATIVE_COLOR
            if direction == "b_higher"
            else _EQUAL_COLOR
        )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=[value if value is not None else 0.0 for value in values],
            marker=dict(color=colors),
            text=texts,
            textposition="outside",
            customdata=[
                [
                    "不可比较" if value is None else f"{value:.4f}",
                    "低样本" if stratum.comparison.low_sample else "",
                ]
                for value, stratum in zip(values, stratified.strata)
            ],
            hovertemplate="%{x}<br>均值差 %{customdata[0]} %{customdata[1]}<extra></extra>",
        )
    )

    matched = stratified.matched_overall.difference
    if matched is not None and math.isfinite(float(matched)):
        fig.add_hline(
            y=float(matched),
            line_dash="dash",
            line_color="#444444",
            annotation_text="匹配样本总体差值",
            annotation_position="top right",
        )
    fig.add_hline(y=0, line_color="#bbbbbb", line_width=1)

    fig.update_layout(
        title=f"分层均值差（分层字段：{stratified.stratum_col}）",
        xaxis_title="分层",
        yaxis_title="均值差（A − B）",
        showlegend=False,
        **_LAYOUT,
    )
    return fig


def strata_composition_figure(stratified: StratifiedResult) -> go.Figure:
    shares = [
        stratum
        for stratum in stratified.strata
        if stratum.a_share is not None and stratum.b_share is not None
    ]
    if not shares:
        return _empty_figure("没有可用的层级构成数据（A/B 有效样本为空）")

    a_label = stratified.matched_overall.a.label
    b_label = stratified.matched_overall.b.label
    positions = [f"A：{a_label}", f"B：{b_label}"]

    fig = go.Figure()
    for stratum in shares:
        fig.add_trace(
            go.Bar(
                x=positions,
                y=[float(stratum.a_share) * 100, float(stratum.b_share) * 100],
                name=stratum.label,
                hovertemplate=(
                    f"层 {stratum.label}<br>%{{x}}：%{{y:.1f}}%<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        title=f"A/B 有效样本的层级构成（%，分层字段：{stratified.stratum_col}）",
        barmode="stack",
        yaxis=dict(title="占比（%）", range=[0, 105]),
        xaxis_title="分组",
        legend_title="分层",
        **_LAYOUT,
    )
    return fig


def build_charts(bundle: AnalysisBundle) -> dict[str, go.Figure]:
    charts: dict[str, go.Figure] = {
        "missing_rate": missing_rate_figure(bundle.issues),
        "scenario_difference": scenario_difference_figure(
            bundle.scenarios, bundle.config.zero_tolerance
        ),
    }

    baseline = next(
        (item for item in bundle.scenarios if item.scenario.id == "S0"),
        bundle.scenarios[0] if bundle.scenarios else None,
    )
    if baseline is not None and baseline.processed_df is not None:
        charts["target_distribution"] = target_distribution_figure(
            baseline.processed_df,
            bundle.config,
            baseline.scenario.id,
            baseline.scenario.name,
        )

    if bundle.stratified is not None:
        charts["strata_difference"] = strata_difference_figure(
            bundle.stratified, bundle.config.zero_tolerance
        )
        charts["strata_composition"] = strata_composition_figure(bundle.stratified)

    return charts
