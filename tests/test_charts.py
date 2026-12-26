from __future__ import annotations

import unittest

import pandas as pd

from dataprism.charts import (
    build_charts,
    missing_rate_figure,
    scenario_difference_figure,
    strata_composition_figure,
    strata_difference_figure,
    target_distribution_figure,
)
from dataprism.models import (
    AnalysisBundle,
    AnalysisConfig,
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


def make_summary(label: str, valid_n: int, mean: float | None) -> GroupSummary:
    return GroupSummary(
        label=label,
        total_rows=valid_n,
        valid_n=valid_n,
        mean=mean,
        median=mean,
        std=None,
    )


def make_comparison(
    difference: float | None,
    low_sample: bool = False,
    status: str = "ok",
) -> GroupComparison:
    a = make_summary("A", 10 if difference is not None else 0, 50.0 if difference is not None else None)
    b = make_summary("B", 10 if difference is not None else 0, 45.0 if difference is not None else None)
    direction = None
    if difference is not None:
        if difference > 1e-9:
            direction = "a_higher"
        elif difference < -1e-9:
            direction = "b_higher"
        else:
            direction = "approximately_equal"
    return GroupComparison(
        status=status,
        reason=None if status == "ok" else "任一组没有有效目标值",
        a=a,
        b=b,
        difference=difference,
        direction=direction,
        low_sample=low_sample,
    )


def make_scenario(
    sid: str,
    name: str,
    difference: float | None,
    low_sample: bool = False,
    status: str = "ok",
) -> ScenarioResult:
    df = pd.DataFrame(
        {
            "group": ["a", "a", "b", "b"],
            "score": [1.0, 2.0, 3.0, 4.0],
        },
        index=pd.Index([1, 2, 3, 4], name="row_id"),
    )
    return ScenarioResult(
        scenario=ScenarioSpec(sid, name),  # type: ignore[arg-type]
        processed_df=df,
        audit=[],
        comparison=make_comparison(difference, low_sample, status),
    )


def make_issue(
    rule_id: str,
    column: str | None,
    count: int,
    denominator: int,
    row_ids: list[int] | None = None,
) -> QualityIssue:
    return QualityIssue(
        rule_id=rule_id,
        column=column,
        severity="warning",
        count=count,
        denominator=denominator,
        row_ids=row_ids or [],
        message=f"{rule_id} on {column}",
        parameters={},
    )


def make_stratified() -> StratifiedResult:
    return StratifiedResult(
        scenario_id="S0",
        stratum_col="site",
        overall=make_comparison(0.8),
        matched_overall=make_comparison(0.5),
        excluded_missing_row_ids=[99],
        strata=[
            StratumResult(
                label="北区",
                comparison=make_comparison(-0.2),
                a_share=0.6,
                b_share=0.4,
            ),
            StratumResult(
                label="南区",
                comparison=make_comparison(1.1, low_sample=True),
                a_share=0.4,
                b_share=0.6,
            ),
            StratumResult(
                label="缺失组",
                comparison=make_comparison(None, status="insufficient_data"),
                a_share=None,
                b_share=None,
            ),
        ],
        complete_reversal=False,
        message="未满足完整方向反转条件",
    )


def make_bundle(stratified: StratifiedResult | None = None) -> AnalysisBundle:
    config = AnalysisConfig(
        group_col="group",
        value_col="score",
        group_a="a",
        group_b="b",
        stratum_col="site" if stratified else None,
    )
    results = [
        make_scenario("S0", "基准方案", 1.5),
        make_scenario("S1", "删除目标缺失", -0.5),
        make_scenario("S2", "去重与过滤", None, status="insufficient_data"),
    ]
    sensitivity = SensitivitySummary(
        calculable_ids=["S0", "S1"],
        incalculable_ids=["S2"],
        low_sample_ids=[],
        direction_reversed=True,
        reversed_vs_baseline_ids=["S1"],
        difference_min=-0.5,
        difference_max=1.5,
        message="可计算方案的组间差异同时出现严格正负方向",
    )
    return AnalysisBundle(
        project_version="0.1.0",
        generated_at="2026-12-11T00:00:00+00:00",
        filename="demo.csv",
        file_sha256="0" * 64,
        raw_row_count=4,
        raw_column_count=3,
        csv_options=CsvOptions(),
        schema=[
            ColumnSpec("group", "categorical"),
            ColumnSpec("score", "numeric"),
            ColumnSpec("site", "categorical"),
        ],
        config=config,
        issues=[
            make_issue("missing", "score", 2, 10, [3, 7]),
            make_issue("duplicate_row", None, 1, 10, [9]),
        ],
        scenarios=results,
        sensitivity=sensitivity,
        stratified=stratified,
    )


class MissingRateChartTests(unittest.TestCase):
    def test_rates_and_unavailable_denominator(self):
        issues = [
            make_issue("missing", "a", 0, 10),
            make_issue("missing", "b", 3, 10, [1, 2, 3]),
            make_issue("missing", "c", 0, 0),
            make_issue("duplicate_row", None, 1, 10, [4]),
        ]
        figure = missing_rate_figure(issues)

        self.assertEqual(len(figure.data), 1)
        bar = figure.data[0]
        self.assertEqual(list(bar.y), ["a", "b", "c"])
        self.assertEqual(list(bar.x), [0.0, 30.0, 0.0])
        self.assertEqual(bar.customdata[2][2], "不可计算（分母为 0）")

    def test_empty_issues_gives_annotation(self):
        figure = missing_rate_figure([])
        self.assertEqual(len(figure.data), 0)
        self.assertTrue(figure.layout.annotations)


class ScenarioDifferenceChartTests(unittest.TestCase):
    def test_zero_line_low_sample_and_insufficient_markers(self):
        results = [
            make_scenario("S0", "基准方案", 5.0),
            make_scenario("S1", "删除目标缺失", -2.0, low_sample=True),
            make_scenario("S2", "去重与过滤", None, status="insufficient_data"),
        ]
        figure = scenario_difference_figure(results, 1e-9)

        names = {trace.name for trace in figure.data}
        self.assertIn("A 较高", names)
        self.assertIn("B 较高", names)
        self.assertIn("低样本提示", names)
        self.assertIn("不可计算", names)

        shapes = list(figure.layout.shapes)
        self.assertTrue(
            any(shape.type == "line" and shape.y0 == 0 and shape.y1 == 0 for shape in shapes),
            "缺少 y=0 的参考线",
        )

        insufficient = next(t for t in figure.data if t.name == "不可计算")
        self.assertEqual(list(insufficient.x), ["S2 去重与过滤"])
        self.assertEqual(list(insufficient.y), [0.0])

    def test_empty_results_gives_annotation(self):
        figure = scenario_difference_figure([], 1e-9)
        self.assertEqual(len(figure.data), 0)
        self.assertTrue(figure.layout.annotations)


class TargetDistributionChartTests(unittest.TestCase):
    def test_box_names_include_sample_sizes_and_scenario_label(self):
        df = pd.DataFrame(
            {
                "group": ["a", "a", "a", "b", "b", "b", "b"],
                "score": [1.0, 2.0, None, 4.0, 5.0, 6.0, 7.0],
            },
            index=pd.Index(range(1, 8), name="row_id"),
        )
        config = AnalysisConfig(group_col="group", value_col="score", group_a="a", group_b="b")

        figure = target_distribution_figure(df, config, "S0", "基准方案")

        names = [trace.name for trace in figure.data]
        self.assertEqual(names, ["a（n=2）", "b（n=4）"])
        self.assertIn("S0", figure.layout.title.text)
        self.assertIn("基准方案", figure.layout.title.text)


class StratifiedChartTests(unittest.TestCase):
    def test_difference_chart_marks_insufficient_and_matched_line(self):
        figure = strata_difference_figure(make_stratified())

        bar = figure.data[0]
        self.assertEqual(list(bar.x), ["北区", "南区", "缺失组"])
        self.assertIn("不可比较", list(bar.text))

        shapes = list(figure.layout.shapes)
        self.assertTrue(
            any(shape.type == "line" and shape.y0 == 0.5 for shape in shapes),
            "缺少匹配样本总体参考线",
        )

    def test_composition_shares_form_full_stacks(self):
        figure = strata_composition_figure(make_stratified())

        self.assertEqual(len(figure.data), 2)
        first = list(figure.data[0].y)
        second = list(figure.data[1].y)
        self.assertAlmostEqual(first[0] + second[0], 100.0)
        self.assertAlmostEqual(first[1] + second[1], 100.0)

    def test_empty_strata_gives_annotation(self):
        stratified = make_stratified()
        stratified.strata = []
        figure = strata_difference_figure(stratified)
        self.assertEqual(len(figure.data), 0)
        self.assertTrue(figure.layout.annotations)


class BuildChartsTests(unittest.TestCase):
    def test_required_keys_and_no_strata(self):
        charts = build_charts(make_bundle())
        self.assertEqual(
            set(charts),
            {"missing_rate", "scenario_difference", "target_distribution"},
        )

    def test_stratified_adds_two_charts(self):
        charts = build_charts(make_bundle(make_stratified()))
        self.assertEqual(
            set(charts),
            {
                "missing_rate",
                "scenario_difference",
                "target_distribution",
                "strata_difference",
                "strata_composition",
            },
        )


if __name__ == "__main__":
    unittest.main()
