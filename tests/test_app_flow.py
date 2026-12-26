"""End-to-end Streamlit page flows with AppTest (no browser required).

These tests complement the pure ``compute_state_key`` unit tests: they exercise
welcome actions, the five tabs, sensitivity/stratification rendering, download
controls and the rule that changed inputs must not leave a stale analysis
displayed as current.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def _app() -> AppTest:
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)


def _no_exception(at: AppTest) -> None:
    assert [item.message for item in at.exception] == []


def test_simpson_flow_detects_complete_stratified_reversal_and_exports():
    at = _app().run()
    _no_exception(at)
    at.button(key="welcome_demo_simpson").click().run()
    _no_exception(at)
    assert at.session_state["source_key"] == "demo_simpson"

    at.button(key="run_analysis").click().run()
    _no_exception(at)
    run = at.session_state["analysis"]
    assert [(result.scenario.id, result.comparison.difference) for result in run.results] == [
        ("S0", 11.0),
        ("S1", 11.0),
        ("S2", 11.0),
        ("S3", 11.0),
    ]
    assert run.sensitivity.direction_reversed is False
    assert run.stratified is None

    # Analysis is no longer stale after a successful run: export controls exist.
    assert {item.key for item in at.get("download_button")} == {
        "download_html",
        "download_json",
        "download_csv",
    }

    at.button(key="run_strata").click().run()
    _no_exception(at)
    stratified = at.session_state["analysis"].stratified
    assert stratified is not None
    assert stratified.scenario_id == "S0"
    assert stratified.complete_reversal is True
    assert stratified.matched_overall.difference == 11.0
    assert [stratum.comparison.difference for stratum in stratified.strata] == [-5.0, -5.0]
    # Partial direction differences: one stratum follows the overall sign.
    assert any("完整方向反转" in item.value for item in at.warning)

    # Changing a config parameter invalidates the previously computed bundle.
    min_n = next(item for item in at.number_input if item.key.startswith("cfg_min_n_"))
    min_n.set_value(10).run()
    _no_exception(at)
    assert any("旧分析结果已失效" in item.value for item in at.warning)
    assert list(at.get("download_button")) == []

    # Re-running creates a fresh result for the new configuration only.
    at.button(key="run_analysis").click().run()
    _no_exception(at)
    new_run = at.session_state["analysis"]
    assert new_run.state_key != run.state_key
    assert len(new_run.results) == 4
    assert len(at.get("download_button")) == 3


def test_outlier_flow_reports_scheme_sensitive_direction_and_invalidation():
    at = _app().run()
    at.button(key="welcome_demo_outlier").click().run()
    _no_exception(at)
    at.button(key="run_analysis").click().run()
    _no_exception(at)

    run = at.session_state["analysis"]
    by_id = {result.scenario.id: result for result in run.results}
    assert by_id["S0"].comparison.direction == "a_higher"
    assert by_id["S0"].comparison.difference is not None
    assert by_id["S0"].comparison.difference > 0
    assert by_id["S2"].comparison.direction == "b_higher"
    assert by_id["S2"].comparison.difference == pytest.approx(-10.0)
    assert run.sensitivity.direction_reversed is True
    assert run.sensitivity.reversed_vs_baseline_ids == ["S2"]
    assert any("严格正差和严格负差" in item.value for item in at.warning)
    assert any("方向相反的方案：S2" in item.value for item in at.warning)
    # The default outlier demo has no categorical stratum, so no fake stacked
    # chart or fabricated reversal is shown.
    assert run.stratified is None

    # Selecting a different scenario subset changes the state key immediately.
    at.multiselect(key="scenario_ids").set_value(["S0", "S2"]).run()
    _no_exception(at)
    assert any("旧分析结果已失效" in item.value for item in at.warning)
    assert list(at.get("download_button")) == []

    at.button(key="run_analysis").click().run()
    _no_exception(at)
    rerun = at.session_state["analysis"]
    assert [result.scenario.id for result in rerun.results] == ["S0", "S2"]
    assert rerun.sensitivity.direction_reversed is True


def test_real_data_source_is_labelled_and_injected_copy_is_labelled():
    at = _app().run()
    labels = [item.label for item in at.button]
    assert any("Palmer Penguins（真实数据）" in label for label in labels)
    assert any("UCI Student Performance 数学（真实数据）" in label for label in labels)
    assert any("人工污染副本" in label for label in labels)

    # The prepared, manually polluted real-data example is selectable and
    # labelled separately from clean real data.
    at.button(key="welcome_student_mat_injected").click().run()
    _no_exception(at)
    assert at.session_state["source_key"] == "student_mat_injected"
    # Source banner text is rendered inside the data tab; capture markdown text.
    markdown_values = "\n".join(item.value for item in at.markdown)
    assert "人工污染副本" in markdown_values
    # It carries the reference schema/analysis preset and can run the pipeline.
    at.button(key="run_analysis").click().run()
    _no_exception(at)
    run = at.session_state["analysis"]
    assert len(run.results) == 4
    missing = next(
        issue
        for issue in run.issues
        if issue.rule_id == "missing" and issue.column == "G3"
    )
    assert missing.count > 0


def test_synthetic_injected_demo_exposes_truth_backed_quality_issues():
    truth = json.loads(
        (ROOT / "data" / "demo" / "injected_truth.json").read_text(encoding="utf-8")
    )
    at = _app().run()
    at.button(key="welcome_demo_injected").click().run()
    _no_exception(at)
    at.button(key="run_analysis").click().run()
    _no_exception(at)
    issues = at.session_state["analysis"].issues

    def ids(rule_id: str, column: str | None) -> list[int]:
        return sorted(
            {
                row_id
                for issue in issues
                if issue.rule_id == rule_id and issue.column == column
                for row_id in issue.row_ids
            }
        )

    assert ids("missing", "score") == truth["expected_rule_row_ids"]["missing:score"]
    assert ids("conversion_failure", "score") == truth["expected_rule_row_ids"][
        "conversion_failure:score"
    ]
    assert ids("duplicate_row", None) == truth["expected_rule_row_ids"]["duplicate_row"]
    assert ids("duplicate_key", "record_id") == truth["expected_rule_row_ids"][
        "duplicate_key:record_id"
    ]
    # The synthetic injected demo has a dedicated schema config so record_id
    # remains an explicitly marked ID despite the copied duplicate keys.
    assert {item.column for item in issues if item.rule_id == "duplicate_key"} == {
        "record_id"
    }


def test_uploaded_valid_csv_completes_and_invalid_header_is_friendly():
    rows = ["record_id,group,site,score"]
    record_id = 0
    for group in ("A", "B"):
        for offset in range(6):
            record_id += 1
            score = 10 + offset + (3 if group == "B" else 0)
            rows.append(f"{record_id:03d},{group},North,{score}")
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    at = _app().run()
    _no_exception(at)
    assert at.button(key="run_analysis").disabled is True
    at.file_uploader[0].set_value(("my_upload.csv", csv_bytes, "text/csv")).run()
    _no_exception(at)
    assert at.session_state["source_key"] == "upload"
    assert at.button(key="run_analysis").disabled is False
    markdown_values = "\n".join(item.value for item in at.markdown)
    assert "用户上传" in markdown_values

    at.button(key="run_analysis").click().run()
    _no_exception(at)
    run = at.session_state["analysis"]
    assert len(run.results) == 4
    assert run.results[0].comparison.a.mean == pytest.approx(12.5)
    assert run.results[0].comparison.b.mean == pytest.approx(15.5)
    assert {item.key for item in at.get("download_button")} == {
        "download_html",
        "download_json",
        "download_csv",
    }

    # Replacing the uploaded file invalidates the old analysis immediately.
    changed_bytes = csv_bytes.replace(b",10\n", b",20\n").replace(b",11\n", b",21\n")
    at.file_uploader[0].set_value(("my_upload.csv", changed_bytes, "text/csv")).run()
    _no_exception(at)
    assert any("旧分析结果已失效" in item.value for item in at.warning)
    assert list(at.get("download_button")) == []
    at.button(key="run_analysis").click().run()
    _no_exception(at)
    changed_run = at.session_state["analysis"]
    assert changed_run.state_key != run.state_key
    assert changed_run.results[0].comparison.a.mean == pytest.approx(95.0 / 6.0)

    # A malformed upload is rejected with an actionable sidebar error and no
    # traceback/exception; stale analysis controls are not presented as current.
    bad = _app().run()
    bad.file_uploader[0].set_value(("bad.csv", b"a,a\n1,2\n", "text/csv")).run()
    _no_exception(bad)
    assert any("原始表头存在重复列名" in item.value for item in bad.error)
    assert list(bad.get("download_button")) == []
