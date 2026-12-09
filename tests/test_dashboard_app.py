"""Exercise the dashboard through its normal Streamlit entry point."""

import json
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from cri import dashboard_pages, dashboard_ui
from cri.dashboard_pages import risk_distribution
from cri.dashboard_research import read_result, reliability
from cri.dashboard_ui import signed_pounds

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_dashboard_navigation_and_interactions():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    navigation = app.sidebar.radio[0]
    for page in navigation.options:
        app.sidebar.radio[0].set_value(page).run()
        assert any(title.value == page for title in app.title)
        assert not app.exception
        if page == "Customer Intelligence":
            app.multiselect[0].set_value([]).run()
            assert any("No active" in info.value for info in app.info)
            next(button for button in app.button if button.label == "Reset filters").click().run()
            assert len(app.multiselect[0].value) == 3
        if page == "Churn & Retention Intelligence":
            assert any(metric.label == "Outreach slots" for metric in app.metric)
            next(radio for radio in app.radio if radio.label == "View").set_value(
                "Historical evaluation"
            ).run()
            assert any("Observed churn" in caption.value for caption in app.caption)
            app.slider[0].set_value(21).run()
            assert app.table[0].value.Prioritised.sum() == 274
            assert any("274 outreach slots" in caption.value for caption in app.caption)
            app.slider[0].set_value(0).run()
            outreach = next(metric for metric in app.metric if metric.label == "Outreach slots")
            assert outreach.value == "0"
            assert any("No accounts match" in info.value for info in app.info)
        if page == "Model Performance & Research":
            next(radio for radio in app.radio if radio.label == "Benchmark cohort").set_value(
                "Matched foundation cohort"
            ).run()
            assert any(metric.value == "2,560" for metric in app.metric)
        assert not app.exception


def test_executive_reporting_scope_bridge_and_chart_styles():
    app = AppTest.from_file(APP).run()
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Closing MRR"] == "£1,390,420"
    assert metrics["Annualised run rate"] == "£16,685,040"
    assert any("12 × closing MRR" in caption.value for caption in app.caption)
    app.selectbox[0].set_value(pd.Timestamp("2025-11-01")).run()
    assert app.selectbox[0].label == "Reporting month"
    assert any("January 2023 – November 2025" in caption.value for caption in app.caption)
    assert any("final three months" in info.value for info in app.info)
    trend, bridge, movements, _, churn = [
        json.loads(plot.proto.spec)["data"] for plot in app.get("plotly_chart")
    ]
    assert trend[0]["x"][-1].startswith("2025-11-01")
    assert bridge[0]["y"] == [1460628, 0, -32536, 0]
    assert bridge[0]["text"] == ["£1,460,628", "£0", "−£32,536", "£1,428,092"]
    assert "%{text}" in bridge[0]["hovertemplate"]
    assert signed_pounds(35) == "+£35"
    for traces, colours in [(movements, ["#2F7068", "#C44E52"]),
                            (churn, ["#C44E52", "#7562A8"])]:
        assert [trace["line"]["color"] for trace in traces] == colours
        assert len({trace["line"]["dash"] for trace in traces}) == 2
    assert len(app.table) == 5
    app.selectbox[0].set_value(pd.Timestamp("2025-09-01")).run()
    assert not any("final three months" in info.value for info in app.info)


def test_executive_lookback_applies_only_to_trends():
    app = AppTest.from_file(APP).run()
    assert app.selectbox[1].value == "All available history"
    app.selectbox[0].set_value(pd.Timestamp("2025-11-01")).run()
    original_metrics = [(item.value, item.delta) for item in app.metric]
    fixed_charts = [app.get("plotly_chart")[i].proto.spec for i in (1, 3)]
    fixed_tables = [app.table[i].value for i in (1, 3)]
    for length, start in [(3, "September"), (6, "June"), (12, "December")]:
        app.selectbox[1].set_value(f"Last {length} months").run()
        expected_dates = pd.date_range(end="2025-11-01", periods=length, freq="MS")
        year = expected_dates[0].year
        assert any(f"{start} {year} – November 2025" in item.value for item in app.caption)
        assert any("October 2025 – November 2025" in item.value for item in app.info)
        plots = app.get("plotly_chart")
        for index in (0, 2, 4):
            for trace in json.loads(plots[index].proto.spec)["data"]:
                assert pd.to_datetime(trace["x"]).tolist() == list(expected_dates)
            assert app.table[index].value.Month.tolist() == list(expected_dates.strftime("%B %Y"))
        assert [(item.value, item.delta) for item in app.metric] == original_metrics
        assert [plots[i].proto.spec for i in (1, 3)] == fixed_charts
        for index, expected in zip((1, 3), fixed_tables):
            pd.testing.assert_frame_equal(app.table[index].value, expected)
    app.radio[0].set_value("ARR run rate").run()
    assert "ARR run rate (£)" in app.table[0].value
    app.selectbox[0].set_value(pd.Timestamp("2023-02-01")).run()
    assert app.table[0].value.Month.tolist() == ["January 2023", "February 2023"]
    assert any("January 2023 – February 2023" in item.value for item in app.caption)
    app.selectbox[0].set_value(pd.Timestamp("2023-01-01")).run()
    assert app.table[0].value.Month.tolist() == ["January 2023"]
    assert any("Historical trend period: January 2023." in item.value for item in app.caption)
    assert not app.info
    assert not app.exception


def test_customer_scope_exact_id_and_numerical_alternatives():
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.sidebar.radio[0].set_value("Customer Intelligence").run()
    app.text_input[0].set_value("ORG-000007").run()
    assert any("export contains 1 record." in caption.value for caption in app.caption)
    assert any("Recorded history" in caption.value for caption in app.caption)
    assert app.dataframe[0].value.organisation_id.tolist() == ["ORG-000007"]
    segment, cohort = [table.value for table in app.table]
    assert segment.Eligible.sum() == 1191
    assert (segment.Observed + segment.Missing).equals(segment.Eligible)
    assert "Not yet elapsed" in cohort.Retention.values
    app.text_input[0].set_value("no-match").run()
    assert any("export contains 0 records." in caption.value for caption in app.caption)
    assert app.table[-1].value.equals(cohort)
    app.sidebar.radio[0].set_value("Executive Overview").run()
    app.sidebar.radio[0].set_value("Customer Intelligence").run()
    assert app.text_input[0].value == ""
    assert any("export contains 1,191 records." in caption.value for caption in app.caption)


def test_prediction_windows_reference_forecast_and_research_readouts():
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.sidebar.radio[0].set_value("Churn & Retention Intelligence").run()
    assert any("1 January 2026 to 31 March 2026" in item.value for item in app.caption)
    assert any("outcomes are unavailable" in item.value for item in app.caption)
    assert app.table[0].value.Prioritised.sum() == 238
    app.selectbox[-1].set_value("ORG-000972").run()
    assert any("Risk-raising association" in item.value for item in app.markdown)
    assert any("**Open support tickets** · 1 ticket ·" in item.value for item in app.markdown)
    assert any("Raw model log odds" in item.value for item in app.caption)
    next(radio for radio in app.radio if radio.label == "View").set_value(
        "Historical evaluation"
    ).run()
    assert any("1 October 2025 to 31 December 2025" in item.value for item in app.caption)
    assert any("outcomes are available" in item.value for item in app.caption)
    app.sidebar.radio[0].set_value("Survival & Retention Forecasting").run()
    app.selectbox[-1].set_value("ORG-000008").run()
    forecast = app.table[-1].value
    probability = float(forecast.iloc[-1]["Survival probability"].strip("%"))
    assert abs(probability - 86.6082) < .005
    assert forecast.iloc[-1]["Through month end"] == "30 June 2026"
    app.sidebar.radio[0].set_value("Model Performance & Research").run()
    assert any("four of the five" in item.value for item in app.info)
    assert any("0.1561" in item.value for item in app.caption)
    next(radio for radio in app.radio if radio.label == "Benchmark cohort").set_value(
        "Matched foundation cohort"
    ).run()
    assert any("512 test rows" in item.value for item in app.info)
    assert any("0.2161" in item.value for item in app.caption)
    app.sidebar.radio[0].set_value("Data Quality & Methodology").run()
    assert any("30,401 raw records = 29,786 validated records + 615" in item.value
               for item in app.markdown)
    assert any("Cleaning set 311 invalid support values to missing" in item.value
               for item in app.caption)
    assert not app.exception


def test_explicit_risk_bands_cover_boundaries_and_empty_groups():
    ranked = pd.DataFrame({"probability": [0, .099, .1, .3, .9, 1.0],
                           "prioritised": [False] * 6})
    bands = risk_distribution(ranked)
    assert bands["Other eligible"].tolist() == [2, 1, 0, 1, 0, 0, 0, 0, 0, 2]
    assert not bands.Prioritised.any()
    assert bands["Predicted risk"].iloc[[0, -1]].tolist() == ["0–<10%", "90–100%"]


@pytest.mark.parametrize("value, tickets, tenure", [
    (0, "0 tickets", "0 months"), (1, "1 ticket", "1 month"), (3, "3 tickets", "3 months"),
])
def test_risk_fact_count_grammar(monkeypatch, value, tickets, tenure):
    displayed = []
    monkeypatch.setattr(dashboard_pages.st, "markdown", displayed.append)
    monkeypatch.setattr(dashboard_pages.st, "caption", lambda text: None)
    feature = pd.Series({"satisfaction_score": 80, "engagement": .7, "features_adopted": 4,
                         "open_tickets": value, "tenure_months": value})
    history = pd.DataFrame({"active_users": [7], "seats": [10]})
    dashboard_pages.risk_facts(feature, history, pd.Series(dtype=float))
    assert f"**Open support tickets** · {tickets}" in displayed
    assert f"**Tenure** · {tenure}" in displayed


def test_risk_distribution_quota_endpoints_and_boundary_tie(monkeypatch):
    month = pd.Timestamp("2025-12-01")
    scores = pd.DataFrame({
        "month": month, "organisation_id": ["ORG-000972", "ORG-000007"],
        "plan": "growth", "contracted_mrr": 800, "probability": .21,
    })
    monkeypatch.setattr(dashboard_pages, "load_risk_scores", lambda: scores)
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.sidebar.radio[0].set_value("Churn & Retention Intelligence").run()
    for capacity, slots in [(0, 0), (50, 1), (100, 2)]:
        app.slider[0].set_value(capacity).run()
        distribution = app.table[0].value
        assert distribution.Prioritised.sum() == slots
        assert distribution["Other eligible"].sum() == 2 - slots
        traces = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
        assert len({trace["marker"]["pattern"]["shape"] for trace in traces}) == 2
        displays_lowest = any("Lowest prioritised score** 21.00%" in item.value
                              for item in app.markdown)
        assert displays_lowest == bool(slots)
        tie = any("selected 1 of 2 tied accounts" in item.value for item in app.caption)
        assert tie == (slots == 1)
        if tie:
            assert app.dataframe[0].value.organisation_id.tolist() == ["ORG-000007"]
            assert any("1 outreach slot)" in item.value for item in app.caption)
        assert not app.exception


def test_calibration_chart_geometry_and_bin_counts_for_both_cohorts():
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.sidebar.radio[0].set_value("Model Performance & Research").run()
    for cohort, model, result, key in [
        ("Full cohort", "CatBoost", "full_benchmark", "catboost"),
        ("Matched foundation cohort", "TabPFN v2", "foundation_benchmark", "tabpfn_v2"),
    ]:
        app.radio[0].set_value(cohort).run()
        app.selectbox[0].set_value(model).run()
        spec = json.loads(app.get("plotly_chart")[1].proto.spec)
        layout = spec["layout"]
        assert layout["xaxis"]["range"] == layout["yaxis"]["range"]
        assert layout["yaxis"]["scaleanchor"] == "x"
        assert layout["yaxis"]["scaleratio"] == 1
        raw, calibrated, parity = spec["data"]
        assert raw["line"]["dash"] != calibrated["line"]["dash"]
        assert raw["marker"]["symbol"] != calibrated["marker"]["symbol"]
        assert parity["x"] == parity["y"] == layout["xaxis"]["range"]
        values = app.table[0].value
        expected = reliability(read_result(result), key)
        assert values.Observations.tolist() == expected.rows.tolist()
        assert values.Observations.ge(50).all()
        assert values["Mean predicted probability"].tolist() == [
            f"{value:.2%}" for value in expected.mean_probability
        ]
        assert any("Lower is better" in item.value for item in app.caption)
        assert not app.exception


def test_display_formats_keep_csv_values_numeric(monkeypatch):
    assert dashboard_ui.pounds(1390420) == "£1,390,420"
    assert dashboard_ui.signed_pounds(-32536) == "−£32,536"
    assert dashboard_ui.percentage_points(-.0034) == "−0.3 pp"
    assert dashboard_ui.percentage_points(.002) == "+0.2 pp"
    assert dashboard_ui.percentage_points(0) == "0.0 pp"
    assert dashboard_ui.date_label("2026-01-01") == "1 January 2026"
    assert dashboard_ui.percent(.866081781125, 4) == "86.6082%"
    assert dashboard_ui.percent(0) == "0.0%"
    assert dashboard_ui.percent(float("nan")) == "—"
    captured = []
    monkeypatch.setattr(dashboard_ui.st, "download_button",
                        lambda label, data, **kwargs: captured.append(data))
    dashboard_ui.download(pd.DataFrame({
        "contracted_mrr": [1390420, 0], "probability": [.866081781125, 0],
        "weighted_mrr": [17.123456789, 0], "engagement": [.6187, None],
    }), "numeric")
    csv = pd.read_csv(StringIO(captured[0]))
    assert csv["Contracted MRR (£)"].tolist() == [1390420, 0]
    assert csv["Predicted risk"].tolist() == [.866081781125, 0]
    assert csv["Probability-weighted MRR (£)"].tolist() == [17.123456789, 0]
    assert pd.isna(csv["Engagement"].iloc[1])
