"""Exercise the dashboard through its normal Streamlit entry point."""

import json
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from cri.dashboard_pages import risk_distribution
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
            app.slider[0].set_value(0).run()
            outreach = next(metric for metric in app.metric if metric.label == "Outreach slots")
            assert outreach.value == "0"
            assert any("No customers match" in info.value for info in app.info)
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


def test_customer_scope_exact_id_and_numerical_alternatives():
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.sidebar.radio[0].set_value("Customer Intelligence").run()
    app.text_input[0].set_value("ORG-000007").run()
    assert any("export: 1." in caption.value for caption in app.caption)
    assert any("Recorded history" in caption.value for caption in app.caption)
    assert app.dataframe[0].value.organisation_id.tolist() == ["ORG-000007"]
    segment, cohort = [table.value for table in app.table]
    assert segment.Eligible.sum() == 1191
    assert (segment.Observed + segment.Missing).equals(segment.Eligible)
    assert "Not yet elapsed" in cohort.Retention.values
    app.text_input[0].set_value("no-match").run()
    assert any("export: 0." in caption.value for caption in app.caption)
    assert app.table[-1].value.equals(cohort)
    app.sidebar.radio[0].set_value("Executive Overview").run()
    app.sidebar.radio[0].set_value("Customer Intelligence").run()
    assert app.text_input[0].value == ""


def test_prediction_windows_reference_forecast_and_research_readouts():
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.sidebar.radio[0].set_value("Churn & Retention Intelligence").run()
    assert any("01 January 2026 to 31 March 2026" in item.value for item in app.caption)
    assert any("outcomes are unavailable" in item.value for item in app.caption)
    assert app.table[0].value.Prioritised.sum() == 238
    app.selectbox[-1].set_value("ORG-000972").run()
    assert any("Risk-raising association" in item.value for item in app.markdown)
    assert any("Raw model log odds" in item.value for item in app.caption)
    next(radio for radio in app.radio if radio.label == "View").set_value(
        "Historical evaluation"
    ).run()
    assert any("01 October 2025 to 31 December 2025" in item.value for item in app.caption)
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
    assert any("311 invalid support values were set to missing" in item.value
               for item in app.caption)
    assert not app.exception


def test_explicit_risk_bands_cover_boundaries_and_empty_groups():
    ranked = pd.DataFrame({"probability": [0, .099, .1, .3, .9, 1.0],
                           "prioritised": [False] * 6})
    bands = risk_distribution(ranked)
    assert bands["Other eligible"].tolist() == [2, 1, 0, 1, 0, 0, 0, 0, 0, 2]
    assert not bands.Prioritised.any()
