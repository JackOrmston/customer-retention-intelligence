"""Exercise the dashboard through its normal Streamlit entry point."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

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
            app.multiselect(key="customer_plans").set_value([]).run()
            assert any("No active" in info.value for info in app.info)
            next(button for button in app.button if button.label == "Reset filters").click().run()
            assert len(app.multiselect(key="customer_plans").value) == 3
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
