from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_initial_render_has_no_exceptions() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    assert not at.exception
    assert at.title[0].value == "IT ticket routing & triage"


def test_empty_submission_shows_warning() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    at.button(key="suggest_category").click().run()
    assert not at.exception
    assert at.warning
    assert "Enter a ticket description first." in at.warning[0].value


def test_example_click_and_prediction_renders_routing_and_chart() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    at.button(key="example_0").click().run()
    assert "VPN" in at.text_area(key="ticket").value

    at.button(key="suggest_category").click().run()
    assert not at.exception
    assert at.success
    assert "Network Support" in at.success[0].value
    assert len(at.echarts_chart) >= 1


def test_ambiguous_example_flags_human_review() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    at.button(key="example_5").click().run()
    at.button(key="suggest_category").click().run()
    assert not at.exception
    assert at.warning
    assert "Flagged for manual triage" in at.warning[0].value


def test_batch_sample_queue_loads_predictions() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    at.button(key="load_sample_batch").click().run()
    assert not at.exception
    assert any(len(df.value) == 12 for df in at.dataframe)
