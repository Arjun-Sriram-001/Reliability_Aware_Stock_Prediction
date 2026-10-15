from pathlib import Path


APP = Path(__file__).resolve().parents[1] / "app" / "app.py"


def test_app_marks_frozen_rows_as_historical_and_warns_users():
    source = APP.read_text(encoding="utf-8")
    assert "Archived historical test artifact — not live data" in source
    assert "Historical test prediction for the next session" in source
    assert "Research and education only" in source
    assert "st.warning(HONEST_DISCLAIMER" in source
    assert "Prediction for next trading day" not in source


def test_live_web_search_is_opt_in_by_default():
    source = APP.read_text(encoding="utf-8")
    assert 'checkbox("Enable live web search", value=False' in source
    assert 'get("enable_web_search", True)' not in source
    assert 'if msg["role"] == "assistant" and enable_web:' in source
    assert "answer(user_question, default_symbol=default_sym, enable_web=enable_web)" in source
