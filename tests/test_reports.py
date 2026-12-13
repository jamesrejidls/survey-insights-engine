"""End-to-end tests: reports, the app, awkward inputs and the Gemini fallback."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import openpyxl
import pandas as pd
import pytest
from pptx import Presentation
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from survey_engine import gemini                              # noqa: E402
from survey_engine.loader import load_survey                  # noqa: E402
from survey_engine.pipeline import Config, run                # noqa: E402
from survey_engine.report_excel import build_excel            # noqa: E402
from survey_engine.report_pptx import build_pptx              # noqa: E402

DATA = ROOT / "data" / "simulated_pharma_benchmark.csv"


@pytest.fixture(scope="module")
def analysis():
    return run(load_survey(DATA), Config(focal="Company C"))


def test_powerpoint_is_labelled_simulated(analysis):
    deck = Presentation(io.BytesIO(build_pptx(analysis)))
    assert len(deck.slides) > 15
    for slide in deck.slides:
        text = " ".join(s.text_frame.text for s in slide.shapes if s.has_text_frame)
        assert "SIMULATED" in text


def test_excel_has_all_sheets(analysis):
    book = openpyxl.load_workbook(io.BytesIO(build_excel(analysis)))
    for name in ("Summary", "Data quality", "Crosstabs", "Significance tests", "Peer benchmark",
                 "Text themes", "Coded answers", "PBI_Respondents", "PBI_Responses"):
        assert name in book.sheetnames


def awkward_csv() -> bytes:
    """No Qualtrics headers, a formula-like comment, a control character, odd types."""
    rows = []
    for i in range(60):
        rows.append({
            "group": "A" if i % 2 else "B",
            "score": str(1 + i % 5),
            "comment": "=HYPERLINK(\"http://example.com\",\"click\") is slow" if i % 3 == 0
            else "data quality is poor\x07 and reporting is slow",
            "empty": "",
        })
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def test_awkward_file_is_handled_and_formulas_stay_text():
    result = run(load_survey(awkward_csv(), "awkward.csv"), Config())
    assert result.segment == "group" and not result.simulated
    build_pptx(result)
    book = openpyxl.load_workbook(io.BytesIO(build_excel(result)))
    cells = [c for sheet in book for row in sheet.iter_rows() for c in row]
    assert any(str(c.value).startswith("=HYPERLINK") for c in cells)
    assert not any(c.data_type == "f" for c in cells)


def test_excel_upload_works():
    buffer = io.BytesIO()
    pd.read_csv(io.BytesIO(awkward_csv())).to_excel(buffer, index=False)
    assert len(load_survey(buffer.getvalue(), "survey.xlsx").data) == 60


def test_no_segment_still_builds_reports():
    result = run(load_survey(DATA), Config(segment=None, company=None))
    assert result.findings == [] and result.benchmark.empty
    build_pptx(result)
    build_excel(result)


def test_gemini_failure_falls_back_to_local(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("quota")

    monkeypatch.setattr(gemini, "analyse_answers", broken)
    result = run(load_survey(DATA), Config(use_gemini=True))
    assert result.texts[0].method.startswith("Local")
    assert "Gemini was not used" in result.texts[0].note


def test_gemini_replies_are_matched_to_answers(monkeypatch):
    replies = iter([
        {"themes": ["Data", "Access"]},
        {"results": [{"id": "1", "theme": "Access", "sentiment": "Negative"},
                     {"id": "0", "theme": "made up", "sentiment": "angry"}]},
    ])
    monkeypatch.setattr(gemini, "api_key", lambda: "test-key")
    monkeypatch.setattr(gemini, "_ask", lambda *args: next(replies))
    labelled = gemini.analyse_answers("Q", ["first", "second"])
    assert labelled == [{"theme": "Other", "sentiment": "neutral"},
                        {"theme": "Access", "sentiment": "negative"}]


def test_app_runs_with_demo_data_and_setting_changes():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not app.exception and not app.error
    assert app.metric[0].value == "301"
    split = next(s for s in app.selectbox if s.label == "Split results by")
    split.select("Q3").run()
    assert not app.exception and not app.error
    split = next(s for s in app.selectbox if s.label == "Split results by")
    split.select("(none)").run()
    assert not app.exception and not app.error
    for code in ("Q1", "Q9", "Q7"):
        next(s for s in app.selectbox if s.label == "Question").select(code).run()
        assert not app.exception, code


def test_gemini_retries_a_malformed_reply(monkeypatch):
    replies = iter(['{"themes": [', '{"themes": ["Data"]}'])

    class Models:
        def generate_content(self, **request):
            return type("Reply", (), {"text": next(replies)})()

    monkeypatch.setattr(gemini.time, "sleep", lambda seconds: None)
    client = type("Client", (), {"models": Models()})()
    assert gemini._ask(client, gemini.DEFAULT_MODEL, "prompt") == {"themes": ["Data"]}
