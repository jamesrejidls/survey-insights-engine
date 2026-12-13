"""Tests for loading, cleaning, type detection and statistics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from survey_engine import stats                                   # noqa: E402
from survey_engine.cleaning import clean                          # noqa: E402
from survey_engine.loader import load_survey                      # noqa: E402
from survey_engine.question_types import detect_questions, match_scale, parse_number  # noqa: E402

DATA = ROOT / "data" / "simulated_pharma_benchmark.csv"


@pytest.fixture(scope="module")
def prepared():
    survey = load_survey(DATA)
    cleaned = clean(survey)
    questions = detect_questions(cleaned.data, survey.question_text)
    return survey, cleaned, questions


def test_qualtrics_headers_are_recognised(prepared):
    survey, _, _ = prepared
    assert survey.question_text["Q1"] == "Company (anonymised)"
    assert survey.data["ResponseId"].iloc[0].startswith("R_SIM")


def test_cleaning_removes_the_planted_mess(prepared):
    _, cleaned, _ = prepared
    log = dict(cleaned.log)
    assert log["Removed: preview, test or spam responses"] == 4
    assert log["Removed: repeated ResponseId"] == 7
    assert log["Removed: less than 50% complete"] == 10
    assert log["Removed: speeders (under 207 seconds)"] == 9
    assert cleaned.data["ResponseId"].is_unique
    assert not cleaned.data.isin(["Don't know / Not applicable", "N/A"]).any().any()


def test_question_types_are_detected(prepared):
    types = {q.code: q.qtype for q in prepared[2]}
    assert types["Q1"] == types["Q2"] == types["Q3"] == "single"
    assert types["Q5_1"] == types["Q6_1"] == "likert"
    assert types["Q7"] == types["Q8"] == "multi"
    assert types["Q9"] == types["Q10"] == types["Q12"] == "numeric"
    assert types["Q13"] == types["Q14"] == "text"


def test_typed_numbers_are_parsed():
    parsed = parse_number(pd.Series(["1,200", "$3.5", "40%", "about ten", "inf"]))
    assert parsed.iloc[:3].tolist() == [1200, 3.5, 40]
    assert parsed.iloc[3:].isna().all()


def test_two_groups_use_welch_t_test():
    a, b = np.array([1.0, 2, 3, 4, 5]), np.array([3.0, 4, 5, 6, 7])
    name, _, p, _, d = stats.mean_test([a, b])
    assert name == "Welch t-test"
    assert p == pytest.approx(scipy_stats.ttest_ind(a, b, equal_var=False).pvalue)
    assert d > 1


def test_benjamini_hochberg_keeps_missing_tests_missing():
    adjusted = stats._adjust([0.01, np.nan, 0.04])
    assert np.isnan(adjusted[1])
    assert adjusted[[0, 2]] == pytest.approx([0.02, 0.04])


def test_planted_differences_are_found_and_controls_are_not(prepared):
    _, cleaned, questions = prepared
    results = {r.code: r for r in stats.analyse(cleaned.data, questions, "Q2")}

    for code in ("Q5_1", "Q5_3", "Q8", "Q9", "Q10"):
        assert results[code].significant, code
    # Incentive compensation and field training have no planted difference.
    assert not results["Q5_2"].significant
    assert not results["Q5_5"].significant

    crm = {f.segment: f for f in results["Q5_1"].flags}
    assert not crm["Emerging"].higher
    analytics = {f.segment: f for f in results["Q5_3"].flags}
    assert analytics["Large"].higher


def test_top2box_matches_a_hand_count(prepared):
    _, cleaned, questions = prepared
    result = next(r for r in stats.analyse(cleaned.data, questions, None) if r.code == "Q5_1")
    answers = cleaned.data["Q5_1"]
    answers = answers[answers != ""]
    expected = 100 * answers.isin(["Satisfied", "Very satisfied"]).mean()
    assert result.table.loc[stats.TOP2, stats.OVERALL] == pytest.approx(expected)
    assert result.base == len(answers)


def test_benchmark_shows_company_c_lagging_on_omnichannel(prepared):
    _, cleaned, questions = prepared
    table = stats.benchmark(cleaned.data, questions, "Q1", "Company C")
    row = table.set_index("Measure").loc["Omnichannel coordination"]
    assert row["Gap to median"] < -10


def test_company_is_not_tested_against_its_own_size_tier(prepared):
    _, cleaned, questions = prepared
    company = next(r for r in stats.analyse(cleaned.data, questions, "Q2") if r.code == "Q1")
    assert not company.significant and not company.flags
    assert company.note.startswith("Not tested")


def test_scales_with_a_neutral_midpoint_are_recognised():
    answers = pd.Series(["Strongly Disagree", "Neutral", "Agree", "Strongly Agree"])
    assert match_scale(answers) == ["Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"]
