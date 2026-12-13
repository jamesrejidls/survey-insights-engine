"""Run the whole analysis once; the app, the reports and the CLI all use this."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import stats
from .cleaning import CleaningOptions, CleaningResult, clean
from .loader import Survey
from .question_types import Question, detect_questions
from .text_analysis import TextResult, analyse_text

AUTO = "auto"


@dataclass
class Config:
    segment: str | None = AUTO          # question code to split by; None for no split
    company: str | None = AUTO          # question code holding the company
    focal: str | None = None            # company to benchmark against its peers
    peer_group: str | None = None       # e.g. size tier: compare within the same group only
    alpha: float = 0.05
    overrides: dict[str, str] = field(default_factory=dict)     # question code -> type
    use_gemini: bool = False
    n_themes: int | None = None
    cleaning: CleaningOptions = field(default_factory=CleaningOptions)
    simulated: bool = False


@dataclass
class Analysis:
    name: str
    simulated: bool
    alpha: float
    survey: Survey
    cleaning: CleaningResult
    questions: list[Question]
    segment: str | None
    company: str | None
    focal: str | None
    results: list[stats.QuestionResult]
    findings: list[str]
    benchmark: pd.DataFrame
    texts: list[TextResult]

    def text_of(self, code: str | None) -> str:
        return self.survey.question_text.get(code, code) if code else ""


def default_segment(questions: list[Question], data: pd.DataFrame) -> str | None:
    """The first question that splits people into a handful of groups."""
    candidates = stats.segment_candidates(questions, data)
    small = [c for c in candidates if data[c].replace("", pd.NA).nunique() <= 6]
    return (small or candidates or [None])[0]


def default_company(questions: list[Question]) -> str | None:
    words = ("company", "organisation", "organization", "firm")
    for question in questions:
        if question.qtype == "single" and len(question.options) >= 3:
            if any(question.text.lower().startswith(w) for w in words) or question.code.lower() in words:
                return question.code
    return None


def run(survey: Survey, config: Config | None = None) -> Analysis:
    config = config or Config()
    cleaned = clean(survey, config.cleaning)
    data = cleaned.data
    questions = detect_questions(data, survey.question_text, config.overrides)
    codes = {q.code for q in questions}

    segment = default_segment(questions, data) if config.segment == AUTO else config.segment
    company = default_company(questions) if config.company == AUTO else config.company
    segment = segment if segment in codes else None
    company = company if company in codes else None
    peer_group = config.peer_group if config.peer_group in codes else None

    results = stats.analyse(data, questions, segment, config.alpha)
    bench = pd.DataFrame()
    if company and config.focal:
        bench = stats.benchmark(data, questions, company, config.focal, peer_group)

    texts = []
    for question in questions:
        if question.qtype == "text":
            found = analyse_text(data, question.code, question.text, segment,
                                 config.use_gemini, config.n_themes)
            if found:
                texts.append(found)

    return Analysis(survey.name, config.simulated or "simulated" in survey.name.lower(),
                    config.alpha, survey, cleaned, questions, segment, company,
                    config.focal if not bench.empty else None, results,
                    stats.key_findings(results), bench, texts)
