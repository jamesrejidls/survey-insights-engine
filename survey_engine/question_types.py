"""Work out what kind of question each column is.

Types: likert, single (one choice), multi (select all), numeric, text, ignore.
The guesses are heuristics, so the app lets the user override any of them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from .cleaning import is_metadata

TYPES = ["likert", "single", "multi", "numeric", "text", "ignore"]

# Each scale is written from most negative to most positive (scores 1..n).
_SCALES = [
    ["very dissatisfied", "dissatisfied", "neither satisfied nor dissatisfied", "satisfied", "very satisfied"],
    ["very dissatisfied", "somewhat dissatisfied", "neither satisfied nor dissatisfied", "somewhat satisfied", "very satisfied"],
    ["strongly disagree", "disagree", "neither agree nor disagree", "agree", "strongly agree"],
    ["strongly disagree", "somewhat disagree", "neither agree nor disagree", "somewhat agree", "strongly agree"],
    ["strongly disagree", "disagree", "neutral", "agree", "strongly agree"],
    ["strongly disagree", "somewhat disagree", "neutral", "somewhat agree", "strongly agree"],
    ["very dissatisfied", "dissatisfied", "neutral", "satisfied", "very satisfied"],
    ["very dissatisfied", "somewhat dissatisfied", "neutral", "somewhat satisfied", "very satisfied"],
    ["very unlikely", "unlikely", "neutral", "likely", "very likely"],
    ["very ineffective", "ineffective", "neutral", "effective", "very effective"],
    ["not at all important", "slightly important", "moderately important", "very important", "extremely important"],
    ["never", "rarely", "sometimes", "often", "always"],
    ["very poor", "poor", "fair", "good", "excellent"],
]


@dataclass
class Question:
    code: str                                   # column name, or prefix for a split multi-select
    text: str
    qtype: str
    columns: list[str] = field(default_factory=list)
    scale: list[str] = field(default_factory=list)   # likert labels, negative -> positive
    options: list[str] = field(default_factory=list)  # choices for single / multi
    delimiter: str = ""                          # multi-select stored in one column


def parse_number(values: pd.Series) -> pd.Series:
    """Read typed numbers such as "1,200", "$3.5" or "40%"."""
    cleaned = values.str.replace(r"[,$%\s₹€£]", "", regex=True)
    numbers = pd.to_numeric(cleaned, errors="coerce")
    return numbers.where(numbers.abs() != float("inf"))


def match_scale(values: pd.Series) -> list[str]:
    """Return the ordered labels if the answers come from a known text or number scale."""
    seen = {v.lower() for v in values.unique()}
    if len(seen) < 2:
        return []
    for scale in _SCALES:
        if seen <= set(scale):
            return [label.capitalize() for label in scale]
    if all(re.fullmatch(r"[1-7](\.0)?", v) for v in seen) and len(seen) >= 3:
        top = max(int(float(v)) for v in seen)
        return [str(i) for i in range(1, (5 if top <= 5 else 7) + 1)]
    return []


def likert_scores(values: pd.Series, scale: list[str]) -> pd.Series:
    """Convert scale answers to 1..n; anything else becomes missing."""
    lookup = {label.lower(): score for score, label in enumerate(scale, start=1)}
    lowered = values.str.lower().str.replace(r"^([1-7])\.0$", r"\1", regex=True)
    return lowered.map(lookup).astype(float)


def _delimiter_for(values: pd.Series) -> str:
    """Detect a select-all question stored as "A,B,C" in one column."""
    for delimiter in (";", "|", ","):
        parts = values.str.split(delimiter)
        if (parts.str.len() > 1).mean() < 0.25:
            continue
        tokens = parts.explode().str.strip()
        tokens = tokens[tokens != ""]
        counts = tokens.value_counts()
        # Real options are few, short and picked repeatedly; sentences are not.
        if len(counts) <= 25 and counts.median() >= 3 and tokens.str.split().str.len().mean() <= 6:
            return delimiter
    return ""


def _split_groups(data: pd.DataFrame) -> dict[str, list[str]]:
    """Find multi-selects exported as one column per option (Q8_1, Q8_2, ...)."""
    groups: dict[str, list[str]] = {}
    for column in data.columns:
        if match := re.fullmatch(r"(.+)_\d+", column):
            groups.setdefault(match.group(1), []).append(column)

    def is_option_column(column: str) -> bool:
        values = data.loc[data[column] != "", column].unique()
        return len(values) == 1 and values[0] not in ("0", "1")

    return {
        prefix: columns for prefix, columns in groups.items()
        if len(columns) >= 2 and all(is_option_column(c) for c in columns)
    }


def _common_stem(texts: list[str]) -> str:
    """Question wording shared by the columns of a split multi-select."""
    stem = texts[0].split(" - ")[0]
    return stem.replace(" - Selected Choice", "").strip() or texts[0]


def _classify(code: str, text: str, column: pd.Series) -> Question:
    question = Question(code=code, text=text, qtype="ignore", columns=[code])
    values = column[column != ""]
    if values.empty or values.nunique() < 2:
        return question

    if scale := match_scale(values):
        question.qtype, question.scale = "likert", scale
    elif parse_number(values).notna().mean() >= 0.9:
        question.qtype = "numeric"
    elif delimiter := _delimiter_for(values):
        question.qtype, question.delimiter = "multi", delimiter
        tokens = values.str.split(delimiter).explode().str.strip()
        question.options = tokens[tokens != ""].value_counts().index.tolist()
    else:
        unique = values.nunique()
        words = values.str.split().str.len().mean()
        if unique <= 30 and (unique <= 0.5 * len(values) or words < 3):
            question.qtype = "single"
            question.options = sorted(values.unique())
        elif words >= 3:
            question.qtype = "text"
        # otherwise: names, codes, IDs -> ignore
    return question


def detect_questions(data: pd.DataFrame, question_text: dict[str, str],
                     overrides: dict[str, str] | None = None) -> list[Question]:
    """Return the questions in column order, applying any user overrides."""
    overrides = overrides or {}
    candidates = data[[c for c in data.columns if not is_metadata(c)]]
    groups = _split_groups(candidates)
    grouped = {column: prefix for prefix, columns in groups.items() for column in columns}

    questions: list[Question] = []
    done: set[str] = set()
    for column in candidates.columns:
        prefix = grouped.get(column)
        if prefix:
            if prefix in done:
                continue
            done.add(prefix)
            columns = groups[prefix]
            options = [candidates.loc[candidates[c] != "", c].iloc[0] for c in columns]
            question = Question(code=prefix, text=_common_stem([question_text[c] for c in columns]),
                                qtype="multi", columns=columns, options=options)
        else:
            question = _classify(column, question_text.get(column, column), candidates[column])
        if question.code in overrides:
            _apply_override(question, overrides[question.code], candidates)
        questions.append(question)
    return questions


def _apply_override(question: Question, new_type: str, data: pd.DataFrame) -> None:
    if new_type == question.qtype or new_type not in TYPES:
        return
    if len(question.columns) > 1 and new_type != "ignore":
        return  # a split multi-select can only be kept or ignored
    values = data[question.columns[0]]
    values = values[values != ""]
    if new_type == "likert":
        scale = match_scale(values)
        if not scale:
            return  # no known order for these answers, so keep the detected type
        question.scale = scale
    elif new_type == "single":
        question.options = sorted(values.unique())
    elif new_type == "multi":
        question.delimiter = question.delimiter or ","
        tokens = values.str.split(question.delimiter).explode().str.strip()
        question.options = tokens[tokens != ""].value_counts().index.tolist()
    question.qtype = new_type


def selections(data: pd.DataFrame, question: Question) -> tuple[pd.DataFrame, pd.Series]:
    """For a multi-select: a True/False column per option, and who answered at all."""
    if question.delimiter:
        chosen = data[question.columns[0]].map(
            lambda v: {p.strip() for p in v.split(question.delimiter) if p.strip()})
        table = pd.DataFrame({o: chosen.map(lambda s, o=o: o in s) for o in question.options})
    else:
        table = pd.DataFrame({o: data[c] != "" for o, c in zip(question.options, question.columns)})
    return table, table.any(axis=1)
