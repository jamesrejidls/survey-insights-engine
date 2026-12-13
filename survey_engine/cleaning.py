"""Automatic cleaning of a survey export, with a log of every change.

Missing answers are never invented (no imputation): each question is analysed
on the people who answered it, and that base size is always reported.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .loader import Survey

# Columns a survey platform adds by itself; they are not questions.
METADATA_COLUMNS = {
    "startdate", "enddate", "status", "ipaddress", "progress", "duration (in seconds)",
    "finished", "recordeddate", "responseid", "recipientlastname", "recipientfirstname",
    "recipientemail", "externalreference", "locationlatitude", "locationlongitude",
    "distributionchannel", "userlanguage", "respondentid", "respondent_id", "timestamp",
}
# Metadata that identifies a person; dropped so it never reaches a report.
PERSONAL_COLUMNS = {
    "ipaddress", "recipientlastname", "recipientfirstname", "recipientemail",
    "externalreference", "locationlatitude", "locationlongitude",
}
MISSING_MARKERS = {
    "", "n/a", "na", "nan", "null", "none", "-", "--", "don't know", "dont know",
    "not applicable", "don't know / not applicable", "prefer not to say", "-99", "-999",
}


@dataclass
class CleaningOptions:
    min_progress: float = 50.0          # drop responses less complete than this (%)
    speeder_fraction: float = 1 / 3     # drop if faster than this share of the median time
    drop_speeders: bool = True
    drop_straightliners: bool = False   # flagged by default, removed only on request


@dataclass
class CleaningResult:
    data: pd.DataFrame                  # missing answers are ""
    log: list[tuple[str, int]]          # (what was done, how many)
    missing: pd.DataFrame               # per question: answered / missing / % missing


def _find(columns: list[str], wanted: str) -> str | None:
    return next((c for c in columns if c.lower() == wanted), None)


def is_metadata(column: str) -> bool:
    return column.lower() in METADATA_COLUMNS


def clean(survey: Survey, options: CleaningOptions | None = None) -> CleaningResult:
    options = options or CleaningOptions()
    data = survey.data.copy()
    columns = list(data.columns)
    questions = [c for c in columns if not is_metadata(c)]
    log: list[tuple[str, int]] = [("Rows in the uploaded file", len(data))]

    def drop(mask: pd.Series, reason: str) -> None:
        nonlocal data
        count = int(mask.sum())
        if count:
            data = data[~mask]
            log.append((f"Removed: {reason}", count))

    if status := _find(columns, "status"):
        drop(data[status].str.lower().str.contains("preview|test|spam", regex=True),
             "preview, test or spam responses")

    drop(data[questions].eq("").all(axis=1), "rows with no answers at all")

    # A duplicate is a repeated ResponseId, or the same answers to every question.
    if response_id := _find(columns, "responseid"):
        drop(data[response_id].ne("") & data[response_id].duplicated(), "repeated ResponseId")
    elif len(questions) >= 4:
        drop(data.duplicated(subset=questions), "identical duplicate rows")

    if progress := _find(columns, "progress"):
        done = pd.to_numeric(data[progress], errors="coerce")
        drop(done < options.min_progress, f"less than {options.min_progress:.0f}% complete")

    duration = _find(columns, "duration (in seconds)")
    if duration and options.drop_speeders:
        seconds = pd.to_numeric(data[duration], errors="coerce")
        limit = seconds.median() * options.speeder_fraction
        drop(seconds < limit, f"speeders (under {limit:.0f} seconds)")

    straight = _straightliners(data, survey.question_text)
    if straight.any():
        if options.drop_straightliners:
            drop(straight, "straight-liners (same answer on every scale item)")
        else:
            log.append(("Flagged, kept: straight-liners (same answer on every scale item)",
                        int(straight.sum())))

    personal = [c for c in data.columns if c.lower() in PERSONAL_COLUMNS]
    if personal:
        data = data.drop(columns=personal)
        log.append(("Dropped columns holding personal data", len(personal)))

    # Turn "Don't know", "N/A" and similar into real blanks.
    questions = [c for c in data.columns if not is_metadata(c)]
    markers = data[questions].apply(lambda col: col.str.lower().isin(MISSING_MARKERS) & col.ne(""))
    if recoded := int(markers.to_numpy().sum()):
        data[questions] = data[questions].mask(markers, "")
        log.append(("Answers like 'Don't know' or 'N/A' treated as missing", recoded))

    data = data.reset_index(drop=True)
    log.append(("Responses used in the analysis", len(data)))
    if data.empty:
        raise ValueError("Cleaning removed every response. Check the cleaning settings.")

    answered = data[questions].ne("").sum()
    missing = pd.DataFrame({
        "Question": questions,
        "Answered": answered.to_numpy(),
        "Missing": (len(data) - answered).to_numpy(),
        "% missing": ((1 - answered / len(data)) * 100).round(1).to_numpy(),
    })
    return CleaningResult(data=data, log=log, missing=missing)


def _straightliners(data: pd.DataFrame, question_text: dict[str, str]) -> pd.Series:
    """Respondents giving one identical answer across a set of 5+ scale items.

    A scale item is a column named like Q5_1 whose values are short and few.
    """
    items = [
        c for c in data.columns
        if "_" in c and not is_metadata(c) and 3 <= data[c].replace("", pd.NA).nunique() <= 8
    ]
    if len(items) < 5:
        return pd.Series(False, index=data.index)
    answers = data[items]
    answered_all = answers.ne("").all(axis=1)
    return answered_all & answers.eq(answers.iloc[:, 0], axis=0).all(axis=1)
