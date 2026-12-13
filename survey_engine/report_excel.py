"""Build the Excel summary, including tidy tables ready to load into Power BI."""

from __future__ import annotations

import io

import pandas as pd
from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from . import stats
from .pipeline import Analysis
from .question_types import likert_scores, parse_number, selections

HEADER_FILL = PatternFill("solid", fgColor="0B2A4A")
HEADER_FONT = Font(color="FFFFFF", bold=True)
UP_FILL = PatternFill("solid", fgColor="D8F0E2")
DOWN_FILL = PatternFill("solid", fgColor="FADBD7")
BOLD = Font(bold=True)
EXCEL_MAX_ROWS = 1_048_575


def _write(sheet, row: int, column: int, value):
    """Write one value safely.

    Survey answers are untrusted: a comment starting with "=" must stay text and
    never run as a formula in the reader's spreadsheet.
    """
    if isinstance(value, str):
        value = ILLEGAL_CHARACTERS_RE.sub("", value)[:32_000]
    elif pd.isna(value):
        value = None
    elif hasattr(value, "item"):        # NumPy scalar -> plain Python
        value = value.item()
    cell = sheet.cell(row=row, column=column, value=value)
    if isinstance(value, str) and value.startswith("="):
        cell.data_type = "s"
    return cell


def _table(sheet, frame: pd.DataFrame, row: int = 1, number_format: str | None = None) -> int:
    """Write a DataFrame with a styled header; return the next free row."""
    for c, name in enumerate(frame.columns, start=1):
        cell = _write(sheet, row, c, str(name))
        cell.fill, cell.font = HEADER_FILL, HEADER_FONT
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    for r, record in enumerate(frame.itertuples(index=False), start=row + 1):
        for c, value in enumerate(record, start=1):
            cell = _write(sheet, r, c, value)
            if number_format and isinstance(value, float):
                cell.number_format = number_format
    return row + len(frame) + 1


def _widths(sheet, *widths: int) -> None:
    for index, width in enumerate(widths, start=1):
        sheet.column_dimensions[get_column_letter(index)].width = width


def _summary(book: Workbook, a: Analysis) -> None:
    sheet = book.active
    sheet.title = "Summary"
    lines = [("Survey", a.name), ("Responses analysed", len(a.cleaning.data)),
             ("Compared by", a.text_of(a.segment) or "(no segment)"),
             ("Significance threshold (adjusted p)", a.alpha)]
    if a.simulated:
        lines.insert(0, ("WARNING", "SIMULATED DATA - for demonstration only"))
    row = 1
    for name, value in lines:
        _write(sheet, row, 1, name).font = BOLD
        _write(sheet, row, 2, value)
        row += 1
    row += 1
    _write(sheet, row, 1, "Key findings").font = BOLD
    for finding in a.findings or ["No significant differences found."]:
        row += 1
        _write(sheet, row, 2, finding).alignment = Alignment(wrap_text=True)
    _widths(sheet, 36, 110)


def _crosstabs(book: Workbook, a: Analysis) -> None:
    sheet = book.create_sheet("Crosstabs")
    row = 1
    _write(sheet, row, 1, "Green / red: segment significantly higher / lower than all others. "
                          "Percentages are out of 100.")
    row += 2
    for result in a.results:
        _write(sheet, row, 1, f"{result.code}. {result.text}").font = BOLD
        row += 1
        frame = result.table.rename_axis("Row").reset_index()
        header = row
        row = _table(sheet, frame, row, number_format="0.0")
        columns = list(frame.columns)
        for flag in result.flags:
            r = header + 1 + list(frame["Row"]).index(flag.row)
            sheet.cell(r, columns.index(flag.segment) + 1).fill = UP_FILL if flag.higher else DOWN_FILL
        _write(sheet, row, 1, "Base (n)").font = Font(italic=True)
        for c, name in enumerate(columns[1:], start=2):
            _write(sheet, row, c, result.bases[name]).font = Font(italic=True)
        row += 2
    _widths(sheet, 44, *[16] * 14)


def _tests(book: Workbook, a: Analysis) -> None:
    sheet = book.create_sheet("Significance tests")
    _table(sheet, pd.DataFrame([{
        "Question": r.code, "Item": r.label, "Type": r.qtype, "n": r.base, "Test": r.test,
        "Statistic": r.statistic, "p": r.p, "Adjusted p": r.p_adj, "Effect measure": r.effect_name,
        "Effect size": r.effect, "Significant": "Yes" if r.significant else "No", "Note": r.note,
    } for r in a.results]), number_format="0.0000")
    _widths(sheet, 10, 40, 10, 7, 34, 11, 10, 11, 16, 11, 11, 60)
    sheet.freeze_panes = "A2"


def _text(book: Workbook, a: Analysis) -> None:
    if not a.texts:
        return
    themes = book.create_sheet("Text themes")
    row = 1
    for text in a.texts:
        _write(themes, row, 1, f"{text.code}. {text.question}  [{text.method}]").font = BOLD
        row = _table(themes, text.themes, row + 1, number_format="0.0") + 2
    _widths(themes, 40, 11, 13, 11, 11, 11, 90)

    answers = book.create_sheet("Coded answers")
    _table(answers, pd.concat([
        t.answers.assign(Question=t.code)[["Question", "Segment", "Theme", "Sentiment", "Response"]]
        for t in a.texts]))
    _widths(answers, 10, 22, 40, 11, 100)
    answers.freeze_panes = "A2"


def tidy_tables(a: Analysis) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Star-schema tables: one row per respondent, and one row per answer."""
    data = a.cleaning.data
    ids = next((data[c] for c in data.columns if c.lower() == "responseid"),
               pd.Series([f"Row {i}" for i in range(1, len(data) + 1)]))
    respondents = pd.DataFrame({"RespondentId": ids})
    for q in a.questions:
        if q.qtype == "single":
            respondents[q.text] = data[q.code]

    pieces = []
    for q in a.questions:
        if q.qtype in ("likert", "numeric"):
            raw = data[q.columns[0]]
            score = (likert_scores(raw, q.scale) if q.qtype == "likert" else parse_number(raw))
            piece = pd.DataFrame({"RespondentId": ids, "Answer": raw, "Score": score})
            piece["Top2Box"] = ((score >= len(q.scale) - 1).astype(float).where(score.notna())
                                if q.qtype == "likert" else float("nan"))
            pieces.append(piece[score.notna()].assign(
                QuestionCode=q.code, Item=stats.short_label(q.text)))
        elif q.qtype == "multi":
            chosen, _ = selections(data, q)
            for option in chosen.columns:
                pieces.append(pd.DataFrame({
                    "RespondentId": ids[chosen[option]], "Answer": option}).assign(
                    QuestionCode=q.code, Item=stats.short_label(q.text)))
    columns = ["RespondentId", "QuestionCode", "Item", "Answer", "Score", "Top2Box"]
    responses = (pd.concat(pieces, ignore_index=True).reindex(columns=columns)
                 if pieces else pd.DataFrame(columns=columns))
    return respondents, responses


def build_excel(analysis: Analysis) -> bytes:
    a = analysis
    book = Workbook()
    _summary(book, a)

    quality = book.create_sheet("Data quality")
    row = _table(quality, pd.DataFrame(a.cleaning.log, columns=["Cleaning step", "Count"]))
    _table(quality, a.cleaning.missing, row + 2)
    _widths(quality, 66, 12, 12, 12)

    _crosstabs(book, a)
    _tests(book, a)
    if not a.benchmark.empty:
        sheet = book.create_sheet("Peer benchmark")
        _write(sheet, 1, 1, f"{a.focal} vs peer median (each peer company counts once)").font = BOLD
        _table(sheet, a.benchmark, 3, number_format="0.00")
        _widths(sheet, 56, 14, 14, 13, 10, 10, 14, 9, 6, 12)
    _text(book, a)

    respondents, responses = tidy_tables(a)
    for name, frame, widths in (("PBI_Respondents", respondents, [16] + [30] * 10),
                                ("PBI_Responses", responses, [16, 13, 48, 34, 9, 9])):
        sheet = book.create_sheet(name)
        _table(sheet, frame.head(EXCEL_MAX_ROWS))
        _widths(sheet, *widths[:max(1, len(frame.columns))])
        sheet.freeze_panes = "A2"

    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()
