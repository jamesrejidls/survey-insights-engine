"""Read a CSV/Excel survey export into a table of strings plus question text.

Everything is loaded as text on purpose: deciding what is a number or a scale is
the job of `question_types`, not of the CSV parser.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# Characters that are illegal inside the XML behind .xlsx and .pptx files.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


@dataclass
class Survey:
    data: pd.DataFrame                  # all values are str; missing values are ""
    question_text: dict[str, str]       # column name -> question wording
    name: str


def _read_table(raw: bytes, suffix: str) -> pd.DataFrame:
    """Return the file as strings with no header interpretation."""
    options = {"header": None, "dtype": str, "keep_default_na": False}
    if suffix in (".xlsx", ".xlsm"):
        return pd.read_excel(io.BytesIO(raw), **options)
    if suffix not in (".csv", ".tsv", ".txt"):
        raise ValueError(f"Unsupported file type '{suffix}'. Upload a CSV, TSV or XLSX file.")

    # Qualtrics can export UTF-8 CSV or UTF-16 tab-separated files.
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", errors="replace")
    first_line = text.split("\n", 1)[0]
    separator = "\t" if first_line.count("\t") > first_line.count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=separator, **options)


def _unique_names(names: list[str]) -> list[str]:
    """Make column names non-empty and unique."""
    seen: dict[str, int] = {}
    result = []
    for position, name in enumerate(names, start=1):
        name = name.strip() or f"Column_{position}"
        seen[name] = seen.get(name, 0) + 1
        result.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return result


def load_survey(source: str | Path | bytes, filename: str | None = None) -> Survey:
    """Load a survey from a path, or from raw bytes plus the original filename."""
    if isinstance(source, (str, Path)):
        filename = filename or Path(source).name
        raw = Path(source).read_bytes()
    else:
        raw = source
    if not filename:
        raise ValueError("A filename is needed to tell CSV from Excel.")

    table = _read_table(raw, Path(filename).suffix.lower())
    table = table.fillna("")
    if len(table) < 2:
        raise ValueError("The file has no data rows.")
    table = table.apply(
        lambda column: column.map(lambda value: _CONTROL_CHARS.sub("", str(value)).strip())
    )

    columns = _unique_names(table.iloc[0].tolist())
    body = table.iloc[1:]
    question_text = dict(zip(columns, columns))

    # Qualtrics adds two extra header rows: question wording, then ImportId JSON.
    if len(body) >= 2 and body.iloc[1].str.contains('"ImportId"', regex=False).any():
        wording = body.iloc[0].tolist()
        question_text = {c: (w or c) for c, w in zip(columns, wording)}
        body = body.iloc[2:]

    data = body.reset_index(drop=True)
    data.columns = columns
    if data.empty:
        raise ValueError("The file has headers but no responses.")
    return Survey(data=data, question_text=question_text, name=Path(filename).stem)
