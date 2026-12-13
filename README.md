# Survey Insights Engine

Automated survey analytics and report generation. Upload a survey export (CSV or
Excel, including Qualtrics format) and get cleaned data, significance-tested
crosstabs, a company-vs-peers benchmark, themes and sentiment from open
comments, an editable PowerPoint deck and an Excel workbook.

> The bundled demo survey is **simulated**. All companies, respondents and
> answers are invented. See [data/README.md](data/README.md).

## Setup (Windows, PowerShell)

Tested on Windows 11 with Python 3.13.

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

```powershell
.venv\Scripts\python -m streamlit run app.py
```

The app opens at http://localhost:8501 with the demo data loaded.

Without the web app:

```powershell
.venv\Scripts\python run_report.py data\simulated_pharma_benchmark.csv --focal "Company C"
```

Reports are written to `outputs\`.

Tests:

```powershell
.venv\Scripts\python -m pytest -q
```

## Optional: Gemini for open comments

The app works fully without this. To enable it:

1. Create a key at https://aistudio.google.com/apikey.
2. Copy `.env.example` to `.env` and paste the key after `GEMINI_API_KEY=`.
3. Restart the app and switch on **Use Google Gemini** in the sidebar.

`.env` is ignored by git. With the switch on, open-text answers (no IDs or other
columns) are sent to Google. Do not send confidential data on a free-tier key.
If a call fails, the app says so and shows the local analysis.
Expect about 3 minutes for the demo data, and theme names can differ a little
between runs.

## How it works

```
file -> loader -> cleaning -> question_types -> stats --------+-> report_pptx
                                             -> text_analysis +-> report_excel
                                                              +-> app.py
```

| File | Does |
|---|---|
| `survey_engine/loader.py` | Reads CSV/TSV/XLSX, recognises Qualtrics' three header rows |
| `survey_engine/cleaning.py` | Removes test, duplicate, incomplete and speeder responses; flags straight-liners; logs every step |
| `survey_engine/question_types.py` | Detects Likert, single choice, multi-select, numeric and open text |
| `survey_engine/stats.py` | Crosstabs, top-2-box, significance tests, peer benchmark |
| `survey_engine/text_analysis.py` | Theme clustering and sentiment |
| `survey_engine/gemini.py` | Optional Gemini calls |
| `survey_engine/pipeline.py` | One `run()` used by the app and the command line |
| `survey_engine/report_pptx.py`, `report_excel.py` | Reports |

## Design decisions

- **No imputation.** Filling in survey answers would invent opinions. Each
  result is based on the people who answered, and shows that base size.
- **Top-2-box** is the share choosing the two most positive points of a scale.
- **Welch t-test and Welch ANOVA** for scale and numeric questions, because
  segments differ in size and spread. Scale scores are ordinal, so treating
  them as numbers is a common convention and an approximation.
- **Chi-square** for choice questions, with Fisher's exact test for small 2x2
  tables.
- **Multiple testing:** many tests at p < 0.05 produce false positives, so
  p-values are adjusted with Benjamini-Hochberg.
- **Effect sizes** (Cohen's d, eta squared, Cramer's V) are reported because a
  significant difference can still be too small to matter.
- **Segment flags** compare one segment with all other respondents, not with the
  total that includes it.
- **Peer benchmark** takes the median across companies, so a company with many
  respondents does not dominate. Groups under 5 answers are hidden.
- **Spreadsheet safety:** a comment starting with `=` is stored as text, never
  as a formula.

## Power BI dashboard

[dashboard/survey_dashboard.pbix](dashboard/survey_dashboard.pbix) is built on
the simulated data.

**Overview:** top-2-box by company size, with filters for function and therapy area.

![Power BI overview page: top-2-box by company size for eight rating questions, 301 respondents, simulated data](dashboard/overview.png)

**Companies and outsourcing** (simulated data):

![Power BI second page: omnichannel satisfaction by company, and outsourced activities by company size, simulated data](dashboard/companies.png)

To build it from your own report:

1. In Power BI Desktop, load the sheets `PBI_Respondents` and `PBI_Responses`
   from the Excel report.
2. If columns show as `Column1`, `Column2`, open **Transform data** and choose
   **Use First Row as Headers**.
3. Relate the tables on `RespondentId` (one respondent to many responses).
4. Add the measures:

```
Top2Box % = AVERAGE(PBI_Responses[Top2Box])
Respondents = COUNTROWS(PBI_Respondents)
Selection % = DIVIDE(DISTINCTCOUNT(PBI_Responses[RespondentId]),
    CALCULATE(DISTINCTCOUNT(PBI_Responses[RespondentId]), ALL(PBI_Responses[Answer])))
```

Significance testing is done in Python; the dashboard shows the results only as
percentages.

## Limitations

- Question types are guessed; correct them under *Detected question types*.
- A numeric column holding only whole numbers 1 to 7 is read as a scale.
- Local theme clustering groups answers by shared words, so two phrasings of one
  idea can land in different themes, and theme names are keyword lists.
- VADER sentiment is a word list. It misreads some business phrasing, for
  example "we lack a single trusted view" can score as positive.
- Responses are unweighted, and repeated respondents from one company are
  treated as independent.
- Built for a single user on one computer; there is no login or database.
