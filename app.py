"""Streamlit front end.  Run with:  streamlit run app.py"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from survey_engine import gemini, stats
from survey_engine.cleaning import CleaningOptions, clean
from survey_engine.loader import load_survey
from survey_engine.pipeline import Config, default_company, default_segment, run
from survey_engine.question_types import TYPES, detect_questions
from survey_engine.report_excel import build_excel
from survey_engine.report_pptx import build_pptx

DEMO_FILE = Path(__file__).parent / "data" / "simulated_pharma_benchmark.csv"
NONE = "(none)"
FLAG_STYLE = {True: "background-color: #d8f0e2; color: #14532d",
              False: "background-color: #fadbd7; color: #7f1d1d"}


@st.cache_data(max_entries=5, show_spinner="Reading the file...")
def prepare(raw: bytes, filename: str, drop_straightliners: bool, drop_speeders: bool):
    """Load, clean and detect question types (before any user overrides)."""
    survey = load_survey(raw, filename)
    cleaned = clean(survey, CleaningOptions(drop_straightliners=drop_straightliners,
                                            drop_speeders=drop_speeders))
    return survey, cleaned, detect_questions(cleaned.data, survey.question_text)


@st.cache_data(max_entries=5, show_spinner="Analysing responses (Gemini can take a minute or two)...")
def analyse(raw: bytes, filename: str, config: dict):
    return run(load_survey(raw, filename), Config(**config))


def crosstab_style(result: stats.QuestionResult):
    """Format the crosstab and colour the significantly different cells."""
    flags = {(f.row, f.segment): f.higher for f in result.flags}

    def colour(frame: pd.DataFrame) -> pd.DataFrame:
        styles = pd.DataFrame("", index=frame.index, columns=frame.columns)
        for (row, column), higher in flags.items():
            styles.at[row, column] = FLAG_STYLE[higher]
        return styles

    return result.table.style.apply(colour, axis=None).format("{:.1f}", na_rep="-")


def question_picker(label: str, options: list[str], default: str | None, texts: dict, key: str):
    choices = [NONE] + options
    chosen = st.selectbox(label, choices, index=choices.index(default) if default in choices else 0,
                          format_func=lambda c: c if c == NONE else f"{c}: {texts[c]}", key=key)
    return None if chosen == NONE else chosen


st.set_page_config(page_title="Survey Insights Engine", page_icon=":material/insights:", layout="wide")
st.title("Survey Insights Engine")
st.caption("Upload a survey export; get cleaned data, significance-tested crosstabs, "
           "open-text themes and a ready-made report.")

# ------------------------------------------------------------------ data source
with st.sidebar:
    st.header("1. Data")
    source = st.segmented_control("Data source", ["Demo data", "Upload a file"],
                                  default="Demo data", required=True)
    upload = None
    if source == "Upload a file":
        upload = st.file_uploader("Survey export (CSV, TSV or XLSX)", type=["csv", "tsv", "txt", "xlsx"])
    drop_speeders = st.checkbox("Remove speeders", value=True,
                                help="Faster than one third of the median completion time.")
    drop_straight = st.checkbox("Remove straight-liners", value=False,
                                help="Same answer on every scale item. Flagged either way.")

if source == "Demo data":
    raw, filename = DEMO_FILE.read_bytes(), DEMO_FILE.name
    st.warning("The demo survey is **simulated**: every company and response is invented.",
               icon=":material/science:")
elif upload:
    raw, filename = upload.getvalue(), upload.name
else:
    st.info("Upload a survey file in the sidebar, or switch to the demo data.")
    st.stop()

try:
    survey, cleaned, detected = prepare(raw, filename, drop_straight, drop_speeders)
except Exception as error:      # any unreadable file should give a message, not a crash
    st.error(f"Could not read this file: {error}")
    st.stop()

# ------------------------------------------------------------------ settings
texts = survey.question_text | {q.code: q.text for q in detected}
singles = stats.segment_candidates(detected, cleaned.data)

with st.sidebar:
    st.header("2. Compare")
    segment = question_picker("Split results by", singles,
                              default_segment(detected, cleaned.data), texts, f"seg_{filename}")
    company = question_picker("Column holding the company", singles,
                              default_company(detected), texts, f"company_{filename}")
    focal = peer_group = None
    if company:
        names = sorted(v for v in cleaned.data[company].unique() if v)
        demo_focal = "Company C" if source == "Demo data" and "Company C" in names else NONE
        choice = st.selectbox("Company to benchmark", [NONE] + names,
                              index=([NONE] + names).index(demo_focal), key=f"focal_{filename}_{company}")
        focal = None if choice == NONE else choice
        if focal:
            peer_group = question_picker("Limit peers to the same", [c for c in singles if c != company],
                                         None, texts, f"peers_{filename}")
    alpha = st.select_slider("Significance threshold", options=[0.01, 0.05, 0.10], value=0.05)

    st.header("3. Open comments")
    has_key = bool(gemini.api_key())
    use_gemini = st.toggle("Use Google Gemini", value=False, disabled=not has_key,
                           help="Sends the open-text answers (no IDs or other columns) to Google. "
                                "Do not use with confidential client data on a free-tier key.")
    if not has_key:
        st.caption("Add GEMINI_API_KEY to a `.env` file to enable Gemini. The local method needs no key.")
    themes = st.slider("Number of themes (0 = choose automatically)", 0, 10, 0)

overview, crosstabs, benchmark, comments, downloads = st.tabs(
    ["Overview", "Crosstabs", "Peer benchmark", "Open comments", "Download report"])

# ------------------------------------------------------------------ question types
with overview:
    summary = st.container()    # filled after the analysis, but shown first
    with st.expander("Detected question types (correct any wrong guess here)"):
        type_table = pd.DataFrame({"Code": [q.code for q in detected],
                                   "Question": [q.text for q in detected],
                                   "Type": [q.qtype for q in detected]})
        edited = st.data_editor(
            type_table, hide_index=True, disabled=["Code", "Question"], key=f"types_{filename}",
            column_config={"Type": st.column_config.SelectboxColumn(options=TYPES, required=True)},
            alt="Question codes, wording and detected type")
    overrides = {code: new for code, new, old in
                 zip(edited["Code"], edited["Type"], type_table["Type"]) if new != old}

config = dict(segment=segment, company=company, focal=focal, peer_group=peer_group, alpha=alpha,
              overrides=overrides, use_gemini=use_gemini, n_themes=themes or None,
              cleaning=CleaningOptions(drop_straightliners=drop_straight, drop_speeders=drop_speeders),
              simulated=source == "Demo data")
try:
    analysis = analyse(raw, filename, config)
except Exception as error:
    st.error(f"The analysis failed: {error}")
    st.stop()

# A type change can be refused (e.g. text answers have no scale order).
applied = {q.code: q.qtype for q in analysis.questions}
refused = [code for code, new in overrides.items() if applied.get(code) != new]

with summary:
    if refused:
        st.warning(f"Could not change the type of {', '.join(refused)}: the answers do not fit it.")
    with st.container(horizontal=True):
        st.metric("Responses used", len(analysis.cleaning.data), border=True)
        st.metric("Rows removed", len(survey.data) - len(analysis.cleaning.data), border=True)
        st.metric("Questions analysed", len(analysis.results) + len(analysis.texts), border=True)
        st.metric("Significant differences", sum(len(r.flags) for r in analysis.results), border=True)
    st.subheader("Key findings")
    if analysis.findings:
        st.markdown("\n".join(f"- {f}" for f in analysis.findings).replace("$", "\\$"))
    else:
        st.write("No significant differences for this split." if segment
                 else "Choose a question under **Split results by** to test for differences.")
    with st.expander("Data cleaning log and missing answers"):
        st.table(pd.DataFrame(analysis.cleaning.log, columns=["Step", "Count"]).set_index("Step"),
                 alt="What cleaning removed or changed")
        st.dataframe(analysis.cleaning.missing, hide_index=True, alt="Missing answers per question")

# ------------------------------------------------------------------ crosstabs
with crosstabs:
    if not analysis.results:
        st.info("No closed questions were found.")
    else:
        lookup = {r.code: r for r in analysis.results}
        first = next((i for i, r in enumerate(analysis.results) if r.qtype == "likert"), 0)
        code = st.selectbox("Question", list(lookup), index=first,
                            format_func=lambda c: f"{c}: {lookup[c].text}")
        result = lookup[code]
        if result.test:
            verdict = "Significant difference" if result.significant else "No significant difference"
            st.markdown(f"**{verdict}** between segments. {result.test}, adjusted p = "
                        f"{result.p_adj:.3g}, {result.effect_name} = {result.effect:.2f}.")
        if result.note:
            st.caption(result.note)

        st.dataframe(crosstab_style(result), alt=f"Crosstab for {result.label}")
        st.caption("Base: " + ", ".join(
            f"{name} n={n}{' (low)' if n < stats.LOW_BASE else ''}" for name, n in result.bases.items())
            + ". Green / red cells are significantly higher / lower than all other respondents.")

        if result.qtype == "likert":
            st.bar_chart(result.table.loc[stats.TOP2], horizontal=True, y_label="",
                         x_label="Top-2-box %", alt=f"Top-2-box by segment for {result.label}")
            st.markdown("**Full distribution (%)**")
            st.dataframe(result.distribution.style.format("{:.0f}", na_rep="-"),
                         alt=f"Answer distribution for {result.label}")
        elif result.qtype == "numeric":
            st.bar_chart(result.table.loc[stats.MEAN], horizontal=True, x_label="Mean",
                         alt=f"Mean by segment for {result.label}")
        else:
            st.bar_chart(result.table, horizontal=True, stack=False, x_label="%",
                         height=max(300, 90 * len(result.table)),
                         alt=f"Share choosing each option for {result.label}")

# ------------------------------------------------------------------ benchmark
with benchmark:
    if analysis.benchmark.empty:
        st.info("Choose a company under **Company to benchmark**. A measure is only shown when the "
                f"company and at least two peers each have {stats.MIN_BASE} or more answers.")
    else:
        st.subheader(f"{focal} compared with its peers")
        st.caption("Top-2-box % for scale questions, mean for numeric ones. "
                   "Each peer company counts once in the median.")
        numeric = [focal, "Peer median", "Peer low", "Peer high", "Gap to median"]
        st.dataframe(analysis.benchmark, hide_index=True, alt=f"Benchmark of {focal} against peers",
                     column_config={**{c: st.column_config.NumberColumn(format="%.1f") for c in numeric},
                                    "p (adjusted)": st.column_config.NumberColumn(format="%.3f")})

# ------------------------------------------------------------------ open text
with comments:
    if not analysis.texts:
        st.info("No open-text question with enough answers was found.")
    if use_gemini and any(t.note for t in analysis.texts):
        # The fallback result is cached, so offer a way to try the API again.
        st.button("Try Gemini again", icon=":material/refresh:", on_click=analyse.clear)
    for text in analysis.texts:
        st.subheader(text.question)
        st.caption(f"{len(text.answers)} answers. Method: {text.method}.")
        if text.note:
            st.warning(text.note)
        st.dataframe(text.themes, hide_index=True, alt=f"Themes for: {text.question}",
                     column_config={c: st.column_config.NumberColumn(format="%.0f") for c in
                                    ("% of answers", "Positive %", "Neutral %", "Negative %")})
        with st.expander("Read the answers by theme"):
            theme = st.selectbox("Theme", text.themes["Theme"], key=f"theme_{text.code}")
            shown = text.answers[text.answers["Theme"] == theme]
            st.dataframe(shown[["Segment", "Sentiment", "Response"]], hide_index=True,
                         alt=f"Answers in theme {theme}")

# ------------------------------------------------------------------ downloads
with downloads:
    st.subheader("One-click report")
    st.write("Both files use the settings in the sidebar.")
    with st.container(horizontal=True):
        st.download_button("PowerPoint report", data=lambda: build_pptx(analysis),
                           file_name=f"{analysis.name}_report.pptx", type="primary",
                           icon=":material/slideshow:", on_click="ignore")
        st.download_button("Excel summary", data=lambda: build_excel(analysis),
                           file_name=f"{analysis.name}_report.xlsx",
                           icon=":material/table_view:", on_click="ignore")
    st.caption("The Excel file includes PBI_Respondents and PBI_Responses sheets for Power BI "
               "(relate them on RespondentId).")
