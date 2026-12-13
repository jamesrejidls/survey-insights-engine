"""Build the client-style PowerPoint report.

Charts and tables are native PowerPoint objects, so they can be edited after
export. Each analysis slide is headed by its takeaway, not just the topic.
"""

from __future__ import annotations

import io
from datetime import date

import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

from . import stats
from .pipeline import Analysis

NAVY = RGBColor(0x0B, 0x2A, 0x4A)
TEAL = RGBColor(0x00, 0x7C, 0x89)
GREY = RGBColor(0x5F, 0x6B, 0x76)
LIGHT = RGBColor(0xF2, 0xF4, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x1E, 0x7F, 0x4F)
RED = RGBColor(0xB4, 0x23, 0x18)
SERIES = [NAVY, TEAL, RGBColor(0xE0, 0x8E, 0x0B), RGBColor(0x8E, 0x5E, 0xA8),
          RGBColor(0x4C, 0x9A, 0x2A), RGBColor(0xC0, 0x50, 0x4D), GREY]
# Negative -> positive colours for stacked scale charts (5 or 7 points).
DIVERGING = {
    5: ["B42318", "E8998D", "D0D5DB", "7FB8BF", "007C89"],
    7: ["B42318", "D9685C", "F0B4AB", "D0D5DB", "A9D0D4", "59A6AE", "007C89"],
}


class Deck:
    def __init__(self, analysis: Analysis):
        self.a = analysis
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)

    # ---------------------------------------------------------------- helpers
    def slide(self, title: str):
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[5])   # "Title Only"
        heading = slide.shapes.title
        heading.left, heading.top = Inches(0.5), Inches(0.3)
        heading.width, heading.height = Inches(12.3), Inches(0.9)
        frame = heading.text_frame
        frame.word_wrap = True
        frame.text = title
        paragraph = frame.paragraphs[0]
        paragraph.alignment = 1     # left
        paragraph.font.size = Pt(22 if len(title) < 90 else 18)
        paragraph.font.bold = True
        paragraph.font.color.rgb = NAVY
        rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.22),
                                      Inches(1.2), Inches(0.05))
        rule.fill.solid()
        rule.fill.fore_color.rgb = TEAL
        rule.line.fill.background()
        if self.a.simulated:
            self.text(slide, "SIMULATED DATA - for demonstration only", 0.5, 7.05, 6, 0.3,
                      size=10, color=RED)
        self.text(slide, str(len(self.prs.slides)), 12.3, 7.05, 0.8, 0.3, size=10, color=GREY)
        return slide

    def text(self, slide, content, left, top, width, height, size=14, color=NAVY, bold=False):
        box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        frame = box.text_frame
        frame.word_wrap = True
        lines = [content] if isinstance(content, str) else content
        for index, line in enumerate(lines):
            paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
            paragraph.text = line
            paragraph.font.size, paragraph.font.bold = Pt(size), bold
            paragraph.font.color.rgb = color
            paragraph.space_after = Pt(8 if len(lines) > 1 else 0)
        return box

    def table(self, slide, rows: list[list[str]], left, top, width, col_widths=None,
              size=11, colors: dict | None = None, row_height=0.3):
        """Add a table; `colors` maps (row, column) to a font colour."""
        shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top),
                                       Inches(width), Inches(row_height * len(rows)))
        table = shape.table
        if col_widths:
            for column, share in zip(table.columns, col_widths):
                column.width = Inches(width * share / sum(col_widths))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                cell = table.cell(r, c)
                cell.margin_top = cell.margin_bottom = Inches(0.02)
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY if r == 0 else (LIGHT if r % 2 == 0 else WHITE)
                cell.text = value
                paragraph = cell.text_frame.paragraphs[0]
                paragraph.font.size = Pt(size)
                paragraph.font.bold = r == 0
                paragraph.font.color.rgb = WHITE if r == 0 else (colors or {}).get((r, c), NAVY)

    def chart(self, slide, categories, series: dict, left, top, width, height,
              kind=XL_CHART_TYPE.BAR_CLUSTERED, number_format='0"%"', colors=None, labels=True):
        data = CategoryChartData()
        data.categories = [str(c) for c in categories]
        for name, values in series.items():
            data.add_series(str(name), [None if pd.isna(v) else round(float(v), 1) for v in values])
        frame = slide.shapes.add_chart(kind, Inches(left), Inches(top), Inches(width),
                                       Inches(height), data)
        chart = frame.chart
        chart.font.size = Pt(11)
        chart.font.color.rgb = NAVY
        chart.has_title = False
        chart.has_legend = len(series) > 1
        if chart.has_legend:
            chart.legend.position = XL_LEGEND_POSITION.BOTTOM
            chart.legend.include_in_layout = False
        chart.value_axis.visible = False
        chart.value_axis.has_major_gridlines = False
        chart.value_axis.minimum_scale = 0
        if kind != XL_CHART_TYPE.COLUMN_CLUSTERED:
            chart.category_axis.reverse_order = True    # first category at the top
        plot = chart.plots[0]
        plot.gap_width = 50
        if kind == XL_CHART_TYPE.BAR_STACKED_100:
            plot.overlap = 100
        palette = colors or SERIES
        for index, item in enumerate(plot.series):
            item.format.fill.solid()
            item.format.fill.fore_color.rgb = palette[index % len(palette)]
            item.invert_if_negative = False
        if labels:
            plot.has_data_labels = True
            plot.data_labels.number_format = number_format
            plot.data_labels.number_format_is_linked = False
            plot.data_labels.font.size = Pt(9)
            if kind == XL_CHART_TYPE.BAR_STACKED_100:
                plot.data_labels.font.color.rgb = WHITE
                plot.data_labels.number_format = '[>=8]0"%";""'   # hide tiny slices
        return chart

    # ---------------------------------------------------------------- slides
    def title_slide(self):
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])   # blank
        background = slide.background.fill
        background.solid()
        background.fore_color.rgb = NAVY
        heading = "Pharma Commercial Benchmarking" if self.a.simulated else "Survey Insights Report"
        self.text(slide, heading, 0.9, 2.2, 11.5, 1.0, size=40, color=WHITE, bold=True)
        base = len(self.a.cleaning.data)
        subtitle = f"{base} responses  |  {date.today():%d %B %Y}"
        if self.a.segment:
            subtitle += f"  |  compared by: {self.a.text_of(self.a.segment)}"
        self.text(slide, subtitle, 0.9, 3.4, 11.5, 0.5, size=16, color=WHITE)
        if self.a.simulated:
            self.text(slide, "SIMULATED DATA - companies and responses are invented",
                      0.9, 5.8, 11.5, 0.5, size=16, color=RGBColor(0xFF, 0xC2, 0x66), bold=True)

    def summary_slide(self):
        slide = self.slide("Executive summary")
        findings = self.a.findings or [
            "No statistically significant differences were found between segments."
            if self.a.segment else "No segment was chosen, so results are shown for all respondents."]
        self.text(slide, [f"•  {f}" for f in findings[:7]], 0.6, 1.6, 12.1, 4.2, size=15)
        for text in self.a.texts[:2]:
            top = text.themes.iloc[0]
            index = self.a.texts.index(text)
            self.text(slide, f"Most common theme for \"{text.question}\": {top['Theme']} "
                             f"({top['% of answers']:.0f}% of answers)",
                      0.6, 5.9 + 0.45 * index, 12.1, 0.4, size=12, color=TEAL)

    def quality_slide(self):
        slide = self.slide("Sample and data quality")
        rows = [["Cleaning step", "Count"]] + [[s, f"{n:,}"] for s, n in self.a.cleaning.log]
        self.table(slide, rows, 0.6, 1.6, 6.6, col_widths=[5, 1], row_height=0.42)
        if self.a.segment:
            counts = self.a.cleaning.data[self.a.segment].replace("", pd.NA).value_counts()
            self.text(slide, f"Respondents by {self.a.text_of(self.a.segment)}", 7.7, 1.55, 5, 0.4,
                      size=13, bold=True)
            self.chart(slide, counts.index, {"Respondents": counts.values}, 7.6, 2.0, 5.2, 4.3,
                       number_format="0")

    def scorecard_slides(self):
        """All scale questions on one page: top-2-box by segment."""
        results = [r for r in self.a.results if r.qtype == "likert"]
        if not results:
            return
        columns = list(results[0].table.columns)[:7]     # Overall + up to 6 segments
        for start in range(0, len(results), 12):
            slide = self.slide("Scorecard: top-2-box by segment")
            rows, colors = [["Item"] + columns], {}
            for r, result in enumerate(results[start:start + 12], start=1):
                row = [result.label]
                for c, column in enumerate(columns, start=1):
                    value = result.table.loc[stats.TOP2].get(column)
                    cell = "-" if pd.isna(value) else f"{value:.0f}%"
                    flag = next((f for f in result.flags if f.segment == column), None)
                    if flag:
                        cell += " ▲" if flag.higher else " ▼"
                        colors[(r, c)] = GREEN if flag.higher else RED
                    row.append(cell)
                rows.append(row)
            self.table(slide, rows, 0.6, 1.6, 12.1, col_widths=[3.2] + [1] * len(columns),
                       size=12, colors=colors, row_height=0.4)
            self.text(slide, "▲ / ▼: significantly higher / lower than all other respondents "
                             f"(adjusted p < {self.a.alpha}). Top-2-box = share choosing the two most "
                             "positive scale points.", 0.6, 6.6, 12, 0.4, size=10, color=GREY)

    def _footnote(self, slide, result: stats.QuestionResult, columns):
        parts = [f"Question {result.code}: {result.text}"]
        bases = ", ".join(f"{c} n={result.bases[c]}" + ("*" if result.bases[c] < stats.LOW_BASE else "")
                          for c in columns)
        parts.append(f"Base: {bases}" + ("   (* low base)" if "*" in bases else ""))
        if result.test:
            verdict = "significant" if result.significant else "not significant"
            parts.append(f"{result.test}: adjusted p = {result.p_adj:.3g} ({verdict}); "
                         f"{result.effect_name} = {result.effect:.2f}. {result.note}")
        elif result.note:
            parts.append(result.note)
        box = self.text(slide, parts, 0.5, 6.2, 12.3, 0.8, size=10, color=GREY)
        for paragraph in box.text_frame.paragraphs:
            paragraph.space_after = Pt(0)

    def question_slide(self, result: stats.QuestionResult):
        if result.flags:
            title = stats.key_findings([result], 1)[0].rstrip(".")
        elif result.significant:
            title = f"{result.label}: segments differ overall"
        elif result.test:
            title = f"{result.label}: no significant difference between segments"
        else:
            title = result.label
        slide = self.slide(title)
        columns = list(result.table.columns)
        if len(columns) > 7:        # too many segments to chart legibly
            columns = columns[:1]

        if result.qtype == "likert":
            distribution = result.distribution[columns]
            colors = [RGBColor.from_string(c) for c in DIVERGING[len(distribution)]]
            self.chart(slide, columns, {label: distribution.loc[label] for label in distribution.index},
                       0.5, 1.5, 9.4, 4.6, kind=XL_CHART_TYPE.BAR_STACKED_100, colors=colors)
            rows = [["Segment", "Top-2", "Mean"]] + [
                [c, f"{result.table.at[stats.TOP2, c]:.0f}%", f"{result.table.at[stats.MEAN, c]:.2f}"]
                for c in columns]
            self.table(slide, rows, 10.1, 1.7, 2.8, col_widths=[2, 1, 1], size=11)
        elif result.qtype == "numeric":
            self.chart(slide, columns, {"Mean": result.table.loc[stats.MEAN, columns]},
                       0.5, 1.5, 8.6, 4.6, number_format="#,##0.0")
            rows = [["Segment", "Mean", "Median"]] + [
                [c, f"{result.table.at[stats.MEAN, c]:,.1f}", f"{result.table.at[stats.MEDIAN, c]:,.1f}"]
                for c in columns]
            self.table(slide, rows, 9.4, 1.7, 3.5, col_widths=[2, 1.2, 1.2])
        else:
            table = result.table.sort_values(stats.OVERALL, ascending=False).head(10)
            self.chart(slide, table.index, {c: table[c] for c in columns}, 0.5, 1.45, 12.3, 4.7,
                       labels=len(columns) <= 4)
        self._footnote(slide, result, columns)

    def benchmark_slides(self):
        table = self.a.benchmark
        if table.empty:
            return
        for start in range(0, len(table), 12):
            slide = self.slide(f"{self.a.focal} compared with its peers")
            rows = [["Measure", "Metric", self.a.focal, "Peer median", "Peer range", "Gap", "Rank"]]
            colors = {}
            for r, (_, row) in enumerate(table.iloc[start:start + 12].iterrows(), start=1):
                percent = row["Metric"] == stats.TOP2
                show = (lambda v: f"{v:.0f}%") if percent else (lambda v: f"{v:,.1f}")
                gap = row["Gap to median"]
                gap_text = f"{gap:+.0f} pts" if percent else f"{gap:+,.1f}"
                if row["p (adjusted)"] < self.a.alpha:
                    gap_text += " ▲" if gap > 0 else " ▼"
                    colors[(r, 5)] = GREEN if gap > 0 else RED
                rows.append([row["Measure"], "Top-2-box" if percent else "Mean", show(row[self.a.focal]),
                             show(row["Peer median"]), f"{show(row['Peer low'])} - {show(row['Peer high'])}",
                             gap_text, row["Rank"]])
            self.table(slide, rows, 0.6, 1.6, 12.1, col_widths=[4, 1.1, 1.3, 1.2, 1.6, 1.1, 0.9],
                       colors=colors, row_height=0.36)
            self.text(slide, "Each peer company counts once in the median and range. Peers are not named. "
                             "▲ / ▼: statistically significant gap (colour shows direction, "
                             "not whether higher is better).", 0.6, 6.6, 12, 0.4, size=10, color=GREY)

    def text_slides(self):
        for text in self.a.texts:
            themes = text.themes.head(8)
            slide = self.slide(f"Open comments: \"{themes.iloc[0]['Theme']}\" is the most common theme")
            self.text(slide, text.question, 0.6, 1.4, 12, 0.4, size=13, color=TEAL, bold=True)
            rows = [["Theme", "Answers", "Positive", "Neutral", "Negative", "Typical answer"]] + [
                [t["Theme"], f"{t['Responses']} ({t['% of answers']:.0f}%)", f"{t['Positive %']:.0f}%",
                 f"{t['Neutral %']:.0f}%", f"{t['Negative %']:.0f}%", t["Typical answer"][:160]]
                for _, t in themes.iterrows()]
            self.table(slide, rows, 0.5, 1.95, 12.3, col_widths=[2.6, 1.1, 0.8, 0.8, 0.9, 5], size=11,
                       row_height=0.5)
            self.text(slide, f"Method: {text.method}. {len(text.answers)} answers. Automated coding "
                             "should be spot-checked before client use. " + text.note,
                      0.6, 6.65, 12, 0.35, size=10, color=GREY)

    def method_slide(self):
        slide = self.slide("Method notes")
        self.text(slide, [
            "•  Cleaning removes test, duplicate, incomplete and implausibly fast responses. "
            "Missing answers are not imputed; each result shows its own base.",
            "•  Scale and numeric questions: Welch t-test (two segments) or Welch one-way ANOVA "
            "(three or more). Choice questions: chi-square.",
            "•  Segment flags compare one segment with all other respondents.",
            "•  p-values are adjusted for multiple testing (Benjamini-Hochberg). Threshold: "
            f"{self.a.alpha}.",
            f"•  Segments under {stats.MIN_BASE} respondents are not tested; under "
            f"{stats.LOW_BASE} they are marked as low base.",
            "•  A significant difference is not necessarily a large or a causal one.",
        ], 0.6, 1.6, 12, 4.5, size=15)

    def build(self) -> bytes:
        self.title_slide()
        self.summary_slide()
        self.quality_slide()
        self.scorecard_slides()
        self.benchmark_slides()
        for result in self.a.results:
            # Untested profile questions (e.g. company inside size tier) add nothing.
            if not result.note.startswith("Not tested"):
                self.question_slide(result)
        self.text_slides()
        self.method_slide()
        buffer = io.BytesIO()
        self.prs.save(buffer)
        return buffer.getvalue()


def build_pptx(analysis: Analysis) -> bytes:
    return Deck(analysis).build()
