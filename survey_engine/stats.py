"""Crosstabs, top-2-box scores, significance tests and peer benchmarking.

Two levels of testing:

1. One overall test per question: "do the segments differ at all?"
     scale / numeric : Welch t-test (2 segments) or Welch one-way ANOVA (3+)
     single choice   : chi-square test of independence
     select-all      : chi-square per option, Bonferroni-corrected
2. Cell flags: "which segment is different?" Each segment is compared with all
   other respondents (two-proportion chi-square / Fisher exact, or Welch t-test).

Running many tests produces false positives by chance, so the p-values of each
level are adjusted with the Benjamini-Hochberg false discovery rate procedure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .question_types import Question, likert_scores, parse_number, selections

OVERALL = "Overall"
TOP2 = "Top-2-box %"
BOTTOM2 = "Bottom-2-box %"
MEAN = "Mean"
MEDIAN = "Median"

MIN_BASE = 5      # segments smaller than this are never tested (or shown in benchmarks)
LOW_BASE = 30     # segments smaller than this are marked "low base"
MAX_LEVELS = 15


@dataclass
class Flag:
    """One segment that differs significantly from everyone else."""
    code: str
    label: str          # short question / item name
    row: str            # which metric or option
    segment: str
    value: float
    rest: float
    n: int
    p: float
    p_adj: float = np.nan

    @property
    def higher(self) -> bool:
        return self.value > self.rest

    @property
    def is_percent(self) -> bool:
        return self.row != MEAN

    def sentence(self) -> str:
        direction = "higher" if self.higher else "lower"
        if self.row == MEAN:
            return (f"{self.label}: the {self.segment} average is {direction}, "
                    f"{self.value:,.1f} vs {self.rest:,.1f} for all others.")
        gap = f"{self.value:.0f}% vs {self.rest:.0f}% for all others"
        if self.row == TOP2:
            return f"{self.label}: {self.segment} top-2-box is {direction}, {gap}."
        return f"{self.label}: '{self.row}' is {direction} among {self.segment}, {gap}."


@dataclass
class QuestionResult:
    code: str
    text: str
    label: str
    qtype: str
    base: int
    table: pd.DataFrame                     # rows = metrics/options; columns = Overall + segments
    bases: dict[str, int]                   # column name -> respondents answering
    distribution: pd.DataFrame | None = None   # scale questions: % per scale point
    test: str = ""
    statistic: float = np.nan
    p: float = np.nan
    p_adj: float = np.nan
    effect_name: str = ""
    effect: float = np.nan
    note: str = ""
    significant: bool = False
    flags: list[Flag] = field(default_factory=list)


def short_label(text: str) -> str:
    """'How satisfied are you ...? - CRM system' -> 'CRM system'."""
    label = text.rsplit(" - ", 1)[-1] if " - " in text else text
    label = re.sub(r"\(select all[^)]*\)", "", label, flags=re.I)
    return label.strip().rstrip("?:.").strip() or text


def segment_candidates(questions: list[Question], data: pd.DataFrame) -> list[str]:
    """Single-choice questions that can split the sample."""
    return [q.code for q in questions
            if q.qtype == "single" and 2 <= data[q.code].replace("", np.nan).nunique() <= MAX_LEVELS]


# --------------------------------------------------------------------------- #
# Individual tests
# --------------------------------------------------------------------------- #
def proportion_p(hits_a: int, n_a: int, hits_b: int, n_b: int) -> float:
    """p-value for the difference between two proportions."""
    table = np.array([[hits_a, n_a - hits_a], [hits_b, n_b - hits_b]])
    if (table.sum(axis=0) == 0).any():
        return 1.0      # everybody (or nobody) chose it: no difference to test
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / table.sum()
    if expected.min() < 5:
        return float(stats.fisher_exact(table).pvalue)
    return float(stats.chi2_contingency(table, correction=False).pvalue)


def mean_test(groups: list[np.ndarray]) -> tuple[str, float, float, str, float]:
    """(test name, statistic, p, effect name, effect size) for 2+ groups of numbers."""
    if len(groups) == 2:
        a, b = groups
        result = stats.ttest_ind(a, b, equal_var=False)
        pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                         / (len(a) + len(b) - 2))
        d = abs(a.mean() - b.mean()) / pooled if pooled else 0.0
        return "Welch t-test", float(result.statistic), float(result.pvalue), "Cohen's d", float(d)

    everything = np.concatenate(groups)
    between = sum(len(g) * (g.mean() - everything.mean()) ** 2 for g in groups)
    total = ((everything - everything.mean()) ** 2).sum()
    eta = between / total if total else 0.0
    # Welch's version does not assume the segments have equal variance, but it
    # cannot handle a segment with no variation at all.
    welch = all(g.var() > 0 for g in groups)
    result = stats.f_oneway(*groups, equal_var=not welch)
    name = "Welch one-way ANOVA" if welch else "One-way ANOVA"
    return name, float(result.statistic), float(result.pvalue), "Eta squared", float(eta)


def chi_square(table: np.ndarray) -> tuple[float, float, float, str]:
    """(statistic, p, Cramer's V, warning) for a contingency table of counts."""
    table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
    if min(table.shape) < 2:
        return np.nan, np.nan, np.nan, ""
    result = stats.chi2_contingency(table, correction=False)
    expected = result.expected_freq
    warning = ""
    if (expected < 5).mean() > 0.2 or expected.min() < 1:
        warning = "Some expected counts are small; treat this p-value with caution."
    v = np.sqrt(result.statistic / (table.sum() * (min(table.shape) - 1)))
    p = float(result.pvalue)
    if table.shape == (2, 2) and warning:
        p, warning = float(stats.fisher_exact(table).pvalue), "Fisher exact test used (small counts)."
    return float(result.statistic), p, float(v), warning


# --------------------------------------------------------------------------- #
# One question
# --------------------------------------------------------------------------- #
def _masks(segment: pd.Series | None, answered: pd.Series) -> dict[str, pd.Series]:
    """Boolean mask of respondents for 'Overall' and for each segment level."""
    masks = {OVERALL: answered}
    if segment is not None:
        for level in sorted(v for v in segment.unique() if v):
            masks[level] = answered & (segment == level)
    return masks


def _flag_proportions(result: QuestionResult, hit: pd.Series, row: str,
                      masks: dict[str, pd.Series], segmented: pd.Series) -> None:
    for level, mask in masks.items():
        if level == OVERALL:
            continue
        rest = segmented & ~mask
        n, n_rest = int(mask.sum()), int(rest.sum())
        if n < MIN_BASE or n_rest < MIN_BASE:
            continue
        hits, hits_rest = int(hit[mask].sum()), int(hit[rest].sum())
        result.flags.append(Flag(
            result.code, result.label, row, level, 100 * hits / n, 100 * hits_rest / n_rest, n,
            proportion_p(hits, n, hits_rest, n_rest)))


def _numeric_question(result: QuestionResult, values: pd.Series,
                      masks: dict[str, pd.Series], segmented: pd.Series) -> None:
    """Overall mean test shared by scale and numeric questions."""
    groups = [values[m].to_numpy() for level, m in masks.items()
              if level != OVERALL and m.sum() >= MIN_BASE]
    if len(groups) >= 2 and values[segmented].nunique() > 1:
        result.test, result.statistic, result.p, result.effect_name, result.effect = mean_test(groups)


def analyse_question(data: pd.DataFrame, question: Question,
                     segment: pd.Series | None) -> QuestionResult | None:
    """Build the crosstab and tests for one question (None if nothing to analyse)."""
    label = short_label(question.text)

    if question.qtype == "likert":
        scores = likert_scores(data[question.columns[0]], question.scale)
        answered = scores.notna()
    elif question.qtype == "numeric":
        scores = parse_number(data[question.columns[0]])
        answered = scores.notna()
    elif question.qtype == "single":
        answered = data[question.columns[0]] != ""
    elif question.qtype == "multi":
        chosen, answered = selections(data, question)
    else:
        return None
    if not answered.any():
        return None

    masks = _masks(segment, answered)
    segmented = answered & (segment != "") if segment is not None else answered
    bases = {name: int(mask.sum()) for name, mask in masks.items()}
    result = QuestionResult(question.code, question.text, label, question.qtype,
                            int(answered.sum()), pd.DataFrame(), bases)
    columns: dict[str, dict[str, float]] = {name: {} for name in masks}
    empty = {name for name, mask in masks.items() if not mask.any()}

    if question.qtype in ("likert", "numeric"):
        if question.qtype == "likert":
            top = len(question.scale)
            for name, mask in masks.items():
                values = scores[mask]
                columns[name] = {
                    TOP2: 100 * (values >= top - 1).mean(),
                    BOTTOM2: 100 * (values <= 2).mean(),
                    MEAN: values.mean(),
                }
            result.distribution = pd.DataFrame({
                name: [100 * (scores[mask] == point).mean() for point in range(1, top + 1)]
                for name, mask in masks.items()}, index=question.scale)
            _flag_proportions(result, scores >= top - 1, TOP2, masks, segmented)
        else:
            for name, mask in masks.items():
                columns[name] = {MEAN: scores[mask].mean(), MEDIAN: scores[mask].median()}
            for level, mask in masks.items():
                if level == OVERALL:
                    continue
                inside, rest = scores[mask], scores[segmented & ~mask]
                if len(inside) >= MIN_BASE and len(rest) >= MIN_BASE and scores[segmented].nunique() > 1:
                    p = float(stats.ttest_ind(inside, rest, equal_var=False).pvalue)
                    result.flags.append(Flag(result.code, label, MEAN, level,
                                             inside.mean(), rest.mean(), len(inside), p))
        _numeric_question(result, scores, masks, segmented)

    else:
        if question.qtype == "single":
            chosen = pd.DataFrame({o: data[question.columns[0]] == o for o in question.options})
        for option in chosen.columns:
            for name, mask in masks.items():
                columns[name][option] = 100 * chosen.loc[mask, option].mean()
            _flag_proportions(result, chosen[option], option, masks, segmented)

        levels = [m for name, m in masks.items() if name != OVERALL and m.sum() >= MIN_BASE]
        if len(levels) >= 2 and question.qtype == "single":
            counts = np.array([[int(chosen.loc[m, o].sum()) for m in levels] for o in chosen.columns])
            result.statistic, result.p, result.effect, result.note = chi_square(counts)
            result.test, result.effect_name = "Chi-square", "Cramer's V"
        elif len(levels) >= 2:
            tests = []
            for option in chosen.columns:
                counts = np.array([[int(chosen.loc[m, option].sum()) for m in levels],
                                   [int((~chosen.loc[m, option]).sum()) for m in levels]])
                statistic, p, v, warning = chi_square(counts)
                if not np.isnan(p):
                    tests.append((p, statistic, v, warning))
            if tests:
                p, result.statistic, _, result.note = min(tests)
                result.p = min(1.0, p * len(tests))
                result.effect = max(t[2] for t in tests)
                result.test, result.effect_name = "Chi-square per option (Bonferroni)", "Max Cramer's V"

    result.table = pd.DataFrame(columns)
    result.table[list(empty)] = np.nan
    return result


def _adjust(p_values: list[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values, leaving NaN where there was no test."""
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan)
    tested = ~np.isnan(values)
    if tested.any():
        adjusted[tested] = stats.false_discovery_control(values[tested], method="bh")
    return adjusted


def _nested(a: pd.Series, b: pd.Series) -> bool:
    """True if one variable fully determines the other (e.g. company -> company size)."""
    both = pd.DataFrame({"a": a, "b": b})[(a != "") & (b != "")]
    return any(both.groupby(x)[y].nunique().max() == 1 for x, y in (("a", "b"), ("b", "a")))


def analyse(data: pd.DataFrame, questions: list[Question], segment_code: str | None,
            alpha: float = 0.05) -> list[QuestionResult]:
    """Analyse every closed question, split by the segment question if given."""
    segment = data[segment_code] if segment_code else None
    results = []
    for question in questions:
        if question.code == segment_code or question.qtype in ("text", "ignore"):
            continue
        if (result := analyse_question(data, question, segment)) is None:
            continue
        if (segment is not None and question.qtype == "single"
                and _nested(data[question.columns[0]], segment)):
            # Testing this would only "discover" how the two are defined.
            result.test, result.p, result.statistic, result.effect, result.flags = "", np.nan, np.nan, np.nan, []
            result.note = "Not tested: this question and the segment determine each other."
        results.append(result)

    for result, p_adj in zip(results, _adjust([r.p for r in results])):
        result.p_adj = p_adj
        result.significant = bool(p_adj < alpha)

    flags = [f for r in results for f in r.flags]
    for flag, p_adj in zip(flags, _adjust([f.p for f in flags])):
        flag.p_adj = p_adj
    for result in results:
        result.flags = [f for f in result.flags if f.p_adj < alpha]
    return results


def key_findings(results: list[QuestionResult], limit: int = 8) -> list[str]:
    """The most useful significant differences, at most one per question.

    Opinion questions come first; numeric differences (often just company size)
    come last. Within a type, the biggest gap leads.
    """
    order = {"likert": 0, "multi": 1, "single": 2, "numeric": 3}

    def gap(flag: Flag) -> float:
        # Percentage-point gap, or relative gap for means.
        if flag.is_percent:
            return abs(flag.value - flag.rest)
        return 100 * abs(flag.value - flag.rest) / (abs(flag.rest) or 1)

    best = [(order[r.qtype], max(r.flags, key=gap)) for r in results if r.flags]
    best.sort(key=lambda pair: (pair[0], -gap(pair[1])))
    return [flag.sentence() for _, flag in best[:limit]]


# --------------------------------------------------------------------------- #
# Peer benchmarking: one company against the others
# --------------------------------------------------------------------------- #
def benchmark(data: pd.DataFrame, questions: list[Question], company_code: str, focal: str,
              peer_group_code: str | None = None) -> pd.DataFrame:
    """Compare `focal` with the median of its peers, each company weighted equally.

    If `peer_group_code` is given (for example company size), peers are limited
    to companies in the same group as the focal company.
    """
    company = data[company_code]
    in_focal = company == focal
    if not in_focal.any():
        return pd.DataFrame()
    peers = company[~in_focal & (company != "")]
    if peer_group_code:
        group = data.loc[in_focal, peer_group_code].mode()
        if not group.empty:
            peers = peers[data.loc[peers.index, peer_group_code] == group.iloc[0]]

    rows = []
    for question in questions:
        if question.qtype == "likert":
            scores = likert_scores(data[question.columns[0]], question.scale)
            hit = (scores >= len(question.scale) - 1).astype(float) * 100
            values, metric = hit.where(scores.notna()), TOP2
        elif question.qtype == "numeric":
            values, metric = parse_number(data[question.columns[0]]), MEAN
        else:
            continue
        mine = values[in_focal].dropna()
        theirs = values[peers.index].dropna()
        by_company = theirs.groupby(company[theirs.index]).agg(["mean", "size"])
        by_company = by_company.loc[by_company["size"] >= MIN_BASE, "mean"]
        if len(mine) < MIN_BASE or len(by_company) < 2:
            continue    # too few answers to report without exposing individuals

        if metric == TOP2:
            p = proportion_p(int(mine.sum() / 100), len(mine), int(theirs.sum() / 100), len(theirs))
        elif pd.concat([mine, theirs]).nunique() > 1:
            p = float(stats.ttest_ind(mine, theirs, equal_var=False).pvalue)
        else:
            p = 1.0
        rows.append({
            "Measure": short_label(question.text),
            "Metric": metric,
            focal: mine.mean(),
            "Peer median": by_company.median(),
            "Peer low": by_company.min(),
            "Peer high": by_company.max(),
            "Gap to median": mine.mean() - by_company.median(),
            "Rank": f"{int((by_company > mine.mean()).sum()) + 1} of {len(by_company) + 1}",
            "n": len(mine),
            "p": p,
        })
    table = pd.DataFrame(rows)
    if not table.empty:
        table["p (adjusted)"] = _adjust(table.pop("p").tolist())
    return table
