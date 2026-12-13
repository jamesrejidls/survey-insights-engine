"""Theme clustering and sentiment for open-ended answers.

Local method (default, nothing leaves the computer):
  * themes    - TF-IDF vectors, reduced with SVD (latent semantic analysis),
                grouped with k-means; k chosen by silhouette score
  * sentiment - VADER, a rule-based sentiment lexicon

Optional method: Google Gemini (see gemini.py). It falls back to the local
method if the call fails.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from . import gemini

# Filler words that would otherwise name themes.
FILLER = {"honestly", "right", "view", "year", "soon", "hope", "fix", "really", "just", "like",
          "leadership", "concerned", "frustrating", "brands", "biggest", "challenge", "great",
          "step", "forward", "better", "makes", "getting", "new", "need", "needs"}
NON_ANSWERS = {"", "n/a", "na", "none", "nil", "nothing", "no", "no comment", "-", ".", "nope"}
SENTIMENTS = ["positive", "neutral", "negative"]
MIN_ANSWERS = 10
# Business words VADER's general-purpose lexicon does not score (-4 to +4 scale).
DOMAIN_LEXICON = {
    "lack": -1.5, "lacks": -1.5, "slow": -1.0, "unreliable": -1.8, "disconnected": -1.4,
    "inconsistent": -1.4, "duplicate": -0.8, "restrict": -1.2, "restrictions": -1.2,
    "declining": -1.3, "harder": -1.2, "cuts": -1.1, "turnover": -1.0,
}


@dataclass
class TextResult:
    code: str
    question: str
    method: str
    themes: pd.DataFrame        # one row per theme
    answers: pd.DataFrame       # one row per answer: response, theme, sentiment, segment
    note: str = ""


def _vectorise(answers: list[str]):
    vectoriser = TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS | FILLER), ngram_range=(1, 2),
                                 min_df=2, sublinear_tf=True)
    matrix = vectoriser.fit_transform(answers)
    return matrix, vectoriser.get_feature_names_out()


def _cluster(matrix, n_themes: int | None) -> np.ndarray:
    """Group similar answers; pick the number of groups if not given."""
    dims = min(30, matrix.shape[1] - 1, matrix.shape[0] - 1)
    points = matrix.toarray() if dims < 2 else TruncatedSVD(dims, random_state=0).fit_transform(matrix)
    points = normalize(points)
    distinct = len(np.unique(points.round(6), axis=0))

    def fit(k: int) -> np.ndarray:
        return KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(points)

    if n_themes:
        return fit(min(n_themes, distinct))
    scored = []
    for k in range(3, min(8, distinct - 1, len(points) - 1) + 1):
        labels = fit(k)
        scored.append((silhouette_score(points, labels, sample_size=min(2000, len(points)),
                                        random_state=0), labels))
    if not scored:
        return np.zeros(len(points), dtype=int)
    # Fewer themes are easier to read, so take the smallest k close to the best.
    best = max(score for score, _ in scored)
    return next(labels for score, labels in scored if score >= 0.9 * best)


def _theme_name(centre: np.ndarray, terms: np.ndarray) -> str:
    """Up to three top terms that do not repeat each other's words."""
    chosen: list[str] = []
    used: set[str] = set()
    for index in centre.argsort()[::-1]:
        words = set(terms[index].split())
        if centre[index] <= 0 or len(chosen) == 3:
            break
        if not words & used:
            chosen.append(terms[index])
            used |= words
    name = ", ".join(chosen).capitalize() or "Other"
    return re.sub(r"\b(ai|crm|hcp|roi|kpi|msl)\b", lambda m: m.group().upper(), name, flags=re.I)


def _local_themes(answers: list[str], n_themes: int | None) -> tuple[list[str], list[float]]:
    """Theme name for each answer, and how close the answer is to its theme's centre."""
    try:
        matrix, terms = _vectorise(answers)
    except ValueError:          # no term appears twice
        return ["Other"] * len(answers), [0.0] * len(answers)
    labels = _cluster(matrix, n_themes)
    names, closeness = {}, np.zeros(len(answers))
    for k in np.unique(labels):
        rows = np.flatnonzero(labels == k)
        centre = np.asarray(matrix[rows].mean(axis=0)).ravel()
        names[k] = _theme_name(centre, terms)
        closeness[rows] = matrix[rows] @ centre
    return [names[k] for k in labels], closeness.tolist()


def _local_sentiment(answers: list[str]) -> list[str]:
    analyser = SentimentIntensityAnalyzer()
    analyser.lexicon.update(DOMAIN_LEXICON)
    labels = []
    for answer in answers:
        score = analyser.polarity_scores(answer)["compound"]
        labels.append("positive" if score >= 0.05 else "negative" if score <= -0.05 else "neutral")
    return labels


def _summarise(answers: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for theme, group in answers.groupby("Theme"):
        shares = group["Sentiment"].value_counts(normalize=True).mul(100)
        rows.append({
            "Theme": theme,
            "Responses": len(group),
            "% of answers": 100 * len(group) / len(answers),
            **{f"{s.capitalize()} %": shares.get(s, 0.0) for s in SENTIMENTS},
            "Typical answer": group.loc[group["Closeness"].idxmax(), "Response"],
        })
    return pd.DataFrame(rows).sort_values("Responses", ascending=False, ignore_index=True)


def analyse_text(data: pd.DataFrame, code: str, question: str, segment_code: str | None = None,
                 use_gemini: bool = False, n_themes: int | None = None) -> TextResult | None:
    """Theme and sentiment analysis of one open question (None if too few answers)."""
    values = data[code]
    keep = ~values.str.lower().str.strip(" .!").isin(NON_ANSWERS)
    answers = values[keep].tolist()
    if len(answers) < MIN_ANSWERS:
        return None

    method, note, themes, sentiment = "Local (TF-IDF + k-means, VADER)", "", None, None
    closeness = [0.0] * len(answers)
    if use_gemini:
        try:
            labelled = gemini.analyse_answers(question, answers, n_themes)
            themes = [item["theme"] for item in labelled]
            sentiment = [item["sentiment"] for item in labelled]
            method = "Google Gemini"
        except Exception as error:      # network, quota, bad key, malformed reply
            note = f"Gemini was not used ({type(error).__name__}); local analysis shown instead."
    if themes is None:
        themes, closeness = _local_themes(answers, n_themes)
        sentiment = _local_sentiment(answers)

    if not any(closeness):          # Gemini: prefer a mid-length answer as the example
        median = np.median([len(a) for a in answers])
        closeness = [-abs(len(a) - median) for a in answers]
    table = pd.DataFrame({"Response": answers, "Theme": themes, "Sentiment": sentiment,
                          "Closeness": closeness})
    table["Segment"] = data.loc[keep, segment_code].to_numpy() if segment_code else ""
    return TextResult(code, question, method, _summarise(table),
                      table.drop(columns="Closeness"), note)
