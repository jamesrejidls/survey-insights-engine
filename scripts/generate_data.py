"""Generate the SIMULATED pharma commercial benchmarking survey used by the demo.

Every company, respondent and answer is made up. The output mimics a Qualtrics
CSV export (three header rows) and includes the usual mess: preview responses,
duplicates, speeders, partial completes, "Don't know" answers and typed numbers.

Differences between segments are planted on purpose (see PLANTED EFFECTS), so
the statistics engine can be checked against a known truth.

Run:  python scripts/generate_data.py
"""

from __future__ import annotations

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

SEED = 2026
N_RESPONDENTS = 320
OUT = Path(__file__).resolve().parents[1] / "data" / "simulated_pharma_benchmark.csv"

# Twelve anonymised companies and the size tier of each.
COMPANIES = {
    **{f"Company {c}": "Large" for c in "ABCD"},
    **{f"Company {c}": "Mid-size" for c in "EFGH"},
    **{f"Company {c}": "Emerging" for c in "IJKL"},
}
FUNCTIONS = ["Sales Operations", "Marketing", "Commercial Analytics", "Market Access", "Commercial Training"]
THERAPY_AREAS = ["Oncology", "Immunology", "Rare Disease", "Cardiometabolic", "Neuroscience"]

SATISFACTION = ["Very dissatisfied", "Dissatisfied", "Neither satisfied nor dissatisfied", "Satisfied", "Very satisfied"]
AGREEMENT = ["Strongly disagree", "Disagree", "Neither agree nor disagree", "Agree", "Strongly agree"]
DONT_KNOW = "Don't know / Not applicable"

SATISFACTION_ITEMS = {
    "Q5_1": "CRM system",
    "Q5_2": "Incentive compensation design",
    "Q5_3": "Data and analytics support",
    "Q5_4": "Omnichannel coordination",
    "Q5_5": "Field training",
}
AGREEMENT_ITEMS = {
    "Q6_1": "AI tools have improved field force targeting",
    "Q6_2": "Our commercial data is trusted by decision makers",
    "Q6_3": "We can measure the return on our digital spend",
}
CHANNELS = ["Field sales representatives", "Medical science liaisons", "Email", "Webinars",
            "Paid digital media", "Remote detailing", "Peer-to-peer programmes"]
OUTSOURCED = ["Contract sales force", "Data management", "Analytics and reporting",
              "Incentive compensation administration", "Call centre"]

# Open-text answers are assembled from parts so that wording varies.
CHALLENGES = {
    "data": ["Our data sits in separate systems that do not talk to each other",
             "Poor data quality and integration makes reporting slow and unreliable",
             "We lack a single trusted view of customer data across teams",
             "Too much time is lost reconciling data from different vendors"],
    "access": ["Physicians are increasingly hard to reach and restrict rep visits",
               "Declining HCP access limits the impact of our field force",
               "Getting time with oncologists and specialists keeps getting harder",
               "Access restrictions at large hospital systems are a serious problem"],
    "omnichannel": ["Our omnichannel efforts are disconnected and messaging is inconsistent",
                    "Marketing and sales do not coordinate digital outreach well",
                    "Customers receive duplicate and poorly timed emails from us",
                    "We struggle to orchestrate channels around each physician"],
    "budget": ["Budget cuts are forcing us to do more with a smaller team",
               "Cost pressure makes it difficult to invest in new capabilities",
               "Pricing pressure and tighter budgets are our main worry",
               "We cannot fund the headcount needed for upcoming launches"],
    "talent": ["It is hard to hire and retain skilled analytics talent",
               "High field turnover means constant retraining",
               "Training does not keep pace with new product complexity",
               "We are short of people who understand both data and the business"],
}
IMPROVEMENTS = {
    "integration": ["Integrate CRM and sales data into one platform",
                    "Build a single data warehouse that every team trusts"],
    "automation": ["Automate routine reporting so analysts can focus on insight",
                   "Better dashboards that update automatically would save us days"],
    "ai": ["Use AI to suggest the next best action for representatives",
           "Smarter AI targeting and segmentation would be a great step forward"],
    "coordination": ["Plan campaigns jointly across marketing, sales and medical",
                     "A clear omnichannel owner who coordinates every touchpoint"],
    "training": ["More practical and engaging field training on new launches",
                 "Invest in coaching for first line sales managers"],
}
OPENERS = ["", "", "", "Honestly, ", "For us, ", "Right now, ", "In my view, "]
TAILS = ["", "", "", " and it is frustrating", " across our brands", " this year",
         " and leadership is concerned", " which we hope to fix soon"]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def scale_answer(rng: random.Random, labels: list[str], mean: float) -> str:
    """Draw a 1-5 answer around `mean`; a few people answer "Don't know"."""
    if rng.random() < 0.03:
        return DONT_KNOW
    if rng.random() < 0.02:
        return ""
    return labels[int(clamp(round(rng.gauss(mean, 0.95)), 1, 5)) - 1]


def sentence(rng: random.Random, pool: dict[str, list[str]], weights: dict[str, float]) -> str:
    theme = rng.choices(list(pool), weights=[weights.get(t, 1.0) for t in pool])[0]
    opener = rng.choice(OPENERS)
    body = rng.choice(pool[theme])
    if opener:  # lower-case the first word unless it is an acronym
        body = body if body[1:2].isupper() else body[0].lower() + body[1:]
    return f"{opener}{body}{rng.choice(TAILS)}."


def make_respondent(rng: random.Random, index: int) -> dict[str, str]:
    company = rng.choice(list(COMPANIES))
    size = COMPANIES[company]
    function = rng.choice(FUNCTIONS)
    therapy = rng.choice(THERAPY_AREAS)
    attitude = rng.gauss(0, 0.3)  # some people simply answer more positively

    start = datetime(2026, 9, 7, 9) + timedelta(minutes=rng.randint(0, 60 * 24 * 21))
    duration = int(clamp(rng.gauss(620, 140), 300, 1200))
    row = {
        "StartDate": start.strftime("%Y-%m-%d %H:%M:%S"),
        "EndDate": (start + timedelta(seconds=duration)).strftime("%Y-%m-%d %H:%M:%S"),
        "Status": "IP Address",
        "Progress": "100",
        "Duration (in seconds)": str(duration),
        "Finished": "True",
        "ResponseId": f"R_SIM{index:05d}",
        "Q1": company,
        "Q2": size,
        "Q3": function,
        "Q4": therapy,
    }

    # ---- PLANTED EFFECTS: satisfaction --------------------------------------
    means = {"Q5_1": 3.4, "Q5_2": 3.2, "Q5_3": 3.0, "Q5_4": 3.0, "Q5_5": 3.5}
    if size == "Emerging":
        means["Q5_1"] -= 0.8          # emerging firms: weaker CRM
    if size == "Large":
        means["Q5_3"] += 0.8          # large firms: better analytics support
    if company == "Company C":
        means["Q5_4"] -= 1.1          # one company lags its peers on omnichannel
    # Q5_2 and Q5_5 have no planted difference (they act as controls).
    for code in SATISFACTION_ITEMS:
        row[code] = scale_answer(rng, SATISFACTION, means[code] + attitude)

    agree = {"Q6_1": 3.0, "Q6_2": 3.3, "Q6_3": 2.7}
    if function == "Commercial Analytics":
        agree["Q6_1"] += 0.8          # analytics teams are more positive on AI
    for code in AGREEMENT_ITEMS:
        row[code] = scale_answer(rng, AGREEMENT, agree[code] + attitude)

    # ---- Multi-select: one comma-separated column ---------------------------
    probability = dict(zip(CHANNELS, [0.90, 0.55, 0.75, 0.50, 0.45, 0.40, 0.35]))
    if therapy == "Oncology":
        probability["Medical science liaisons"] = 0.88
    if size == "Large":
        probability["Paid digital media"] = 0.70
    picked = [c for c in CHANNELS if rng.random() < probability[c]] or [CHANNELS[0]]
    row["Q7"] = ",".join(picked)

    # ---- Multi-select: one column per option (the other Qualtrics layout) ---
    base = {"Large": 0.20, "Mid-size": 0.32, "Emerging": 0.55}[size]
    for number, option in enumerate(OUTSOURCED, start=1):
        row[f"Q8_{number}"] = option if rng.random() < base else ""

    # ---- Numeric ------------------------------------------------------------
    field_force = {"Large": 1400, "Mid-size": 450, "Emerging": 120}[size]
    budget = {"Large": 28.0, "Mid-size": 11.0, "Emerging": 3.5}[size]
    digital = {"Large": 42, "Mid-size": 36, "Emerging": 31}[size]
    size_value = max(20, int(rng.gauss(field_force, field_force * 0.22)))
    row["Q9"] = f"{size_value:,}" if rng.random() < 0.15 else str(size_value)
    row["Q10"] = f"{max(0.5, rng.gauss(budget, budget * 0.25)):.1f}"
    row["Q11"] = str(int(clamp(rng.gauss(digital, 11), 5, 90)))
    crm_score = SATISFACTION.index(row["Q5_1"]) + 1 if row["Q5_1"] in SATISFACTION else 3
    row["Q12"] = str(int(clamp(round(rng.gauss(crm_score * 2 - 0.5, 1.4)), 0, 10)))

    # ---- Open text ----------------------------------------------------------
    weights = {"data": 1.3, "access": 1.2, "omnichannel": 1.0, "budget": 0.8, "talent": 0.8}
    if size == "Emerging":
        weights["budget"] = 2.5
    if company == "Company C":
        weights["omnichannel"] = 4.0
    row["Q13"] = sentence(rng, CHALLENGES, weights) if rng.random() < 0.92 else rng.choice(["", "N/A", "none"])
    row["Q14"] = sentence(rng, IMPROVEMENTS, {}) if rng.random() < 0.85 else ""
    return row


def add_mess(rng: random.Random, rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Inject the data-quality problems a real export tends to have."""
    picks = rng.sample(range(len(rows)), 34)
    for i in picks[:9]:        # speeders: finished implausibly fast
        rows[i]["Duration (in seconds)"] = str(rng.randint(45, 140))
    for i in picks[9:19]:      # abandoned early: answers missing after Q4
        rows[i]["Progress"], rows[i]["Finished"] = "25", "False"
        for key in rows[i]:
            if key.startswith("Q") and key not in ("Q1", "Q2", "Q3", "Q4"):
                rows[i][key] = ""
    for i in picks[19:27]:     # straight-liners: same point on every scale item
        for code in SATISFACTION_ITEMS:
            rows[i][code] = SATISFACTION[3]
        for code in AGREEMENT_ITEMS:
            rows[i][code] = AGREEMENT[3]
    duplicates = [dict(rows[i]) for i in picks[27:34]]  # submitted twice

    previews = [make_respondent(rng, 90000 + n) for n in range(4)]
    for row in previews:       # the researcher's own test runs
        row["Status"] = "Survey Preview"

    combined = previews + rows + duplicates
    rng.shuffle(combined)
    return combined


def question_text() -> dict[str, str]:
    text = {
        "StartDate": "Start Date", "EndDate": "End Date", "Status": "Response Type",
        "Progress": "Progress", "Duration (in seconds)": "Duration (in seconds)",
        "Finished": "Finished", "ResponseId": "Response ID",
        "Q1": "Company (anonymised)", "Q2": "Company size tier",
        "Q3": "Your function", "Q4": "Primary therapy area",
        "Q7": "Which channels do you use to engage healthcare professionals? (select all)",
        "Q9": "Approximate field force size (number of representatives)",
        "Q10": "Annual commercial analytics budget (USD millions)",
        "Q11": "Percentage of HCP interactions that are digital",
        "Q12": "How likely are you to recommend your CRM platform? (0-10)",
        "Q13": "What is the biggest challenge facing your commercial organisation?",
        "Q14": "What one improvement would have the most impact?",
    }
    for code, item in SATISFACTION_ITEMS.items():
        text[code] = f"How satisfied are you with each of the following? - {item}"
    for code, item in AGREEMENT_ITEMS.items():
        text[code] = f"How much do you agree with each statement? - {item}"
    for number, option in enumerate(OUTSOURCED, start=1):
        text[f"Q8_{number}"] = f"Which activities do you outsource? - Selected Choice - {option}"
    return text


def main() -> None:
    rng = random.Random(SEED)
    rows = add_mess(rng, [make_respondent(rng, i) for i in range(1, N_RESPONDENTS + 1)])
    columns = list(rows[0])
    text = question_text()

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerow([text[c] for c in columns])
        writer.writerow(['{"ImportId":"%s"}' % c for c in columns])
        writer.writerows([[row[c] for c in columns] for row in rows])
    print(f"Wrote {len(rows)} SIMULATED rows to {OUT}")


if __name__ == "__main__":
    main()
