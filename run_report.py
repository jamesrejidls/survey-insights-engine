"""Make the PowerPoint and Excel reports from the command line.

Example:
    python run_report.py data/simulated_pharma_benchmark.csv --focal "Company C"
"""

from __future__ import annotations

import argparse
from pathlib import Path

from survey_engine.loader import load_survey
from survey_engine.pipeline import AUTO, Config, run
from survey_engine.report_excel import build_excel
from survey_engine.report_pptx import build_pptx


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn a survey export into reports.")
    parser.add_argument("file", type=Path, help="CSV or XLSX survey export")
    parser.add_argument("--segment", default=AUTO, help="question code to compare by, e.g. Q2")
    parser.add_argument("--focal", help="company to benchmark against its peers")
    parser.add_argument("--peer-group", help="question code that limits peers, e.g. Q2")
    parser.add_argument("--gemini", action="store_true", help="use Gemini for open-text answers")
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="output folder")
    args = parser.parse_args()

    analysis = run(load_survey(args.file), Config(
        segment=args.segment, focal=args.focal, peer_group=args.peer_group, use_gemini=args.gemini))
    args.out.mkdir(parents=True, exist_ok=True)
    for suffix, build in ((".pptx", build_pptx), (".xlsx", build_excel)):
        path = args.out / f"{analysis.name}_report{suffix}"
        path.write_bytes(build(analysis))
        print("Wrote", path)
    for text in analysis.texts:
        if text.note:
            print(text.note)


if __name__ == "__main__":
    main()
