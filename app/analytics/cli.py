"""Command line for the analyses: run one on a CSV without the web app."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from app.analytics.catalog import ANALYSES, AUTO, DEFAULT_MONTHS, run_analysis
from app.analytics.storage import read_dataset

logger = logging.getLogger(__name__)


def as_json(result: dict[str, object]) -> str:
    return json.dumps(result, indent=2, allow_nan=False)


def as_text(result: dict[str, object]) -> str:
    """The findings as numbered sentences, most important first."""
    insights = result.get("insights")
    if not isinstance(insights, list) or not insights:
        return "No findings. Use --format json to see the full result."
    lines = []
    for number, insight in enumerate(insights, start=1):
        lines.append(f"{number}. [{insight['kind']}] {insight['title']}")
        if insight["detail"]:
            lines.append(f"   {insight['detail']}")
    return "\n".join(lines)


FORMATS: dict[str, Callable[[dict[str, object]], str]] = {"text": as_text, "json": as_json}


def build_parser() -> argparse.ArgumentParser:
    analyses = "\n".join(f"  {a.name:10s} {a.summary}" for a in ANALYSES.values())
    parser = argparse.ArgumentParser(
        prog="python -m app.analytics",
        description="Analyse a CSV around a KPI: drivers, forecast, anomalies, changes, segments.",
        epilog=(
            f"analyses:\n{analyses}\n\nexamples:\n"
            "  python -m app.analytics sales.csv\n"
            "  python -m app.analytics sales.csv --analysis forecast --kpi Revenue --months 6\n"
            "  python -m app.analytics sales.csv --format json > result.json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("csv", nargs="?", type=Path, help="dataset to analyse")
    parser.add_argument("--analysis", choices=tuple(ANALYSES), default=AUTO)
    parser.add_argument("--kpi", help="outcome column (default: inferred from column names)")
    parser.add_argument("--date-column", help="timeline column (default: inferred)")
    parser.add_argument(
        "--other-kpi",
        action="append",
        default=[],
        help="another outcome column to keep out of the drivers; repeatable",
    )
    parser.add_argument("--months", type=int, default=DEFAULT_MONTHS, help="forecast horizon")
    parser.add_argument("--format", choices=tuple(FORMATS), default="text")
    parser.add_argument("--verbose", action="store_true", help="log progress to standard error")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; returns the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.csv is None:
        parser.print_help()
        return 0
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, stream=sys.stderr)
    for noisy in ("cmdstanpy", "prophet"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    body = {
        "kpi": args.kpi,
        "date_column": args.date_column,
        "kpi_list": args.other_kpi,
        "no_of_months": args.months,
    }
    try:
        result = run_analysis(args.analysis, read_dataset(args.csv), body)
    except (ValueError, OSError) as error:
        logger.error("%s", error)
        return 1
    sys.stdout.write(FORMATS[args.format](result) + "\n")
    return 0
