"""The analyses the app offers, as one table.

Routes, background tasks, help text and the automatic run are all built
from ANALYSES, so adding an analysis is one entry here.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property

import pandas as pd

from app.analytics.anomalies import THRESHOLD, anomaly_causes, find_anomalies
from app.analytics.changes import cause_dimensions, period_change
from app.analytics.columns import DatasetProfile, Role, profile_dataset
from app.analytics.drivers import DATE_PARTS, DriverReport, explain_kpi
from app.analytics.forecast import forecast_kpi
from app.analytics.narrative import (
    Insight,
    anomaly_insights,
    change_insights,
    driver_insights,
    forecast_insights,
    quality_insights,
    ranked,
    segment_insights,
)
from app.analytics.segments import segment_kpi
from app.analytics.series import Grain, kpi_series, parsed_dates
from app.analytics.storage import jsonable

logger = logging.getLogger(__name__)

DEFAULT_MONTHS = 3
MAX_MONTHS = 36
EXPLAINED_ANOMALIES = 5
AUTO = "auto"


@dataclass(frozen=True)
class Request:
    """What the caller asked for; anything left out is inferred from the data."""

    kpi: str | None = None
    date_column: str | None = None
    other_kpis: tuple[str, ...] = ()
    months: int = DEFAULT_MONTHS
    days: int | None = None
    threshold: float = THRESHOLD


@dataclass(frozen=True)
class Context:
    """One dataset and request, with the costly shared steps (profiling,
    date parsing, the driver model) done once however many analyses use them."""

    df: pd.DataFrame
    request: Request

    @cached_property
    def profile(self) -> DatasetProfile:
        return profile_dataset(self.df)

    @cached_property
    def kpi(self) -> str:
        if self.request.kpi is not None:
            self.profile.role(self.request.kpi)  # raises with the column list when unknown
            return self.request.kpi
        if not self.profile.kpi_candidates:
            raise ValueError("no numeric amount column to use as the KPI; pass 'kpi'")
        return self.profile.kpi_candidates[0]

    @cached_property
    def date_column(self) -> str:
        column = self.request.date_column or self.profile.date_column
        if column is None:
            raise ValueError(
                "this analysis needs a date column and none was found; pass 'date_column'"
            )
        self.profile.role(column)
        return column

    @cached_property
    def dates(self) -> pd.Series:
        return parsed_dates(self.df[self.date_column])

    @cached_property
    def series(self) -> tuple[pd.Series, Grain]:
        role = self.profile.role(self.kpi)
        return kpi_series(self.df[self.kpi], self.dates, role)

    @cached_property
    def drivers(self) -> DriverReport:
        return explain_kpi(self.df, self.profile, self.kpi, self.request.other_kpis)


@dataclass(frozen=True)
class Analysis:
    name: str
    summary: str
    run: Callable[[Context], dict[str, object]]


def whole_number(body: Mapping[str, object], key: str, default: int | None) -> int | None:
    value = body.get(key, default)
    if value is None or (isinstance(value, int) and not isinstance(value, bool)):
        return value
    raise ValueError(f"{key!r} must be a whole number, got {value!r}")


def request_from(body: Mapping[str, object]) -> Request:
    """Validate a request body, saying what was wrong and what is allowed."""
    for key in ("kpi", "date_column"):
        if not isinstance(body.get(key), str | None):
            raise ValueError(f"{key!r} must be a column name, got {body[key]!r}")
    kpi_list = body.get("kpi_list") or []
    if not isinstance(kpi_list, list) or not all(isinstance(k, str) for k in kpi_list):
        raise ValueError(f"'kpi_list' must be a list of column names, got {kpi_list!r}")
    months = whole_number(body, "no_of_months", DEFAULT_MONTHS)
    if months is None or not 1 <= months <= MAX_MONTHS:
        raise ValueError(f"'no_of_months' must be between 1 and {MAX_MONTHS}, got {months}")
    threshold = body.get("threshold", THRESHOLD)
    if isinstance(threshold, bool) or not isinstance(threshold, int | float) or threshold <= 0:
        raise ValueError(f"'threshold' must be a positive number, got {threshold!r}")
    kpi, date = body.get("kpi"), body.get("date_column")
    return Request(
        kpi=kpi if isinstance(kpi, str) else None,
        date_column=date if isinstance(date, str) else None,
        other_kpis=tuple(kpi_list),
        months=months,
        days=whole_number(body, "days", None),
        threshold=float(threshold),
    )


def run_profile(context: Context) -> dict[str, object]:
    return {"profile": context.profile}


def run_drivers(context: Context) -> dict[str, object]:
    return {"drivers": context.drivers, "insights": driver_insights(context.drivers)}


def run_forecast(context: Context) -> dict[str, object]:
    series, grain = context.series
    forecast = forecast_kpi(series, grain, context.request.months)
    return {"forecast": forecast, "insights": forecast_insights(forecast)}


def run_anomalies(context: Context) -> dict[str, object]:
    series, grain = context.series
    kpi, df = context.kpi, context.df
    anomalies = find_anomalies(series, grain, context.request.threshold)
    is_amount = context.profile.role(kpi) is Role.MEASURE
    dimensions = cause_dimensions(df, context.profile, kpi) if is_amount else []
    causes = {
        a.date: anomaly_causes(df, context.dates, kpi, dimensions, a, grain)
        for a in anomalies[:EXPLAINED_ANOMALIES]
    }
    return {
        "kpi": kpi,
        "grain": grain.name,
        "anomalies": anomalies,
        "causes": causes,
        "insights": anomaly_insights(kpi, anomalies, causes),
    }


def run_changes(context: Context) -> dict[str, object]:
    report = period_change(
        context.df, context.profile, context.kpi, context.dates, context.request.days
    )
    return {"change": report, "insights": change_insights(report)}


def segment_features(report: DriverReport) -> list[str]:
    """Columns to group rows on: the reliable drivers of the KPI, since a
    segment built on columns that do not move the KPI says nothing about it."""
    derived = tuple(f" ({part})" for part in DATE_PARTS)
    return [d.feature for d in report.drivers if d.reliable and not d.feature.endswith(derived)]


def run_segments(context: Context) -> dict[str, object]:
    features = segment_features(context.drivers)
    segmentation = segment_kpi(context.df, context.profile, context.kpi, features)
    return {"segments": segmentation, "insights": segment_insights(segmentation)}


def run_auto(context: Context) -> dict[str, object]:
    """Every analysis the data supports, merged into one ranked list of
    findings. One that cannot run (no date column, too few rows) is recorded
    under `skipped` with its reason; the rest still report."""
    profile = context.profile
    result: dict[str, object] = {
        "kpi": context.kpi,
        "date_column": context.request.date_column or profile.date_column,
        "profile": profile,
    }
    insights: list[Insight] = quality_insights(profile)
    skipped: dict[str, str] = {}
    for name, analysis in ANALYSES.items():
        if name in (AUTO, "profile"):
            continue
        try:
            found = analysis.run(context)
        except ValueError as error:
            logger.info("auto analysis skipped %s: %s", name, error)
            skipped[name] = str(error)
            continue
        step_insights = found.pop("insights", [])
        if isinstance(step_insights, list):
            insights.extend(step_insights)
        result[name] = found
    return {**result, "skipped": skipped, "insights": ranked(insights)}


ANALYSES: dict[str, Analysis] = {
    a.name: a
    for a in (
        Analysis("profile", "Column roles, summaries and data-quality warnings", run_profile),
        Analysis("drivers", "What moves the KPI, how strongly and in which direction", run_drivers),
        Analysis("forecast", "Backtested KPI forecast with a likely range", run_forecast),
        Analysis("anomalies", "Unusual periods and the categories behind them", run_anomalies),
        Analysis("changes", "Latest period against the previous one, and why", run_changes),
        Analysis("segments", "Groups of rows described in words and sized by KPI", run_segments),
        Analysis(AUTO, "Everything above in one run, as ranked findings", run_auto),
    )
}


def run_analysis(kind: str, df: pd.DataFrame, body: Mapping[str, object]) -> dict[str, object]:
    """Run one analysis and return its result as plain JSON types."""
    try:
        analysis = ANALYSES[kind]
    except KeyError:
        raise ValueError(f"unknown analysis {kind!r}; choose from {tuple(ANALYSES)}") from None
    result = jsonable(analysis.run(Context(df, request_from(body))))
    assert isinstance(result, dict)
    return result
