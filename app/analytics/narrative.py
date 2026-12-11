"""Analysis results as ranked plain-language findings.

A dashboard of tables leaves the reading to the user. Each builder here
turns one result into sentences with the numbers that back them and an
importance, so the most consequential finding can be shown first.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.analytics.anomalies import Anomaly
from app.analytics.changes import ChangeReport, Contribution
from app.analytics.columns import DatasetProfile
from app.analytics.drivers import MIN_EXPLAINED, Driver, DriverReport
from app.analytics.forecast import Forecast
from app.analytics.segments import Segmentation

UNITS = ((1e9, "B"), (1e6, "M"), (1e3, "k"))
MAX_DRIVER_INSIGHTS = 3
# A driver below this share of the explanation is real but not worth a headline.
MIN_DRIVER_SHARE = 0.05
MAX_ANOMALY_INSIGHTS = 3
CAUSES_PER_INSIGHT = 2
# Robust z-score at which an anomaly counts as fully important.
ANOMALY_FULL_SCORE = 10.0
# A period change of this share or more counts as fully important.
CHANGE_FULL_SHARE = 0.3
# A segment is notable when its KPI share differs from its row share by this much.
MIN_SEGMENT_SKEW = 0.1
QUALITY_IMPORTANCE = 0.3
UNEXPLAINED_IMPORTANCE = 0.5


@dataclass(frozen=True)
class Insight:
    kind: str
    title: str
    detail: str
    importance: float


def compact(value: float) -> str:
    """Short human number: 1234567 -> 1.23M, 0.0812 -> 0.0812."""
    for size, suffix in UNITS:
        if abs(value) >= size:
            return f"{value / size:.3g}{suffix}"
    return f"{value:.3g}"


def percent(share: float) -> str:
    return f"{share:+.0%}"


def forecast_insights(forecast: Forecast) -> list[Insight]:
    """Expected total, its range and how far the backtest says to trust it."""
    months = [m for m in forecast.monthly if m.complete] or forecast.monthly
    total = sum(m.value for m in months)
    low, high = sum(m.lower for m in months), sum(m.upper for m in months)
    error = forecast.scores["ensemble"]
    span = f"{months[0].month} to {months[-1].month}" if len(months) > 1 else months[0].month
    return [
        Insight(
            kind="forecast",
            title=f"{forecast.kpi} is forecast at {compact(total)} for {span}",
            detail=(
                f"Likely range {compact(low)} to {compact(high)}. On past data this forecast "
                f"missed monthly totals by {error:.0f}% on average, "
                f"{forecast.skill_vs_baseline:.0%} better than assuming the recent average continues."
            ),
            importance=0.8,
        )
    ]


def driver_sentence(driver: Driver, kpi: str) -> str:
    size = compact(abs(driver.effect))
    if driver.direction == "varies":
        return f"{kpi} is highest for {driver.high} and lowest for {driver.low}, a gap of {size} per row."
    if driver.direction == "mixed":
        return f"The effect is not one-directional: {kpi} swings by up to {size} per row across its range."
    verb = "raises" if driver.direction == "up" else "lowers"
    return f"Going from {driver.low} to {driver.high} {verb} {kpi} by {size} per row."


def driver_insights(report: DriverReport) -> list[Insight]:
    """The strongest reliable drivers, or a plain statement that there are none."""
    if report.explained < MIN_EXPLAINED:
        return [
            Insight(
                kind="drivers",
                title=f"The other columns do not explain {report.kpi}",
                detail=(
                    "A model trained on them predicts unseen rows no better than the average, "
                    "so any ranking of drivers would be noise."
                ),
                importance=UNEXPLAINED_IMPORTANCE,
            )
        ]
    notable = [d for d in report.drivers if d.reliable and d.share >= MIN_DRIVER_SHARE]
    reliable = notable[:MAX_DRIVER_INSIGHTS]
    return [
        Insight(
            kind="drivers",
            title=f"{d.feature} accounts for {d.share:.0%} of what explains {report.kpi}",
            detail=(
                f"{driver_sentence(d, report.kpi)} Together the columns explain "
                f"{report.explained:.0%} of the variation in {report.kpi} on unseen rows."
            ),
            importance=d.share * report.explained,
        )
        for d in reliable
    ]


def cause_phrase(cause: Contribution) -> str:
    side = "above" if cause.change > 0 else "below"
    return (
        f"{cause.dimension} {cause.value} was {compact(abs(cause.change))} {side} its usual level"
    )


def anomaly_insights(
    kpi: str, anomalies: list[Anomaly], causes: dict[str, list[Contribution]]
) -> list[Insight]:
    """The most extreme unusual periods, each with what stood out inside it."""
    found = []
    for anomaly in anomalies[:MAX_ANOMALY_INSIGHTS]:
        gap = anomaly.actual / anomaly.expected - 1 if anomaly.expected else 0.0
        top = causes.get(anomaly.date, [])[:CAUSES_PER_INSIGHT]
        reason = "; ".join(cause_phrase(c) for c in top)
        found.append(
            Insight(
                kind="anomaly",
                title=(
                    f"{kpi} {anomaly.direction} on {anomaly.date}: {compact(anomaly.actual)} "
                    f"against an expected {compact(anomaly.expected)} ({percent(gap)})"
                ),
                detail=f"Largest contributors: {reason}."
                if reason
                else "No single category stands out.",
                importance=min(abs(anomaly.score) / ANOMALY_FULL_SCORE, 1.0),
            )
        )
    return found


def change_phrase(cause: Contribution) -> str:
    verb = "rose" if cause.change > 0 else "fell"
    side = "above" if cause.excess > 0 else "below"
    return (
        f"{cause.dimension} {cause.value} {verb} by {compact(abs(cause.change))}, "
        f"{compact(abs(cause.excess))} {side} where the overall trend would put it"
    )


def change_insights(report: ChangeReport) -> list[Insight]:
    """Latest period against the one before, and where the difference sits."""
    if report.change_share is None:
        return []
    direction = "up" if report.change > 0 else "down"
    top = "; ".join(change_phrase(c) for c in report.contributions[:CAUSES_PER_INSIGHT])
    return [
        Insight(
            kind="change",
            title=(
                f"{report.kpi} is {direction} {abs(report.change_share):.0%} over the last "
                f"{report.period_days} days ({compact(report.current)} vs {compact(report.baseline)})"
            ),
            detail=f"What moved differently from the rest: {top}." if top else "",
            importance=min(abs(report.change_share) / CHANGE_FULL_SHARE, 1.0),
        )
    ]


def segment_insights(segmentation: Segmentation) -> list[Insight]:
    """Segments whose share of the KPI is out of line with their size."""
    return [
        Insight(
            kind="segment",
            title=(
                f"The '{s.name}' segment is {s.row_share:.0%} of rows "
                f"but {s.kpi_share:.0%} of {segmentation.kpi}"
            ),
            detail=(
                f"{s.rows} rows averaging {compact(s.kpi_mean)} each, "
                f"{s.lift:.1f}x the overall average."
            ),
            importance=min(abs(s.kpi_share - s.row_share) * 2, 1.0),
        )
        for s in segmentation.segments
        if abs(s.kpi_share - s.row_share) >= MIN_SEGMENT_SKEW
    ]


def quality_insights(profile: DatasetProfile) -> list[Insight]:
    return [
        Insight("data_quality", warning, "", QUALITY_IMPORTANCE) for warning in profile.warnings
    ]


def ranked(insights: list[Insight]) -> list[Insight]:
    """Most important first; ties keep the order they were found in."""
    return sorted(insights, key=lambda insight: insight.importance, reverse=True)
