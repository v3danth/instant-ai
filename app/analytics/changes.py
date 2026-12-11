"""Why a KPI moved between two periods.

The change in the total is split across the values of each category
(region, channel, product). A value matters when it moved differently from
the business as a whole, not merely because it is large.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from app.analytics.columns import DatasetProfile, Role, is_calendar

DEFAULT_PERIOD_DAYS = 28
MAX_CONTRIBUTIONS = 10
# Values of a dimension beyond this many are too granular to read as a cause.
MAX_DIMENSION_VALUES = 200


@dataclass(frozen=True)
class Contribution:
    """One category value's part in the change. `excess` is how far it moved
    beyond what it would have if it had simply followed the total."""

    dimension: str
    value: str
    current: float
    baseline: float
    change: float
    excess: float


@dataclass(frozen=True)
class ChangeReport:
    kpi: str
    period_days: int
    current_start: str
    current_end: str
    current: float
    baseline: float
    change: float
    change_share: float | None
    contributions: list[Contribution]


def contributions(
    current: pd.DataFrame,
    baseline: pd.DataFrame,
    kpi: str,
    dimensions: list[str],
    baseline_weight: float = 1.0,
) -> list[Contribution]:
    """Per-value changes in every dimension, the most out-of-line first.

    `baseline_weight` rescales the baseline when it spans more periods than
    the current window (eight past Mondays against one Monday is 1/8).
    """
    now_total = float(current[kpi].sum())
    before_total = float(baseline[kpi].sum()) * baseline_weight
    growth = now_total / before_total if before_total else 1.0
    found: list[Contribution] = []
    for dimension in dimensions:
        now = current.groupby(current[dimension].astype(str))[kpi].sum()
        before = baseline.groupby(baseline[dimension].astype(str))[kpi].sum() * baseline_weight
        if len(now.index.union(before.index)) > MAX_DIMENSION_VALUES:
            continue
        table = pd.DataFrame({"now": now, "before": before}).fillna(0.0)
        found.extend(
            Contribution(
                dimension=dimension,
                value=str(value),
                current=float(row.now),
                baseline=float(row.before),
                change=float(row.now - row.before),
                excess=float(row.now - row.before * growth),
            )
            for value, row in table.iterrows()
        )
    return sorted(found, key=lambda c: abs(c.excess), reverse=True)[:MAX_CONTRIBUTIONS]


def cause_dimensions(df: pd.DataFrame, profile: DatasetProfile, kpi: str) -> list[str]:
    """Categories that can explain a change over time: all but the KPI and
    columns that merely restate the date."""
    return [c for c in profile.names(Role.CATEGORY) if c != kpi and not is_calendar(df[c])]


def period_days(span_days: int, requested: int | None) -> int:
    """Length of each compared period: as asked, else four weeks, but never
    more than half the history so both periods exist."""
    if requested is not None and requested < 1:
        raise ValueError(f"days must be at least 1, got {requested}")
    if span_days < 2:
        raise ValueError("comparing periods needs at least two days of history")
    return min(requested or DEFAULT_PERIOD_DAYS, span_days // 2)


def period_change(
    df: pd.DataFrame,
    profile: DatasetProfile,
    kpi: str,
    dates: pd.Series,
    days: int | None = None,
) -> ChangeReport:
    """Compare the latest period with the one before it and name the
    category values that account for the difference. `dates` are the rows'
    parsed dates (see `series.parsed_dates`)."""
    if profile.role(kpi) is not Role.MEASURE:
        raise ValueError(f"{kpi!r} is a {profile.role(kpi).value} column; only amounts add up")
    rows = df.assign(**{kpi: pd.to_numeric(df[kpi], errors="coerce")})[dates.notna()]
    dates = dates[dates.notna()]
    end = dates.max()
    length = period_days(int((end - dates.min()).days) + 1, days)
    start = end - pd.Timedelta(days=length - 1)
    previous = start - pd.Timedelta(days=length)
    current = rows[dates >= start]
    baseline = rows[(dates >= previous) & (dates < start)]
    now_total, before_total = float(current[kpi].sum()), float(baseline[kpi].sum())
    dimensions = cause_dimensions(df, profile, kpi)
    return ChangeReport(
        kpi=kpi,
        period_days=length,
        current_start=start.date().isoformat(),
        current_end=end.date().isoformat(),
        current=now_total,
        baseline=before_total,
        change=now_total - before_total,
        change_share=(now_total - before_total) / before_total if before_total else None,
        contributions=contributions(current, baseline, kpi, dimensions),
    )
