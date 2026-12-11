"""KPI time series at the grain the data supports.

Order-level rows become one value per day, week or month. Forecasting daily
when the data only has one row a month would model the gaps, not the KPI.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from app.analytics.columns import Role

DAYS_PER_MONTH = 30.4375
# Below this share of periods with any data the series is mostly gaps, and a
# model would learn the gaps; shops closed at weekends still pass at 5/7.
MIN_FILLED_SHARE = 0.6


@dataclass(frozen=True)
class Grain:
    """A reporting period: its pandas frequency, the short cycle that repeats
    inside it (7 days in a week), how many periods make a year or a month, and
    how many count as "recently" (about four weeks, or a quarter of months)."""

    name: str
    freq: str
    season: int
    year: float
    month: float
    recent: int


# Ordered finest first; the first grain with data in most of its periods wins.
GRAINS = (
    Grain("day", "D", season=7, year=365.25, month=DAYS_PER_MONTH, recent=28),
    Grain("week", "W", season=1, year=52.18, month=DAYS_PER_MONTH / 7, recent=4),
    Grain("month", "MS", season=12, year=12, month=1, recent=3),
)

# Amounts add up over a period; a rate (discount, conversion) is averaged.
AGGREGATIONS = {Role.MEASURE: "sum", Role.RATE: "mean"}


def parsed_dates(values: pd.Series) -> pd.Series:
    """Dates as midnight timestamps; unparseable entries become NaT."""
    return pd.to_datetime(values, errors="coerce", format="mixed").dt.normalize()


def grain_for(dates: pd.Series) -> Grain:
    """The finest grain at which most periods hold data."""
    present = pd.Series(1, index=pd.DatetimeIndex(dates.dropna()))
    if present.index.nunique() < 2:
        raise ValueError("a time series needs at least two distinct dates")
    for grain in GRAINS:
        filled = present.resample(grain.freq).size() > 0
        if filled.mean() >= MIN_FILLED_SHARE:
            return grain
    return GRAINS[-1]


def kpi_series(values: pd.Series, dates: pd.Series, role: Role) -> tuple[pd.Series, Grain]:
    """One KPI value per period with no gaps, and the grain it was built at.
    `dates` are the rows' parsed dates (see `parsed_dates`)."""
    try:
        how = AGGREGATIONS[role]
    except KeyError:
        allowed = [r.value for r in AGGREGATIONS]
        raise ValueError(
            f"{values.name!r} is a {role.value} column; a KPI must be one of {allowed}"
        ) from None
    grain = grain_for(dates)
    numbers = pd.to_numeric(values, errors="coerce")
    series = numbers.groupby(dates).agg(how).resample(grain.freq).agg(how)
    # An empty period sold nothing; a rate has no value there, so carry the last one.
    filled = series.fillna(0.0) if how == "sum" else series.ffill().bfill()
    return filled.astype(float).rename(str(values.name)), grain
