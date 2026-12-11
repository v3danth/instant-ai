"""Unusual periods in a KPI series.

Each period is compared with what the same point in the cycle looked like
over the previous weeks (the last eight Mondays for a Monday), so a normal
quiet Sunday is not flagged and a slow trend does not hide a real spike.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.analytics.changes import Contribution, contributions
from app.analytics.series import Grain

# Cycles of history behind each expectation, and the fewest that will do.
LOOKBACK_CYCLES = 8
MIN_CYCLES = 4
# Robust z-score cut-off. The textbook 3.5 gave about one false alarm per
# clean year of daily data here, because the expectation and the noise scale
# are themselves estimated from few points; 4.0 cut that to 0.4 for three
# points of recall (evals/analytics_eval.py).
THRESHOLD = 4.0
# Scales MAD to a standard deviation for normally distributed noise.
MAD_TO_SIGMA = 1.4826
# Noise never counts as smaller than this share of the expected value, so a
# very steady series does not flag every small wobble.
MIN_NOISE_SHARE = 0.02
MAX_REPORTED = 20
# A category value is named as a cause only when it moved beyond the total by at
# least this share of the gap between actual and expected.
MIN_CAUSE_SHARE = 0.1


@dataclass(frozen=True)
class Anomaly:
    date: str
    actual: float
    expected: float
    score: float
    direction: str


def expected_values(series: pd.Series, grain: Grain) -> pd.Series:
    """Median of the same cycle position over the previous cycles, excluding
    the period itself so a spike cannot vouch for its own normality."""
    position = np.arange(len(series)) % grain.season
    past = series.groupby(position).transform(
        lambda s: s.shift(1).rolling(LOOKBACK_CYCLES, min_periods=MIN_CYCLES).median()
    )
    return past.rename("expected")


def surprise(series: pd.Series, expected: pd.Series, grain: Grain) -> pd.Series:
    """Robust z-score of each period's deviation from its expectation.

    A trailing expectation lags a growing series, so the usual recent
    deviation (rolling median) is removed first; what remains is divided by
    the usual size of deviations (rolling MAD), floored at a small share of
    the expected value.
    """
    window, enough = LOOKBACK_CYCLES * grain.season, MIN_CYCLES * grain.season
    residual = series - expected
    usual = residual.shift(1).rolling(window, min_periods=enough).median()
    spread = (residual - usual).abs().shift(1).rolling(window, min_periods=enough).median()
    scale = (spread * MAD_TO_SIGMA).clip(lower=expected.abs() * MIN_NOISE_SHARE)
    return (residual - usual) / scale.replace(0, np.nan)


def anomaly_scores(series: pd.Series, grain: Grain) -> pd.DataFrame:
    """Actual, expected and robust z-score for every period."""
    expected = expected_values(series, grain)
    score = surprise(series, expected, grain)
    return pd.DataFrame({"actual": series, "expected": expected, "score": score})


def find_anomalies(series: pd.Series, grain: Grain, threshold: float = THRESHOLD) -> list[Anomaly]:
    """Periods far from their expected value, most extreme first."""
    if threshold <= 0:
        raise ValueError(f"threshold must be positive, got {threshold}")
    scored = anomaly_scores(series, grain).dropna()
    flagged = scored[scored["score"].abs() >= threshold]
    ordered = flagged.reindex(flagged["score"].abs().sort_values(ascending=False).index)
    top = ordered.head(MAX_REPORTED)
    rows = zip(
        pd.DatetimeIndex(top.index),
        top["actual"].to_numpy(dtype=float),
        top["expected"].to_numpy(dtype=float),
        top["score"].to_numpy(dtype=float),
        strict=True,
    )
    return [
        Anomaly(
            date=date.date().isoformat(),
            actual=float(actual),
            expected=float(expected),
            score=float(score),
            direction="spike" if score > 0 else "drop",
        )
        for date, actual, expected, score in rows
    ]


def period_of(date: str, grain: Grain) -> pd.Period:
    return pd.Period(date, freq=grain.freq)


def anomaly_causes(
    df: pd.DataFrame,
    dates: pd.Series,
    kpi: str,
    dimensions: list[str],
    anomaly: Anomaly,
    grain: Grain,
) -> list[Contribution]:
    """Category values that account for an anomaly: the anomalous period
    against the average of the same cycle position in the previous cycles."""
    period = period_of(anomaly.date, grain)
    periods = dates.dt.to_period(grain.freq)
    earlier = [period - grain.season * k for k in range(1, LOOKBACK_CYCLES + 1)]
    earlier = [p for p in earlier if p >= periods.min()]
    if not earlier:
        return []
    rows = df.assign(**{kpi: pd.to_numeric(df[kpi], errors="coerce")})
    gap = anomaly.actual - anomaly.expected
    found = contributions(
        rows[periods == period],
        rows[periods.isin(earlier)],
        kpi,
        dimensions,
        baseline_weight=1 / len(earlier),
    )
    # A cause moved further than the total did, in the anomaly's direction:
    # a value that only kept pace with the total explains nothing.
    return [c for c in found if c.excess * gap > 0 and abs(c.excess) >= MIN_CAUSE_SHARE * abs(gap)]
