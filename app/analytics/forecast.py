"""Forecast a KPI with the models that backtest best on its own history.

No single forecaster wins on every dataset, so each candidate is scored on
held-out stretches of the series and the final forecast averages them by
how well they did. The backtest errors also size the prediction interval,
so the band reflects how wrong the forecast has actually been.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset
from sklearn.linear_model import PoissonRegressor

from app.analytics.series import Grain

logger = logging.getLogger(__name__)

Forecaster = Callable[[pd.Series, int, Grain], np.ndarray]

BASELINE = "recent_mean"
ENSEMBLE = "ensemble"
# Weight falls with the fourth power of backtest error; errors under MIN_SCORE
# percent are treated as equal so one lucky fold cannot take all the weight.
WEIGHT_POWER = 4
MIN_SCORE = 0.5
MAX_FOLDS = 3
MIN_TRAIN_PERIODS = 14
RECENT_CYCLES = 4
YEARLY_HARMONICS = 3
# A yearly shape can be learned once every part of the year has been seen.
MIN_YEARS_FOR_YEARLY = 1.0
# Trend is carried forward at most this fraction of a year, then flattens:
# a straight line extended for months is the usual way a forecast goes wrong.
TREND_REACH_YEARS = 0.5
GLM_PENALTY = 1e-3
GLM_MAX_ITER = 300
INTERVAL = (0.1, 0.9)
# z-score of the interval's upper bound, for totals with too few errors to rank.
INTERVAL_Z = 1.2816
HISTORY_POINTS = 400
MIN_ERRORS_FOR_QUANTILES = 10


@dataclass(frozen=True)
class Point:
    date: str
    value: float
    lower: float | None = None
    upper: float | None = None


@dataclass(frozen=True)
class MonthTotal:
    month: str
    value: float
    lower: float
    upper: float
    complete: bool


@dataclass(frozen=True)
class Forecast:
    kpi: str
    grain: str
    model: str
    weights: dict[str, float]
    scores: dict[str, float]
    skill_vs_baseline: float
    history: list[Point]
    forecast: list[Point]
    monthly: list[MonthTotal]


def wape(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Total absolute error as a percentage of the total actual."""
    total = float(np.abs(actual).sum())
    if total == 0:
        return float("inf")
    return float(np.abs(predicted - actual).sum() / total * 100)


def recent_mean(history: pd.Series, horizon: int, grain: Grain) -> np.ndarray:
    """Flat line at the recent average: the forecast any model must beat."""
    return np.full(horizon, history.tail(grain.recent).mean())


def seasonal_naive(history: pd.Series, horizon: int, grain: Grain) -> np.ndarray:
    """Each step repeats the average of its last few counterparts in the
    cycle (the last four Mondays for a Monday)."""
    values = history.to_numpy()
    if len(values) < grain.season:
        return recent_mean(history, horizon, grain)
    start = len(values)
    return np.array(
        [
            values[(start + k) % grain.season :: grain.season][-RECENT_CYCLES:].mean()
            for k in range(horizon)
        ]
    )


def year_ago(history: pd.Series, horizon: int, grain: Grain) -> np.ndarray:
    """The same periods one year back, scaled by how much the recent level
    has grown on the same stretch a year earlier."""
    year = round(grain.year)
    window = grain.recent
    values = history.to_numpy()
    if len(values) < year + window or horizon > year:
        return seasonal_naive(history, horizon, grain)
    before = values[-year - window : -year].mean()
    growth = values[-window:].mean() / before if before > 0 else 1.0
    return values[len(values) - year : len(values) - year + horizon] * growth


def future_index(history: pd.Series, horizon: int, grain: Grain) -> pd.DatetimeIndex:
    return pd.date_range(history.index[-1], periods=horizon + 1, freq=grain.freq)[1:]


def damped_steps(horizon: int, grain: Grain) -> np.ndarray:
    """Steps ahead on the trend axis, saturating at TREND_REACH_YEARS."""
    reach = TREND_REACH_YEARS * grain.year
    return reach * (1 - np.exp(-np.arange(1, horizon + 1) / reach))


def calendar_features(index: pd.DatetimeIndex, grain: Grain, with_yearly: bool) -> np.ndarray:
    """Cycle-position dummies plus smooth yearly waves, one row per period."""
    columns: list[np.ndarray] = []
    if grain.name == "day":
        columns.append(np.eye(7)[index.dayofweek])
    if grain.name == "month" and with_yearly:
        columns.append(np.eye(12)[index.month - 1])
    elif with_yearly:
        angle = 2 * np.pi * index.dayofyear.to_numpy() / 365.25
        waves = [f(k * angle) for k in range(1, YEARLY_HARMONICS + 1) for f in (np.sin, np.cos)]
        columns.append(np.column_stack(waves))
    return np.hstack(columns) if columns else np.empty((len(index), 0))


def seasonal_trend(history: pd.Series, horizon: int, grain: Grain) -> np.ndarray:
    """Poisson regression of the KPI on trend, weekday and yearly waves: fast,
    multiplicative like most business seasonality, and unlike a fit on logs
    it keeps totals right when some periods are zero."""
    periods = len(history)
    with_yearly = periods >= MIN_YEARS_FOR_YEARLY * grain.year
    ahead = future_index(history, horizon, grain)
    trend = np.arange(periods) / periods
    trend_ahead = (periods - 1 + damped_steps(horizon, grain)) / periods
    train = np.column_stack(
        [trend, calendar_features(pd.DatetimeIndex(history.index), grain, with_yearly)]
    )
    future = np.column_stack([trend_ahead, calendar_features(ahead, grain, with_yearly)])
    observed = history.clip(lower=0).to_numpy()
    scale = observed.mean()
    if scale == 0:
        return np.zeros(horizon)
    model = PoissonRegressor(alpha=GLM_PENALTY, max_iter=GLM_MAX_ITER).fit(train, observed / scale)
    return model.predict(future) * scale


def prophet(history: pd.Series, horizon: int, grain: Grain) -> np.ndarray:
    """The app's Prophet configuration, kept as one candidate among several."""
    from prophet import Prophet

    from app.ml_models.time_series import PROPHET_CONFIG

    settings = {
        **PROPHET_CONFIG,
        "weekly_seasonality": grain.name == "day",
        "yearly_seasonality": len(history) >= MIN_YEARS_FOR_YEARLY * grain.year,
    }
    model = Prophet(**settings).fit(pd.DataFrame({"ds": history.index, "y": history.to_numpy()}))
    future = pd.DataFrame({"ds": future_index(history, horizon, grain)})
    return model.predict(future)["yhat"].clip(lower=0).to_numpy()


FORECASTERS: dict[str, Forecaster] = {
    BASELINE: recent_mean,
    "seasonal_naive": seasonal_naive,
    "year_ago": year_ago,
    "seasonal_trend": seasonal_trend,
    "prophet": prophet,
}


def backtest_cutoffs(periods: int, horizon: int) -> tuple[list[int], int]:
    """Training lengths to test from and the horizon tested at each.

    The tested horizon shrinks for short series so at least one fold fits;
    scoring a 90-day forecast needs more than 90 days to learn from.
    """
    tested = max(1, min(horizon, periods // 4))
    floor = max(2 * tested, MIN_TRAIN_PERIODS)
    cutoffs = [periods - tested * fold for fold in range(MAX_FOLDS, 0, -1)]
    cutoffs = [c for c in cutoffs if c >= floor]
    if not cutoffs:
        needed = floor + tested
        raise ValueError(f"forecasting needs at least {needed} periods of history, got {periods}")
    return cutoffs, tested


def fold_predictions(
    series: pd.Series, grain: Grain, cutoffs: list[int], tested: int, names: tuple[str, ...]
) -> dict[str, list[np.ndarray]]:
    """Each candidate's forecast for each held-out stretch."""
    return {
        name: [FORECASTERS[name](series.iloc[:cut], tested, grain) for cut in cutoffs]
        for name in names
    }


def block_sums(values: np.ndarray, block: int) -> np.ndarray:
    """Totals over consecutive blocks; a trailing partial block is kept."""
    return np.add.reduceat(values, np.arange(0, len(values), block))


def fold_score(predicted: list[np.ndarray], actual: list[np.ndarray], block: int) -> float:
    """Fold error on month-sized totals, later folds counting more.

    Day-level error is mostly noise no model can predict, and it hides which
    model gets the level and season right. Later folds train on nearly as
    much history as the real forecast will, so they say more about it.
    """
    folds = zip(predicted, actual, strict=True)
    errors = [wape(block_sums(p, block), block_sums(a, block)) for p, a in folds]
    return float(np.average(errors, weights=np.arange(1, len(errors) + 1) ** 2))


def ensemble_weights(scores: dict[str, float]) -> dict[str, float]:
    """Share of the final forecast each candidate gets: steeply more for a
    lower backtest error, so a clear winner dominates and near-ties average
    out. On real series this beat picking the single best, whose backtest
    lead is often luck."""
    strength = {name: max(score, MIN_SCORE) ** -WEIGHT_POWER for name, score in scores.items()}
    total = sum(strength.values())
    return {name: value / total for name, value in strength.items()}


def weighted(forecasts: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    return np.sum([weights[name] * forecasts[name] for name in weights], axis=0)


def relative_errors(
    predicted: list[np.ndarray], actual: list[np.ndarray], block: int
) -> np.ndarray:
    """(actual - forecast) / forecast over blocks of `block` periods, pooled
    across folds; block sums show how totals miss, which is less than days do."""
    errors: list[float] = []
    for p, a in zip(predicted, actual, strict=True):
        whole = len(p) // block * block
        if whole == 0:
            continue
        p_sum = p[:whole].reshape(-1, block).sum(axis=1)
        a_sum = a[:whole].reshape(-1, block).sum(axis=1)
        errors.extend((a_sum[p_sum > 0] - p_sum[p_sum > 0]) / p_sum[p_sum > 0])
    return np.array(errors)


def interval(errors: np.ndarray, fallback: np.ndarray, block: int) -> tuple[float, float]:
    """Multipliers for the lower and upper bound of an 80% band.

    With enough errors their own quantiles are used. With a few, a normal
    band of their size. With none (the backtest was shorter than one block),
    the per-period `fallback` errors are narrowed as independent errors
    average out over a block.
    """
    if len(errors) >= MIN_ERRORS_FOR_QUANTILES:
        low, high = np.quantile(errors, INTERVAL)
    else:
        if len(errors):
            spread = float(np.sqrt(np.mean(errors**2)))
        elif len(fallback):
            spread = float(np.sqrt(np.mean(fallback**2) / block))
        else:
            spread = 0.0
        low, high = -INTERVAL_Z * spread, INTERVAL_Z * spread
    return max(1 + float(low), 0.0), 1 + float(high)


def month_totals(values: pd.Series, band: tuple[float, float], grain: Grain) -> list[MonthTotal]:
    """Forecast summed by calendar month; a month the forecast only partly
    covers is marked so it is not read as a full month."""
    index = pd.DatetimeIndex(values.index)
    step = to_offset(grain.freq)
    totals = []
    for month, total in values.groupby(index.to_period("M")).sum().items():
        inside = index[index.to_period("M") == month]
        starts_month = (inside[0] - step).to_period("M") != month
        ends_month = (inside[-1] + step).to_period("M") != month
        totals.append(
            MonthTotal(
                month=str(month),
                value=float(total),
                lower=float(total * band[0]),
                upper=float(total * band[1]),
                complete=bool(starts_month and ends_month),
            )
        )
    return totals


def points(values: pd.Series, band: tuple[float, float] | None = None) -> list[Point]:
    dated = zip(pd.DatetimeIndex(values.index), values.to_numpy(), strict=True)
    if band is None:
        return [Point(d.date().isoformat(), float(v)) for d, v in dated]
    return [
        Point(d.date().isoformat(), float(v), float(v * band[0]), float(v * band[1]))
        for d, v in dated
    ]


def forecast_kpi(
    series: pd.Series,
    grain: Grain,
    months: int,
    candidates: tuple[str, ...] = tuple(FORECASTERS),
) -> Forecast:
    """Backtest the candidates, forecast `months` ahead with their
    error-weighted average and attach intervals sized by its backtest errors."""
    if unknown := set(candidates) - set(FORECASTERS):
        raise ValueError(f"unknown forecasters {sorted(unknown)}; choose from {tuple(FORECASTERS)}")
    if months < 1:
        raise ValueError(f"months must be at least 1, got {months}")
    horizon = math.ceil(months * grain.month)
    block = max(round(grain.month), 1)
    cutoffs, tested = backtest_cutoffs(len(series), horizon)
    actual = [series.iloc[cut : cut + tested].to_numpy() for cut in cutoffs]
    predictions = fold_predictions(series, grain, cutoffs, tested, candidates)
    scores = {name: fold_score(p, actual, block) for name, p in predictions.items()}
    weights = ensemble_weights(scores)
    logger.info("forecast for %s: weights %s from scores %s", series.name, weights, scores)

    folds = [
        weighted({name: predictions[name][fold] for name in weights}, weights)
        for fold in range(len(cutoffs))
    ]
    scores[ENSEMBLE] = fold_score(folds, actual, block)
    ahead = weighted({name: FORECASTERS[name](series, horizon, grain) for name in weights}, weights)
    values = pd.Series(ahead, index=future_index(series, horizon, grain))
    baseline = scores.get(BASELINE)
    step_errors = relative_errors(folds, actual, block=1)
    return Forecast(
        kpi=str(series.name),
        grain=grain.name,
        model=max(weights, key=lambda name: weights[name]),
        weights={name: round(weight, 3) for name, weight in weights.items()},
        scores={
            name: round(score, 2) for name, score in sorted(scores.items(), key=lambda s: s[1])
        },
        skill_vs_baseline=float(1 - scores[ENSEMBLE] / baseline) if baseline else 0.0,
        history=points(series.tail(HISTORY_POINTS)),
        forecast=points(values, interval(step_errors, step_errors, 1)),
        monthly=month_totals(
            values, interval(relative_errors(folds, actual, block), step_errors, block), grain
        ),
    )
