"""Forecast backtest: does the KPI forecast beat a flat recent average?

Rolling origin: for each cutoff, train on everything before it, forecast the
next 90 days exactly as the app does (KPI model + forecast regressors), and
score against what happened. WAPE = total absolute error / total actual, on
daily values and on calendar-month totals (what the dashboard plots).

Then the what-if: the app's adjustments ("+10% Discount") must move the
forecast the way the data does. order_history's revenue is
Units * Unit Price * (1 - Discount), so the true effects are known.

Rerun before and after any change to app/ml_models/time_series.py and quote
both numbers in the commit message.

    python -m evals.forecast_eval                  # built-in order history
    python -m evals.forecast_eval --csv sales.csv  # your own data
"""

import argparse
import logging
import warnings

import numpy as np
import pandas as pd

from app.ml_models import time_series
from tests.sample_data import DATE, KPI, order_history

HORIZON_DAYS = 90
REGRESSOR_SETS = {"no regressors": [], "Units + Discount": ["Units", "Discount"]}


def wape(predicted, actual) -> float:
    return float(np.abs(np.asarray(predicted) - np.asarray(actual)).sum() / np.sum(actual) * 100)


def app_forecast(train: pd.DataFrame, horizon: int, regressors: list) -> np.ndarray:
    """The app's pipeline from a cutoff: fit, forecast regressors, predict."""
    model = time_series.fit_kpi_model(train, DATE, KPI, regressors)
    baseline_model = time_series.fit_kpi_model(train, DATE, KPI, []) if regressors else None
    start = train[DATE].max() + pd.Timedelta(days=1)
    end = start + pd.Timedelta(days=horizon - 1)
    future = time_series.forecast_regressors_for_date_range(
        start, end, train, regressors, DATE, horizon + 30
    )
    original, _ = time_series.original_and_modified(model, baseline_model, future, future)
    return original["yhat"].clip(lower=0).to_numpy()


def recent_mean(train: pd.DataFrame, horizon: int) -> np.ndarray:
    return np.full(horizon, train[KPI].tail(28).mean())


def backtest(daily: pd.DataFrame, cutoffs: list[pd.Timestamp]) -> dict[str, dict[str, list]]:
    daily = daily.set_index(DATE).asfreq("D", fill_value=0).reset_index()
    models = {
        f"app, {name}": (lambda t, h, r=r: app_forecast(t, h, r))
        for name, r in REGRESSOR_SETS.items()
    }
    models["baseline: last-28-day mean"] = recent_mean
    scores = {name: {"daily": [], "monthly": []} for name in models}
    for cutoff in cutoffs:
        train = daily[daily[DATE] < cutoff]
        test = daily[daily[DATE] >= cutoff].head(HORIZON_DAYS)
        for name, forecast in models.items():
            predicted = forecast(train, len(test))
            months = test[DATE].dt.to_period("M")
            monthly = (
                pd.DataFrame({"p": predicted, "a": test[KPI].to_numpy(), "m": months})
                .groupby("m")
                .sum()
            )
            scores[name]["daily"].append(wape(predicted, test[KPI]))
            scores[name]["monthly"].append(wape(monthly["p"], monthly["a"]))
    return scores


def what_if_effect(daily: pd.DataFrame, regressor: str, change: str) -> float:
    """Percent change in the 90-day forecast when one regressor is adjusted."""
    model = time_series.fit_kpi_model(daily, DATE, KPI, [regressor])
    baseline_model = time_series.fit_kpi_model(daily, DATE, KPI, [])
    start = daily[DATE].max() + pd.Timedelta(days=1)
    future = time_series.forecast_regressors_for_date_range(
        start, start + pd.Timedelta(days=HORIZON_DAYS - 1), daily, [regressor], DATE
    )
    adjusted = time_series.adjust_columns(None, future, {regressor: change})
    original, modified = time_series.original_and_modified(model, baseline_model, future, adjusted)
    return 100 * (modified["yhat"].sum() / original["yhat"].sum() - 1)


def true_effects(raw: pd.DataFrame) -> dict[str, float]:
    """+10% on each order's discount or price, with everything else held."""
    discount_cut = raw["Discount"] * 0.1 / (1 - raw["Discount"])
    return {"Discount": -100 * (discount_cut * raw[KPI]).sum() / raw[KPI].sum(), "Unit Price": 10.0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--csv", help="order-level CSV with 'Order Date', 'Revenue', 'Units', 'Discount'"
    )
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    for name in ("cmdstanpy", "prophet"):
        logging.getLogger(name).setLevel(logging.ERROR)

    raw = pd.read_csv(args.csv) if args.csv else order_history()
    daily = time_series.daily_series(raw, DATE)
    last = daily[DATE].max()
    cutoffs = [last - pd.Timedelta(days=d) for d in (270, 180, 90)]
    scores = backtest(daily, cutoffs)

    print(
        f"Backtest: {len(cutoffs)} cutoffs x {HORIZON_DAYS} days ({'your CSV' if args.csv else 'order_history'})"
    )
    print(f"{'model':32s} {'daily WAPE':>11s} {'monthly WAPE':>13s}   monthly per fold")
    for name, s in scores.items():
        folds = ", ".join(f"{v:.1f}" for v in s["monthly"])
        print(f"{name:32s} {np.mean(s['daily']):10.1f}% {np.mean(s['monthly']):12.1f}%   {folds}")
    if not args.csv:
        print("What-if: +10% on one regressor, change in forecast revenue")
        for regressor, truth in true_effects(raw).items():
            effect = what_if_effect(daily, regressor, "+10%")
            print(f"  {regressor:12s} app {effect:+5.1f}%   truth {truth:+5.1f}%")


if __name__ == "__main__":
    main()
