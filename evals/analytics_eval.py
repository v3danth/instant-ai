"""Does app.analytics give right answers? Measured on known truth and on public data.

Synthetic data has planted answers (a driver, an anomaly, a cause), so each
analysis can be scored exactly. Public datasets have no planted answers but
are what real files look like: forecasts are scored on a held-out final
stretch, and anomaly detection on the documented incidents in NYC taxi demand.

Rerun before and after any change to app/analytics and quote both numbers.

    python -m evals.analytics_eval            # synthetic only, offline (about 1 min)
    python -m evals.analytics_eval --real     # also download and score public datasets
"""

from __future__ import annotations

import argparse
import contextlib
import io
import logging
import math
import sys
import urllib.request
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.analytics import forecast as forecasting
from app.analytics.anomalies import find_anomalies
from app.analytics.changes import period_change
from app.analytics.columns import Role, profile_dataset
from app.analytics.drivers import explain_kpi
from app.analytics.series import GRAINS, Grain, kpi_series, parsed_dates
from app.analytics.storage import read_dataset
from app.data_preparation_ulits.label_encode_data import apply_label_encoding
from app.ml_models import feature_rank
from tests.sample_data import NOISE_FEATURES, SIGNED_DRIVERS, signed_drivers

DAY, _WEEK, MONTH = GRAINS
HOLDOUT_MONTHS = 3
SEEDS = range(3)
ANOMALY_SEEDS = range(20)
DRIVER_SEEDS = range(5)
DEFAULT_CACHE = Path.home() / ".cache" / "instant-ai-evals"
GITHUB = "https://raw.githubusercontent.com"


@dataclass(frozen=True)
class PublicSeries:
    name: str
    url: str
    date: str
    kpi: str


PUBLIC_SERIES = (
    PublicSeries(
        "superstore orders",
        f"{GITHUB}/curran/data/gh-pages/superstoreSales/superstoreSales.csv",
        "Order Date",
        "Sales",
    ),
    PublicSeries(
        "uci online retail",
        f"{GITHUB}/databricks/Spark-The-Definitive-Guide/master/data/retail-data/all/online-retail-dataset.csv",
        "InvoiceDate",
        "Quantity",
    ),
    PublicSeries(
        "supermarket sales",
        f"{GITHUB}/selva86/datasets/master/supermarket_sales.csv",
        "Date",
        "Total",
    ),
    PublicSeries(
        "bike sharing",
        f"{GITHUB}/christophM/interpretable-ml-book/master/data/bike.csv",
        "dteday",
        "cnt",
    ),
    PublicSeries(
        "melbourne min temp",
        f"{GITHUB}/jbrownlee/Datasets/master/daily-min-temperatures.csv",
        "Date",
        "Temp",
    ),
    PublicSeries(
        "daily births",
        f"{GITHUB}/jbrownlee/Datasets/master/daily-total-female-births.csv",
        "Date",
        "Births",
    ),
    PublicSeries(
        "airline passengers",
        f"{GITHUB}/jbrownlee/Datasets/master/airline-passengers.csv",
        "Month",
        "Passengers",
    ),
    PublicSeries(
        "us retail sales",
        f"{GITHUB}/facebook/prophet/main/examples/example_retail_sales.csv",
        "ds",
        "y",
    ),
    PublicSeries(
        "wikipedia page views",
        f"{GITHUB}/facebook/prophet/main/examples/example_wp_log_peyton_manning.csv",
        "ds",
        "y",
    ),
    PublicSeries(
        "nyc taxi demand",
        f"{GITHUB}/numenta/NAB/master/data/realKnownCause/nyc_taxi.csv",
        "timestamp",
        "value",
    ),
)
# Incidents documented for the NYC taxi series (Numenta Anomaly Benchmark):
# marathon, Thanksgiving, Christmas, New Year's Day and the January blizzard.
TAXI_INCIDENTS = ("2014-11-02", "2014-11-27", "2014-12-25", "2015-01-01", "2015-01-27")
INCIDENT_TOLERANCE_DAYS = 1


def emit(line: str = "") -> None:
    """The eval's report is its result, so it goes to standard output."""
    sys.stdout.write(line + "\n")


def quietly(func: Callable[..., object], *args: object) -> object:
    """Legacy ranking code prints progress; keep the report readable."""
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args)


# ---- forecasting ---------------------------------------------------------


def daily_series(
    days: int, seed: int, trend: float = 0.0, yearly: float = 0.35, noise: float = 0.1
) -> pd.Series:
    """Daily KPI with a weekend dip, a yearly wave of size `yearly` and
    `trend` growth per year."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2022-01-01", periods=days, freq="D")
    weekly = np.where(index.dayofweek >= 5, 0.6, 1.1)
    wave = 1 + yearly * np.sin(2 * np.pi * (index.dayofyear - 80) / 365.25)
    growth = 1 + trend * np.arange(days) / 365
    return pd.Series(
        100 * weekly * wave * growth * rng.normal(1, noise, days).clip(0.1), index=index, name="kpi"
    )


def monthly_series(months: int, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2018-01-01", periods=months, freq="MS")
    wave = 1 + 0.3 * np.sin(2 * np.pi * index.month / 12)
    growth = 1 + 0.1 * np.arange(months) / 12
    return pd.Series(1000 * wave * growth * rng.normal(1, 0.05, months), index=index, name="kpi")


SYNTHETIC_SERIES: dict[str, tuple[Callable[[int], pd.Series], Grain]] = {
    "seasonal, 2 years": (lambda s: daily_series(730, s), DAY),
    "seasonal + growth, 3 years": (lambda s: daily_series(1095, s, trend=0.3), DAY),
    "growth only, 1 year": (lambda s: daily_series(365, s, trend=0.8, yearly=0), DAY),
    "flat and noisy, 1 year": (lambda s: daily_series(365, s, yearly=0, noise=0.4), DAY),
    "short, 150 days": (lambda s: daily_series(150, s, yearly=0.2), DAY),
    "declining, 2 years": (lambda s: daily_series(730, s, trend=-0.25), DAY),
    "monthly, 5 years": (lambda s: monthly_series(60, s), MONTH),
    "monthly, 2.5 years": (lambda s: monthly_series(30, s), MONTH),
}


def holdout_errors(series: pd.Series, grain: Grain) -> dict[str, float]:
    """Monthly-total error of every candidate and of the ensemble on a final
    stretch none of them saw."""
    horizon = min(math.ceil(HOLDOUT_MONTHS * grain.month), len(series) // 4)
    block = max(round(grain.month), 1)
    train, test = series.iloc[:-horizon], series.iloc[-horizon:].to_numpy()

    def error(predicted: np.ndarray) -> float:
        totals = forecasting.block_sums(predicted[:horizon], block)
        return forecasting.wape(totals, forecasting.block_sums(test, block))

    errors = {name: error(f(train, horizon, grain)) for name, f in forecasting.FORECASTERS.items()}
    result = forecasting.forecast_kpi(train, grain, HOLDOUT_MONTHS)
    errors[forecasting.ENSEMBLE] = error(np.array([p.value for p in result.forecast]))
    return errors


def report_forecasts(title: str, cases: dict[str, list[dict[str, float]]]) -> None:
    names = [*forecasting.FORECASTERS, forecasting.ENSEMBLE]
    emit(f"{title}: monthly-total error (WAPE %) on a held-out final {HOLDOUT_MONTHS} months")
    emit(f"  {'series':28s}" + "".join(f"{n[:14]:>15s}" for n in names))
    means = {
        name: [float(np.mean([run[name] for run in runs])) for runs in cases.values()]
        for name in names
    }
    for row, case in enumerate(cases):
        emit(f"  {case:28s}" + "".join(f"{means[n][row]:15.1f}" for n in names))
    emit(f"  {'MEAN':28s}" + "".join(f"{np.mean(means[n]):15.1f}" for n in names))
    emit(f"  {'MEDIAN':28s}" + "".join(f"{np.median(means[n]):15.1f}" for n in names))


def synthetic_forecasts() -> None:
    cases = {
        name: [holdout_errors(make(seed), grain) for seed in SEEDS]
        for name, (make, grain) in SYNTHETIC_SERIES.items()
    }
    report_forecasts("Forecast, synthetic", cases)


# ---- anomalies -----------------------------------------------------------


def series_with_anomalies(seed: int, noise: float) -> tuple[pd.Series, set[str]]:
    """A seasonal, growing daily series with eight days scaled far up or down."""
    rng = np.random.default_rng(seed)
    clean = daily_series(500, seed, trend=0.3, yearly=0.3, noise=noise)
    days = rng.choice(np.arange(80, 500), 8, replace=False)
    values = clean.to_numpy().copy()
    values[days] *= rng.choice([0.3, 0.4, 1.8, 2.2], 8)
    return pd.Series(values, index=clean.index, name="kpi"), set(
        pd.DatetimeIndex(clean.index[days]).strftime("%Y-%m-%d")
    )


def synthetic_anomalies() -> None:
    emit("Anomalies, synthetic: 8 planted per series, 20 series per noise level")
    for noise in (0.05, 0.1, 0.2):
        hits = false_alarms = missed = 0
        for seed in ANOMALY_SEEDS:
            series, truth = series_with_anomalies(seed, noise)
            found = {a.date for a in find_anomalies(series, DAY)}
            hits += len(found & truth)
            false_alarms += len(found - truth)
            missed += len(truth - found)
        emit(
            f"  day-to-day noise {noise:.0%}: precision {hits / max(hits + false_alarms, 1):.2f}, "
            f"recall {hits / (hits + missed):.2f}"
        )


# ---- drivers -------------------------------------------------------------

NONLINEAR_DRIVERS = ["curve", "pair_a", "pair_b", "tier"]
NONLINEAR_NOISE = ["noise1", "noise2", "ticket", "colour"]


def nonlinear_frame(seed: int, rows: int = 3000) -> pd.DataFrame:
    """target = 8*curve^2 + 6*pair_a*pair_b + 10 for gold tier: a U-shape, an
    interaction and a category, none of which a linear ranking can see, next
    to noise columns including a 1000-valued one."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "curve": rng.normal(size=rows),
            "pair_a": rng.normal(size=rows),
            "pair_b": rng.normal(size=rows),
            "tier": rng.choice(["gold", "silver", "bronze"], rows),
            "noise1": rng.normal(size=rows),
            "noise2": rng.normal(size=rows),
            "ticket": rng.integers(0, 1000, rows),
            "colour": rng.choice(list("abcdefgh"), rows),
        }
    )
    target = 8 * frame.curve**2 + 6 * frame.pair_a * frame.pair_b
    return frame.assign(
        target=target + np.where(frame.tier == "gold", 10, 0) + rng.normal(0, 1, rows)
    )


def legacy_order(frame: pd.DataFrame) -> list[str]:
    encoded, _ = apply_label_encoding(frame.copy())
    ranking = quietly(feature_rank.compute_feature_rankings, encoded, "target", [])
    assert isinstance(ranking, pd.DataFrame)
    return ranking["Feature"].tolist()


def analytics_order(frame: pd.DataFrame) -> list[str]:
    report = explain_kpi(frame, profile_dataset(frame), "target")
    return [d.feature for d in report.drivers]


def drivers_lead(order: list[str], drivers: list[str], noise: list[str]) -> bool:
    """Every true driver is ranked above every noise column."""
    return max(order.index(d) for d in drivers) < min(order.index(n) for n in noise if n in order)


def synthetic_drivers() -> None:
    methods = {"existing ranking": legacy_order, "app.analytics": analytics_order}
    linear = dict.fromkeys(methods, 0)
    nonlinear = dict.fromkeys(methods, 0)
    for seed in DRIVER_SEEDS:
        x, y = signed_drivers(seed)
        for name, order in methods.items():
            linear[name] += order(x.assign(target=y))[: len(SIGNED_DRIVERS)] == SIGNED_DRIVERS
            ranked = order(nonlinear_frame(seed))
            nonlinear[name] += drivers_lead(ranked, NONLINEAR_DRIVERS, NONLINEAR_NOISE)
    x, y = signed_drivers(0)
    frame = x.assign(target=y)
    report = explain_kpi(frame, profile_dataset(frame), "target")
    directions = {d.feature: d.direction for d in report.drivers if d.feature in SIGNED_DRIVERS}
    emit(
        f"Drivers, synthetic: {len(DRIVER_SEEDS)} datasets each (noise: {', '.join(NOISE_FEATURES)} / {', '.join(NONLINEAR_NOISE)})"
    )
    for name in methods:
        emit(
            f"  {name:18s} linear: exact order {linear[name]}/{len(DRIVER_SEEDS)}   "
            f"non-linear: drivers above all noise {nonlinear[name]}/{len(DRIVER_SEEDS)}"
        )
    emit(f"  directions found by app.analytics (truth: neg_strong down, others up): {directions}")


# ---- period change -------------------------------------------------------


def sales_with_planted_drop(seed: int) -> pd.DataFrame:
    """Steady sales across four regions and three channels for 120 days,
    except that the West region loses half its sales in the last 28."""
    rng = np.random.default_rng(seed)
    rows = 6000
    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 120, rows), unit="D")
    region = rng.choice(["North", "South", "East", "West"], rows)
    sales = rng.gamma(4, 50, rows)
    sales[(region == "West") & (dates >= pd.Timestamp("2024-01-01") + pd.Timedelta(days=92))] *= 0.5
    return pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Region": region,
            "Channel": rng.choice(["Online", "Dealer", "Store"], rows),
            "Sales": sales,
        }
    )


def synthetic_changes() -> None:
    found = 0
    for seed in range(10):
        frame = sales_with_planted_drop(seed)
        report = period_change(frame, profile_dataset(frame), "Sales", parsed_dates(frame["Date"]))
        top = report.contributions[0]
        found += (top.dimension, top.value) == ("Region", "West") and top.excess < 0
    emit(f"Period change, synthetic: planted cause (Region West, -50%) ranked first in {found}/10")


# ---- public data ---------------------------------------------------------


def downloaded(dataset: PublicSeries, cache: Path) -> Path:
    """The dataset's CSV in its own cache folder, fetched once."""
    folder = cache / dataset.name.replace(" ", "_")
    target = folder / "data.csv"
    if not target.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        logging.getLogger(__name__).info("downloading %s", dataset.url)
        with urllib.request.urlopen(dataset.url, timeout=120) as response:
            target.write_bytes(response.read())
    return target


def public_series(dataset: PublicSeries, cache: Path) -> tuple[pd.Series, Grain]:
    frame = read_dataset(downloaded(dataset, cache))
    return kpi_series(frame[dataset.kpi], parsed_dates(frame[dataset.date]), Role.MEASURE)


def public_forecasts(cache: Path) -> None:
    cases = {}
    for dataset in PUBLIC_SERIES:
        series, grain = public_series(dataset, cache)
        cases[f"{dataset.name} ({grain.name})"] = [holdout_errors(series, grain)]
    report_forecasts("Forecast, public datasets", cases)


def public_anomalies(cache: Path) -> None:
    taxi = next(d for d in PUBLIC_SERIES if d.name == "nyc taxi demand")
    series, grain = public_series(taxi, cache)
    found = [pd.Timestamp(a.date) for a in find_anomalies(series, grain)]
    tolerance = pd.Timedelta(days=INCIDENT_TOLERANCE_DAYS)
    caught = [
        day for day in TAXI_INCIDENTS if any(abs(f - pd.Timestamp(day)) <= tolerance for f in found)
    ]
    emit(
        f"Anomalies, NYC taxi: {len(caught)}/{len(TAXI_INCIDENTS)} documented incidents flagged "
        f"({', '.join(caught)}); {len(found)} days flagged in all"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").splitlines()[0],
        epilog="examples:\n  python -m evals.analytics_eval\n  python -m evals.analytics_eval --real",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--real", action="store_true", help="also score public datasets (downloads them)"
    )
    parser.add_argument(
        "--cache", type=Path, default=DEFAULT_CACHE, help="where downloads are kept"
    )
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    for noisy in ("cmdstanpy", "prophet"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    synthetic_forecasts()
    emit()
    synthetic_anomalies()
    emit()
    synthetic_drivers()
    emit()
    synthetic_changes()
    if args.real:
        emit()
        public_forecasts(args.cache)
        emit()
        public_anomalies(args.cache)
    return 0


if __name__ == "__main__":
    sys.exit(main())
