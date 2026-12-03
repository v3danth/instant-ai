"""The forecast must be right, not just run: these use data whose answer is
known. The full measurement is evals/forecast_eval.py."""

import numpy as np
import pandas as pd
import pytest

from app.ml_models import time_series
from tests.sample_data import DATE, KPI


def rate_history(days=365):
    """A daily rate (a discount) between 0.08 and 0.2, with a yearly swing."""
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    rate = 0.14 + 0.06 * np.sin(2 * np.pi * dates.dayofyear / 365.25)
    return pd.DataFrame({DATE: dates, "Discount": rate})


def two_orders_a_day():
    return pd.DataFrame(
        {
            DATE: ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
            "Discount": [0.1, 0.3, 0.2, 0.2],
            KPI: [100.0, 300.0, 50.0, 50.0],
        }
    )


class TestRegressorForecast:
    @pytest.mark.xfail(
        strict=True, reason="forecast_regressors_for_date_range casts yhat to int: 0.14 -> 0"
    )
    def test_fractional_regressor_keeps_its_level(self):
        history = rate_history()
        start = history[DATE].max() + pd.Timedelta(days=1)
        out = time_series.forecast_regressors_for_date_range(
            start, start + pd.Timedelta(days=29), history, ["Discount"], DATE, 60
        )
        assert out["Discount"].mean() == pytest.approx(history["Discount"].mean(), abs=0.05)

    def test_whole_number_regressor_keeps_its_level(self):
        history = rate_history().assign(Units=lambda d: (d["Discount"] * 1000).round())
        start = history[DATE].max() + pd.Timedelta(days=1)
        out = time_series.forecast_regressors_for_date_range(
            start, start + pd.Timedelta(days=29), history, ["Units"], DATE, 60
        )
        assert out["Units"].mean() == pytest.approx(history["Units"].mean(), rel=0.35)


class TestDailySeries:
    def test_kpi_is_the_days_total(self):
        assert time_series.daily_series(two_orders_a_day(), DATE)[KPI].tolist() == [400, 100]

    @pytest.mark.xfail(
        strict=True,
        reason="daily_series sums every column, so two orders at 20% read as a 40% discount",
    )
    def test_rate_is_the_days_average(self):
        daily = time_series.daily_series(two_orders_a_day(), DATE)
        assert daily["Discount"].tolist() == pytest.approx([0.2, 0.2])
