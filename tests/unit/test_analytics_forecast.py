"""KPI series building and the backtested forecast."""

import numpy as np
import pandas as pd
import pytest

from app.analytics import forecast as forecasting
from app.analytics.columns import Role
from app.analytics.series import GRAINS, grain_for, kpi_series, parsed_dates
from tests.sample_data import DATE, KPI, order_history

DAY, WEEK, MONTH = GRAINS
FAST = ("recent_mean", "seasonal_naive", "year_ago", "seasonal_trend")


def weekly_pattern(days: int = 140, level: float = 100.0) -> pd.Series:
    index = pd.date_range("2024-01-01", periods=days, freq="D")
    return pd.Series(np.where(index.dayofweek >= 5, 0.5, 1.0) * level, index=index, name="kpi")


class TestGrain:
    def test_daily_data_is_daily(self):
        assert grain_for(pd.Series(pd.date_range("2024-01-01", periods=60))) is DAY

    def test_weekday_only_data_is_still_daily(self):
        assert grain_for(pd.Series(pd.bdate_range("2024-01-01", periods=60))) is DAY

    def test_sparse_days_become_weeks(self):
        assert grain_for(pd.Series(pd.date_range("2024-01-01", periods=40, freq="3D"))) is WEEK

    def test_month_starts_are_monthly(self):
        assert grain_for(pd.Series(pd.date_range("2020-01-01", periods=30, freq="MS"))) is MONTH

    def test_one_date_is_rejected(self):
        with pytest.raises(ValueError, match="two distinct dates"):
            grain_for(pd.Series(pd.to_datetime(["2024-01-01", "2024-01-01"])))


class TestKpiSeries:
    def test_amounts_are_summed_and_gaps_are_zero(self):
        frame = pd.DataFrame(
            {
                "d": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-04", "2024-01-05"],
                "v": [1, 2, 3, 4, 5],
            }
        )
        series, grain = kpi_series(frame["v"], parsed_dates(frame["d"]), Role.MEASURE)
        assert grain is DAY
        assert series.tolist() == [3.0, 3.0, 0.0, 4.0, 5.0]

    def test_rates_are_averaged_and_gaps_carried(self):
        frame = pd.DataFrame(
            {
                "d": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-04", "2024-01-05"],
                "v": [0.1, 0.3, 0.5, 0.2, 0.2],
            }
        )
        series, _ = kpi_series(frame["v"], parsed_dates(frame["d"]), Role.RATE)
        assert series.tolist() == pytest.approx([0.2, 0.5, 0.5, 0.2, 0.2])

    def test_category_cannot_be_a_kpi(self):
        frame = pd.DataFrame({"d": ["2024-01-01", "2024-01-02"], "v": ["a", "b"]})
        with pytest.raises(ValueError, match="must be one of"):
            kpi_series(frame["v"], parsed_dates(frame["d"]), Role.CATEGORY)


class TestForecasters:
    @pytest.mark.parametrize("name", FAST)
    def test_every_candidate_returns_the_horizon(self, name):
        predicted = forecasting.FORECASTERS[name](weekly_pattern(), 21, DAY)
        assert predicted.shape == (21,)
        assert (predicted >= 0).all()

    def test_seasonal_naive_repeats_the_week(self):
        predicted = forecasting.seasonal_naive(weekly_pattern(), 14, DAY)
        assert sorted(set(predicted.round(6))) == [50.0, 100.0]

    def test_seasonal_trend_keeps_totals_with_zero_days(self):
        index = pd.date_range("2024-01-01", periods=200, freq="D")
        values = np.where(np.arange(200) % 3 == 0, 300.0, 0.0)
        predicted = forecasting.seasonal_trend(pd.Series(values, index=index), 30, DAY)
        assert predicted.mean() == pytest.approx(100, rel=0.15)

    def test_year_ago_falls_back_without_a_year(self):
        series = weekly_pattern()
        assert np.allclose(
            forecasting.year_ago(series, 7, DAY), forecasting.seasonal_naive(series, 7, DAY)
        )

    def test_all_zero_history_forecasts_zero(self):
        zeros = pd.Series(0.0, index=pd.date_range("2024-01-01", periods=60, freq="D"))
        assert forecasting.seasonal_trend(zeros, 5, DAY).tolist() == [0.0] * 5


class TestBacktest:
    def test_three_folds_when_history_allows(self):
        assert forecasting.backtest_cutoffs(730, 90) == ([460, 550, 640], 90)

    def test_horizon_shrinks_for_short_history(self):
        cutoffs, tested = forecasting.backtest_cutoffs(60, 90)
        assert tested == 15 and cutoffs

    def test_too_short_history_is_rejected(self):
        with pytest.raises(ValueError, match="at least"):
            forecasting.backtest_cutoffs(10, 30)

    def test_weights_favour_the_lower_error(self):
        weights = forecasting.ensemble_weights({"good": 5.0, "bad": 20.0})
        assert weights["good"] > 0.99
        assert sum(weights.values()) == pytest.approx(1)

    def test_tiny_errors_share_the_weight(self):
        weights = forecasting.ensemble_weights({"a": 0.01, "b": 0.3})
        assert weights["a"] == pytest.approx(0.5)

    def test_wape_of_all_zero_actuals_is_infinite(self):
        assert forecasting.wape(np.ones(3), np.zeros(3)) == float("inf")


class TestIntervals:
    def test_quantiles_with_many_errors(self):
        errors = np.linspace(-0.2, 0.2, 41)
        low, high = forecasting.interval(errors, errors, 1)
        assert (low, high) == pytest.approx((0.84, 1.16))

    def test_fallback_narrows_over_a_block(self):
        step = np.array([0.3, -0.3, 0.3, -0.3])
        low, high = forecasting.interval(np.array([]), step, 30)
        assert 0.9 < low < 1 < high < 1.1

    def test_no_errors_gives_no_band(self):
        assert forecasting.interval(np.array([]), np.array([]), 30) == (1.0, 1.0)


class TestForecastKpi:
    def test_seasonal_history_beats_the_flat_baseline(self):
        history = order_history()
        series, grain = kpi_series(history[KPI], parsed_dates(history[DATE]), Role.MEASURE)
        result = forecasting.forecast_kpi(series, grain, 3, candidates=FAST)
        assert result.skill_vs_baseline > 0.1
        assert result.scores["ensemble"] < result.scores["recent_mean"]
        assert sum(result.weights.values()) == pytest.approx(1, abs=0.01)
        assert all(p.lower <= p.value <= p.upper for p in result.forecast)

    def test_months_are_marked_complete_only_when_whole(self):
        series = weekly_pattern(days=135)  # ends 2024-05-14
        result = forecasting.forecast_kpi(series, DAY, 2, candidates=FAST)
        assert [(m.month, m.complete) for m in result.monthly] == [
            ("2024-05", False),
            ("2024-06", True),
            ("2024-07", False),
        ]

    def test_prophet_is_a_candidate_by_default(self):
        result = forecasting.forecast_kpi(weekly_pattern(), DAY, 1)
        assert "prophet" in result.scores

    def test_unknown_candidate_lists_the_choices(self):
        with pytest.raises(ValueError, match="choose from"):
            forecasting.forecast_kpi(weekly_pattern(), DAY, 1, candidates=("magic",))

    def test_zero_months_is_rejected(self):
        with pytest.raises(ValueError, match="at least 1"):
            forecasting.forecast_kpi(weekly_pattern(), DAY, 0)
