"""Forecasting helpers and the older daily-average forecasting utilities."""

import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import OneHotEncoder

from app.ml_models import time_series
from app.routes.time_series_routes import get_encoded_columns_for_column
from app.utils import dynamic_time_series_utils as daily
from tests.sample_data import DATE, KPI, sales_frame


class StubModel:
    """Stands in for a fitted Prophet model: predicts y = 2 * day of month."""

    def __init__(self):
        self.components_plotted = False

    def predict(self, frame):
        ds = pd.to_datetime(frame["ds"])
        yhat = 2.0 * ds.dt.day
        return pd.DataFrame(
            {"ds": ds, "yhat": yhat, "yhat_upper": yhat + 1, "yhat_lower": yhat - 1}
        )

    def plot_components(self, forecast):
        self.components_plotted = True


def daily_history(years=(2024,), month=1, value_by_year=None):
    rows = []
    for year in years:
        for day in pd.date_range(f"{year}-{month:02d}-01", periods=28):
            rows.append({"ds": day, "x": (value_by_year or {}).get(year, 1.0) * day.day, "t": "a"})
    return pd.DataFrame(rows)


# ---- time_series.py -----------------------------------------------------------


class TestPrepareProphetData:
    def test_renames_date_and_target(self):
        out = time_series.prepare_prophet_data(sales_frame(rows=5), DATE, KPI, [])
        assert list(out.columns) == ["ds", "y"] and out["ds"].dtype.kind == "M"

    def test_adds_regressors(self):
        out = time_series.prepare_prophet_data(
            sales_frame(rows=5), DATE, KPI, ["Units", "Discount"]
        )
        assert list(out.columns) == ["ds", "y", "Units", "Discount"]

    def test_unknown_regressor_raises(self):
        with pytest.raises(ValueError, match="Regressor 'Nope' not found"):
            time_series.prepare_prophet_data(sales_frame(rows=5), DATE, KPI, ["Nope"])


class TestAdjustColumns:
    @pytest.fixture
    def forecast(self):
        return pd.DataFrame({"Units": [10.0, 20.0], "Discount": [0.1, 0.2]})

    def test_percentage_change(self, forecast):
        assert time_series.adjust_columns(None, forecast, {"Units": "+10%"})[
            "Units"
        ].tolist() == pytest.approx([11, 22])

    def test_absolute_change_and_input_untouched(self, forecast):
        adjusted = time_series.adjust_columns(None, forecast, {"Discount": "-0.05"})
        assert adjusted["Discount"].tolist() == pytest.approx([0.05, 0.15])
        assert forecast["Discount"].tolist() == [0.1, 0.2]

    def test_unknown_column_and_non_text_rules_are_ignored(self, forecast):
        adjusted = time_series.adjust_columns(None, forecast, {"Missing": "+1", "Units": 5})
        pd.testing.assert_frame_equal(adjusted, forecast)

    def test_malformed_rule_raises(self, forecast):
        with pytest.raises(ValueError):
            time_series.adjust_columns(None, forecast, {"Units": "ten percent"})


@pytest.fixture(scope="module")
def monthly_history():
    days = pd.date_range("2023-01-01", "2024-06-30", freq="D")
    rng = np.random.default_rng(1)
    units = 100 + 10 * np.sin(np.arange(len(days)) / 30) + rng.normal(0, 1, len(days))
    return pd.DataFrame({DATE: days, "Units": units, KPI: units * 5})


class TestForecastRegressors:
    def test_one_row_per_day_in_range(self, monthly_history):
        start, end = pd.Timestamp("2024-07-01"), pd.Timestamp("2024-07-31")
        out = time_series.forecast_regressors_for_date_range(
            start, end, monthly_history, ["Units"], DATE, 40
        )
        assert len(out) == 31 and out["ds"].min() == start and out["ds"].max() == end

    def test_values_stay_near_history(self, monthly_history):
        start, end = pd.Timestamp("2024-07-01"), pd.Timestamp("2024-07-10")
        out = time_series.forecast_regressors_for_date_range(
            start, end, monthly_history, ["Units"], DATE, 20
        )
        assert out["Units"].notna().all() and out["Units"].between(50, 150).all()

    def test_unknown_regressor_raises(self, monthly_history):
        with pytest.raises(KeyError):
            time_series.forecast_regressors_for_date_range(
                pd.Timestamp("2024-07-01"),
                pd.Timestamp("2024-07-02"),
                monthly_history,
                ["Nope"],
                DATE,
            )


def stub_forecast_inputs(monthly_history):
    future = pd.DataFrame({"ds": pd.date_range("2024-07-01", periods=90)})
    return monthly_history.copy(), future, future.copy(), StubModel()


class ScaledModel(StubModel):
    """Predicts the stub's forecast times the row's `lever` column."""

    def predict(self, frame):
        out = super().predict(frame)
        return out.assign(yhat=out["yhat"] * frame["lever"].to_numpy())


class FlatModel(StubModel):
    def predict(self, frame):
        return super().predict(frame).assign(yhat=100.0)


class TestOriginalAndModified:
    def future(self, lever=1.0):
        return pd.DataFrame({"ds": pd.date_range("2024-07-01", periods=10), "lever": lever})

    def test_without_a_baseline_both_come_from_the_model(self):
        original, modified = time_series.original_and_modified(
            ScaledModel(), None, self.future(), self.future(1.5)
        )
        assert (modified["yhat"] / original["yhat"]).tolist() == pytest.approx([1.5] * 10)
        assert original["yhat"].iloc[0] == 2.0

    def test_baseline_sets_the_level_and_the_model_the_effect(self):
        original, modified = time_series.original_and_modified(
            ScaledModel(), FlatModel(), self.future(), self.future(1.5)
        )
        assert original["yhat"].tolist() == [100.0] * 10
        assert modified["yhat"].tolist() == pytest.approx([150.0] * 10)

    def test_zero_forecast_days_are_left_unchanged(self):
        original, modified = time_series.original_and_modified(
            ScaledModel(), FlatModel(), self.future(0.0), self.future(1.5)
        )
        assert modified["yhat"].tolist() == original["yhat"].tolist()

    def test_adjusted_frame_without_the_regressor_raises(self):
        with pytest.raises(KeyError):
            time_series.original_and_modified(
                ScaledModel(), FlatModel(), self.future(), self.future().drop(columns="lever")
            )


class TestPlotActualVsForecast:
    def test_three_traces(self, monthly_history):
        fig = time_series.plot_actual_vs_forecast(
            *stub_forecast_inputs(monthly_history), KPI, DATE, 3, 3
        )
        assert len(fig.data) == 3

    def test_forecast_limited_to_requested_months(self, monthly_history):
        fig = time_series.plot_actual_vs_forecast(
            *stub_forecast_inputs(monthly_history), KPI, DATE, 3, 2
        )
        assert len(fig.data[1].x) == 2

    def test_actuals_cover_the_last_months_only(self, monthly_history):
        fig = time_series.plot_actual_vs_forecast(
            *stub_forecast_inputs(monthly_history), KPI, DATE, 3, 3
        )
        months = pd.DatetimeIndex(fig.data[0].x)
        assert list(months.month) == [4, 5, 6]
        assert fig.data[0].y[-1] == pytest.approx(monthly_history[KPI].tail(30).sum())

    def test_missing_date_column_raises(self, monthly_history):
        with pytest.raises(KeyError):
            time_series.plot_actual_vs_forecast(
                *stub_forecast_inputs(monthly_history), KPI, "Nope", 3, 3
            )


class TestTimeSeriesAnalysis:
    @pytest.fixture
    def history_csv(self, tmp_path, monthly_history):
        path = tmp_path / "data_raw.csv"
        monthly_history.assign(Region="North").to_csv(path, index=False)
        return str(path)

    def test_returns_forecast_figure(self, tmp_path, history_csv):
        fig = time_series.time_series_analysis(
            str(tmp_path), history_csv, KPI, 2, DATE, {}, ["Units"]
        )
        assert len(fig.data) == 3

    def test_adjustment_changes_modified_forecast(self, tmp_path, history_csv):
        fig = time_series.time_series_analysis(
            str(tmp_path), history_csv, KPI, 2, DATE, {"Units": "+50%"}, ["Units"]
        )
        assert list(fig.data[1].y) != list(fig.data[2].y)

    def test_unknown_regressor_raises(self, tmp_path, history_csv):
        with pytest.raises(ValueError, match="Regressor 'Nope' not found"):
            time_series.time_series_analysis(str(tmp_path), history_csv, KPI, 2, DATE, {}, ["Nope"])


class TestEncodedColumnsForColumn:
    @pytest.fixture
    def encoder(self):
        return OneHotEncoder().fit(sales_frame(rows=40)[["Region", "Channel"]])

    def test_lists_encoded_columns(self, encoder):
        names = get_encoded_columns_for_column("Region", encoder, ["Region", "Channel"])
        assert sorted(names) == ["Region_East", "Region_North", "Region_South", "Region_West"]

    def test_other_column_not_included(self, encoder):
        names = get_encoded_columns_for_column("Channel", encoder, ["Region", "Channel"])
        assert all(n.startswith("Channel_") for n in names) and len(names) == 3

    def test_categorical_list_must_match_encoder(self, encoder):
        with pytest.raises(ValueError):
            get_encoded_columns_for_column("Region", encoder, ["Order Date", "Region", "Channel"])


# ---- dynamic_time_series_utils.py -------------------------------------------------


@pytest.mark.parametrize(
    "averages", [daily.calculate_daily_averages, daily.calculate_daily_averages_2]
)
class TestDailyAverages:
    def test_single_year_is_the_day_value(self, averages):
        out = averages(daily_history(), 1, 2024, ["x"])
        assert out["x"][:3] == [1.0, 2.0, 3.0] and len(out["x"]) == 31

    def test_recent_years_weigh_more(self, averages):
        history = daily_history(years=(2023, 2024), value_by_year={2023: 1.0, 2024: 4.0})
        day_one = averages(history, 1, 2024, ["x"])["x"][0]
        assert day_one == pytest.approx((1.0 * 0.5 + 4.0 * 1.0) / 1.5)

    def test_days_without_data_are_missing(self, averages):
        assert all(np.isnan(v) for v in averages(daily_history(), 1, 2024, ["x"])["x"][28:])

    def test_unknown_regressor_raises(self, averages):
        with pytest.raises(KeyError):
            averages(daily_history(), 1, 2024, ["nope"])


class TestCreateFutureDf:
    def test_whole_month_takes_each_day_average(self):
        out = daily.create_future_df(
            datetime(2024, 1, 1), datetime(2024, 1, 28), daily_history(), ["x"]
        )
        assert out["x"].tolist() == [float(d) for d in range(1, 29)]

    def test_one_row_per_day(self):
        out = daily.create_future_df(
            datetime(2024, 1, 1), datetime(2024, 1, 10), daily_history(), ["x"]
        )
        assert len(out) == 10 and list(out.columns) == ["ds", "x"]

    @pytest.mark.xfail(
        strict=True,
        reason="averages are assigned from day 1 of the month, so a mid-month start gets the wrong days' values",
    )
    def test_mid_month_start_keeps_day_alignment(self):
        out = daily.create_future_df(
            datetime(2024, 1, 15), datetime(2024, 1, 20), daily_history(), ["x"]
        )
        assert out["x"].tolist() == [15.0, 16.0, 17.0, 18.0, 19.0, 20.0]

    def test_unknown_regressor_raises(self):
        with pytest.raises(KeyError):
            daily.create_future_df(
                datetime(2024, 1, 1), datetime(2024, 1, 2), daily_history(), ["nope"]
            )


class TestWeekendEffect:
    @pytest.fixture
    def week(self):
        return pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=7), "x": 10.0})

    def test_weekends_are_scaled(self, week):
        out = daily.adjust_for_weekend_effect(week, ["x"], weekend_factor=0.5)
        assert out["x"].tolist() == [10.0] * 5 + [5.0, 5.0]

    def test_default_factor(self, week):
        assert daily.adjust_for_weekend_effect(week, ["x"])["x"].iloc[-1] == pytest.approx(9.0)

    def test_missing_date_column_raises(self, week):
        with pytest.raises(KeyError):
            daily.adjust_for_weekend_effect(week.drop(columns="ds"), ["x"])


class TestGenerateForecast:
    def test_delegates_to_model(self):
        frame = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=3)})
        assert daily.generate_forecast(StubModel(), frame)["yhat"].tolist() == [2.0, 4.0, 6.0]

    def test_keeps_requested_dates(self):
        frame = pd.DataFrame({"ds": pd.date_range("2024-02-01", periods=2)})
        assert daily.generate_forecast(StubModel(), frame)["ds"].tolist() == frame["ds"].tolist()

    def test_missing_model_raises(self):
        with pytest.raises(AttributeError):
            daily.generate_forecast(None, pd.DataFrame())


MAIN_REGRESSORS = [
    "over_due_adjustment_amount",
    "security_deposit",
    "Percentage_Share",
    "Coupon_Discount",
    "reading_fee_paid",
    "Number_of_Months",
]


class TestMain:
    """main() is a script: it reads a fixed pickle from the working folder and shows plots."""

    @pytest.fixture
    def shown(self, tmp_path, monkeypatch):
        history = pd.DataFrame({"ds": pd.date_range("2023-08-01", "2023-10-31")})
        for name in MAIN_REGRESSORS:
            history[name] = 1.0
        model = StubModel()
        with open(tmp_path / "prophet_model_and_data.pkl", "wb") as f:
            pickle.dump({"model": model, "historical_data": history}, f)
        monkeypatch.chdir(tmp_path)
        figures = []
        monkeypatch.setattr(daily.plt, "show", lambda: None)
        monkeypatch.setattr(daily.go.Figure, "show", lambda fig: figures.append(fig))
        return figures

    def test_shows_forecast_with_bounds(self, shown):
        daily.main()
        assert [t.name for t in shown[0].data] == ["Forecast", "Upper Bound", "Lower Bound"]

    def test_forecasts_the_fixed_window(self, shown):
        daily.main()
        dates = pd.to_datetime(shown[0].data[0].x)
        assert (str(dates.min().date()), str(dates.max().date())) == ("2024-08-15", "2024-10-31")

    def test_missing_pickle_raises(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(FileNotFoundError):
            daily.main()
