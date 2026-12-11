"""Anomalies, period changes, drivers and segments on data with planted answers."""

import numpy as np
import pandas as pd
import pytest

from app.analytics.anomalies import anomaly_causes, anomaly_scores, find_anomalies
from app.analytics.changes import contributions, period_change, period_days
from app.analytics.columns import profile_dataset
from app.analytics.drivers import explain_kpi, pooled_levels
from app.analytics.segments import describe_segments, segment_kpi
from app.analytics.series import GRAINS, parsed_dates
from tests.sample_data import KPI, KPI_LIST, sales_frame, signed_drivers

DAY = GRAINS[0]
SPIKE_DAY = "2024-04-10"


def steady_series(days: int = 150) -> pd.Series:
    rng = np.random.default_rng(1)
    index = pd.date_range("2024-01-01", periods=days, freq="D")
    weekly = np.where(index.dayofweek >= 5, 0.6, 1.0)
    return pd.Series(1000 * weekly * rng.normal(1, 0.03, days), index=index, name="kpi")


def regional_orders(days: int = 120, drop_region: str | None = "West") -> pd.DataFrame:
    """Even sales across regions and channels; `drop_region` halves in the last 28 days."""
    rng = np.random.default_rng(2)
    rows = 6000
    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, days, rows), unit="D")
    region = rng.choice(["North", "South", "East", "West"], rows)
    sales = rng.gamma(4, 50, rows)
    late = dates >= pd.Timestamp("2024-01-01") + pd.Timedelta(days=days - 28)
    sales[(region == drop_region) & late] *= 0.5
    return pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Region": region,
            "Channel": rng.choice(["Online", "Dealer", "Store"], rows),
            "Month Name": dates.month_name(),
            "Sales": sales,
        }
    )


class TestAnomalies:
    def test_planted_spike_is_found_first(self):
        series = steady_series()
        series[SPIKE_DAY] *= 3
        found = find_anomalies(series, DAY)
        assert (found[0].date, found[0].direction) == (SPIKE_DAY, "spike")
        assert found[0].expected == pytest.approx(1000, rel=0.1)

    def test_planted_drop_is_a_drop(self):
        series = steady_series()
        series[SPIKE_DAY] *= 0.2
        assert find_anomalies(series, DAY)[0].direction == "drop"

    def test_regular_weekends_are_not_anomalies(self):
        index = pd.date_range("2024-01-01", periods=150, freq="D")
        weekly = pd.Series(np.where(index.dayofweek >= 5, 400.0, 1000.0), index=index)
        assert find_anomalies(weekly, DAY) == []

    def test_noise_alone_rarely_alarms(self):
        flagged = find_anomalies(steady_series(days=365), DAY)
        assert len(flagged) <= 2

    def test_growth_alone_is_not_an_anomaly(self):
        series = steady_series() * np.linspace(1, 3, 150)
        assert find_anomalies(series, DAY) == []

    def test_early_periods_have_no_score(self):
        assert anomaly_scores(steady_series(), DAY)["score"].head(28).isna().all()

    def test_threshold_must_be_positive(self):
        with pytest.raises(ValueError, match="positive"):
            find_anomalies(steady_series(), DAY, threshold=0)

    def test_cause_is_the_value_that_moved_beyond_the_total(self):
        orders = regional_orders(drop_region=None)
        day = pd.Timestamp("2024-04-10")
        extra = (
            orders[orders["Region"] == "North"]
            .head(60)
            .assign(Date=day.strftime("%Y-%m-%d"), Sales=900.0)
        )
        orders = pd.concat([orders, extra], ignore_index=True)
        dates = parsed_dates(orders["Date"])
        series = orders.groupby(dates)["Sales"].sum().asfreq("D", fill_value=0).rename("Sales")
        spike = find_anomalies(series, DAY)[0]
        causes = anomaly_causes(orders, dates, "Sales", ["Region", "Channel"], spike, DAY)
        assert spike.date == "2024-04-10"
        assert (causes[0].dimension, causes[0].value) == ("Region", "North")
        assert all(c.excess > 0 for c in causes)


class TestPeriodChange:
    def test_planted_cause_ranks_first(self):
        orders = regional_orders()
        report = period_change(
            orders, profile_dataset(orders), "Sales", parsed_dates(orders["Date"])
        )
        top = report.contributions[0]
        assert (top.dimension, top.value) == ("Region", "West")
        assert top.excess < 0 and report.change < 0
        assert report.period_days == 28

    def test_calendar_columns_are_not_causes(self):
        orders = regional_orders()
        report = period_change(
            orders, profile_dataset(orders), "Sales", parsed_dates(orders["Date"])
        )
        assert "Month Name" not in {c.dimension for c in report.contributions}

    def test_requested_days_are_used(self):
        orders = regional_orders()
        report = period_change(
            orders, profile_dataset(orders), "Sales", parsed_dates(orders["Date"]), days=7
        )
        assert report.period_days == 7

    def test_a_rate_cannot_be_compared_as_a_total(self):
        frame = sales_frame()
        with pytest.raises(ValueError, match="only amounts add up"):
            period_change(
                frame, profile_dataset(frame), "Discount", parsed_dates(frame["Order Date"])
            )

    def test_period_is_capped_at_half_the_history(self):
        assert period_days(20, None) == 10

    def test_zero_days_is_rejected(self):
        with pytest.raises(ValueError, match="at least 1"):
            period_days(100, 0)

    def test_contributions_follow_the_total_when_nothing_is_out_of_line(self):
        before = pd.DataFrame({"g": ["a", "b"], "v": [100.0, 300.0]})
        found = contributions(before.assign(v=before.v * 2), before, "v", ["g"])
        assert all(c.excess == pytest.approx(0) for c in found)
        assert sorted(c.change for c in found) == [100.0, 300.0]


class TestDrivers:
    def test_known_drivers_in_order_with_directions(self):
        x, y = signed_drivers(0)
        frame = x.assign(target=y)
        report = explain_kpi(frame, profile_dataset(frame), "target")
        top = report.drivers[:3]
        assert [d.feature for d in top] == ["neg_strong", "pos_medium", "pos_weak"]
        assert [d.direction for d in top] == ["down", "up", "up"]
        assert all(d.reliable for d in top)
        assert not any(d.reliable for d in report.drivers[3:])
        assert report.explained > 0.95

    def test_other_kpis_and_constants_are_excluded_with_a_reason(self):
        frame = sales_frame()
        report = explain_kpi(frame, profile_dataset(frame), KPI, tuple(KPI_LIST))
        assert "Margin" in report.excluded and "Currency" in report.excluded
        assert KPI not in report.excluded
        # Customer Type sets Units in this data, so the two share the credit.
        assert {d.feature for d in report.drivers[:2]} == {"Units", "Customer Type"}

    def test_category_driver_names_best_and_worst(self):
        rng = np.random.default_rng(0)
        tier = rng.choice(["gold", "silver", "bronze"], 600)
        frame = pd.DataFrame({"tier": tier, "noise": rng.normal(size=600)})
        frame["target"] = np.select(
            [tier == "gold", tier == "silver"], [30.0, 20.0], 10.0
        ) + rng.normal(0, 1, 600)
        driver = explain_kpi(frame, profile_dataset(frame), "target").drivers[0]
        assert (driver.feature, driver.low, driver.high) == ("tier", "bronze", "gold")
        assert driver.effect == pytest.approx(20, abs=2)

    def test_copy_of_the_kpi_is_excluded(self):
        x, y = signed_drivers(0, rows=400)
        frame = x.assign(target=y, target_in_cents=y * 100)
        report = explain_kpi(frame, profile_dataset(frame), "target")
        assert "target_in_cents" in report.excluded

    def test_unpredictable_kpi_has_no_reliable_drivers(self):
        rng = np.random.default_rng(0)
        frame = pd.DataFrame(rng.normal(size=(500, 4)), columns=["a", "b", "c", "target"])
        report = explain_kpi(frame, profile_dataset(frame), "target")
        assert report.explained < 0.05
        assert not any(d.reliable for d in report.drivers)

    def test_text_kpi_is_rejected(self):
        frame = sales_frame()
        with pytest.raises(ValueError, match="must be numeric"):
            explain_kpi(frame, profile_dataset(frame), "Region")

    def test_too_few_rows_is_rejected(self):
        frame = sales_frame(rows=20)
        with pytest.raises(ValueError, match="at least 50 rows"):
            explain_kpi(frame, profile_dataset(frame), KPI)

    def test_rare_levels_are_pooled(self):
        values = pd.Series([f"v{i % 40}" for i in range(400)] + [None] * 50)
        pooled = pooled_levels(values)
        assert len(pooled.cat.categories) == 31
        assert {"(other)", "(missing)"} <= set(pooled.cat.categories)


class TestSegments:
    def test_segments_are_named_and_sized(self):
        frame = sales_frame()
        result = segment_kpi(frame, profile_dataset(frame), KPI, ["Units", "Customer Type"])
        assert sum(s.rows for s in result.segments) == len(frame)
        assert sum(s.kpi_share for s in result.segments) == pytest.approx(1)
        top = result.segments[0]
        assert top.lift > 1 and "Enterprise" in top.name

    def test_traits_describe_the_rows(self):
        frame = sales_frame()
        labels = (frame["Customer Type"] == "Enterprise").astype(int).to_numpy()
        segments = {
            s.label: s for s in describe_segments(frame, labels, profile_dataset(frame), KPI)
        }
        assert "mostly Enterprise" in [t.description for t in segments[1].traits]
        assert "high Units" in [t.description for t in segments[1].traits]

    def test_no_features_is_rejected(self):
        frame = sales_frame()
        with pytest.raises(ValueError, match="at least one"):
            segment_kpi(frame, profile_dataset(frame), KPI, [KPI])

    def test_too_few_rows_is_rejected(self):
        frame = sales_frame(rows=20)
        with pytest.raises(ValueError, match="at least 30 rows"):
            segment_kpi(frame, profile_dataset(frame), KPI, ["Units"])
