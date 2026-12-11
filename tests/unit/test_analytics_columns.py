"""Column roles and the dataset profile."""

import numpy as np
import pandas as pd
import pytest

from app.analytics.columns import (
    Role,
    column_role,
    is_calendar,
    is_date_like,
    kpi_rank,
    profile_dataset,
)
from tests.sample_data import CONSTANT, DATE, KPI, order_history, sales_frame

# One row per rule: (column name, values, expected role).
ROLE_CASES = [
    ("Revenue", [10.5, 20.0, 31.2, 8.0] * 10, Role.MEASURE),
    ("Discount", [0.1, 0.25, 0.4, 0.0] * 10, Role.RATE),
    ("Is Member", [0, 1, 1, 0] * 10, Role.CATEGORY),
    ("Region", ["North", "South", "East", "West"] * 10, Role.CATEGORY),
    ("Currency", ["INR"] * 40, Role.CONSTANT),
    ("Order ID", [f"ORD-{i}" for i in range(40)], Role.IDENTIFIER),
    ("Row", list(range(1, 41)), Role.IDENTIFIER),
    ("Postal Code", [560001, 560002, 110001, 400001] * 10, Role.CATEGORY),
    ("Order Date", pd.date_range("2024-01-01", periods=40).strftime("%Y-%m-%d"), Role.DATE),
    ("Time", [f"{h:02d}:{m:02d}" for h in range(8, 18) for m in (0, 15, 30, 45)], Role.IDENTIFIER),
]


class TestColumnRole:
    @pytest.mark.parametrize(
        ("name", "values", "expected"), ROLE_CASES, ids=[c[0] for c in ROLE_CASES]
    )
    def test_role_table(self, name, values, expected):
        assert column_role(pd.Series(values, name=name)) is expected

    def test_numbers_that_look_like_dates_are_not_dates(self):
        assert not is_date_like(pd.Series(["20240101", "20240102"] * 20))

    def test_time_of_day_is_not_a_timeline(self):
        assert not is_date_like(pd.Series([f"{h:02d}:30" for h in range(24)] * 2))

    def test_dates_sorted_with_one_day_first_are_still_found(self):
        dates = ["2024-01-01"] * 3000 + list(
            pd.date_range("2024-01-02", periods=3000).strftime("%Y-%m-%d")
        )
        assert is_date_like(pd.Series(dates))


class TestCalendar:
    @pytest.mark.parametrize(
        "values", [["Jan", "FEB", "mar"], ["Monday", "tue"], [2011, 2012], ["WINTER", "fall"]]
    )
    def test_calendar_labels(self, values):
        assert is_calendar(pd.Series(values))

    def test_ordinary_category_is_not_calendar(self):
        assert not is_calendar(pd.Series(["North", "South", "May"]))

    def test_empty_column_is_not_calendar(self):
        assert not is_calendar(pd.Series([None, None], dtype=object))


class TestProfile:
    def test_sales_frame_roles(self):
        profile = profile_dataset(sales_frame())
        assert profile.date_column == DATE
        assert profile.kpi_candidates[0] == KPI
        assert profile.role("Discount") is Role.RATE
        assert profile.role(CONSTANT) is Role.CONSTANT
        assert profile.names(Role.CATEGORY) == ["Region", "Channel", "Customer Type"]

    def test_first_date_column_wins_a_near_tie(self):
        frame = order_history(days=120).assign(**{"Ship Date": lambda f: f[DATE]})
        assert profile_dataset(frame).date_column == DATE

    def test_warnings_name_the_problem(self):
        frame = sales_frame(rows=100).drop(columns=[DATE])
        frame.loc[:40, "Units"] = np.nan
        warnings = " | ".join(profile_dataset(pd.concat([frame, frame.head(5)])).warnings)
        assert "Units: 41%" in warnings or "Units: 4" in warnings
        assert "duplicate rows" in warnings
        assert "no date column" in warnings
        assert CONSTANT in warnings

    def test_summaries_are_numbers(self):
        units = next(c for c in profile_dataset(sales_frame()).columns if c.name == "Units")
        assert units.summary["min"] <= units.summary["median"] <= units.summary["max"]

    def test_empty_dataset_is_rejected(self):
        with pytest.raises(ValueError, match="no rows"):
            profile_dataset(pd.DataFrame({"a": []}))

    def test_unknown_column_lists_the_known_ones(self):
        with pytest.raises(ValueError, match="choose from"):
            profile_dataset(sales_frame()).role("nope")


class TestKpiRank:
    def test_revenue_outranks_price(self):
        assert kpi_rank("Total Revenue") < kpi_rank("Unit Price")

    def test_unmatched_names_sort_last(self):
        assert kpi_rank("Delivery Days") > kpi_rank("Margin")
