"""Segment summaries and period-over-period comparison."""

import json

import pandas as pd
import pytest

from app.ml_models.Fearure_discription import process_and_describe_features
from app.ml_models.idk_api import analyze_similarity_with_recent_data
from app.ml_models.summarising import summerise_cluster
from tests.sample_data import CATEGORICAL, sales_frame


@pytest.fixture
def sales_csv(tmp_path):
    path = tmp_path / "data_raw.csv"
    sales_frame(rows=60).to_csv(path, index=False)
    return path


def outputs(tmp_path):
    return str(tmp_path / "out.csv"), str(tmp_path / "out.json")


class TestSummeriseCluster:
    def test_numeric_means_and_counts(self, sales_csv, tmp_path):
        rows = summerise_cluster(str(sales_csv), *outputs(tmp_path))
        units = next(r for r in rows if r["Feature"] == "Units")
        assert units["Statistic"] == "Mean" and units["Count"] == 60
        assert units["Mean"] == pytest.approx(pd.read_csv(sales_csv)["Units"].mean())

    def test_writes_csv_and_json_lines(self, sales_csv, tmp_path):
        rows = summerise_cluster(str(sales_csv), *outputs(tmp_path))
        assert len(pd.read_csv(tmp_path / "out.csv")) == len(rows)
        assert len((tmp_path / "out.json").read_text().splitlines()) == len(rows)

    def test_created_date_column_is_ignored(self, tmp_path):
        pd.DataFrame({"created_date": [1, 2], "x": [1, 2]}).to_csv(tmp_path / "d.csv", index=False)
        assert [
            r["Feature"] for r in summerise_cluster(str(tmp_path / "d.csv"), *outputs(tmp_path))
        ] == ["x"]

    @pytest.mark.xfail(
        strict=True,
        reason="pandas 3 reads text as `str`, not `object`, so `dtype == 'O'` skips every categorical",
    )
    def test_categoricals_are_summarised(self, sales_csv, tmp_path):
        rows = summerise_cluster(str(sales_csv), *outputs(tmp_path))
        assert {r["Feature"] for r in rows if r["Type"] == "Categorical"} >= set(CATEGORICAL)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            summerise_cluster(str(tmp_path / "nope.csv"), *outputs(tmp_path))


class TestDescribeFeatures:
    def test_many_valued_numbers_get_a_mean(self, sales_csv, tmp_path):
        process_and_describe_features(str(sales_csv), *outputs(tmp_path))
        price = pd.read_csv(tmp_path / "out.csv").query("Feature == 'Unit Price'")
        assert price["Statistic"].tolist() == ["Mean"]
        assert price["Mean"].iloc[0] == pytest.approx(pd.read_csv(sales_csv)["Unit Price"].mean())

    def test_few_valued_numbers_get_top_values(self, sales_csv, tmp_path):
        process_and_describe_features(str(sales_csv), *outputs(tmp_path))
        days = pd.read_csv(tmp_path / "out.csv").query("Feature == 'Delivery Days'")
        assert days["Statistic"].tolist() == [
            "Top 1 Value",
            "Top 2 Value",
            "Top 3 Value",
            "Lowest Value",
        ]
        assert [
            json.loads(line)["Feature"] for line in (tmp_path / "out.json").read_text().splitlines()
        ]

    @pytest.mark.xfail(
        strict=True,
        reason="same pandas 3 `dtype == 'O'` check as summerise_cluster, so categoricals are skipped",
    )
    def test_categoricals_are_described(self, sales_csv, tmp_path):
        process_and_describe_features(str(sales_csv), *outputs(tmp_path))
        assert set(CATEGORICAL) <= set(pd.read_csv(tmp_path / "out.csv")["Feature"])

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            process_and_describe_features(str(tmp_path / "nope.csv"), *outputs(tmp_path))


def write_periods(tmp_path, history_value=10.0, recent_value=12.0):
    history = pd.DataFrame(
        {"date": pd.date_range("2024-01-01", periods=20).astype(str), "kpi": history_value}
    )
    recent = pd.DataFrame(
        {"date": pd.date_range("2024-01-21", periods=10).astype(str), "kpi": recent_value}
    )
    history.to_csv(tmp_path / "h.csv", index=False)
    recent.to_csv(tmp_path / "n.csv", index=False)
    return str(tmp_path / "h.csv"), str(tmp_path / "n.csv")


class TestAnalyzeSimilarity:
    def test_percent_change_against_matching_window(self, tmp_path):
        result = analyze_similarity_with_recent_data(*write_periods(tmp_path), "kpi", "date")
        assert result["New KPI Value"] == 120 and result["Historical KPI Value"] == 100
        assert result["Percent Change (KPI)"] == pytest.approx(20.0)

    def test_matching_window_ends_the_day_before(self, tmp_path):
        result = analyze_similarity_with_recent_data(*write_periods(tmp_path), "kpi", "date")
        start, end = result["Matching Historical Period"]
        assert (str(start.date()), str(end.date())) == ("2024-01-11", "2024-01-20")

    def test_no_history_gives_infinite_change(self, tmp_path):
        result = analyze_similarity_with_recent_data(
            *write_periods(tmp_path, history_value=0), "kpi", "date"
        )
        assert result["Percent Change (KPI)"] == float("inf")

    def test_missing_kpi_column_raises(self, tmp_path):
        with pytest.raises(KeyError):
            analyze_similarity_with_recent_data(*write_periods(tmp_path), "nope", "date")
