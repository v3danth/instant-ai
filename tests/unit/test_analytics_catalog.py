"""The analysis table, request validation, insights and result storage."""

import json

import numpy as np
import pandas as pd
import pytest

from app.analytics import ANALYSES, run_analysis
from app.analytics.catalog import Request, request_from
from app.analytics.columns import Role
from app.analytics.narrative import Insight, compact, ranked
from app.analytics.storage import jsonable, load_result, read_dataset, result_filename, save_result
from tests.sample_data import DATE, KPI, KPI_LIST, order_history, sales_frame

# One row per rule: (body, text the error must contain).
BAD_BODIES = [
    ({"kpi": 5}, "'kpi' must be a column name"),
    ({"date_column": ["a"]}, "'date_column' must be a column name"),
    ({"kpi_list": "Revenue"}, "'kpi_list' must be a list"),
    ({"no_of_months": 0}, "between 1 and 36"),
    ({"no_of_months": "3"}, "must be a whole number"),
    ({"no_of_months": True}, "must be a whole number"),
    ({"days": 2.5}, "must be a whole number"),
    ({"threshold": -1}, "positive number"),
]


class TestRequest:
    def test_defaults(self):
        assert request_from({}) == Request()

    def test_fields_are_read(self):
        body = {
            "kpi": KPI,
            "date_column": DATE,
            "kpi_list": KPI_LIST,
            "no_of_months": 6,
            "days": 14,
        }
        assert request_from(body) == Request(KPI, DATE, tuple(KPI_LIST), 6, 14)

    @pytest.mark.parametrize(("body", "message"), BAD_BODIES, ids=[m for _, m in BAD_BODIES])
    def test_bad_bodies_say_what_is_allowed(self, body, message):
        with pytest.raises(ValueError, match=message):
            request_from(body)


class TestRunAnalysis:
    @pytest.mark.parametrize("kind", [k for k in ANALYSES if k != "auto"])
    def test_every_analysis_returns_json(self, kind):
        result = run_analysis(kind, order_history(days=200), {"kpi": KPI, "no_of_months": 1})
        assert json.loads(json.dumps(result, allow_nan=False)) == result

    def test_auto_infers_kpi_and_date_and_ranks_insights(self):
        result = run_analysis("auto", order_history(days=200), {})
        assert (result["kpi"], result["date_column"]) == (KPI, DATE)
        assert result["skipped"] == {}
        importance = [i["importance"] for i in result["insights"]]
        assert importance == sorted(importance, reverse=True)
        assert {"forecast", "drivers"} <= {i["kind"] for i in result["insights"]}
        assert set(ANALYSES) - {"auto", "profile"} <= set(result)

    def test_auto_without_dates_skips_time_analyses_and_keeps_the_rest(self):
        result = run_analysis("auto", sales_frame().drop(columns=[DATE]), {"kpi_list": KPI_LIST})
        assert set(result["skipped"]) == {"forecast", "anomalies", "changes"}
        assert "date column" in result["skipped"]["forecast"]
        top_two = {d["feature"] for d in result["drivers"]["drivers"]["drivers"][:2]}
        assert top_two == {"Units", "Customer Type"}

    def test_unknown_kind_lists_the_choices(self):
        with pytest.raises(ValueError, match="choose from"):
            run_analysis("horoscope", sales_frame(), {})

    def test_unknown_kpi_lists_the_columns(self):
        with pytest.raises(ValueError, match="unknown column 'Nope'"):
            run_analysis("drivers", sales_frame(), {"kpi": "Nope"})

    def test_summaries_exist_for_every_analysis(self):
        assert all(a.summary and a.name == name for name, a in ANALYSES.items())


class TestNarrative:
    @pytest.mark.parametrize(
        ("value", "text"),
        [
            (1234567, "1.23M"),
            (45600, "45.6k"),
            (-2.5e9, "-2.5B"),
            (12.345, "12.3"),
            (0.0812, "0.0812"),
        ],
    )
    def test_compact(self, value, text):
        assert compact(value) == text

    def test_ranked_puts_the_most_important_first(self):
        low, high = Insight("a", "low", "", 0.1), Insight("b", "high", "", 0.9)
        assert ranked([low, high]) == [high, low]

    def test_unexplained_kpi_is_said_plainly(self):
        rng = np.random.default_rng(0)
        frame = pd.DataFrame(rng.normal(size=(300, 3)), columns=["a", "b", "target"])
        insights = run_analysis("drivers", frame, {"kpi": "target"})["insights"]
        assert [i["title"] for i in insights] == ["The other columns do not explain target"]


class TestStorage:
    def test_jsonable_handles_numpy_enums_and_nan(self):
        value = {
            "n": np.int64(3),
            "x": np.float64("nan"),
            "r": Role.RATE,
            "t": (1, 2),
            "b": np.bool_(True),
        }
        assert jsonable(value) == {"n": 3, "x": None, "r": "rate", "t": [1, 2], "b": True}

    def test_jsonable_unpacks_dataclasses(self):
        assert jsonable(Insight("k", "t", "d", 0.5)) == {
            "kind": "k",
            "title": "t",
            "detail": "d",
            "importance": 0.5,
        }

    def test_save_and_load_round_trip(self, tmp_path):
        path = tmp_path / "result.json"
        save_result(path, {"a": [Insight("k", "t", "d", float("inf"))]})
        assert load_result(path) == {
            "a": [{"kind": "k", "title": "t", "detail": "d", "importance": None}]
        }

    def test_result_filename_is_safe(self):
        assert (
            result_filename("drivers", "../Net Revenue (₹)") == "analysis_drivers_NetRevenue.json"
        )
        assert result_filename("auto", None) == "analysis_auto_auto.json"

    def test_byte_order_mark_does_not_reach_the_header(self, tmp_path):
        path = tmp_path / "bom.csv"
        path.write_bytes("﻿Row ID,Sales\n1,2\n".encode())
        assert list(read_dataset(path).columns) == ["Row ID", "Sales"]

    def test_latin1_file_is_read(self, tmp_path):
        path = tmp_path / "latin.csv"
        path.write_bytes("City,Sales\nMálaga,2\n".encode("latin-1"))
        assert read_dataset(path)["City"].tolist() == ["Málaga"]

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            read_dataset(tmp_path / "absent.csv")
