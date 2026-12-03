"""Route cases the feature-level API tests do not already cover, so every route
has at least two passing cases and one failing input."""

import io
import json
import pickle

import pandas as pd
import plotly.graph_objects as go
import pytest

from tests.conftest import (
    create_project,
    rank,
    run_task,
    segment,
    segment_sizes,
    start_task,
    task_status,
    upload,
)
from tests.sample_data import DATE, KPI, KPI_LIST, NUMERIC_DRIVERS, sales_frame, to_csv_bytes

pytestmark = pytest.mark.services


@pytest.fixture(scope="module")
def project(analysed_project):
    return analysed_project[0]


@pytest.fixture(scope="module")
def sizes(analysed_project):
    return segment_sizes(analysed_project[1])


def post(client, project_id, endpoint, body=None):
    return client.post(f"/projects/{project_id}/{endpoint}", json=body if body is not None else {})


# ---- tasks --------------------------------------------------------------------------


class TestTaskStatus:
    def test_finished_task_is_success(self, client):
        project_id = create_project(client)
        upload(client, project_id)
        task_id = start_task(client, project_id, "dataset/columns/drop", {"column": ["Currency"]})
        assert task_status(client, task_id) == "SUCCESS"

    def test_failed_task_is_failure(self, client):
        project_id = create_project(client)
        upload(client, project_id)
        task_id = start_task(
            client,
            project_id,
            "time-series/analysis",
            {
                "path": [],
                "kpi": KPI,
                "no_of_months": 1,
                "date_column": DATE,
                "adjustments": {},
                "regressors": ["Nope"],
            },
        )
        assert task_status(client, task_id) == "FAILURE"
        assert client.post(f"/projects/tasks/{task_id}/status").get_json()["status"] == "FAILURE"

    def test_unknown_task_is_pending(self, client):
        assert task_status(client, "no-such-task") == "PENDING"


class TestRunningTasks:
    def test_empty(self, client):
        resp = client.get("/projects/tasks/running")
        assert resp.status_code == 200 and resp.get_json() == {"running_tasks": []}

    def test_lists_entries_of_the_hash_it_reads(self, client):
        from redis import Redis

        from tests.conftest import TEST_REDIS_DB

        Redis(db=TEST_REDIS_DB).hset("running_tasks", "t1", json.dumps({"task_id": "t1"}))
        assert client.get("/projects/tasks/running").get_json()["running_tasks"] == [
            {"task_id": "t1"}
        ]

    def test_corrupt_entry_raises(self, client):
        from redis import Redis

        from tests.conftest import TEST_REDIS_DB

        Redis(db=TEST_REDIS_DB).hset("running_tasks", "t1", "not json")
        with pytest.raises(json.JSONDecodeError):
            client.get("/projects/tasks/running")


# ---- projects -----------------------------------------------------------------------


class TestListProjects:
    def test_lists_every_created_project(self, client):
        ids = {create_project(client, f"p{i}") for i in range(2)}
        assert ids <= {p["id"] for p in client.get("/projects/").get_json()["projects"]}

    def test_database_error_is_500(self, client, monkeypatch):
        from app.routes import project_routes

        monkeypatch.setattr(
            project_routes, "get_all_projects", lambda: (_ for _ in ()).throw(RuntimeError("down"))
        )
        resp = client.get("/projects/")
        assert resp.status_code == 500 and "down" in resp.get_json()["error"]

    def test_empty_database_message(self, client, monkeypatch):
        from app.routes import project_routes

        monkeypatch.setattr(project_routes, "get_all_projects", lambda: [])
        assert client.get("/projects/").get_json() == {"message": "No projects found"}


class TestCreateProject:
    def test_limits_are_inclusive(self, client):
        resp = client.post("/projects/", json={"name": "x" * 100, "description": "y" * 500})
        assert resp.status_code == 201


class TestProjectStatus:
    def test_lists_uploaded_files(self, client):
        project_id = create_project(client)
        upload(client, project_id, filename="q3.csv")
        files = client.get(f"/projects/{project_id}/status").get_json()["files"]
        assert [f["filename"] for f in files] == ["q3.csv"]

    def test_lists_dataset_columns(self, client):
        project_id = create_project(client)
        upload(client, project_id)
        assert client.get(f"/projects/{project_id}/status").get_json()["columns"] == list(
            sales_frame().columns
        )

    def test_database_error_is_500(self, client, monkeypatch):
        from app.routes import project_routes

        monkeypatch.setattr(
            project_routes,
            "get_project_info",
            lambda _: (_ for _ in ()).throw(RuntimeError("down")),
        )
        assert client.get("/projects/x/status").status_code == 500


class TestDelete:
    @pytest.mark.xfail(
        strict=True,
        reason="route `delete_project` shadows the helper, so nothing is deleted (project_routes.py:90)",
    )
    def test_project_leaves_listing(self, client):
        project_id = create_project(client)
        client.post(f"/projects/{project_id}/delete")
        assert project_id not in {p["id"] for p in client.get("/projects/").get_json()["projects"]}

    def test_unknown_project_is_rejected(self, client):
        assert client.post("/projects/missing/delete").status_code == 400


# ---- dataset ------------------------------------------------------------------------


class TestValidate:
    def test_reports_missing_values(self, client):
        project_id = create_project(client)
        df = sales_frame(rows=50)
        df.loc[3, "Units"] = None
        upload(client, project_id, df)
        assert client.get(f"/projects/{project_id}/dataset/validate").get_json()["message"][
            "Missing Values"
        ] == {"Units": 1}


class TestConnector:
    @pytest.fixture
    def fake_mysql(self, monkeypatch):
        from app import tasks

        class Cursor:
            description = [("a",), ("b",)]

            def execute(self, query):
                pass

            def fetchall(self):
                return [(1, 2)]

            def close(self):
                pass

        class Connection:
            def cursor(self):
                return Cursor()

            def close(self):
                pass

        monkeypatch.setattr(tasks.mysql.connector, "connect", lambda **config: Connection())

    def test_imports_table_as_dataset(self, client, fake_mysql):
        project_id = create_project(client)
        run_task(
            client,
            project_id,
            "dataset/connector",
            {"db_config": {"database": "shop"}, "table": "orders"},
        )
        assert client.get(f"/projects/{project_id}/dataset/columns").get_json()["columns"] == [
            "a",
            "b",
        ]

    def test_records_source_on_project(self, client, fake_mysql):
        project_id = create_project(client)
        run_task(
            client,
            project_id,
            "dataset/connector",
            {"db_config": {"database": "shop"}, "table": "orders"},
        )
        files = client.get(f"/projects/{project_id}/status").get_json()["files"]
        assert files[0]["db_name"] == "shop" and files[0]["db_table"] == "orders"

    @pytest.mark.xfail(
        strict=True,
        raises=AttributeError,
        reason="db_config is not validated, so a missing config crashes after the task is queued",
    )
    def test_missing_config_is_rejected(self, client):
        project_id = create_project(client)
        assert post(client, project_id, "dataset/connector", {"table": "orders"}).status_code == 400


# ---- features and segments -------------------------------------------------------------


class TestRanking:
    def test_second_kpi_can_be_ranked(self, client, project):
        rank(client, project, kpi="Margin")
        assert post(
            client, project, "features/weight/label", {"path": [], "kpi": "Margin"}
        ).get_json()

    def test_missing_kpi_is_rejected(self, client, project):
        resp = post(client, project, "features/ranking", {"kpi_list": KPI_LIST})
        assert resp.status_code == 400 and resp.get_json()["error"] == "Missing 'kpi' in request"


class TestSegmentRanking:
    @pytest.mark.xfail(
        strict=True, reason="the one-hot ranking has no way to exclude the project's other KPIs"
    )
    @pytest.mark.parametrize(
        "body", [{}, {"kpi_list": KPI_LIST}], ids=["project-kpis", "request-kpis"]
    )
    def test_onehot_weights_exclude_other_kpis(self, client, project, body):
        run_task(client, project, "features/onehot", {"path": [0], "kpi": KPI, **body})
        weights = post(
            client, project, "features/weight/onehot", {"path": [0], "kpi": KPI}
        ).get_json()
        assert "Margin" not in {w["feature"] for w in weights}

    def test_label_ranking_at_root(self, client, project):
        run_task(
            client,
            project,
            "features/label",
            {"path": [], "kpi": KPI, "kpi_list": KPI_LIST, "important_features": NUMERIC_DRIVERS},
        )
        assert (
            post(client, project, "features/weight/label", {"path": [], "kpi": KPI}).status_code
            == 200
        )

    def test_onehot_ranking_at_root(self, client, project):
        run_task(client, project, "features/onehot", {"path": [], "kpi": KPI})
        weights = post(
            client, project, "features/weight/onehot", {"path": [], "kpi": KPI}
        ).get_json()
        assert {"feature", "final_importance"} <= set(weights[0])

    @pytest.mark.parametrize("endpoint", ["features/label", "features/onehot"])
    def test_unknown_segment_is_rejected(self, client, project, endpoint):
        resp = post(client, project, endpoint, {"path": [99], "kpi": KPI})
        assert resp.status_code == 400 and resp.get_json()["message"] == "Cluster not found"

    @pytest.mark.parametrize("endpoint", ["features/label", "features/onehot"])
    def test_missing_kpi_is_rejected(self, client, project, endpoint):
        assert post(client, project, endpoint, {"path": [0]}).status_code == 400

    def test_onehot_weights_for_unknown_segment(self, client, project):
        assert (
            post(client, project, "features/weight/onehot", {"path": [99], "kpi": KPI}).status_code
            == 404
        )


class TestSubcluster:
    def test_needs_a_dataset(self, client):
        project_id = create_project(client)
        resp = post(client, project_id, "clusters/subcluster", {"kpi": KPI, "path": []})
        assert resp.status_code == 400


class TestClusterInfo:
    def test_nested_segment(self, client, project):
        segment(client, project, [2])
        clusters = post(client, project, "clusters", {"path": [2]}).get_json()["clusters"]
        assert len(clusters) >= 2 and all(c.startswith("cluster_") for c in clusters)


class TestDownload:
    def test_root_returns_every_row(self, client, project):
        resp = post(client, project, "clusters/download", {"path": []})
        assert len(pd.read_csv(io.BytesIO(resp.data))) == len(sales_frame())

    def test_each_segment_downloads_its_rows(self, client, project, sizes):
        for name, rows in sizes.items():
            resp = post(
                client, project, "clusters/download", {"path": [int(name.removeprefix("cluster_"))]}
            )
            assert len(pd.read_csv(io.BytesIO(resp.data))) == rows, name


class TestDefinitions:
    def test_sorted_by_distinctiveness(self, client, project):
        rows = post(
            client, project, "clusters/defination", {"path": [], "kpi": KPI, "cluster_no": 0}
        ).get_json()
        scores = [r["abs_z_score"] for r in rows]
        assert scores == sorted(scores, reverse=True)

    def test_unknown_label_is_empty(self, client, project):
        assert (
            post(
                client, project, "clusters/defination", {"path": [], "kpi": KPI, "cluster_no": 99}
            ).get_json()
            == []
        )

    def test_unknown_segment_is_404(self, client, project):
        assert (
            post(
                client, project, "clusters/defination", {"path": [99], "kpi": KPI, "cluster_no": 0}
            ).status_code
            == 404
        )


class TestSummarize:
    def test_every_summary_has_numeric_rows(self, client, project):
        summary = post(client, project, "clusters/summarize", {"path": []}).get_json()
        for entry in summary:
            (rows,) = entry.values()
            assert {"Units", "Revenue"} <= {r["Feature"] for r in rows}

    @pytest.mark.xfail(
        strict=True,
        raises=FileNotFoundError,
        reason="summarize lists the folder without checking it exists, so an unknown segment crashes",
    )
    def test_unknown_segment_is_404(self, client, project):
        assert post(client, project, "clusters/summarize", {"path": [99]}).status_code == 404


class TestWeightLabel:
    def test_segment_weights_after_ranking(self, client, project):
        run_task(
            client,
            project,
            "features/label",
            {"path": [1], "kpi": KPI, "kpi_list": KPI_LIST, "important_features": NUMERIC_DRIVERS},
        )
        weights = post(
            client, project, "features/weight/label", {"path": [1], "kpi": KPI}
        ).get_json()
        assert weights and all(set(w) == {"Feature", "Impact_Score"} for w in weights)


# ---- time series --------------------------------------------------------------------


def plant_figure(app, project_id, path, kpi=KPI):
    from app.utils.filename_utils import filename_time_series_figure_pkl
    from app.utils.os_utils import directory_project_path_full

    figure = go.Figure(go.Scatter(x=[1, 2], y=[3, 4], name="Forecast"))
    with app.app_context():
        folder = directory_project_path_full(project_id, path)
    with open(f"{folder}/{filename_time_series_figure_pkl(kpi)}", "wb") as f:
        pickle.dump(figure, f)


class TestFigure:
    def test_returns_plotly_json_at_root(self, app, client, project):
        plant_figure(app, project, [])
        figure = json.loads(
            post(client, project, "time-series/figure", {"path": [], "kpi": KPI}).get_json()[
                "plotly_figure"
            ]
        )
        assert figure["data"][0]["name"] == "Forecast"

    def test_returns_figure_for_a_segment(self, app, client, project):
        plant_figure(app, project, [0], kpi="Margin")
        resp = post(client, project, "time-series/figure", {"path": [0], "kpi": "Margin"})
        assert resp.status_code == 200

    def test_missing_figure_is_404(self, client, project):
        assert (
            post(client, project, "time-series/figure", {"path": [1], "kpi": KPI}).status_code
            == 404
        )

    def test_unknown_segment_is_404(self, client, project):
        assert (
            post(client, project, "time-series/figure", {"path": [99], "kpi": KPI}).status_code
            == 404
        )


class TestTimeSeriesColumns:
    def test_encoded_columns_without_a_date_column(self, client):
        project_id = create_project(client)
        upload(client, project_id, sales_frame().drop(columns=DATE))
        rank(client, project_id)
        segment(client, project_id, [])
        resp = post(
            client,
            project_id,
            "time-series/encoded-columns",
            {"path": [0], "column_name": "Region"},
        )
        assert resp.status_code == 200 and all(
            c.startswith("Region_") for c in resp.get_json()["categorical_column"]
        )

    def test_categorical_columns_of_another_segment(self, client, project):
        resp = post(client, project, "time-series/categorical-columns", {"path": [1]})
        assert "Region" in resp.get_json()["categorical_columns"]

    def test_categorical_columns_unknown_segment_is_404(self, client, project):
        assert (
            post(client, project, "time-series/categorical-columns", {"path": [99]}).status_code
            == 404
        )

    def test_encoded_columns_unknown_segment_is_404(self, client, project):
        assert (
            post(
                client,
                project,
                "time-series/encoded-columns",
                {"path": [99], "column_name": "Region"},
            ).status_code
            == 404
        )


# ---- similarity ---------------------------------------------------------------------


class TestSimilarityRoute:
    def test_reports_both_periods(self, client):
        project_id = create_project(client)
        frame = sales_frame(rows=60)
        data = {
            "historical_file": (io.BytesIO(to_csv_bytes(frame.iloc[:40])), "h.csv"),
            "new_file": (io.BytesIO(to_csv_bytes(frame.iloc[40:])), "n.csv"),
            "kpi_column": KPI,
            "date_column": DATE,
        }
        body = client.post(
            f"/projects/{project_id}/files/analyze_similarity",
            data=data,
            content_type="multipart/form-data",
        ).get_json()
        assert len(body["New Data Period"]) == 2 and len(body["Matching Historical Period"]) == 2

    def test_missing_columns_are_rejected(self, client):
        project_id = create_project(client)
        frame = sales_frame(rows=10)
        data = {
            "historical_file": (io.BytesIO(to_csv_bytes(frame)), "h.csv"),
            "new_file": (io.BytesIO(to_csv_bytes(frame)), "n.csv"),
        }
        resp = client.post(
            f"/projects/{project_id}/files/analyze_similarity",
            data=data,
            content_type="multipart/form-data",
        )
        assert resp.status_code == 400
