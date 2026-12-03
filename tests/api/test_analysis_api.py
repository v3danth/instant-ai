"""Forecasting and period comparison."""

import io
import os

import pytest

from tests.conftest import create_project, start_task, task_status, upload
from tests.sample_data import DATE, KPI, to_csv_bytes, sales_frame

pytestmark = pytest.mark.services


def task_error(task_id) -> str:
    from app import celery

    return str(celery.AsyncResult(task_id).result)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="time_series.py:151 calls DataFrame.last, removed in pandas 3",
)
def test_forecast_with_regressors(client):
    project_id = create_project(client, "forecast")
    upload(client, project_id)
    body = {
        "path": [],
        "kpi": KPI,
        "no_of_months": 2,
        "date_column": DATE,
        "adjustments": {"Units": "+10%"},
        "regressors": ["Units"],
    }
    task_id = start_task(client, project_id, "time-series/analysis", body)
    assert task_status(client, task_id) == "SUCCESS", task_error(task_id)

    figure = client.post(
        f"/projects/{project_id}/time-series/figure", json={"path": [], "kpi": KPI}
    )
    assert figure.status_code == 200
    assert "plotly_figure" in figure.get_json()


def test_forecast_for_missing_segment_is_404(client):
    project_id = create_project(client)
    upload(client, project_id)
    resp = client.post(
        f"/projects/{project_id}/time-series/analysis", json={"path": [5], "kpi": KPI}
    )
    assert resp.status_code == 404


def similarity_files(new_name="new.csv"):
    frame = sales_frame(rows=60)
    return {
        "historical_file": (io.BytesIO(to_csv_bytes(frame.iloc[:40])), "history.csv"),
        "new_file": (io.BytesIO(to_csv_bytes(frame.iloc[40:])), new_name),
        "kpi_column": KPI,
        "date_column": DATE,
    }


def test_similarity_compares_matching_periods(client):
    project_id = create_project(client)
    resp = client.post(
        f"/projects/{project_id}/files/analyze_similarity",
        data=similarity_files(),
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    body = resp.get_json()
    frame = sales_frame(rows=60)
    assert body["New KPI Value"] == pytest.approx(frame.iloc[40:][KPI].sum())
    assert body["Historical KPI Value"] == pytest.approx(frame.iloc[20:40][KPI].sum())


def test_similarity_needs_both_files(client):
    project_id = create_project(client)
    files = similarity_files()
    del files["new_file"]
    resp = client.post(
        f"/projects/{project_id}/files/analyze_similarity",
        data=files,
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400


@pytest.mark.xfail(
    strict=True,
    reason="analyze_similarity saves uploads under the client-supplied filename, so '../' escapes the project folder",
)
def test_similarity_upload_cannot_escape_project(app, client):
    from config import Config

    project_id = create_project(client)
    client.post(
        f"/projects/{project_id}/files/analyze_similarity",
        data=similarity_files(new_name="../escaped.csv"),
        content_type="multipart/form-data",
    )
    assert not os.path.exists(os.path.join(Config.PROJECTS_DIR, "escaped.csv"))
