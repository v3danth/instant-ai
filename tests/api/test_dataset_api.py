"""Dataset intake: upload, validate, list, drop and rename columns, DB connector,
and the task bookkeeping around them."""

import io

import pandas as pd
import pytest

from app.utils.filename_utils import filename_raw_data_csv
from tests.conftest import create_project, run_task, start_task, task_status, upload
from tests.sample_data import CONSTANT, sales_frame

pytestmark = pytest.mark.services


@pytest.fixture
def project_id(client):
    project_id = create_project(client, "dataset")
    upload(client, project_id)
    return project_id


def stored_frame(app, project_id) -> pd.DataFrame:
    from app.utils.os_utils import directory_project_path_full

    with app.app_context():
        return pd.read_csv(
            f"{directory_project_path_full(project_id, [])}/{filename_raw_data_csv()}"
        )


def test_upload_stores_file_and_columns(app, client, project_id):
    assert len(stored_frame(app, project_id)) == len(sales_frame())
    columns = client.get(f"/projects/{project_id}/dataset/columns").get_json()["columns"]
    assert columns == list(sales_frame().columns)


def test_upload_without_file_is_rejected(client):
    project_id = create_project(client)
    resp = client.post(
        f"/projects/{project_id}/files/upload", data={}, content_type="multipart/form-data"
    )
    assert resp.status_code == 400


def test_endpoints_need_a_dataset_first(client):
    project_id = create_project(client)
    assert client.get(f"/projects/{project_id}/dataset/columns").status_code == 400
    assert client.post(f"/projects/{project_id}/dataset/validate").status_code == 400
    resp = client.post(f"/projects/{project_id}/features/ranking", json={"kpi": "Revenue"})
    assert resp.get_json()["message"] == "Data set not uploaded"


def test_validate_reports_constant_column(client, project_id):
    report = client.post(f"/projects/{project_id}/dataset/validate").get_json()["message"]
    assert report == {"Constant Columns": [CONSTANT]}


def test_drop_columns(app, client, project_id):
    run_task(client, project_id, "dataset/columns/drop", {"column": [CONSTANT]})
    assert CONSTANT not in stored_frame(app, project_id).columns
    assert (
        CONSTANT not in client.get(f"/projects/{project_id}/dataset/columns").get_json()["columns"]
    )


@pytest.mark.parametrize("columns, status", [([], 400), (["Nope"], 400)])
def test_drop_rejects_bad_columns(client, project_id, columns, status):
    resp = client.post(f"/projects/{project_id}/dataset/columns/drop", json={"column": columns})
    assert resp.status_code == status


@pytest.mark.parametrize("mapping", [{"Revenue": "Sales"}, '{"Revenue": "Sales"}'])
def test_mapping_renames_column(app, client, project_id, mapping):
    run_task(client, project_id, "dataset/columns/mapping", {"column_mapping": mapping})
    assert "Sales" in stored_frame(app, project_id).columns
    columns = client.get(f"/projects/{project_id}/dataset/columns").get_json()["columns"]
    assert "Sales" in columns and "Revenue" not in columns


@pytest.mark.parametrize("mapping", [None, "{not json", ["Revenue"], {"Nope": "x"}])
def test_mapping_rejects_bad_input(client, project_id, mapping):
    resp = client.post(
        f"/projects/{project_id}/dataset/columns/mapping", json={"column_mapping": mapping}
    )
    assert resp.status_code == 400


def test_unknown_task_is_pending(client):
    assert task_status(client, "no-such-task") == "PENDING"


@pytest.mark.xfail(
    strict=True,
    reason="the dedup key stores 'task:<id>' and the route returns it verbatim, so clients poll a task that does not exist",
)
def test_duplicate_request_returns_the_running_task_id(client, project_id, monkeypatch):
    from app.tasks import async_drop_columns

    class Queued:
        id = "queued-task"

    # Keep the first task "running" so the second request hits the dedup path.
    monkeypatch.setattr(async_drop_columns, "apply_async", lambda *a, **k: Queued())
    body = {"column": [CONSTANT]}
    first = start_task(client, project_id, "dataset/columns/drop", body)
    second = client.post(f"/projects/{project_id}/dataset/columns/drop", json=body)
    assert second.status_code == 200
    assert second.get_json()["task_id"] == first


@pytest.mark.xfail(
    strict=True,
    reason="the dedup key is written after the task is queued; a task that finishes first "
    "cannot delete it, so the same request is refused for REDIS_TIMEOUT_TASK_ID (50 hours)",
)
def test_same_request_runs_again_after_task_finished(client, project_id):
    body = {"column_mapping": {"Revenue": "Sales"}}
    run_task(client, project_id, "dataset/columns/mapping", body)
    resp = client.post(f"/projects/{project_id}/dataset/columns/mapping", json=body)
    assert resp.status_code == 202


@pytest.mark.xfail(
    strict=True,
    reason="/tasks/running reads the 'running_tasks' hash but tasks are written to 'running_<name>_tasks'",
)
def test_running_tasks_lists_started_task(client, project_id, monkeypatch):
    from app.tasks import async_drop_columns

    class Queued:
        id = "queued-task"

    monkeypatch.setattr(async_drop_columns, "apply_async", lambda *a, **k: Queued())
    start_task(client, project_id, "dataset/columns/drop", {"column": [CONSTANT]})
    running = client.get("/projects/tasks/running").get_json()["running_tasks"]
    assert [t["task_id"] for t in running] == ["queued-task"]


@pytest.mark.xfail(
    strict=True,
    reason="async_connector_table catches every DB error and returns normally, so a failed import reports SUCCESS",
)
def test_connector_failure_is_reported(client):
    project_id = create_project(client)
    body = {
        "db_config": {
            "host": "127.0.0.1",
            "port": 1,
            "user": "u",
            "password": "p",
            "database": "d",
            "connection_timeout": 1,
        },
        "table": "sales",
    }
    task_id = start_task(client, project_id, "dataset/connector", body)
    assert task_status(client, task_id) == "FAILURE"


def test_reupload_replaces_dataset(app, client, project_id):
    upload(client, project_id, sales_frame(rows=50))
    assert len(stored_frame(app, project_id)) == 50


def test_upload_accepts_any_filename(client):
    """The stored name is fixed, so a hostile client filename cannot pick the path."""
    project_id = create_project(client)
    data = {"file": (io.BytesIO(b"a,b\n1,2\n"), "../../escape.csv")}
    resp = client.post(
        f"/projects/{project_id}/files/upload", data=data, content_type="multipart/form-data"
    )
    assert task_status(client, resp.get_json()["task_id"]) == "SUCCESS"
    assert client.get(f"/projects/{project_id}/dataset/columns").get_json()["columns"] == ["a", "b"]
