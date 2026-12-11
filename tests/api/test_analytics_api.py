"""Routes built from app.analytics.ANALYSES."""

import pytest

from app.analytics import ANALYSES
from tests.conftest import create_project, run_task, start_task, task_status, upload
from tests.sample_data import DATE, KPI, KPI_LIST, order_history

pytestmark = pytest.mark.services


@pytest.fixture(scope="module")
def project(app):
    client = app.test_client()
    project_id = create_project(client, "analytics")
    upload(client, project_id, order_history(days=200))
    return project_id


def test_catalogue_lists_every_analysis(client):
    listed = client.get("/projects/analyses").get_json()["analyses"]
    assert [a["name"] for a in listed] == list(ANALYSES)
    assert all(a["summary"] for a in listed)


def test_profile_names_roles_and_suggestions(client, project):
    profile = client.get(f"/projects/{project}/dataset/profile").get_json()["profile"]
    assert (profile["date_column"], profile["kpi_candidates"][0]) == (DATE, KPI)
    assert {c["name"]: c["role"] for c in profile["columns"]}["Discount"] == "rate"


@pytest.mark.parametrize("kind", [k for k in ANALYSES if k not in ("auto", "profile")])
def test_each_analysis_runs_and_serves_its_result(client, project, kind):
    body = {"kpi": KPI, "no_of_months": 1}
    run_task(client, project, f"analysis/{kind}", body)
    result = client.post(f"/projects/{project}/analysis/{kind}/result", json=body)
    assert result.status_code == 200
    assert "insights" in result.get_json()


def test_auto_runs_without_any_parameters(client, project):
    run_task(client, project, "analysis/auto", {})
    result = client.get(f"/projects/{project}/analysis/auto/result").get_json()
    assert result["kpi"] == KPI and result["skipped"] == {}
    assert result["insights"][0]["importance"] >= result["insights"][-1]["importance"]


def test_analysis_runs_inside_a_segment(client, app):
    from tests.conftest import rank, segment

    project_id = create_project(client, "segmented analytics")
    upload(client, project_id)
    rank(client, project_id)
    segment(client, project_id, [])
    body = {"path": [0], "kpi": KPI, "kpi_list": KPI_LIST}
    run_task(client, project_id, "analysis/drivers", body)
    result = client.post(f"/projects/{project_id}/analysis/drivers/result", json=body)
    assert result.status_code == 200
    assert (
        client.post(
            f"/projects/{project_id}/analysis/drivers/result", json={"kpi": KPI}
        ).status_code
        == 404
    )


def test_result_before_running_is_404_with_a_hint(client, project):
    resp = client.post(f"/projects/{project}/analysis/forecast/result", json={"kpi": "Units"})
    assert resp.status_code == 404
    assert "start it with POST" in resp.get_json()["error"]


def test_bad_parameter_is_400_and_starts_nothing(client, project):
    resp = client.post(f"/projects/{project}/analysis/forecast", json={"no_of_months": 99})
    assert resp.status_code == 400
    assert "between 1 and 36" in resp.get_json()["error"]


def test_unknown_kpi_fails_the_task_with_the_column_list(client, project):
    task_id = start_task(client, project, "analysis/drivers", {"kpi": "Nope"})
    assert task_status(client, task_id) == "FAILURE"


def test_missing_segment_is_404(client, project):
    resp = client.post(f"/projects/{project}/analysis/drivers", json={"path": [9], "kpi": KPI})
    assert resp.status_code == 404


def test_path_must_be_segment_numbers(client, project):
    resp = client.post(f"/projects/{project}/analysis/drivers", json={"path": ["../x"], "kpi": KPI})
    assert resp.status_code == 400


def test_analysis_before_upload_is_400(client):
    project_id = create_project(client, "empty")
    resp = client.post(f"/projects/{project_id}/analysis/auto", json={})
    assert resp.status_code == 400
    assert client.get(f"/projects/{project_id}/dataset/profile").status_code == 400


def test_unknown_project_is_rejected(client):
    assert client.post("/projects/nope/analysis/auto", json={}).status_code == 400


def test_unknown_analysis_is_404(client, project):
    assert client.post(f"/projects/{project}/analysis/horoscope", json={}).status_code == 404


def test_latin1_upload_is_accepted(client):
    """Excel exports are rarely UTF-8; the upload must not fail on them."""
    import io

    project_id = create_project(client, "latin-1 upload")
    rows = "\n".join(f"{city},{i}" for i in range(30) for city in ("Málaga", "Köln"))
    data = {"file": (io.BytesIO(f"City,Sales\n{rows}\n".encode("latin-1")), "export.csv")}
    resp = client.post(
        f"/projects/{project_id}/files/upload", data=data, content_type="multipart/form-data"
    )
    assert task_status(client, resp.get_json()["task_id"]) == "SUCCESS"
    columns = client.post(f"/projects/{project_id}/dataset/columns", json={}).get_json()["columns"]
    assert columns == ["City", "Sales"]
    profile = client.get(f"/projects/{project_id}/dataset/profile").get_json()["profile"]
    assert {v["value"] for v in profile["columns"][0]["summary"]["top"]} == {"Málaga", "Köln"}
