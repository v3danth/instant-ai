"""Project lifecycle: create, list, status, validation, delete."""

import pytest

from tests.conftest import create_project

pytestmark = pytest.mark.services


def test_create_returns_project_and_directory(client):
    resp = client.post("/projects/", json={"name": "  Sales  ", "description": "Q3"})
    body = resp.get_json()
    assert resp.status_code == 201
    assert body["project"]["name"] == "Sales", "name is trimmed"
    assert body["status"] == "success"


@pytest.mark.parametrize(
    "payload, error",
    [
        ({"description": "d"}, "Project name is required"),
        ({"name": "   ", "description": "d"}, "Project name is required"),
        ({"name": "x" * 101, "description": "d"}, "Project name must not exceed 100 characters"),
        ({"name": "n"}, "Project description is required"),
        (
            {"name": "n", "description": "x" * 501},
            "Project description must not exceed 500 characters",
        ),
    ],
)
def test_create_rejects_invalid_input(client, payload, error):
    resp = client.post("/projects/", json=payload)
    assert resp.status_code == 400
    assert resp.get_json()["error"] == error


def test_list_includes_new_project(client):
    project_id = create_project(client, "listed")
    projects = client.get("/projects/").get_json()["projects"]
    assert {"id": project_id, "name": "listed"}.items() <= next(
        p for p in projects if p["id"] == project_id
    ).items()


def test_status_returns_document(client):
    project_id = create_project(client)
    resp = client.get(f"/projects/{project_id}/status")
    assert resp.status_code == 200
    assert resp.get_json()["_id"] == project_id


def test_unknown_project_is_rejected(client):
    assert client.get("/projects/nope/status").status_code == 400
    resp = client.post("/projects/nope/clusters", json={"path": []})
    assert resp.status_code == 400
    assert resp.get_json()["error"] == "Invalid Project ID"


def test_project_with_missing_directory_is_rejected(client):
    from app.utils.mongo_utils import mongo_client

    projects = mongo_client.get_collection("projects")
    projects.insert_one({"_id": "orphan", "name": "o", "description": "d"})
    try:
        resp = client.post("/projects/orphan/dataset/validate")
        assert resp.status_code == 400
        assert resp.get_json()["error"] == "Project directory not found"
    finally:
        projects.delete_one({"_id": "orphan"})


@pytest.mark.xfail(
    strict=True,
    reason="the route function `delete_project` shadows the helper, so the inner call hits the "
    "route again with no project id, gets a discarded 400, and nothing is deleted (project_routes.py:90)",
)
def test_delete_removes_project(client):
    project_id = create_project(client, "to delete")
    resp = client.post(f"/projects/{project_id}/delete")
    assert resp.status_code == 200
    assert client.get(f"/projects/{project_id}/status").status_code == 400
