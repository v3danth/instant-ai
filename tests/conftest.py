"""Test setup. Storage is redirected before the app is imported, so tests
never touch real projects: a temporary projects folder, the
`instant-ai-test` Mongo database and Redis database 15. Celery runs tasks
inline, so no worker is needed, but MongoDB and Redis must be running for
the API tests (they are skipped otherwise)."""

import io
import os
import shutil
import socket
import tempfile

import pytest

TEST_DB = "instant-ai-test"
TEST_REDIS_DB = 15
_TMP = tempfile.mkdtemp(prefix="instant-ai-test-")
os.environ["INSTANT_AI_PROJECTS_DIR"] = os.path.join(_TMP, "projects")
os.environ["INSTANT_AI_MONGO_DB"] = TEST_DB
os.environ["INSTANT_AI_REDIS_DB"] = str(TEST_REDIS_DB)
# Plots must never open a window during tests.
os.environ["MPLBACKEND"] = "Agg"

from tests.sample_data import (
    KPI,
    KPI_LIST,
    NUMERIC_DRIVERS,
    sales_frame,
    to_csv_bytes,
)  # noqa: E402


def _port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


SERVICES_UP = _port_open(27017) and _port_open(6379)


def pytest_collection_modifyitems(config, items):
    if SERVICES_UP:
        return
    skip = pytest.mark.skip(
        reason="MongoDB and Redis are not running (start them to run API tests)"
    )
    for item in items:
        if "services" in item.keywords:
            item.add_marker(skip)


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_TMP, ignore_errors=True)


@pytest.fixture(scope="session")
def app():
    from app import app as flask_app
    from app import celery
    from app.utils.mongo_utils import mongo_client
    from config import Config

    # Guard against ever wiping a real database.
    assert Config.MONGO_DB_NAME == TEST_DB and Config.REDIS_DB == TEST_REDIS_DB

    celery.conf.update(
        task_always_eager=True, task_eager_propagates=False, task_store_eager_result=True
    )
    flask_app.config["TESTING"] = True
    mongo_client.client.drop_database(TEST_DB)
    yield flask_app
    mongo_client.client.drop_database(TEST_DB)


@pytest.fixture(autouse=True)
def _clean_redis(request):
    """Task de-duplication keys live in Redis; start every test without them."""
    if "services" not in request.keywords or not SERVICES_UP:
        yield
        return
    from redis import Redis

    redis = Redis(db=TEST_REDIS_DB)
    redis.flushdb()
    yield
    redis.flushdb()


@pytest.fixture
def client(app):
    return app.test_client()


# ---- API helpers ---------------------------------------------------------


def create_project(client, name="test project"):
    resp = client.post("/projects/", json={"name": name, "description": "created by tests"})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()["project"]["_id"]


def task_status(client, task_id) -> str:
    return client.get(f"/projects/tasks/{task_id}/status").get_json()["status"]


def start_task(client, project_id, endpoint, body):
    """POST a task endpoint, assert it was accepted, and return its task id."""
    resp = client.post(f"/projects/{project_id}/{endpoint}", json=body)
    assert resp.status_code == 202, resp.get_json()
    return resp.get_json()["task_id"]


def run_task(client, project_id, endpoint, body):
    """Run a task endpoint (inline under test) and assert it succeeded."""
    task_id = start_task(client, project_id, endpoint, body)
    assert task_status(client, task_id) == "SUCCESS"
    return task_id


def upload(client, project_id, df=None, filename="sales.csv"):
    data = {"file": (io.BytesIO(to_csv_bytes(df if df is not None else sales_frame())), filename)}
    resp = client.post(
        f"/projects/{project_id}/files/upload", data=data, content_type="multipart/form-data"
    )
    assert resp.status_code == 202, resp.get_json()
    assert task_status(client, resp.get_json()["task_id"]) == "SUCCESS"


def rank(client, project_id, kpi=KPI):
    return run_task(
        client,
        project_id,
        "features/ranking",
        {"kpi": kpi, "kpi_list": KPI_LIST, "important_features": NUMERIC_DRIVERS},
    )


def segment(client, project_id, path, kpi=KPI):
    run_task(
        client, project_id, "clusters/subcluster", {"kpi": kpi, "level": len(path), "path": path}
    )
    resp = client.post(f"/projects/{project_id}/clusters/summarize", json={"path": path})
    assert resp.status_code == 200, resp.get_json()
    return resp.get_json()


def segment_sizes(summary) -> dict:
    """{'cluster_0': rows, ...} from a summarize payload, using any numeric row's count."""
    sizes = {}
    for entry in summary:
        ((name, rows),) = entry.items()
        sizes[name] = next(r["Count"] for r in rows if r["Statistic"] == "Mean")
    return sizes


@pytest.fixture(scope="module")
def analysed_project(app):
    """One project uploaded, ranked and split at the root, shared by a module's tests."""
    client = app.test_client()
    project_id = create_project(client, "analysed")
    upload(client, project_id)
    rank(client, project_id)
    summary = segment(client, project_id, [])
    return project_id, summary
