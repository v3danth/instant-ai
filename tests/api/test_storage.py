"""Mongo model, Redis task bookkeeping, decorators and Celery tasks, called directly."""

import json

import pandas as pd
import pytest
from flask import jsonify

from app.utils.filename_utils import filename_feature_rank_list_pkl, filename_raw_data_csv
from tests.conftest import TEST_REDIS_DB, create_project, rank, upload
from tests.sample_data import CONSTANT, KPI, KPI_LIST, sales_frame

pytestmark = pytest.mark.services


@pytest.fixture
def model(app):
    from app.models.project_model import ProjectModel

    return ProjectModel()


@pytest.fixture
def redis():
    from redis import Redis

    return Redis(db=TEST_REDIS_DB)


def new_id():
    from app.utils.filename_utils import create_project_uuid

    return create_project_uuid()


# ---- MongoDB / ProjectModel -------------------------------------------------------


class TestMongoDB:
    def test_uses_configured_database(self, app):
        from app.utils.mongo_utils import mongo_client

        assert mongo_client.db.name == "instant-ai-test"

    def test_get_collection_round_trip(self, app):
        from app.utils.mongo_utils import mongo_client

        collection = mongo_client.get_collection("scratch")
        collection.insert_one({"_id": "k", "v": 1})
        assert collection.find_one({"_id": "k"})["v"] == 1

    def test_unknown_collection_is_empty(self, app):
        from app.utils.mongo_utils import mongo_client

        assert mongo_client.get_collection("never-written").find_one() is None


class TestProjectModel:
    def test_create_stores_document(self, model):
        project_id = new_id()
        project = model.create_project(project_id, "n", "d")
        assert model.get_project_by_id(project_id)["name"] == "n" and project["clusters"] == []

    def test_create_sets_timestamps(self, model):
        from datetime import datetime

        project = model.create_project(new_id(), "n", "d")
        created = datetime.fromisoformat(project["created_at"])
        assert (datetime.fromisoformat(project["updated_at"]) - created).total_seconds() < 1

    def test_create_duplicate_raises(self, model):
        project_id = new_id()
        model.create_project(project_id, "n", "d")
        with pytest.raises(ValueError, match="already exists"):
            model.create_project(project_id, "n", "d")

    def test_get_all_lists_summaries(self, model):
        project_id = new_id()
        model.create_project(project_id, "listed", "d")
        entry = next(p for p in model.get_all_projects() if p["id"] == project_id)
        assert set(entry) == {"id", "name", "description", "created_at", "updated_at"}

    def test_get_all_normalises_timestamps(self, model):
        from datetime import datetime

        model.collection.insert_one(
            {
                "_id": new_id(),
                "name": "dt",
                "description": "d",
                "created_at": datetime(2024, 1, 1),
                "updated_at": None,
            }
        )
        entry = next(p for p in model.get_all_projects() if p["name"] == "dt")
        assert entry["created_at"] == "2024-01-01T00:00:00" and entry["updated_at"] is None

    def test_get_all_rejects_malformed_document(self, model):
        model.collection.insert_one({"_id": new_id(), "name": "broken"})
        try:
            with pytest.raises(KeyError):
                model.get_all_projects()
        finally:
            model.collection.delete_one({"name": "broken"})

    def test_get_by_id_returns_string_id(self, model):
        project_id = new_id()
        model.create_project(project_id, "n", "d")
        assert model.get_project_by_id(project_id)["_id"] == project_id

    def test_get_by_id_returns_full_document(self, model):
        project_id = new_id()
        model.create_project(project_id, "n", "desc")
        assert model.get_project_by_id(project_id)["description"] == "desc"

    def test_get_by_unknown_id_is_none(self, model):
        assert model.get_project_by_id("missing") is None

    def test_update_changes_fields(self, model):
        project_id = new_id()
        model.create_project(project_id, "n", "d")
        assert model.update_project(project_id, {"name": "renamed"})
        assert model.get_project_by_id(project_id)["name"] == "renamed"

    def test_update_bumps_updated_at(self, model):
        project_id = new_id()
        created = model.create_project(project_id, "n", "d")
        model.update_project(project_id, {"name": "x"})
        assert model.get_project_by_id(project_id)["updated_at"] >= created["updated_at"]

    def test_update_unknown_returns_false(self, model):
        assert model.update_project("missing", {"name": "x"}) is False

    def test_delete_removes(self, model):
        project_id = new_id()
        model.create_project(project_id, "n", "d")
        assert model.delete_project(project_id) and model.get_project_by_id(project_id) is None

    def test_delete_only_that_project(self, model):
        keep, drop = new_id(), new_id()
        model.create_project(keep, "k", "d")
        model.create_project(drop, "x", "d")
        model.delete_project(drop)
        assert model.get_project_by_id(keep) is not None

    def test_delete_unknown_returns_false(self, model):
        assert model.delete_project("missing") is False

    def test_add_task_metadata_appends(self, model):
        project_id = new_id()
        model.create_project(project_id, "n", "d")
        info = {"status": "pending", "start_time": "t", "params": {"level": 1, "path": [0]}}
        model.add_task_metadata(project_id, "t1", info)
        model.add_task_metadata(project_id, "t2", info)
        tasks = model.get_project_by_id(project_id)["tasks"]
        assert [t["task_id"] for t in tasks] == ["t1", "t2"] and tasks[0]["path"] == [0]

    def test_add_task_metadata_copies_kpi(self, model):
        project_id = new_id()
        model.create_project(project_id, "n", "d")
        model.add_task_metadata(
            project_id, "t", {"status": "p", "start_time": "t", "params": {}, "kpi": KPI}
        )
        assert model.get_project_by_id(project_id)["tasks"][0]["kpi"] == KPI

    def test_add_task_metadata_needs_params(self, model):
        with pytest.raises(KeyError):
            model.add_task_metadata("any", "t", {"status": "p", "start_time": "t"})


# ---- model_utils ---------------------------------------------------------------


class TestModelUtils:
    def test_create_project_and_directory(self, app):
        from app.utils.model_utils import create_project_and_directory

        with app.app_context():
            status, body = create_project_and_directory("n", "d")
        assert status == 201 and body["status"] == "success"

    def test_create_gives_unique_ids(self, app):
        from app.utils.model_utils import create_project_and_directory

        with app.app_context():
            ids = {create_project_and_directory("n", "d")[1]["project"]["_id"] for _ in range(3)}
        assert len(ids) == 3

    def test_create_reports_directory_failure(self, app, monkeypatch):
        from app.utils import model_utils

        monkeypatch.setattr(
            model_utils, "create_directory", lambda *a: {"status": "error", "message": "disk full"}
        )
        with app.app_context():
            assert model_utils.create_project_and_directory("n", "d") == (
                500,
                {"error": "disk full"},
            )

    def test_project_columns_from_mongo(self, app, client):
        from app.utils.model_utils import get_project_columns

        project_id = create_project(client)
        upload(client, project_id)
        assert get_project_columns(project_id, "unused.csv") == list(sales_frame().columns)

    def test_project_columns_read_from_file_and_cached(self, app, client, tmp_path):
        from app.utils.model_utils import get_project_columns, get_project_info

        project_id = create_project(client)
        pd.DataFrame({"a": [1], "b": [2]}).to_csv(tmp_path / "d.csv", index=False)
        assert get_project_columns(project_id, str(tmp_path / "d.csv")) == ["a", "b"]
        assert get_project_info(project_id)["columns"] == ["a", "b"]

    def test_project_columns_unknown_project_raises(self, app):
        from app.utils.model_utils import get_project_columns

        with pytest.raises(ValueError, match="Invalid Project ID"):
            get_project_columns("missing", "x.csv")

    def test_kpi_list_from_latest_ranking(self, app, client):
        from app.utils.model_utils import project_kpi_list

        project_id = create_project(client)
        upload(client, project_id)
        rank(client, project_id)
        assert project_kpi_list(project_id) == KPI_LIST

    def test_kpi_list_skips_tasks_without_one(self, app, model):
        from app.utils.model_utils import project_kpi_list

        project_id = new_id()
        model.create_project(project_id, "n", "d")
        for params in ({"kpi_list": ["A", "B"]}, {"path": [0]}):
            model.add_task_metadata(
                project_id, "t", {"status": "p", "start_time": "t", "params": params}
            )
        assert project_kpi_list(project_id) == ["A", "B"]

    def test_kpi_list_of_unknown_project_is_empty(self, app):
        from app.utils.model_utils import project_kpi_list

        assert project_kpi_list("missing") == []

    def test_project_info(self, app, client):
        from app.utils.model_utils import get_project_info

        project_id = create_project(client, "info")
        assert get_project_info(project_id)["name"] == "info"

    def test_project_info_has_description(self, app, client):
        from app.utils.model_utils import get_project_info

        project_id = create_project(client)
        assert get_project_info(project_id)["description"] == "created by tests"

    def test_project_info_unknown_is_none(self, app):
        from app.utils.model_utils import get_project_info

        assert get_project_info("missing") is None

    def test_all_projects(self, app, client):
        from app.utils.model_utils import get_all_projects

        project_id = create_project(client)
        assert project_id in {p["id"] for p in get_all_projects()}

    def test_all_projects_grows(self, app, client):
        from app.utils.model_utils import get_all_projects

        before = len(get_all_projects())
        create_project(client)
        assert len(get_all_projects()) == before + 1

    def test_all_projects_excludes_deleted(self, app, client):
        from app.utils.model_utils import delete_project, get_all_projects

        project_id = create_project(client)
        delete_project(project_id)
        assert project_id not in {p["id"] for p in get_all_projects()}

    def test_delete_project(self, app, client):
        from app.utils.model_utils import delete_project

        assert delete_project(create_project(client)) is True

    def test_delete_project_twice(self, app, client):
        from app.utils.model_utils import delete_project

        project_id = create_project(client)
        delete_project(project_id)
        assert delete_project(project_id) is False

    def test_delete_unknown_project(self, app):
        from app.utils.model_utils import delete_project

        assert delete_project("missing") is False

    def test_running_tasks_reads_hash(self, app, redis):
        from app.utils.model_utils import get_all_running_tasking

        redis.hset("running_tasks", "t1", json.dumps({"task_id": "t1"}))
        assert json.loads(get_all_running_tasking()[b"t1"]) == {"task_id": "t1"}

    def test_running_tasks_lists_all(self, app, redis):
        from app.utils.model_utils import get_all_running_tasking

        redis.hset("running_tasks", mapping={"a": "{}", "b": "{}"})
        assert set(get_all_running_tasking()) == {b"a", b"b"}

    def test_running_tasks_empty(self, app):
        from app.utils.model_utils import get_all_running_tasking

        assert get_all_running_tasking() == {}


# ---- tasks.py helpers ---------------------------------------------------------------


class TestDeleteTaskKey:
    def test_removes_key(self, app, redis):
        from app.tasks import delete_task_key

        redis.set("k", "task:1")
        delete_task_key("k", "1")
        assert redis.get("k") is None

    def test_leaves_other_keys(self, app, redis):
        from app.tasks import delete_task_key

        redis.set("k", "1")
        redis.set("other", "2")
        delete_task_key("k", "1")
        assert redis.get("other") == b"2"

    def test_missing_key_is_harmless(self, app, capsys):
        from app.tasks import delete_task_key

        delete_task_key(None, "1")
        assert "Task key not found" in capsys.readouterr().out


class FakeTask:
    def __init__(self, task_id):
        self.request = type("Request", (), {"id": task_id})()


class TestUpdateTaskStatus:
    @pytest.fixture
    def tracked(self, model):
        project_id = new_id()
        model.create_project(project_id, "n", "d")
        model.collection.update_one(
            {"_id": project_id}, {"$push": {"tasks": {"task_id": "t1", "status": "queued"}}}
        )
        return project_id

    def status_of(self, model, project_id):
        return model.get_project_by_id(project_id)["tasks"][0]["status"]

    def test_marks_completed_and_returns_result(self, model, tracked, redis):
        from app.tasks import update_task_status

        redis.set("key", "task:t1")
        wrapped = update_task_status(model.collection, "tasks")(
            lambda self, project_id, task_key: "done"
        )
        assert wrapped(FakeTask("t1"), project_id=tracked, task_key="key") == "done"
        assert self.status_of(model, tracked)["status"] == "completed" and redis.get("key") is None

    def test_untracked_task_still_runs(self, model, tracked):
        from app.tasks import update_task_status

        wrapped = update_task_status(model.collection, "tasks")(lambda self, project_id: 42)
        assert wrapped(FakeTask("other"), project_id=tracked) == 42

    def test_failure_is_recorded_and_raised(self, model, tracked, redis):
        from app.tasks import update_task_status

        def boom(self, project_id, task_key):
            raise RuntimeError("bad data")

        redis.set("key", "task:t1")
        with pytest.raises(RuntimeError):
            update_task_status(model.collection, "tasks")(boom)(
                FakeTask("t1"), project_id=tracked, task_key="key"
            )
        status = self.status_of(model, tracked)
        assert (
            status["status"] == "failed"
            and status["error"] == "bad data"
            and redis.get("key") is None
        )

    def test_missing_project_id_raises(self, model):
        from app.tasks import update_task_status

        with pytest.raises(ValueError, match="Project ID"):
            update_task_status(model.collection, "tasks")(lambda self: None)(FakeTask("t"))


# ---- Celery tasks, run directly -------------------------------------------------------


@pytest.fixture
def project_dir(app, client):
    from app.utils.os_utils import directory_project_path_full

    project_id = create_project(client)
    upload(client, project_id)
    with app.app_context():
        folder = directory_project_path_full(project_id, [])
    return project_id, folder


def run(task, *args, **kwargs):
    result = task.apply(args=args, kwargs=kwargs)
    return result.status, result.result


class TestCeleryTasks:
    def test_save_file_stores_csv_and_columns(self, app, client):
        from app.tasks import async_save_file
        from app.utils.model_utils import get_project_info
        from app.utils.os_utils import directory_project_path_full

        project_id = create_project(client)
        with app.app_context():
            folder = directory_project_path_full(project_id, [])
        status, _ = run(async_save_file, folder, b"a,b\n1,2\n", project_id=project_id)
        assert status == "SUCCESS" and get_project_info(project_id)["columns"] == ["a", "b"]

    def test_save_file_overwrites(self, project_dir):
        from app.tasks import async_save_file

        project_id, folder = project_dir
        run(async_save_file, folder, b"x\n1\n", project_id=project_id)
        assert list(pd.read_csv(f"{folder}/{filename_raw_data_csv()}").columns) == ["x"]

    def test_save_file_rejects_empty_upload(self, project_dir):
        from app.tasks import async_save_file

        project_id, folder = project_dir
        assert run(async_save_file, folder, b"", project_id=project_id)[0] == "FAILURE"

    def test_drop_columns_task(self, project_dir):
        from app.tasks import async_drop_columns

        project_id, folder = project_dir
        path = f"{folder}/{filename_raw_data_csv()}"
        assert (
            run(async_drop_columns, path, [CONSTANT], project_id=project_id, task_key=None)[0]
            == "SUCCESS"
        )
        assert CONSTANT not in pd.read_csv(path).columns

    def test_drop_several_columns_task(self, project_dir):
        from app.tasks import async_drop_columns

        project_id, folder = project_dir
        path = f"{folder}/{filename_raw_data_csv()}"
        run(async_drop_columns, path, [CONSTANT, "Region"], project_id=project_id, task_key=None)
        assert len(pd.read_csv(path).columns) == len(sales_frame().columns) - 2

    def test_drop_unknown_column_task_fails(self, project_dir):
        from app.tasks import async_drop_columns

        project_id, folder = project_dir
        path = f"{folder}/{filename_raw_data_csv()}"
        assert (
            run(async_drop_columns, path, ["Nope"], project_id=project_id, task_key=None)[0]
            == "FAILURE"
        )

    def test_mapping_task(self, project_dir):
        from app.tasks import async_mapping_columns

        project_id, folder = project_dir
        path = f"{folder}/{filename_raw_data_csv()}"
        assert (
            run(async_mapping_columns, path, {KPI: "Sales"}, project_id=project_id, task_key=None)[
                0
            ]
            == "SUCCESS"
        )
        assert "Sales" in pd.read_csv(path).columns

    def test_mapping_task_keeps_rows(self, project_dir):
        from app.tasks import async_mapping_columns

        project_id, folder = project_dir
        path = f"{folder}/{filename_raw_data_csv()}"
        run(async_mapping_columns, path, {KPI: "Sales"}, project_id=project_id, task_key=None)
        assert len(pd.read_csv(path)) == len(sales_frame())

    def test_mapping_task_without_project_fails(self, project_dir):
        from app.tasks import async_mapping_columns

        _, folder = project_dir
        assert run(async_mapping_columns, f"{folder}/x.csv", {}, task_key=None)[0] == "FAILURE"

    def test_ranking_task_writes_feature_list(self, project_dir):
        from app.tasks import async_optimised_feature_rank

        project_id, folder = project_dir
        status, _ = run(
            async_optimised_feature_rank,
            KPI,
            list(KPI_LIST),
            [],
            folder,
            project_id=project_id,
            task_key=None,
        )
        assert status == "SUCCESS"
        assert pd.io.common.file_exists(f"{folder}/{filename_feature_rank_list_pkl(KPI)}")

    def test_ranking_task_for_second_kpi(self, project_dir):
        from app.tasks import async_optimised_feature_rank

        project_id, folder = project_dir
        status, _ = run(
            async_optimised_feature_rank,
            "Margin",
            list(KPI_LIST),
            [],
            folder,
            project_id=project_id,
            task_key=None,
        )
        assert status == "SUCCESS" and pd.io.common.file_exists(
            f"{folder}/{filename_feature_rank_list_pkl('Margin')}"
        )

    def test_ranking_task_unknown_kpi_fails(self, project_dir):
        from app.tasks import async_optimised_feature_rank

        project_id, folder = project_dir
        assert (
            run(
                async_optimised_feature_rank,
                "Nope",
                [],
                [],
                folder,
                project_id=project_id,
                task_key=None,
            )[0]
            == "FAILURE"
        )

    def test_onehot_ranking_task(self, project_dir):
        from app.tasks import async_optimised_feature_rank_one_hot_encoded

        project_id, folder = project_dir
        assert (
            run(
                async_optimised_feature_rank_one_hot_encoded,
                KPI,
                folder,
                project_id=project_id,
                task_key=None,
            )[0]
            == "SUCCESS"
        )

    def test_onehot_ranking_task_second_kpi(self, project_dir):
        from app.tasks import async_optimised_feature_rank_one_hot_encoded

        project_id, folder = project_dir
        assert (
            run(
                async_optimised_feature_rank_one_hot_encoded,
                "Margin",
                folder,
                project_id=project_id,
                task_key=None,
            )[0]
            == "SUCCESS"
        )

    def test_onehot_ranking_task_unknown_kpi_fails(self, project_dir):
        from app.tasks import async_optimised_feature_rank_one_hot_encoded

        project_id, folder = project_dir
        assert (
            run(
                async_optimised_feature_rank_one_hot_encoded,
                "Nope",
                folder,
                project_id=project_id,
                task_key=None,
            )[0]
            == "FAILURE"
        )

    def test_clustering_task_writes_segments(self, project_dir):
        from app.tasks import async_optimised_clustering, async_optimised_feature_rank
        from app.utils.os_utils import list_sub_directories

        project_id, folder = project_dir
        run(
            async_optimised_feature_rank,
            KPI,
            list(KPI_LIST),
            [],
            folder,
            project_id=project_id,
            task_key=None,
        )
        ranking = f"{folder}/{filename_feature_rank_list_pkl(KPI)}"
        assert (
            run(async_optimised_clustering, folder, ranking, project_id=project_id, task_key=None)[
                0
            ]
            == "SUCCESS"
        )
        assert len(list_sub_directories(folder)) >= 2

    def test_clustering_task_on_a_segment(self, project_dir):
        from app.tasks import async_optimised_clustering, async_optimised_feature_rank

        project_id, folder = project_dir
        run(
            async_optimised_feature_rank,
            KPI,
            list(KPI_LIST),
            [],
            folder,
            project_id=project_id,
            task_key=None,
        )
        ranking = f"{folder}/{filename_feature_rank_list_pkl(KPI)}"
        run(async_optimised_clustering, folder, ranking, project_id=project_id, task_key=None)
        assert (
            run(
                async_optimised_clustering,
                f"{folder}/cluster_0",
                ranking,
                project_id=project_id,
                task_key=None,
            )[0]
            == "SUCCESS"
        )

    def test_clustering_task_without_ranking_fails(self, project_dir):
        from app.tasks import async_optimised_clustering

        project_id, folder = project_dir
        assert (
            run(
                async_optimised_clustering,
                folder,
                f"{folder}/nope.pkl",
                project_id=project_id,
                task_key=None,
            )[0]
            == "FAILURE"
        )

    @pytest.mark.xfail(
        strict=True, reason="time_series.py:151 calls DataFrame.last, removed in pandas 3"
    )
    def test_time_series_task_saves_figure(self, project_dir):
        from app.tasks import async_time_series_analysis

        project_id, folder = project_dir
        args = (folder, f"{folder}/{filename_raw_data_csv()}", KPI, 2, "Order Date", {}, ["Units"])
        status, error = run(async_time_series_analysis, *args, project_id=project_id, task_key=None)
        assert status == "SUCCESS", error

    @pytest.mark.xfail(
        strict=True, reason="time_series.py:151 calls DataFrame.last, removed in pandas 3"
    )
    def test_time_series_task_with_adjustment(self, project_dir):
        from app.tasks import async_time_series_analysis

        project_id, folder = project_dir
        args = (
            folder,
            f"{folder}/{filename_raw_data_csv()}",
            KPI,
            2,
            "Order Date",
            {"Units": "+5%"},
            ["Units"],
        )
        status, error = run(async_time_series_analysis, *args, project_id=project_id, task_key=None)
        assert status == "SUCCESS", error

    def test_time_series_task_unknown_regressor_fails(self, project_dir):
        from app.tasks import async_time_series_analysis

        project_id, folder = project_dir
        args = (folder, f"{folder}/{filename_raw_data_csv()}", KPI, 2, "Order Date", {}, ["Nope"])
        assert (
            run(async_time_series_analysis, *args, project_id=project_id, task_key=None)[0]
            == "FAILURE"
        )

    def test_connector_task_imports_table(self, project_dir, monkeypatch):
        from app import tasks

        class Cursor:
            description = [("a",), ("b",)]

            def execute(self, query):
                self.query = query

            def fetchall(self):
                return [(1, 2), (3, 4)]

            def close(self):
                pass

        class Connection:
            def cursor(self):
                return Cursor()

            def close(self):
                pass

        monkeypatch.setattr(tasks.mysql.connector, "connect", lambda **config: Connection())
        project_id, folder = project_dir
        path = f"{folder}/{filename_raw_data_csv()}"
        assert (
            run(tasks.async_connector_table, path, {}, "t", project_id=project_id, task_key=None)[0]
            == "SUCCESS"
        )
        assert pd.read_csv(path).to_dict("list") == {"a": [1, 3], "b": [2, 4]}

    def test_connector_task_reports_written_status(self, project_dir, monkeypatch):
        from app import tasks

        class Connection:
            def cursor(self):
                return type(
                    "C",
                    (),
                    {
                        "description": [("x",)],
                        "execute": lambda s, q: None,
                        "fetchall": lambda s: [],
                        "close": lambda s: None,
                    },
                )()

            def close(self):
                pass

        monkeypatch.setattr(tasks.mysql.connector, "connect", lambda **config: Connection())
        project_id, folder = project_dir
        _, result = run(
            tasks.async_connector_table,
            f"{folder}/{filename_raw_data_csv()}",
            {},
            "t",
            project_id=project_id,
            task_key=None,
        )
        assert result == {"status": "File saved and processing completed successfully."}

    @pytest.mark.xfail(
        strict=True,
        reason="async_connector_table catches every DB error and returns normally, so a failed import reports SUCCESS",
    )
    def test_connector_task_failure_is_reported(self, project_dir):
        from app.tasks import async_connector_table

        project_id, folder = project_dir
        config = {
            "host": "127.0.0.1",
            "port": 1,
            "user": "u",
            "password": "p",
            "connection_timeout": 1,
        }
        assert (
            run(
                async_connector_table,
                f"{folder}/x.csv",
                config,
                "t",
                project_id=project_id,
                task_key=None,
            )[0]
            == "FAILURE"
        )


# ---- decorators -----------------------------------------------------------------------


class TestValidateProject:
    def test_valid_project_passes(self, app, client):
        from app.decorator import validate_project

        project_id = create_project(client)
        with app.app_context():
            assert validate_project(project_id) is None

    def test_decorator_calls_through(self, app, client):
        from app.decorator import project_validation_decorator

        project_id = create_project(client)
        with app.app_context():
            assert (
                project_validation_decorator(lambda project_id: f"ran {project_id}")(
                    project_id=project_id
                )
                == f"ran {project_id}"
            )

    def test_unknown_project_is_rejected(self, app):
        from app.decorator import project_validation_decorator, validate_project

        with app.app_context():
            assert validate_project("missing")[1] == 400
            assert (
                project_validation_decorator(lambda project_id: "ran")(project_id="missing")[1]
                == 400
            )


class TestTaskManagerDecorator:
    def call(self, app, redis, project_id, body, status=202, task_id="t-1"):
        from app.decorator import task_manager_decorator

        @task_manager_decorator("demo")
        def route(project_id, task_key=None, task_params=None):
            return jsonify({"task_id": task_id, "key": task_key, "params": task_params}), status

        with app.test_request_context(json=body):
            return route(project_id=project_id)

    def test_records_started_task(self, app, client, redis, model):
        project_id = create_project(client)
        response, status = self.call(app, redis, project_id, {"kpi": KPI})
        assert status == 202 and redis.hget("running_demo_tasks", "t-1")
        assert model.get_project_by_id(project_id)["tasks"][0]["params"]["kpi"] == KPI

    def test_passes_stable_key_and_params(self, app, client, redis):
        from app.tasks import generate_task_key

        project_id = create_project(client)
        response, _ = self.call(app, redis, project_id, {"kpi": KPI})
        body = response.get_json()
        assert body["params"] == {"project_id": project_id, "task_name": "demo", "kpi": KPI}
        assert body["key"] == generate_task_key(**body["params"])

    def test_rejected_request_is_not_recorded(self, app, client, redis):
        project_id = create_project(client)
        _, status = self.call(app, redis, project_id, {"kpi": KPI}, status=400)
        assert status == 400 and not redis.exists("running_demo_tasks")
