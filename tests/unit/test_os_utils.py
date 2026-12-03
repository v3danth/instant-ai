"""Filesystem helpers. Path checks guard every request that names a segment."""

import os

import pytest

from app.utils import os_utils


@pytest.fixture
def app_ctx(tmp_path):
    from app import app
    from config import Config

    with app.app_context():
        previous = app.config[Config.PROJECTS_DIR_VAR_NAME]
        app.config[Config.PROJECTS_DIR_VAR_NAME] = str(tmp_path)
        yield tmp_path
        app.config[Config.PROJECTS_DIR_VAR_NAME] = previous


class TestJoinSecure:
    def test_joins_inside_base(self, tmp_path):
        assert os_utils.os_path_join_secure(str(tmp_path), "a", "b") == str(tmp_path / "a" / "b")

    def test_normalises_harmless_dots(self, tmp_path):
        assert os_utils.os_path_join_secure(str(tmp_path), "a", "..", "b") == str(tmp_path / "b")

    @pytest.mark.parametrize("escape", [("..", "etc"), ("/etc",), ("a", "..", "..", "x")])
    def test_rejects_escape(self, tmp_path, escape):
        with pytest.raises(ValueError):
            os_utils.os_path_join_secure(str(tmp_path), *escape)

    @pytest.mark.xfail(
        strict=True,
        reason="the check is a string prefix test, so '../<base>x' reaches a sibling folder "
        "whose name starts with the base folder's name",
    )
    def test_rejects_sibling_with_same_prefix(self, tmp_path):
        base = tmp_path / "project"
        with pytest.raises(ValueError):
            os_utils.os_path_join_secure(str(base), "..", "project-other")


class TestDirectoryTree:
    def test_lists_nested_folders(self, tmp_path):
        (tmp_path / "cluster_0" / "cluster_1").mkdir(parents=True)
        tree = os_utils.get_directory_tree(str(tmp_path))
        assert tree["subcluster"][0]["name"] == "cluster_0"
        assert tree["subcluster"][0]["subcluster"][0]["name"] == "cluster_1"

    def test_ignores_files(self, tmp_path):
        (tmp_path / "data_raw.csv").write_text("a\n")
        assert os_utils.get_directory_tree(str(tmp_path)) == {
            "name": tmp_path.name,
            "subcluster": [],
        }

    def test_missing_folder_reports_error(self, tmp_path):
        assert "error" in os_utils.get_directory_tree(str(tmp_path / "missing"))


class TestProjectPaths:
    def test_root_of_project(self, app_ctx):
        assert os_utils.directory_project_path_full("p1", []) == str(app_ctx / "p1")

    def test_nested_segment(self, app_ctx):
        path = os_utils.directory_project_path_full("p1", [0, 2])
        assert path == str(app_ctx / "p1" / "cluster_0" / "cluster_2")

    def test_rejects_escape_through_segment_number(self, app_ctx):
        with pytest.raises(ValueError):
            os_utils.directory_project_path_full("p1", ["../../../etc"])

    def test_projects_dir_comes_from_config(self, app_ctx):
        assert os_utils.all_project_dir_path() == str(app_ctx)

    def test_projects_dir_is_read_per_call(self, app_ctx):
        from app import app
        from config import Config

        app.config[Config.PROJECTS_DIR_VAR_NAME] = "elsewhere"
        assert os_utils.all_project_dir_path() == "elsewhere"

    def test_projects_dir_needs_app_context(self):
        with pytest.raises(RuntimeError):
            os_utils.all_project_dir_path()


class TestCreateDirectory:
    def test_creates_nested(self, tmp_path):
        result = os_utils.create_directory(str(tmp_path), "a", "b")
        assert result["status"] == "success" and (tmp_path / "a" / "b").is_dir()

    def test_existing_folder_is_fine(self, tmp_path):
        os_utils.create_directory(str(tmp_path), "a")
        assert os_utils.create_directory(str(tmp_path), "a")["status"] == "success"

    def test_reports_failure_when_a_file_is_in_the_way(self, tmp_path):
        (tmp_path / "a").write_text("x")
        assert os_utils.create_directory(str(tmp_path), "a", "b")["status"] == "error"


class TestListSubDirectories:
    def test_lists_only_folders(self, tmp_path):
        (tmp_path / "cluster_0").mkdir()
        (tmp_path / "data_raw.csv").write_text("a\n")
        assert os_utils.list_sub_directories(str(tmp_path)) == ["cluster_0"]

    def test_empty_folder(self, tmp_path):
        assert os_utils.list_sub_directories(str(tmp_path)) == []

    def test_missing_folder_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            os_utils.list_sub_directories(str(tmp_path / "missing"))


class TestRankingFilePresent:
    def test_finds_ranking_file(self, tmp_path):
        (tmp_path / "list_feature_ranking_Revenue.pkl").write_bytes(b"")
        assert os_utils.is_feature_ranking_file_present(str(tmp_path))

    def test_finds_any_kpi(self, tmp_path):
        (tmp_path / "list_feature_ranking_Net_Margin_2.pkl").write_bytes(b"")
        assert os_utils.is_feature_ranking_file_present(str(tmp_path))

    def test_ignores_other_files(self, tmp_path):
        (tmp_path / "df_feature_ranking_scores_Revenue.pkl").write_bytes(b"")
        assert not os_utils.is_feature_ranking_file_present(str(tmp_path))


class TestPickle:
    def test_round_trip(self, tmp_path):
        path = str(tmp_path / "x.pkl")
        assert os_utils.save_to_pickle({"a": [1, 2]}, path)
        assert os_utils.load_from_pickle(path) == {"a": [1, 2]}

    def test_overwrites(self, tmp_path):
        path = str(tmp_path / "x.pkl")
        os_utils.save_to_pickle(1, path)
        os_utils.save_to_pickle(2, path)
        assert os_utils.load_from_pickle(path) == 2

    def test_save_to_missing_folder_returns_false(self, tmp_path):
        assert os_utils.save_to_pickle(1, str(tmp_path / "missing" / "x.pkl")) is False

    def test_load_missing_returns_none(self, tmp_path):
        assert os_utils.load_from_pickle(str(tmp_path / "missing.pkl")) is None

    def test_load_none_value(self, tmp_path):
        path = str(tmp_path / "x.pkl")
        os_utils.save_to_pickle(None, path)
        assert os_utils.load_from_pickle(path) is None and os.path.getsize(path) > 0

    @pytest.mark.xfail(
        strict=True,
        raises=EOFError,
        reason="only UnpicklingError and IOError are caught, so an empty or truncated file "
        "raises instead of returning None",
    )
    def test_load_empty_file_returns_none(self, tmp_path):
        path = tmp_path / "empty.pkl"
        path.write_bytes(b"")
        assert os_utils.load_from_pickle(str(path)) is None
