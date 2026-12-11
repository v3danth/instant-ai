"""Segmentation: labelling rows, defining segments and writing them out."""

import os

import pandas as pd
import pytest

from app.ml_models import cluster
from app.utils.filename_utils import (
    filename_categorical_columns_list_pkl,
    filename_cluster_defs_dict_pkl,
    filename_one_hot_encoded_data_csv,
    filename_raw_data_csv,
    filename_rev_one_hot_encoded_dict_pkl,
)
from app.utils.os_utils import load_from_pickle, save_to_pickle
from tests.sample_data import sales_frame, separated_groups, two_blobs


@pytest.fixture(scope="module")
def blobs():
    return two_blobs()


class TestGaussianClustering:
    def test_labels_every_row(self, blobs):
        labelled, k = cluster.gaussian_clustering(blobs.copy(), ["f", "g"])
        assert labelled["hierarchical_cluster"].nunique() == k and len(labelled) == len(blobs)

    def test_separated_groups_never_share_a_segment(self, blobs):
        labelled, _ = cluster.gaussian_clustering(blobs.copy(), ["f", "g"])
        low = set(labelled["hierarchical_cluster"][:40])
        high = set(labelled["hierarchical_cluster"][40:])
        assert not low & high

    def test_two_groups_give_two_segments(self, blobs):
        assert cluster.gaussian_clustering(blobs.copy(), ["f", "g"])[1] == 2

    @pytest.mark.parametrize("groups, seed", [(2, 1), (3, 0), (5, 2)])
    def test_number_of_segments_matches_groups(self, groups, seed):
        """(2, 1) is the dataset where a single GMM start settled in a poor optimum."""
        assert cluster.gaussian_clustering(separated_groups(groups, seed), ["f", "g"])[1] == groups

    def test_unknown_feature_raises(self, blobs):
        with pytest.raises(KeyError):
            cluster.gaussian_clustering(blobs.copy(), ["missing"])

    def test_blank_cells_do_not_stop_the_split_and_every_row_gets_a_segment(self, blobs):
        gappy = blobs.astype({"f": float}).copy()
        gappy.loc[gappy.index[::9], "f"] = float("nan")
        labelled, k = cluster.gaussian_clustering(gappy, ["f", "g"])
        assert k == 2 and labelled["hierarchical_cluster"].notna().all()

    def test_blank_cells_stay_blank_in_the_data_that_is_returned(self, blobs):
        gappy = blobs.astype({"f": float}).copy()
        gappy.loc[gappy.index[::9], "f"] = float("nan")
        labelled, _ = cluster.gaussian_clustering(gappy, ["f", "g"])
        assert labelled["f"].isna().sum() == len(blobs.index[::9])


class TestHierarchicalClustering:
    def test_requested_number_of_segments(self, blobs):
        out, definitions, _ = cluster.hierarchical_clustering_auto(blobs, ["f", "g"], 2)
        assert out["hierarchical_cluster"].nunique() == 2 and sorted(definitions) == [0, 1]

    def test_target_summary_sums_per_segment(self, blobs):
        df = blobs.assign(t=1)
        _, _, summary = cluster.hierarchical_clustering_auto(df, ["f", "g"], 2, cluster_target="t")
        assert sorted(summary["total_t"]) == [40, 40]

    def test_does_not_mutate_input(self, blobs):
        before = blobs.copy()
        cluster.hierarchical_clustering_auto(blobs, ["f", "g"], 2)
        pd.testing.assert_frame_equal(blobs, before)

    def test_too_many_segments_raise(self, blobs):
        with pytest.raises(ValueError):
            cluster.hierarchical_clustering_auto(blobs.head(3), ["f", "g"], 5)


class TestClusterDefinitions:
    @pytest.fixture
    def labelled(self):
        return pd.DataFrame(
            {"x": [0.0, 0.0, 10.0, 10.0], "y": [1.0, 1.0, 1.0, 1.0], "c": [0, 0, 1, 1]}
        )

    def test_means_and_z_scores(self, labelled):
        definitions = cluster.segment_definitions(labelled, ["x", "y"], "c")
        high = definitions[1].set_index("feature")
        assert high.loc["x", "cluster_mean"] == 10 and high.loc["x", "overall_mean"] == 5
        assert (
            high.loc["x", "z_score"] > 0 > definitions[0].set_index("feature").loc["x", "z_score"]
        )

    def test_most_distinctive_feature_first(self, labelled):
        definitions = cluster.segment_definitions(labelled, ["y", "x"], "c")
        assert definitions[0]["feature"].tolist() == ["x", "y"]

    def test_constant_feature_does_not_divide_by_zero(self, labelled):
        definitions = cluster.segment_definitions(labelled, ["y"], "c")
        assert definitions[0]["z_score"].tolist() == [0]


class TestClusterWeights:
    def test_returns_definition(self):
        frame = pd.DataFrame({"feature": ["x"]})
        assert cluster.get_cluster_weights({1: frame}, 1) is frame

    def test_each_label_has_its_own(self):
        a, b = pd.DataFrame({"f": [1]}), pd.DataFrame({"f": [2]})
        assert cluster.get_cluster_weights({0: a, 1: b}, 0) is a

    def test_unknown_label_gives_empty_frame(self):
        assert cluster.get_cluster_weights({}, 7).empty


class TestRemoveSegments:
    def test_removes_segment_folders_and_their_children(self, tmp_path):
        (tmp_path / "cluster_0" / "cluster_1").mkdir(parents=True)
        (tmp_path / "cluster_12").mkdir()
        cluster.remove_segments(str(tmp_path))
        assert list(tmp_path.iterdir()) == []

    def test_keeps_files_and_other_folders(self, tmp_path):
        (tmp_path / "data_raw.csv").write_text("a\n")
        (tmp_path / "cluster_x").mkdir()
        (tmp_path / "cluster_3.csv").write_text("a\n")
        cluster.remove_segments(str(tmp_path))
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "cluster_3.csv",
            "cluster_x",
            "data_raw.csv",
        ]

    def test_missing_folder_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            cluster.remove_segments(str(tmp_path / "missing"))


class TestWriteSegments:
    def test_one_folder_per_segment_with_all_files(self, tmp_path):
        data = sales_frame(rows=20).assign(hierarchical_cluster=[0] * 12 + [1] * 8)
        cluster.hierarchical_clustering_to_csv(data, str(tmp_path))
        for label, rows in ((0, 12), (1, 8)):
            folder = tmp_path / f"cluster_{label}"
            assert len(pd.read_csv(folder / filename_raw_data_csv())) == rows
            for name in (
                filename_one_hot_encoded_data_csv(),
                filename_rev_one_hot_encoded_dict_pkl(),
                filename_categorical_columns_list_pkl(),
            ):
                assert (folder / name).exists(), name

    def test_label_column_is_not_written(self, tmp_path):
        data = sales_frame(rows=10).assign(hierarchical_cluster=0)
        cluster.hierarchical_clustering_to_csv(data, str(tmp_path))
        assert "hierarchical_cluster" not in pd.read_csv(
            tmp_path / "cluster_0" / filename_raw_data_csv()
        )

    def test_missing_label_column_raises(self, tmp_path):
        with pytest.raises(KeyError):
            cluster.hierarchical_clustering_to_csv(sales_frame(rows=5), str(tmp_path))


class TestOptimisedClustering:
    @pytest.fixture
    def segment_inputs(self, tmp_path):
        sales_frame(rows=200).to_csv(tmp_path / filename_raw_data_csv(), index=False)
        save_to_pickle(["Units", "Discount", "Revenue"], str(tmp_path / "features.pkl"))
        return tmp_path

    def run(self, folder):
        cluster.optimised_clustering(
            str(folder), str(folder / filename_raw_data_csv()), str(folder / "features.pkl")
        )

    def test_definitions_describe_their_own_rows(self, segment_inputs):
        self.run(segment_inputs)
        definitions = load_from_pickle(str(segment_inputs / filename_cluster_defs_dict_pkl()))
        for folder in sorted(segment_inputs.glob("cluster_*")):
            rows = pd.read_csv(folder / filename_raw_data_csv())
            means = definitions[int(folder.name.removeprefix("cluster_"))].set_index("feature")
            assert means.loc["Units", "cluster_mean"] == pytest.approx(
                rows["Units"].mean()
            ), folder.name

    def test_resplit_removes_old_segments(self, segment_inputs):
        stale = segment_inputs / "cluster_9" / "cluster_0"
        stale.mkdir(parents=True)
        self.run(segment_inputs)
        assert not (segment_inputs / "cluster_9").exists()

    def test_segments_partition_the_rows(self, segment_inputs):
        cluster.optimised_clustering(
            str(segment_inputs),
            str(segment_inputs / filename_raw_data_csv()),
            str(segment_inputs / "features.pkl"),
        )
        folders = [d for d in os.listdir(segment_inputs) if d.startswith("cluster_")]
        total = sum(len(pd.read_csv(segment_inputs / d / filename_raw_data_csv())) for d in folders)
        assert len(folders) >= 2 and total == 200

    def test_segment_rows_keep_original_text(self, segment_inputs):
        cluster.optimised_clustering(
            str(segment_inputs),
            str(segment_inputs / filename_raw_data_csv()),
            str(segment_inputs / "features.pkl"),
        )
        rows = pd.read_csv(segment_inputs / "cluster_0" / filename_raw_data_csv())
        assert set(rows["Region"]) <= {"North", "South", "East", "West"}
        assert load_from_pickle(str(segment_inputs / filename_cluster_defs_dict_pkl()))

    def test_missing_feature_list_raises(self, segment_inputs):
        with pytest.raises(KeyError):
            cluster.optimised_clustering(
                str(segment_inputs),
                str(segment_inputs / filename_raw_data_csv()),
                str(segment_inputs / "nope.pkl"),
            )
