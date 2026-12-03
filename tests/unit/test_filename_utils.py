"""Every name the backend stores on disk comes from here, so a name that
changes silently orphans every existing project's files."""

import os
import re
import uuid

import pytest

from app.utils import filename_utils as names

FIXED_NAMES = {
    names.filename_raw_data_csv: "data_raw.csv",
    names.filename_pre_label_data_csv: "data_pre_label.csv",
    names.filename_cluster_defs_dict_pkl: "dict_cluster_defs.pkl",
    names.filename_label_encoded_data_csv: "data_label_encode.csv",
    names.filename_one_hot_encoded_data_csv: "data_one_hot_encode.csv",
    names.filename_pre_one_hot_encoded_data_csv: "data_pre_one_hot_encode.csv",
    names.filename_main_data_csv: "data_main_cleaned.csv",
    names.filename_label_mapping_data_csv: "data_label_mapping.csv",
    names.filename_rev_label_encoded_dict_pkl: "dict_rev_label_encode_data.pkl",
    names.filename_rev_one_hot_encoded_dict_pkl: "dict_rev_one_hot_encode_data.pkl",
    names.filename_categorical_columns_list_pkl: "list_categorical_columns.pkl",
    names.feature_descriptions_csv: "feature_descriptions.csv",
    names.feature_descriptions_json: "feature_descriptions.json",
    names.filename_all_kpi_list_pkl: "list_all_kpi.pkl",
    names.filename_drop_columns_list_pkl: "list_drop_columns.pkl",
    names.filename_kpi_list_pkl: "list_kpi.pkl",
    names.filename_project_name_txt: "project_name.txt",
    names.filename_project_description_txt: "project_description.txt",
}

KPI_NAMES = {
    names.filename_feature_rank_score_df: ("df_feature_ranking_scores_", ".pkl"),
    names.filename_feature_rank_list_pkl: ("list_feature_ranking_", ".pkl"),
    names.filename_important_features_list_pkl: ("list_important_features_", ".pkl"),
    names.filename_time_series_figure_pkl: ("figure_time_series_", ".pkl"),
    names.filename_feature_rank_result_txt: ("results_", ".txt"),
}

fixed = pytest.mark.parametrize(
    "name_of, expected", FIXED_NAMES.items(), ids=lambda v: getattr(v, "__name__", v)
)
per_kpi = pytest.mark.parametrize(
    "name_of, parts", KPI_NAMES.items(), ids=lambda v: getattr(v, "__name__", "")
)


@fixed
def test_fixed_name_is_stable(name_of, expected):
    assert name_of() == expected


@fixed
def test_fixed_name_is_a_bare_file_name(name_of, expected):
    assert os.path.basename(name_of()) == name_of() and name_of().count(".") == 1


@fixed
def test_fixed_name_takes_no_arguments(name_of, expected):
    with pytest.raises(TypeError):
        name_of("extra")


@per_kpi
def test_kpi_name_embeds_the_kpi(name_of, parts):
    prefix, suffix = parts
    assert name_of("Revenue") == f"{prefix}Revenue{suffix}"


@per_kpi
def test_kpi_name_strips_unsafe_characters(name_of, parts):
    prefix, suffix = parts
    assert name_of("../Net Revenue ($)") == f"{prefix}NetRevenue{suffix}"


@per_kpi
def test_kpi_name_rejects_missing_kpi(name_of, parts):
    with pytest.raises(TypeError):
        name_of(None)


def test_project_uuid_is_a_uuid4():
    assert uuid.UUID(names.create_project_uuid()).version == 4


def test_project_uuid_is_unique():
    assert len({names.create_project_uuid() for _ in range(100)}) == 100


def test_project_uuid_takes_no_arguments():
    with pytest.raises(TypeError):
        names.create_project_uuid("seed")


@pytest.mark.parametrize(
    "format_name, suffix",
    [(names.directory_cluster_format, ""), (names.filename_cluster_format_csv, ".csv")],
)
class TestSegmentNames:
    def test_formats_a_number(self, format_name, suffix):
        assert format_name(3) == f"cluster_3{suffix}"

    def test_number_and_text_agree(self, format_name, suffix):
        assert format_name("12") == format_name(12)
        assert re.fullmatch(rf"cluster_12{re.escape(suffix)}", format_name(12))

    def test_requires_a_segment_number(self, format_name, suffix):
        with pytest.raises(TypeError):
            format_name()
