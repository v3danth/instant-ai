"""Ranking, segmentation and drill-down on one shared analysed project.

These pin the current file-per-segment behaviour so the storage refactor can
be checked against them: the API responses must not change."""

import io
import os

import pandas as pd
import pytest

from tests.conftest import run_task, segment, segment_sizes
from tests.sample_data import CATEGORICAL, KPI, KPI_LIST, NUMERIC_DRIVERS, sales_frame

pytestmark = pytest.mark.services


@pytest.fixture(scope="module")
def project(analysed_project):
    return analysed_project[0]


@pytest.fixture(scope="module")
def root_summary(analysed_project):
    return analysed_project[1]


def segment_dir(app, project_id, path):
    from app.utils.os_utils import directory_project_path_full

    with app.app_context():
        return directory_project_path_full(project_id, path)


def test_ranking_weights_at_root(client, project):
    resp = client.post(f"/projects/{project}/features/weight/label", json={"path": [], "kpi": KPI})
    weights = resp.get_json()
    assert resp.status_code == 200
    assert weights and set(weights[0]) == {"Feature", "Impact_Score"}
    assert all(0 <= w["Impact_Score"] <= 1 for w in weights)


def test_segmenting_needs_ranking_first(client, project):
    resp = client.post(
        f"/projects/{project}/clusters/subcluster", json={"kpi": "Margin", "level": 0, "path": []}
    )
    assert resp.status_code == 404


def test_root_split_partitions_every_row(root_summary):
    sizes = segment_sizes(root_summary)
    assert len(sizes) >= 2
    assert sum(sizes.values()) == len(sales_frame())


def test_clusters_lists_segment_names(client, project, root_summary):
    clusters = client.post(f"/projects/{project}/clusters", json={"path": []}).get_json()[
        "clusters"
    ]
    assert sorted(clusters) == sorted(segment_sizes(root_summary))


def test_download_returns_segment_rows(client, project, root_summary):
    sizes = segment_sizes(root_summary)
    resp = client.post(f"/projects/{project}/clusters/download", json={"path": [0]})
    assert resp.status_code == 200
    assert len(pd.read_csv(io.BytesIO(resp.data))) == sizes["cluster_0"]


def test_unknown_segment_is_404(client, project):
    for endpoint in ("clusters", "clusters/download", "features/weight/label"):
        resp = client.post(f"/projects/{project}/{endpoint}", json={"path": [99], "kpi": KPI})
        assert resp.status_code == 404, endpoint


def test_definitions_exist_for_each_segment(client, project, root_summary):
    for name in segment_sizes(root_summary):
        label = int(name.removeprefix("cluster_"))
        resp = client.post(
            f"/projects/{project}/clusters/defination",
            json={"path": [], "kpi": KPI, "cluster_no": label},
        )
        assert resp.status_code == 200
        assert resp.get_json(), f"no definition for {name}"


@pytest.mark.xfail(
    strict=True,
    reason="segments come from a Gaussian mixture, definitions from a separate agglomerative "
    "clustering, so a definition describes rows that are not in its segment",
)
def test_definitions_describe_the_segment_rows(client, project, root_summary):
    for name in segment_sizes(root_summary):
        label = int(name.removeprefix("cluster_"))
        rows = client.post(f"/projects/{project}/clusters/download", json={"path": [label]})
        segment_means = pd.read_csv(io.BytesIO(rows.data))[NUMERIC_DRIVERS].mean()
        definition = client.post(
            f"/projects/{project}/clusters/defination",
            json={"path": [], "kpi": KPI, "cluster_no": label},
        ).get_json()
        defined_means = {
            d["feature"]: d["cluster_mean"] for d in definition if d["feature"] in NUMERIC_DRIVERS
        }
        assert defined_means == pytest.approx(segment_means[list(defined_means)].to_dict()), name


def test_drill_down_splits_a_segment(client, project, root_summary):
    parent = segment_sizes(root_summary)["cluster_0"]
    children = segment_sizes(segment(client, project, [0]))
    assert len(children) >= 2
    assert sum(children.values()) == parent


def test_categorical_columns_of_a_segment(client, project):
    resp = client.post(f"/projects/{project}/time-series/categorical-columns", json={"path": [0]})
    assert resp.status_code == 200
    assert set(resp.get_json()["categorical_columns"]) >= set(CATEGORICAL)


def test_encoded_columns_reject_numeric_column(client, project):
    resp = client.post(
        f"/projects/{project}/time-series/encoded-columns",
        json={"path": [0], "column_name": "Units"},
    )
    assert resp.status_code == 400


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="the saved categorical list includes the date column but the encoder was fit "
    "without it, so get_feature_names_out raises whenever the data has a date",
)
def test_encoded_columns_of_a_segment(client, project):
    resp = client.post(
        f"/projects/{project}/time-series/encoded-columns",
        json={"path": [0], "column_name": "Region"},
    )
    assert resp.status_code == 200
    assert all(c.startswith("Region_") for c in resp.get_json()["categorical_column"])


def test_segment_feature_rankings(client, project):
    body = {"path": [0], "kpi": KPI, "kpi_list": KPI_LIST, "important_features": NUMERIC_DRIVERS}
    run_task(client, project, "features/label", body)
    label = client.post(
        f"/projects/{project}/features/weight/label", json={"path": [0], "kpi": KPI}
    )
    assert label.status_code == 200 and label.get_json()

    run_task(client, project, "features/onehot", {"path": [0], "kpi": KPI})
    onehot = client.post(
        f"/projects/{project}/features/weight/onehot", json={"path": [0], "kpi": KPI}
    )
    assert onehot.status_code == 200 and onehot.get_json()


def test_onehot_weights_missing_before_ranking(client, project):
    resp = client.post(
        f"/projects/{project}/features/weight/onehot", json={"path": [1], "kpi": "Margin"}
    )
    assert resp.status_code == 400


@pytest.mark.xfail(
    strict=True,
    reason="re-splitting writes the new cluster_N folders without removing old ones, so a "
    "segment from an earlier split is still listed",
)
def test_resplit_drops_stale_segments(app, client, project):
    stale = os.path.join(segment_dir(app, project, [1]), "cluster_9")
    os.makedirs(stale)
    sales_frame(rows=5).to_csv(os.path.join(stale, "data_raw.csv"), index=False)

    names = segment_sizes(segment(client, project, [1]))
    assert "cluster_9" not in names
