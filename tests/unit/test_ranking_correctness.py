"""The driver ranking must be right, not just run: these use data with known
drivers (see `signed_drivers`). The full measurement is evals/ranking_eval.py."""

import contextlib
import io

import numpy as np
import pytest

from app.ml_models import feature_rank
from app.ml_models.feature_ranking_ulits.feature_ranking_time_series import (
    ensemble_feature_importance_auto,
)
from app.utils.filename_utils import filename_feature_rank_score_df
from app.utils.os_utils import load_from_pickle
from tests.sample_data import (
    KPI,
    KPI_LIST,
    NOISE_FEATURES,
    SIGNED_DRIVERS,
    importance_frame,
    sales_frame,
    signed_drivers,
)

UNSEEDED = pytest.mark.xfail(strict=True, reason="built without random_state")
METHODS = [
    "mutual_info",
    pytest.param("extra_trees", marks=UNSEEDED),
    "seq_feature_selector",
    pytest.param("random_forest", marks=UNSEEDED),
    pytest.param("permutation_importance_svr", marks=UNSEEDED),
]


def quietly(func, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args, **kwargs)


def method_order(method, x, y):
    """Feature order as the ensemble consumes it (rank 1 first)."""
    result = quietly(feature_rank.execute_feature_ranking_algorithm, method, x, y, list(x.columns))
    ranked = feature_rank.compute_rank_score(
        feature_rank.normalize_importance(result), method, {method: 1}
    )
    return ranked.sort_values("Rank")["Feature"].tolist()


@pytest.fixture(scope="module")
def drivers():
    return signed_drivers(rows=600)


@pytest.mark.xfail(
    strict=True,
    reason="random_forest pairs names in argsort order with importances in column order",
)
def test_random_forest_credits_each_feature_with_its_own_importance(drivers):
    assert method_order("random_forest", *drivers)[0] == "neg_strong"


@pytest.mark.xfail(
    strict=True,
    reason="seq_feature_selector sorts by signed coefficient, so a negative driver is last",
)
def test_sequential_selector_ranks_by_size_not_sign(drivers):
    assert method_order("seq_feature_selector", *drivers)[:3] == SIGNED_DRIVERS


@pytest.mark.xfail(strict=True, reason="two of the four ranking methods produce inverted orders")
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_real_drivers_outrank_noise(seed):
    """2000 rows: at 600 the inverted methods are sometimes outvoted by luck."""
    x, y = signed_drivers(seed=seed, rows=2000)
    order = quietly(feature_rank.compute_feature_rankings, x.assign(target=y), "target", [])
    order = order["Feature"].tolist()
    assert order[:3] == SIGNED_DRIVERS and set(order[3:]) == set(NOISE_FEATURES)


@pytest.mark.parametrize("method", METHODS)
def test_method_is_reproducible(method, drivers):
    runs = []
    for global_seed in (1, 2):
        np.random.seed(global_seed)  # code that forgets random_state draws from here
        result = quietly(
            feature_rank.execute_feature_ranking_algorithm,
            method,
            *drivers,
            list(drivers[0].columns),
        )
        runs.append(result.set_index("Feature")["Importance"].sort_index())
    np.testing.assert_allclose(runs[0], runs[1])


@pytest.mark.xfail(
    strict=True,
    reason="the linear model runs on unscaled features, so its importance depends on units",
)
def test_linear_importance_does_not_depend_on_units(drivers):
    x, y = drivers
    pick = lambda r: r.set_index("feature").loc["neg_strong", "linear_importance"]  # noqa: E731
    before = quietly(ensemble_feature_importance_auto, x.assign(target=y), "target")
    after = quietly(
        ensemble_feature_importance_auto,
        x.assign(neg_strong=x.neg_strong * 1000, target=y),
        "target",
    )
    assert pick(after) == pytest.approx(pick(before), rel=0.01)


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="the one-hot ranking has no way to exclude the project's other KPIs",
)
def test_onehot_ranking_excludes_other_kpis(tmp_path):
    path = tmp_path / "data.csv"
    sales_frame(rows=200).to_csv(path, index=False)
    other_kpis = [k for k in KPI_LIST if k != KPI]
    quietly(
        feature_rank.generate_optimized_feature_rankings_one_hot_encoded,
        KPI,
        str(tmp_path),
        str(path),
        other_kpis=other_kpis,
    )
    scores = load_from_pickle(str(tmp_path / filename_feature_rank_score_df(KPI)))
    assert not set(other_kpis) & set(scores["feature"])


@pytest.mark.xfail(
    strict=True, reason="compute_feature_rankings appends the KPI to the caller's list"
)
def test_compute_feature_rankings_leaves_kpi_list_alone(drivers):
    x, y = drivers
    kpis = ["other"]
    quietly(feature_rank.compute_feature_rankings, x.assign(target=y, other=y), "target", kpis)
    assert kpis == ["other"]


@pytest.mark.xfail(strict=True, reason="min-max scaling divides by zero when every score is equal")
def test_impact_score_of_equal_features_is_not_nan():
    df = importance_frame([1.0, 1.0]).rename(columns={"Importance": "Weighted_Rank_Score"})
    assert feature_rank.compute_impact_score(df)["Impact_Score"].notna().all()
