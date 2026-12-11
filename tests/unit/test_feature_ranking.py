"""Feature ranking: each method must put the true driver first."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.tree import DecisionTreeRegressor

from app.ml_models import feature_rank
from app.ml_models.feature_ranking_ulits.extra_trees import extra_trees
from app.ml_models.feature_ranking_ulits.f_test_anova import f_test_anova
from app.ml_models.feature_ranking_ulits.feature_ranking_time_series import (
    _extract_importance,
    _normalize_importances,
    ensemble_feature_importance_auto,
)
from app.ml_models.feature_ranking_ulits.mutual_info import mutual_info
from app.ml_models.feature_ranking_ulits.permutation_importance_svr import (
    permutation_importance_svr,
)
from app.ml_models.feature_ranking_ulits.random_forest import random_forest
from app.ml_models.feature_ranking_ulits.seq_feature_selector import perform_feature_selection
from app.utils.filename_utils import filename_feature_rank_list_pkl, filename_feature_rank_score_df
from app.utils.os_utils import load_from_pickle
from tests.sample_data import KPI, KPI_LIST, driver_frame, importance_frame, sales_frame

FEATURES = ["strong", "weak", "noise"]


@pytest.fixture(scope="module")
def drivers():
    return driver_frame()


def short_y(drivers):
    x, y = drivers
    return x, y.iloc[:-5]


# ---- individual ranking methods ---------------------------------------------


class TestExtraTrees:
    def test_true_driver_first(self, drivers):
        assert extra_trees(*drivers)["Feature"].iloc[0] == "strong"

    def test_importances_sum_to_one(self, drivers):
        assert extra_trees(*drivers)["Importance"].sum() == pytest.approx(1)

    def test_mismatched_lengths_raise(self, drivers):
        with pytest.raises(ValueError):
            extra_trees(*short_y(drivers))


@pytest.mark.parametrize("rank", [f_test_anova, mutual_info])
class TestSelectKBestRankers:
    def test_true_driver_first(self, rank, drivers):
        assert rank(*drivers, 3)["Feature"].iloc[0] == "strong"

    def test_scores_every_feature(self, rank, drivers):
        assert sorted(rank(*drivers, 3)["Feature"]) == sorted(FEATURES)

    def test_mismatched_lengths_raise(self, rank, drivers):
        with pytest.raises(ValueError):
            rank(*short_y(drivers), 3)


class TestPermutationImportanceSvr:
    def test_true_driver_first(self, drivers):
        x, y = drivers
        assert permutation_importance_svr(x, y, 3, x.columns)["Feature"].iloc[0] == "strong"

    def test_returns_top_k(self, drivers):
        x, y = drivers
        assert len(permutation_importance_svr(x, y, 2, x.columns)) == 2

    def test_mismatched_lengths_raise(self, drivers):
        x, y = short_y(drivers)
        with pytest.raises(ValueError):
            permutation_importance_svr(x, y, 3, x.columns)


class TestRandomForest:
    def test_true_driver_selected_last(self, drivers):
        names, _, _ = random_forest(*drivers, 3)
        assert names[-1] == "strong", "argsort puts the most important feature last"

    def test_returns_scaled_matrix_and_model(self, drivers):
        names, scaled, model = random_forest(*drivers, 2)
        assert len(names) == 2 and scaled.shape == (120, 3)
        assert np.allclose(scaled.mean(axis=0), 0) and len(model.feature_importances_) == 3

    def test_mismatched_lengths_raise(self, drivers):
        with pytest.raises(ValueError):
            random_forest(*short_y(drivers), 3)


class TestSequentialSelector:
    def test_selects_true_driver_first(self, drivers):
        names, _, _ = perform_feature_selection(*drivers, 1)
        assert list(names) == ["strong"]

    def test_selects_k_features(self, drivers):
        names, scaled, selector = perform_feature_selection(*drivers, 2)
        assert set(names) == {"strong", "weak"} and len(selector.k_feature_idx_) == 2

    def test_k_above_feature_count_raises(self, drivers):
        with pytest.raises(AttributeError):
            perform_feature_selection(*drivers, 5)


class TestEnsembleImportance:
    def test_regression_ranks_true_driver_first(self, drivers):
        x, y = drivers
        result = ensemble_feature_importance_auto(x.assign(target=y), "target")
        assert result["feature"].iloc[0] == "strong"
        assert result["final_importance"].sum() == pytest.approx(1)

    def test_low_cardinality_target_is_classification(self, drivers):
        x, _ = drivers
        df = x.assign(target=(x["strong"] > 0).astype(int))
        assert ensemble_feature_importance_auto(df, "target")["feature"].iloc[0] == "strong"

    def test_missing_target_raises(self, drivers):
        with pytest.raises(KeyError):
            ensemble_feature_importance_auto(drivers[0], "target")


class TestExtractImportance:
    def test_tree_model_importances(self, drivers):
        model = DecisionTreeRegressor(random_state=0).fit(*drivers)
        assert np.allclose(_extract_importance(model, FEATURES), model.feature_importances_)

    def test_linear_coefficients_as_magnitudes(self, drivers):
        x, y = drivers
        lasso = Lasso(alpha=0.01).fit(x, y)
        assert np.allclose(_extract_importance(lasso, FEATURES), np.abs(lasso.coef_))
        logistic = LogisticRegression().fit(x, (y > 0).astype(int))
        assert _extract_importance(logistic, FEATURES).shape == (3,)

    def test_unknown_model_gives_zeros(self):
        assert _extract_importance(object(), FEATURES).tolist() == [0, 0, 0]


class TestNormalizeImportances:
    def test_sums_to_one(self):
        assert _normalize_importances(np.array([1.0, 3.0])).tolist() == [0.25, 0.75]

    def test_all_zero_stays_zero(self):
        assert _normalize_importances(np.zeros(3)).tolist() == [0, 0, 0]

    def test_rejects_non_array(self):
        with pytest.raises(AttributeError):
            _normalize_importances([1.0, 2.0])


# ---- feature_rank pipeline -------------------------------------------------


class TestExecuteAlgorithm:
    @pytest.mark.parametrize(
        "algorithm", ["mutual_info", "extra_trees", "random_forest", "seq_feature_selector"]
    )
    def test_returns_feature_importances(self, drivers, algorithm):
        result = feature_rank.execute_feature_ranking_algorithm(algorithm, *drivers, FEATURES)
        assert {"Feature", "Importance"} <= set(result.columns) and "strong" in set(
            result["Feature"]
        )

    def test_permutation_importance_is_available(self, drivers):
        result = feature_rank.execute_feature_ranking_algorithm(
            "permutation_importance_svr", *drivers, FEATURES
        )
        assert result["Feature"].iloc[0] == "strong"

    @pytest.mark.parametrize("algorithm", ["unknown", "f_test_anova"])
    def test_unknown_or_disabled_algorithm_returns_none(self, drivers, algorithm):
        assert feature_rank.execute_feature_ranking_algorithm(algorithm, *drivers, FEATURES) is None


class TestScaledToUnitRange:
    def test_scales_lowest_to_zero_and_highest_to_one(self):
        out = feature_rank.scaled_to_unit_range(pd.Series([2.0, 4.0, 6.0]))
        assert out.tolist() == [0, 0.5, 1]

    def test_equal_values_are_all_one(self):
        assert feature_rank.scaled_to_unit_range(pd.Series([3.0, 3.0])).tolist() == [1.0, 1.0]

    def test_rejects_text(self):
        with pytest.raises(TypeError):
            feature_rank.scaled_to_unit_range(pd.Series(["a", "b"]))


class TestNormalizeImportance:
    def test_scales_to_unit_range(self):
        out = feature_rank.normalize_importance(importance_frame([2.0, 4.0, 6.0]))
        assert out["Normalized_Importance"].tolist() == [0, 0.5, 1]

    def test_negative_importances_are_shifted(self):
        out = feature_rank.normalize_importance(importance_frame([-1.0, 1.0]))
        assert out["Normalized_Importance"].tolist() == [0, 1]

    def test_equal_importances_are_not_nan(self):
        out = feature_rank.normalize_importance(importance_frame([1.0, 1.0]))
        assert out["Normalized_Importance"].notna().all()


class TestComputeRankScore:
    def test_best_feature_gets_full_weight(self):
        scored = feature_rank.compute_rank_score(
            feature_rank.normalize_importance(importance_frame([0.1, 0.9])),
            "mutual_info",
            {"mutual_info": 1.5},
        )
        assert scored.set_index("Feature")["Weighted_Rank_Score"].to_dict() == {
            "f1": 1.5,
            "f0": 0.75,
        }

    def test_ties_share_a_rank(self):
        frame = importance_frame([0.5, 0.5, 0.1]).assign(Normalized_Importance=[1.0, 1.0, 0.0])
        scored = feature_rank.compute_rank_score(frame, "a", {"a": 1})
        assert scored["Rank"].tolist() == [1, 1, 2]

    def test_unknown_algorithm_weight_raises(self):
        with pytest.raises(KeyError):
            feature_rank.compute_rank_score(
                importance_frame([1.0]).assign(Normalized_Importance=[1.0]), "x", {}
            )


class TestComputeImpactScore:
    def test_sums_weighted_scores_and_scales(self):
        df = pd.DataFrame(
            {
                "Feature": ["a", "b"],
                "Weighted_Rank_Score": [1.0, 0.5],
                "Weighted_Rank_Score_x": [1.0, 0.0],
            }
        )
        assert feature_rank.compute_impact_score(df)["Impact_Score"].tolist() == [1, 0]

    def test_missing_scores_count_as_zero(self):
        df = pd.DataFrame({"Feature": ["a", "b", "c"], "Weighted_Rank_Score": [1.0, None, 0.5]})
        assert feature_rank.compute_impact_score(df)["Impact_Score"].tolist() == [1, 0, 0.5]

    def test_no_score_columns_gives_equal_scores(self):
        out = feature_rank.compute_impact_score(pd.DataFrame({"Feature": ["a", "b"]}))
        assert out["Impact_Score"].tolist() == [1.0, 1.0]


class TestRunAllAlgorithms:
    def test_one_score_column_per_algorithm(self, drivers):
        out = feature_rank.run_all_ranking_algorithms(
            ["mutual_info", "extra_trees"], *drivers, FEATURES, {"mutual_info": 1, "extra_trees": 1}
        )
        assert sorted(out["Feature"]) == sorted(FEATURES)
        assert len(out.filter(like="Weighted_Rank_Score").columns) == 2

    def test_skips_algorithms_that_return_nothing(self, drivers):
        out = feature_rank.run_all_ranking_algorithms(
            ["f_test_anova", "extra_trees"], *drivers, FEATURES, {"extra_trees": 1}
        )
        assert len(out.filter(like="Weighted_Rank_Score").columns) == 1

    def test_missing_weight_raises(self, drivers):
        with pytest.raises(KeyError):
            feature_rank.run_all_ranking_algorithms(["extra_trees"], *drivers, FEATURES, {})


class TestComputeFeatureRankings:
    def test_true_driver_first(self, drivers):
        x, y = drivers
        top = feature_rank.compute_feature_rankings(x.assign(target=y), "target", [])
        assert top["Feature"].iloc[0] == "strong" and top["Impact_Score"].iloc[0] == 1

    def test_other_kpis_are_not_features(self, drivers):
        x, y = drivers
        top = feature_rank.compute_feature_rankings(
            x.assign(target=y, other=y * 2), "target", ["other"]
        )
        assert "other" not in set(top["Feature"])

    def test_missing_kpi_raises(self, drivers):
        with pytest.raises(KeyError):
            feature_rank.compute_feature_rankings(drivers[0], "target", [])


class TestExtractFeatureVariables:
    def test_excludes_kpis(self):
        assert feature_rank.extract_feature_variables(
            pd.DataFrame(columns=["a", "b", "k"]), ["k"]
        ) == ["a", "b"]

    def test_no_kpis_keeps_all(self):
        assert feature_rank.extract_feature_variables(pd.DataFrame(columns=["a"]), []) == ["a"]

    def test_rejects_missing_kpi_list(self):
        with pytest.raises(TypeError):
            feature_rank.extract_feature_variables(pd.DataFrame(columns=["a"]), None)


class TestSaveResults:
    def test_writes_scores_and_feature_list(self, tmp_path):
        output = pd.DataFrame({"Feature": ["a", "b"], "Impact_Score": [1.0, 0.0], "Extra": [0, 0]})
        feature_rank.save_results(output, str(tmp_path), "Revenue", ["c"])
        scores = pd.read_pickle(tmp_path / filename_feature_rank_score_df("Revenue"))
        assert list(scores.columns) == ["Feature", "Impact_Score"]
        assert sorted(
            load_from_pickle(str(tmp_path / filename_feature_rank_list_pkl("Revenue")))
        ) == ["a", "b", "c"]

    def test_feature_list_has_no_duplicates(self, tmp_path):
        output = pd.DataFrame({"Feature": ["a"], "Impact_Score": [1.0]})
        feature_rank.save_results(output, str(tmp_path), "Revenue", ["a"])
        assert load_from_pickle(str(tmp_path / filename_feature_rank_list_pkl("Revenue"))) == ["a"]

    def test_missing_columns_raise(self, tmp_path):
        with pytest.raises(KeyError):
            feature_rank.save_results(
                pd.DataFrame({"Feature": ["a"]}), str(tmp_path), "Revenue", []
            )


@pytest.fixture
def sales_csv(tmp_path):
    path = tmp_path / "data_raw.csv"
    sales_frame(rows=120).to_csv(path, index=False)
    return path


class TestGenerateRankings:
    def test_returns_and_saves_ranked_features(self, sales_csv, tmp_path):
        features = feature_rank.generate_optimized_feature_rankings(
            KPI, list(KPI_LIST), [], str(tmp_path), str(sales_csv)
        )
        assert features[0] == "Units"
        assert (tmp_path / filename_feature_rank_score_df(KPI)).exists()

    def test_feature_list_includes_important_features(self, sales_csv, tmp_path):
        feature_rank.generate_optimized_feature_rankings(
            KPI, list(KPI_LIST), ["Margin"], str(tmp_path), str(sales_csv)
        )
        assert "Margin" in load_from_pickle(str(tmp_path / filename_feature_rank_list_pkl(KPI)))

    def test_missing_kpi_raises(self, sales_csv, tmp_path):
        with pytest.raises(KeyError):
            feature_rank.generate_optimized_feature_rankings(
                "Nope", [], [], str(tmp_path), str(sales_csv)
            )


class TestGenerateOneHotRankings:
    def test_saves_scores_per_encoded_feature(self, sales_csv, tmp_path):
        feature_rank.generate_optimized_feature_rankings_one_hot_encoded(
            KPI, str(tmp_path), str(sales_csv)
        )
        scores = load_from_pickle(str(tmp_path / filename_feature_rank_score_df(KPI)))
        assert {"North", "Retail"} <= set(scores["feature"])

    def test_true_driver_first(self, sales_csv, tmp_path):
        feature_rank.generate_optimized_feature_rankings_one_hot_encoded(
            KPI, str(tmp_path), str(sales_csv)
        )
        scores = load_from_pickle(str(tmp_path / filename_feature_rank_score_df(KPI)))
        assert scores["feature"].iloc[0] in {"Units", "Margin"}

    def test_missing_kpi_raises(self, sales_csv, tmp_path):
        with pytest.raises(KeyError):
            feature_rank.generate_optimized_feature_rankings_one_hot_encoded(
                "Nope", str(tmp_path), str(sales_csv)
            )


# ---- blank cells in real exports -----------------------------------------------


def gappy_frame(drivers):
    x, y = drivers
    frame = x.assign(kpi=y).astype(float)
    frame.loc[frame.index[::7], "strong"] = np.nan
    frame.loc[frame.index[:3], "kpi"] = np.nan
    return frame


def test_ranking_runs_on_data_with_blank_cells_and_keeps_the_true_driver_first(drivers):
    ranked = feature_rank.compute_feature_rankings(gappy_frame(drivers), "kpi", [])
    assert ranked["Feature"].iloc[0] == "strong"


def test_rows_without_a_kpi_are_dropped_and_blank_features_take_the_median(drivers):
    frame = gappy_frame(drivers)
    x, y = feature_rank.without_gaps(frame, "kpi", list(drivers[0].columns))
    assert len(x) == len(y) == len(frame) - 3
    assert not x.isna().any().any()
    assert x["strong"].iloc[4] == frame["strong"].iloc[3:].median()


def test_a_column_that_is_entirely_blank_does_not_stop_the_ranking(drivers):
    frame = gappy_frame(drivers).assign(empty=np.nan)
    ranked = feature_rank.compute_feature_rankings(frame, "kpi", [])
    assert ranked["Feature"].iloc[0] == "strong"
