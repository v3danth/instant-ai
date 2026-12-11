import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from app.data_preparation_ulits.label_encode_data import apply_label_encoding
from app.data_preparation_ulits.one_hot_encode import prepare_data_for_feature_ranking
from app.ml_models.feature_ranking_ulits.extra_trees import extra_trees
from app.ml_models.feature_ranking_ulits.feature_ranking_time_series import (
    ensemble_feature_importance_auto,
)
from app.ml_models.feature_ranking_ulits.mutual_info import mutual_info
from app.ml_models.feature_ranking_ulits.permutation_importance_svr import (
    permutation_importance_svr,
)
from app.ml_models.feature_ranking_ulits.random_forest import random_forest
from app.ml_models.feature_ranking_ulits.seq_feature_selector import perform_feature_selection
from app.utils.filename_utils import filename_feature_rank_list_pkl, filename_feature_rank_score_df
from app.utils.os_utils import save_to_pickle


def generate_optimized_feature_rankings(
    kpi,
    kpi_list: list,
    important_features: list,
    directory_project: str,
    input_file_path_raw_data_csv: str,
):

    df = pd.read_csv(input_file_path_raw_data_csv)

    df, label_encoders = apply_label_encoding(df)
    del label_encoders
    top_features = compute_feature_rankings(df, kpi, kpi_list)

    final_output = pd.concat([top_features], ignore_index=True)
    save_results(final_output, directory_project, kpi, important_features)

    return final_output["Feature"].to_list()


def generate_optimized_feature_rankings_one_hot_encoded(
    kpi, directory_project: str, input_file_path_raw_data_csv: str, other_kpis=()
):
    """Other KPIs are outcomes, often computed from this one (Margin from
    Revenue), so ranking them as drivers would only report that link."""
    df = pd.read_csv(input_file_path_raw_data_csv)
    df = df.drop(columns=[k for k in other_kpis if k != kpi], errors="ignore")
    df = prepare_data_for_feature_ranking(df, target_col=kpi)
    top_features = ensemble_feature_importance_auto(df, kpi)

    final_output = pd.concat([top_features], ignore_index=True)
    save_to_pickle(
        final_output, os.path.join(directory_project, filename_feature_rank_score_df(kpi))
    )

    pass


def without_gaps(df, kpi, feature_vars):
    """Real exports have blank cells and the ranking algorithms reject them:
    rows with no KPI are dropped, a blank feature takes its column's median."""
    known = df[df[kpi].notna()]
    X = known[feature_vars]
    return X.fillna(X.median(numeric_only=True)).fillna(0), known[kpi]


def compute_feature_rankings(df, kpi, kpi_list):
    outcomes = {*kpi_list, kpi}
    feature_vars = [col for col in df.columns if col not in outcomes]
    X, Y = without_gaps(df, kpi, feature_vars)

    algorithms = [
        "f_test_anova",
        "mutual_info",
        "extra_trees",
        "seq_feature_selector",
        "random_forest",
    ]
    weights = {
        "f_test_anova": 1.5,
        "mutual_info": 1.5,
        "extra_trees": 1.5,
        "seq_feature_selector": 1.0,
        "random_forest": 1.0,
    }

    impact_data = run_all_ranking_algorithms(algorithms, X, Y, feature_vars, weights)
    impact_data = compute_impact_score(impact_data)

    impact_data = impact_data.sort_values("Impact_Score", ascending=False).reset_index(drop=True)

    TOTAL_NUMBER_FEATURES = 20
    top_features = impact_data.head(TOTAL_NUMBER_FEATURES)
    return top_features


def execute_feature_ranking_algorithm(algorithm, X, Y, feature_vars):
    k_features = len(feature_vars)
    if algorithm == "f_test_anova":
        # result = f_test_anova(X, Y, k_features)
        # result = result.rename(columns={"Score": "Importance"})
        # return result
        pass
    elif algorithm == "mutual_info":
        return mutual_info(X, Y, k_features).rename(columns={"Score": "Importance"})
    elif algorithm == "extra_trees":
        return extra_trees(X, Y).rename(columns={"Score": "Importance"})
    elif algorithm == "permutation_importance_svr":
        feature_names = X.columns
        return permutation_importance_svr(X, Y, k_features, feature_names).rename(
            columns={"Score": "Importance"}
        )
    elif algorithm == "seq_feature_selector":
        selected_features, X_scaled, selector = perform_feature_selection(X, Y, k_features)

        X_selected = X_scaled[:, list(selector.k_feature_idx_)]
        coefficients = LinearRegression().fit(X_selected, Y).coef_
        # Features are standardised, so a coefficient's size is its importance;
        # its sign is only the direction, and a strong negative driver matters
        # as much as a strong positive one.
        return pd.DataFrame(
            {"Feature": selected_features, "Importance": np.abs(coefficients)}
        ).sort_values(by="Importance", ascending=False)
    elif algorithm == "random_forest":
        _, _, rf_regressor = random_forest(X, Y, len(feature_vars))
        # feature_importances_ follows X's column order; the selected names come
        # back in importance order, so pairing the two scrambled every ranking.
        return pd.DataFrame(
            {"Feature": X.columns, "Importance": rf_regressor.feature_importances_}
        ).sort_values(by="Importance", ascending=False)
    else:
        return None


def run_all_ranking_algorithms(algorithms, X, Y, feature_vars, weights):
    results = {}
    impact_data = pd.DataFrame(columns=["Feature"])

    for algorithm in algorithms:
        result = execute_feature_ranking_algorithm(algorithm, X, Y, feature_vars)

        if result is not None:
            results[algorithm] = result
            result = normalize_importance(result)
            result = compute_rank_score(result, algorithm, weights)
            impact_data = pd.merge(
                impact_data,
                result[["Feature", "Weighted_Rank_Score"]],
                on="Feature",
                how="outer",
                suffixes=("", f"_{algorithm}"),
            )

    return impact_data


def scaled_to_unit_range(values: pd.Series) -> pd.Series:
    """Min-max scale to 0..1. Equal values carry no ordering, so they all get
    1.0 (equally important) instead of the NaN that 0 / 0 would give."""
    spread = values.max() - values.min()
    if spread == 0:
        return pd.Series(1.0, index=values.index)
    return (values - values.min()) / spread


def normalize_importance(result):
    result["Normalized_Importance"] = scaled_to_unit_range(result["Importance"])
    return result


# Helper Function to compute rank and weighted rank score
def compute_rank_score(result, algorithm, weights):
    result["Rank"] = result["Normalized_Importance"].rank(ascending=False, method="dense")
    result["Weighted_Rank_Score"] = 1 / result["Rank"]
    result["Weighted_Rank_Score"] *= weights[algorithm]
    return result


# Helper Function to compute the final impact score
def compute_impact_score(impact_data):
    impact_data["Impact_Score"] = scaled_to_unit_range(
        impact_data.filter(like="Weighted_Rank_Score").sum(axis=1)
    )
    return impact_data


# Helper Function to save the results
def save_results(final_output, directory_project, kpi, kpi_list):
    final_output[["Feature", "Impact_Score"]].to_pickle(
        os.path.join(directory_project, filename_feature_rank_score_df(kpi))
    )

    feature_list = final_output["Feature"].to_list()
    union_list = list(set(feature_list).union(kpi_list))

    save_to_pickle(union_list, os.path.join(directory_project, filename_feature_rank_list_pkl(kpi)))


def extract_feature_variables(df, kpi_list):
    return [col for col in df.columns if col not in kpi_list]
