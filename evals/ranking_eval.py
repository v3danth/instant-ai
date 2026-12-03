"""Driver-ranking evaluation on data whose true drivers are known.

Unit tests check that functions run; this checks that the ranking is right.
Every number here should be rerun before and after any change to
app/ml_models/feature_rank.py or the ranking utilities, and quoted in the
commit message.

    python -m evals.ranking_eval            # 10 datasets
    python -m evals.ranking_eval --quick    # 3 datasets, for a fast check
"""

import argparse
import contextlib
import io
import tempfile
import warnings

import numpy as np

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
    sales_frame,
    signed_drivers,
)

METHODS = ["mutual_info", "extra_trees", "seq_feature_selector", "random_forest"]


def silently(func, *args, **kwargs):
    """The ranking code prints progress; keep the report readable."""
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return func(*args, **kwargs)


def is_correct_order(order: list[str]) -> bool:
    return order[: len(SIGNED_DRIVERS)] == SIGNED_DRIVERS


def noise_beats_a_driver(order: list[str]) -> bool:
    return max(order.index(d) for d in SIGNED_DRIVERS) > min(order.index(n) for n in NOISE_FEATURES)


def ranking_accuracy(seeds: list[int]) -> dict:
    orders = []
    for seed in seeds:
        x, y = signed_drivers(seed)
        result = silently(feature_rank.compute_feature_rankings, x.assign(target=y), "target", [])
        orders.append(result["Feature"].tolist())
    return {
        "exact": sum(map(is_correct_order, orders)),
        "noise_wins": sum(map(noise_beats_a_driver, orders)),
    }


def many_valued_noise_wins(seeds: list[int]) -> int:
    """Impurity importances favour columns with many distinct values (dates,
    IDs, cities). Count datasets where a 1000-valued noise column beats a driver."""
    wins = 0
    for seed in seeds:
        x, y = signed_drivers(seed)
        x["id_noise"] = np.random.default_rng(100 + seed).integers(0, 1000, len(x))
        result = silently(feature_rank.compute_feature_rankings, x.assign(target=y), "target", [])
        order = result["Feature"].tolist()
        wins += order.index("id_noise") < max(order.index(d) for d in SIGNED_DRIVERS)
    return wins


def method_order(method: str, seed: int = 0) -> list[str]:
    """Order as the ensemble consumes it: rank_score sorts by Normalized_Importance."""
    x, y = signed_drivers(seed)
    result = silently(feature_rank.execute_feature_ranking_algorithm, method, x, y, list(x.columns))
    ranked = feature_rank.compute_rank_score(
        feature_rank.normalize_importance(result.copy()), method, {method: 1}
    )
    return ranked.sort_values("Rank")["Feature"].tolist()


def unreproducible_methods(seed: int = 0) -> list[str]:
    """Methods whose importances change when only the global random state changes.

    The final score uses ranks only, so a well-separated dataset can hide this;
    comparing raw importances does not.
    """
    x, y = signed_drivers(seed)
    changed = []
    for method in METHODS:
        runs = []
        for global_seed in (1, 2):
            np.random.seed(global_seed)  # code that forgets random_state draws from here
            result = silently(
                feature_rank.execute_feature_ranking_algorithm, method, x, y, list(x.columns)
            )
            runs.append(result.set_index("Feature")["Importance"].sort_index())
        if not np.allclose(runs[0], runs[1]):
            changed.append(method)
    return changed


def unit_invariance(seed: int = 0) -> tuple[float, float]:
    """Linear importance of the same feature before and after a change of units."""
    x, y = signed_drivers(seed)
    before = silently(ensemble_feature_importance_auto, x.assign(target=y), "target")
    after = silently(
        ensemble_feature_importance_auto,
        x.assign(neg_strong=x.neg_strong * 1000, target=y),
        "target",
    )
    pick = lambda r: r.set_index("feature").loc["neg_strong", "linear_importance"]  # noqa: E731
    return pick(before), pick(after)


def other_kpi_ranked_as_driver() -> bool:
    with tempfile.TemporaryDirectory() as folder:
        path = f"{folder}/data.csv"
        sales_frame(rows=400).to_csv(path, index=False)
        other_kpis = [k for k in KPI_LIST if k != KPI]
        try:
            silently(
                feature_rank.generate_optimized_feature_rankings_one_hot_encoded,
                KPI,
                folder,
                path,
                other_kpis=other_kpis,
            )
        except TypeError:  # versions without the parameter cannot exclude them
            silently(
                feature_rank.generate_optimized_feature_rankings_one_hot_encoded, KPI, folder, path
            )
        scores = load_from_pickle(f"{folder}/{filename_feature_rank_score_df(KPI)}")
    return bool(set(other_kpis) & set(scores["feature"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="3 datasets instead of 10")
    seeds = list(range(3 if parser.parse_args().quick else 10))

    accuracy = ranking_accuracy(seeds)
    n = len(seeds)
    print(
        f"Known-driver datasets: {n} (truth: {' > '.join(SIGNED_DRIVERS)}; noise: {', '.join(NOISE_FEATURES)})"
    )
    print(f"  exact driver order recovered     {accuracy['exact']}/{n}")
    print(f"  noise ranked above a real driver {accuracy['noise_wins']}/{n}")
    print(f"  many-valued noise above a driver {many_valued_noise_wins(seeds)}/{n}")
    print("  per-method order (dataset 0):")
    for method in METHODS:
        print(f"    {method:22s} {' > '.join(method_order(method))}")
    print(f"  methods that change run to run    {unreproducible_methods() or 'none'}")
    before, after = unit_invariance()
    print(f"  linear importance, unit change    {before:.3f} -> {after:.3f} (should not move)")
    print(f"  other KPI ranked as a driver      {other_kpi_ranked_as_driver()}")


if __name__ == "__main__":
    main()
