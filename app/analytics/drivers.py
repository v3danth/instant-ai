"""What drives a KPI, how strongly and in which direction.

One gradient-boosted model is fitted on all candidate columns and each
column is scored by how much held-out accuracy is lost when its values are
shuffled. Scoring on held-out rows means a column with many distinct values
cannot look important by memorising the training rows, and a category is
scored as one column rather than as a scatter of one-hot pieces.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from app.analytics.columns import NUMERIC_ROLES, DatasetProfile, Role
from app.analytics.series import parsed_dates

logger = logging.getLogger(__name__)

RANDOM_STATE = 0
MAX_ROWS = 50_000
MIN_ROWS = 50
HOLDOUT_SHARE = 0.25
SHUFFLES = 5
# Rarer category values are pooled, both to keep the model's category limit
# and because a value seen a handful of times cannot show a stable effect.
MAX_LEVELS = 30
OTHER = "(other)"
MISSING = "(missing)"
EFFECT_ROWS = 500
# The low and high ends compared when stating a numeric driver's effect.
EFFECT_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
# An effect counts as one-directional when the end-to-end change covers at
# least this share of the whole swing along the way.
MONOTONE_SHARE = 0.6
# A driver is reliable when its importance clears its own shuffle noise.
RELIABLE_SIGMAS = 2.0
MIN_IMPORTANCE = 0.001
# Below this held-out R2 the columns do not predict the KPI, so no ranking
# of them is worth reporting as reliable.
MIN_EXPLAINED = 0.05
# Rank correlation above which a column is the KPI under another name.
DUPLICATE_CORRELATION = 0.995
DATE_PARTS: dict[str, Callable[[pd.Series], pd.Series]] = {
    "month": lambda dates: dates.dt.month_name(),
    "weekday": lambda dates: dates.dt.day_name(),
}


@dataclass(frozen=True)
class Driver:
    feature: str
    importance: float
    share: float
    reliable: bool
    direction: str
    effect: float
    low: str
    high: str
    note: str = ""


@dataclass(frozen=True)
class DriverReport:
    kpi: str
    rows: int
    explained: float
    drivers: list[Driver]
    excluded: dict[str, str]


def pooled_levels(values: pd.Series) -> pd.Series:
    """Category column with missing values named and rare values pooled."""
    labels = values.astype("string").fillna(MISSING)
    keep = labels.value_counts().index[:MAX_LEVELS]
    return labels.where(labels.isin(keep), OTHER).astype("category")


def exclusions(profile: DatasetProfile, kpi: str, other_kpis: tuple[str, ...]) -> dict[str, str]:
    """Columns left out of the model, each with the reason shown to the user."""
    reasons = {
        Role.IDENTIFIER: "identifies a row, so it cannot generalise",
        Role.TEXT: "free text",
        Role.CONSTANT: "never changes",
    }
    excluded = {c.name: reasons[c.role] for c in profile.columns if c.role in reasons}
    excluded.update(dict.fromkeys(other_kpis, "another KPI: an outcome, not a cause"))
    excluded.pop(kpi, None)
    return excluded


def feature_frame(
    df: pd.DataFrame, profile: DatasetProfile, kpi: str, excluded: dict[str, str]
) -> pd.DataFrame:
    """Model inputs: numbers as they are, categories pooled, and each date
    split into month and weekday so seasonality can show up as a driver."""
    usable = [c for c in profile.columns if c.name != kpi and c.name not in excluded]
    columns: dict[str, pd.Series] = {}
    for column in usable:
        if column.role in NUMERIC_ROLES:
            columns[column.name] = pd.to_numeric(df[column.name], errors="coerce").astype(float)
        elif column.role is Role.CATEGORY:
            columns[column.name] = pooled_levels(df[column.name])
        elif column.role is Role.DATE:
            dates = parsed_dates(df[column.name])
            for part, extract in DATE_PARTS.items():
                columns[f"{column.name} ({part})"] = pooled_levels(extract(dates))
    return pd.DataFrame(columns, index=df.index)


def is_duplicate_of_kpi(feature: pd.Series, target: pd.Series) -> bool:
    if not pd.api.types.is_numeric_dtype(feature):
        return False
    return bool(abs(feature.corr(target, method="spearman")) >= DUPLICATE_CORRELATION)


def average_prediction(
    model: HistGradientBoostingRegressor, rows: pd.DataFrame, feature: str, value: object
) -> float:
    """Model's mean prediction with one feature set to `value` on every row:
    the feature's effect with everything else held as observed."""
    column = pd.Series([value] * len(rows), index=rows.index, dtype=rows[feature].dtype)
    return float(model.predict(rows.assign(**{feature: column})).mean())


def numeric_effect(
    model: HistGradientBoostingRegressor, rows: pd.DataFrame, feature: str
) -> tuple[str, float, str, str]:
    """Direction, KPI change from the low to the high end, and those ends."""
    grid = rows[feature].quantile(list(EFFECT_QUANTILES)).to_numpy()
    curve = np.array([average_prediction(model, rows, feature, v) for v in grid])
    change, swing = curve[-1] - curve[0], curve.max() - curve.min()
    if swing == 0 or abs(change) < MONOTONE_SHARE * swing:
        direction = "mixed"
    else:
        direction = "up" if change > 0 else "down"
    return direction, float(change), f"{grid[0]:.4g}", f"{grid[-1]:.4g}"


def category_effect(
    model: HistGradientBoostingRegressor, rows: pd.DataFrame, feature: str
) -> tuple[str, float, str, str]:
    """KPI gap between the worst and best category value, and their names."""
    levels = [v for v in rows[feature].cat.categories if v in set(rows[feature])]
    curve = {level: average_prediction(model, rows, feature, level) for level in levels}
    worst, best = min(curve, key=lambda k: curve[k]), max(curve, key=lambda k: curve[k])
    return "varies", float(curve[best] - curve[worst]), str(worst), str(best)


def fitted_model(features: pd.DataFrame, target: pd.Series) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        categorical_features="from_dtype", random_state=RANDOM_STATE
    )
    return model.fit(features, target)


def explain_kpi(
    df: pd.DataFrame, profile: DatasetProfile, kpi: str, other_kpis: tuple[str, ...] = ()
) -> DriverReport:
    """Rank the columns that move `kpi`, with the size and direction of each
    effect and how much of the KPI the columns explain together."""
    if profile.role(kpi) not in NUMERIC_ROLES:
        raise ValueError(f"{kpi!r} is a {profile.role(kpi).value} column; a KPI must be numeric")
    excluded = exclusions(profile, kpi, tuple(k for k in other_kpis if k != kpi))
    target = pd.to_numeric(df[kpi], errors="coerce").dropna()
    if len(target) < MIN_ROWS:
        raise ValueError(f"driver analysis needs at least {MIN_ROWS} rows with a KPI value")
    target = target.sample(min(len(target), MAX_ROWS), random_state=RANDOM_STATE)
    features = feature_frame(df.loc[target.index], profile, kpi, excluded)
    duplicates = [str(c) for c in features if is_duplicate_of_kpi(features[c], target)]
    excluded.update(
        dict.fromkeys(duplicates, "moves exactly with the KPI: the KPI under another name")
    )
    features = features.drop(columns=duplicates)
    if features.empty:
        raise ValueError("no usable driver columns: every column is an identifier, text or a KPI")

    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=HOLDOUT_SHARE, random_state=RANDOM_STATE
    )
    model = fitted_model(x_train, y_train)
    explained = float(model.score(x_test, y_test))
    shuffled = permutation_importance(
        model, x_test, y_test, n_repeats=SHUFFLES, random_state=RANDOM_STATE, scoring="r2"
    )
    importance = np.clip(shuffled.importances_mean, 0, None)
    total = importance.sum() or 1.0
    sample = x_test.head(EFFECT_ROWS)
    logger.info("drivers of %s: holdout R2 %.3f on %d rows", kpi, explained, len(target))

    drivers = []
    for i in np.argsort(-importance):
        name = features.columns[i]
        effect = (
            category_effect
            if isinstance(features[name].dtype, pd.CategoricalDtype)
            else numeric_effect
        )
        direction, change, low, high = effect(model, sample, name)
        drivers.append(
            Driver(
                feature=name,
                importance=float(importance[i]),
                share=float(importance[i] / total),
                reliable=bool(
                    explained >= MIN_EXPLAINED
                    and importance[i] >= MIN_IMPORTANCE
                    and importance[i] > RELIABLE_SIGMAS * shuffled.importances_std[i]
                ),
                direction=direction,
                effect=change,
                low=low,
                high=high,
            )
        )
    return DriverReport(kpi, len(target), explained, drivers, excluded)
