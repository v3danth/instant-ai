"""Customer or order segments, described in words.

Rows are grouped on the columns that drive the KPI, then each group is
named by what sets it apart ("high Units, mostly Enterprise") and sized by
its share of rows and of the KPI, so a reader sees who the segment is and
why it matters without reading a table of z-scores.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.analytics.columns import NUMERIC_ROLES, DatasetProfile, Role

RANDOM_STATE = 0
MAX_ROWS = 20_000
MIN_ROWS = 30
MAX_FEATURES = 6
MAX_LEVELS = 8
# A numeric trait is worth naming when the segment mean sits this many
# overall standard deviations from the overall mean.
MIN_Z = 0.5
# A category value is a trait when its share in the segment exceeds its
# overall share by this much; "mostly" needs a majority of the segment.
MIN_SHARE_GAP = 0.2
MAJORITY = 0.5
TRAITS_IN_NAME = 2
MAX_TRAITS = 4


@dataclass(frozen=True)
class Trait:
    feature: str
    description: str
    strength: float


@dataclass(frozen=True)
class Segment:
    label: int
    name: str
    rows: int
    row_share: float
    kpi_total: float
    kpi_share: float
    kpi_mean: float
    lift: float
    traits: list[Trait]


@dataclass(frozen=True)
class Segmentation:
    kpi: str
    features: list[str]
    rows: int
    segments: list[Segment]


def clustering_matrix(
    df: pd.DataFrame, profile: DatasetProfile, features: list[str]
) -> pd.DataFrame:
    """Numbers with gaps filled by the median, categories as 0/1 columns for
    their common values; the clustering scales them itself."""
    parts: list[pd.DataFrame] = []
    for name in features:
        if profile.role(name) in NUMERIC_ROLES:
            values = pd.to_numeric(df[name], errors="coerce")
            parts.append(values.fillna(values.median()).to_frame(name))
        else:
            labels = df[name].astype("string")
            common = labels.value_counts().index[:MAX_LEVELS]
            parts.append(
                pd.get_dummies(labels.where(labels.isin(common)), prefix=name, dtype=float)
            )
    return pd.concat(parts, axis=1)


def numeric_traits(values: pd.Series, in_segment: pd.Series) -> list[Trait]:
    spread = values.std(ddof=0)
    if not spread:
        return []
    z = float((values[in_segment].mean() - values.mean()) / spread)
    if abs(z) < MIN_Z:
        return []
    return [Trait(str(values.name), f"{'high' if z > 0 else 'low'} {values.name}", abs(z))]


def category_traits(values: pd.Series, in_segment: pd.Series) -> list[Trait]:
    overall = values.value_counts(normalize=True)
    inside = values[in_segment].value_counts(normalize=True)
    gaps = (inside - overall.reindex(inside.index)).dropna()
    return [
        Trait(
            str(values.name),
            f"{'mostly' if gap + overall.get(value, 0.0) >= MAJORITY else 'more'} {value}",
            float(gap / MIN_SHARE_GAP * MIN_Z),
        )
        for value, gap in gaps.items()
        if gap >= MIN_SHARE_GAP
    ]


def segment_traits(
    df: pd.DataFrame, profile: DatasetProfile, in_segment: pd.Series, skip: str
) -> list[Trait]:
    """What sets the segment's rows apart, strongest first, across every
    numeric and category column except the KPI itself."""
    traits: list[Trait] = []
    for column in profile.columns:
        if column.name == skip:
            continue
        if column.role in NUMERIC_ROLES:
            traits += numeric_traits(pd.to_numeric(df[column.name], errors="coerce"), in_segment)
        elif column.role is Role.CATEGORY:
            traits += category_traits(df[column.name].astype("string"), in_segment)
    return sorted(traits, key=lambda t: t.strength, reverse=True)[:MAX_TRAITS]


def describe_segments(
    df: pd.DataFrame, labels: np.ndarray, profile: DatasetProfile, kpi: str
) -> list[Segment]:
    """Size, KPI weight and defining traits of each segment, biggest KPI first."""
    kpi_values = pd.to_numeric(df[kpi], errors="coerce")
    overall_mean, total = float(kpi_values.mean()), float(kpi_values.sum())
    segments = []
    for label in np.unique(labels):
        in_segment = pd.Series(labels == label, index=df.index)
        traits = segment_traits(df, profile, in_segment, skip=kpi)
        mean = float(kpi_values[in_segment].mean())
        segments.append(
            Segment(
                label=int(label),
                name=", ".join(t.description for t in traits[:TRAITS_IN_NAME]) or "typical",
                rows=int(in_segment.sum()),
                row_share=float(in_segment.mean()),
                kpi_total=float(kpi_values[in_segment].sum()),
                kpi_share=float(kpi_values[in_segment].sum() / total) if total else 0.0,
                kpi_mean=mean,
                lift=mean / overall_mean if overall_mean else 0.0,
                traits=traits,
            )
        )
    return sorted(segments, key=lambda s: s.kpi_total, reverse=True)


def segment_kpi(
    df: pd.DataFrame, profile: DatasetProfile, kpi: str, features: list[str]
) -> Segmentation:
    """Group rows on `features` and describe each group against `kpi`."""
    from app.ml_models.cluster import gaussian_clustering

    usable = [f for f in features if f in df.columns and f != kpi][:MAX_FEATURES]
    if not usable:
        raise ValueError("segmentation needs at least one numeric or category column")
    if len(df) < MIN_ROWS:
        raise ValueError(f"segmentation needs at least {MIN_ROWS} rows, got {len(df)}")
    rows = df.sample(min(len(df), MAX_ROWS), random_state=RANDOM_STATE)
    matrix = clustering_matrix(rows, profile, usable)
    clustered, _ = gaussian_clustering(matrix, list(matrix.columns))
    labels = clustered["hierarchical_cluster"].to_numpy()
    return Segmentation(kpi, usable, len(rows), describe_segments(rows, labels, profile, kpi))
