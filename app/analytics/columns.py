"""Column roles and dataset profile.

Every other analysis needs to know which column is the date, which are
amounts, rates or categories and which are row identifiers; inferring that
once lets the app run without the user labelling columns by hand.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from enum import StrEnum

import pandas as pd

# A date column must parse almost everywhere and hold enough distinct days to
# be a timeline rather than a label such as "2024-Q1".
DATE_PARSE_SHARE = 0.9
MIN_DISTINCT_DATES = 15
DATE_SAMPLE_ROWS = 2000
# Text whose values repeat (each seen twice or more on average) groups rows,
# so it is a category; above IDENTIFIER_SHARE it names the row instead.
MAX_CATEGORY_VALUES = 50
MAX_CATEGORY_SHARE = 0.3
IDENTIFIER_SHARE = 0.9
# A later date column replaces the first only when it is clearly the richer
# timeline; otherwise "Order Date" and "Ship Date" would be a coin toss.
DATE_TIE_SHARE = 0.8
TOP_VALUES = 5
IQR_FENCE = 1.5
MISSING_WARNING_SHARE = 0.2
SHORT_HISTORY_DAYS = 60

# Checked in order, so "revenue" outranks "price" when both columns exist.
KPI_NAME_HINTS = (
    "revenue",
    "sales",
    "profit",
    "margin",
    "amount",
    "income",
    "turnover",
    "gmv",
    "total",
    "value",
    "spend",
    "cost",
)
IDENTIFIER_NAME = re.compile(r"(?i:(^|[\s_])(id|uuid|key|code|number|no|zip))$|[a-z](ID|Id)$")
CALENDAR_LABELS = (
    frozenset(m.lower() for m in (*calendar.month_name[1:], *calendar.month_abbr[1:])),
    frozenset(d.lower() for d in (*calendar.day_name, *calendar.day_abbr)),
    frozenset({"spring", "summer", "fall", "autumn", "winter"}),
    frozenset({"q1", "q2", "q3", "q4"}),
    frozenset(str(year) for year in range(1900, 2101)),
)
LOOKS_NUMERIC = re.compile(r"^\s*-?[\d.,]+\s*$")


class Role(StrEnum):
    """What a column is for; decides how each analysis treats it."""

    DATE = "date"
    MEASURE = "measure"
    RATE = "rate"
    CATEGORY = "category"
    IDENTIFIER = "identifier"
    CONSTANT = "constant"
    TEXT = "text"


NUMERIC_ROLES = frozenset({Role.MEASURE, Role.RATE})


@dataclass(frozen=True)
class ColumnProfile:
    name: str
    role: Role
    missing_share: float
    distinct: int
    summary: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetProfile:
    rows: int
    duplicate_rows: int
    columns: tuple[ColumnProfile, ...]
    date_column: str | None
    kpi_candidates: tuple[str, ...]
    warnings: tuple[str, ...]

    def names(self, *roles: Role) -> list[str]:
        """Column names holding any of the given roles, in dataset order."""
        return [c.name for c in self.columns if c.role in roles]

    def role(self, name: str) -> Role:
        try:
            return next(c.role for c in self.columns if c.name == name)
        except StopIteration:
            known = [c.name for c in self.columns]
            raise ValueError(f"unknown column {name!r}; choose from {known}") from None


def is_date_like(values: pd.Series) -> bool:
    """Whether text parses as a timeline; plain numbers are never dates even
    though pandas would read 20240101 as one."""
    present = values.dropna()
    # Evenly spaced rows: the first rows of a sorted file can all be one day.
    sample = present.iloc[:: max(len(present) // DATE_SAMPLE_ROWS, 1)].astype(str)
    if sample.empty or sample.str.match(LOOKS_NUMERIC).all():
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    # Distinct days, so a time of day ("13:08") is not mistaken for a timeline.
    days = parsed.dt.normalize().nunique()
    return bool(parsed.notna().mean() >= DATE_PARSE_SHARE and days >= MIN_DISTINCT_DATES)


def is_code(values: pd.Series) -> bool:
    """Whole numbers under an id-like name (Postal Code, CustomerID): labels
    written in digits, which must never be summed or averaged."""
    present = values.dropna()
    named_like_id = bool(IDENTIFIER_NAME.search(str(values.name)))
    return bool(named_like_id and len(present) and (present % 1 == 0).all())


def is_rate(values: pd.Series) -> bool:
    """A proportion (0..1) that is not just a 0/1 flag; rates are averaged
    where amounts are summed."""
    present = values.dropna()
    return bool(len(present) and present.between(0, 1).all() and present.nunique() > 2)


def is_row_counter(values: pd.Series) -> bool:
    """Whole numbers that only ever climb down the file with no repeats
    (1, 2, 3, ...): the row's position, which would otherwise pass for a trend."""
    present = values.dropna()
    if len(present) < 3 or not (present % 1 == 0).all():
        return False
    return bool(present.is_unique and present.is_monotonic_increasing)


def is_calendar(values: pd.Series) -> bool:
    """A category that only restates the date (month, weekday, year, season).
    It cannot explain a change over time: it is the time."""
    labels = {str(v).strip().lower() for v in values.dropna().unique()}
    return bool(labels) and any(labels <= names for names in CALENDAR_LABELS)


def label_role(values: pd.Series) -> Role:
    """Role of a column of labels, by how often its values repeat."""
    distinct, rows = values.nunique(), max(int(values.notna().sum()), 1)
    if distinct >= IDENTIFIER_SHARE * rows:
        return Role.IDENTIFIER
    if distinct <= max(MAX_CATEGORY_VALUES, MAX_CATEGORY_SHARE * rows):
        return Role.CATEGORY
    return Role.TEXT


def numeric_role(values: pd.Series) -> Role:
    if is_row_counter(values):
        return Role.IDENTIFIER
    if is_code(values):
        return label_role(values)
    if is_rate(values):
        return Role.RATE
    return Role.CATEGORY if values.nunique() <= 2 else Role.MEASURE


def text_role(values: pd.Series) -> Role:
    return Role.DATE if is_date_like(values) else label_role(values)


def column_role(values: pd.Series) -> Role:
    if values.nunique(dropna=False) <= 1:
        return Role.CONSTANT
    if pd.api.types.is_datetime64_any_dtype(values):
        return Role.DATE
    if pd.api.types.is_bool_dtype(values):
        return Role.CATEGORY
    if pd.api.types.is_numeric_dtype(values):
        return numeric_role(values)
    return text_role(values)


def numeric_summary(values: pd.Series) -> dict[str, object]:
    present = values.dropna()
    low, high = present.quantile(0.25), present.quantile(0.75)
    fence = IQR_FENCE * (high - low)
    outliers = ((present < low - fence) | (present > high + fence)).mean()
    return {
        "min": float(present.min()),
        "max": float(present.max()),
        "mean": float(present.mean()),
        "median": float(present.median()),
        "std": float(present.std(ddof=0)),
        "outlier_share": float(outliers),
    }


def category_summary(values: pd.Series) -> dict[str, object]:
    shares = values.astype(str).where(values.notna()).value_counts(normalize=True)
    return {"top": [{"value": v, "share": float(s)} for v, s in shares.head(TOP_VALUES).items()]}


def date_summary(values: pd.Series) -> dict[str, object]:
    dates = pd.to_datetime(values, errors="coerce", format="mixed").dropna()
    return {
        "start": dates.min().date().isoformat(),
        "end": dates.max().date().isoformat(),
        "days": int((dates.max() - dates.min()).days) + 1,
    }


SUMMARIES = {
    Role.MEASURE: numeric_summary,
    Role.RATE: numeric_summary,
    Role.CATEGORY: category_summary,
    Role.DATE: date_summary,
}


def column_profile(values: pd.Series) -> ColumnProfile:
    role = column_role(values)
    summarise = SUMMARIES.get(role)
    return ColumnProfile(
        name=str(values.name),
        role=role,
        missing_share=float(values.isna().mean()),
        distinct=int(values.nunique()),
        summary=summarise(values) if summarise else {},
    )


def kpi_rank(name: str) -> int:
    """Position of the first KPI word found in the name; unmatched names sort last."""
    lowered = name.lower()
    return next(
        (i for i, hint in enumerate(KPI_NAME_HINTS) if hint in lowered), len(KPI_NAME_HINTS)
    )


def kpi_candidates(columns: tuple[ColumnProfile, ...]) -> tuple[str, ...]:
    """Measures ordered by how much their name reads like an outcome."""
    measures = [c.name for c in columns if c.role is Role.MEASURE]
    return tuple(sorted(measures, key=kpi_rank))


def date_column(columns: tuple[ColumnProfile, ...]) -> str | None:
    """The timeline: the first date column that is about as rich as the richest."""
    dates = [c for c in columns if c.role is Role.DATE]
    if not dates:
        return None
    richest = max(c.distinct for c in dates)
    return next(c.name for c in dates if c.distinct >= DATE_TIE_SHARE * richest)


def quality_warnings(
    rows: int, duplicates: int, columns: tuple[ColumnProfile, ...], timeline: str | None
) -> tuple[str, ...]:
    """Plain-language data problems a reader should know before trusting results."""
    notes = [
        f"{c.name}: {c.missing_share:.0%} of values are missing"
        for c in columns
        if c.missing_share >= MISSING_WARNING_SHARE
    ]
    notes += [
        f"{c.name}: free text with {c.distinct} distinct values is ignored"
        for c in columns
        if c.role is Role.TEXT
    ]
    constant = [c.name for c in columns if c.role is Role.CONSTANT]
    if constant:
        notes.append(f"constant columns carry no information: {', '.join(constant)}")
    if duplicates:
        notes.append(f"{duplicates} duplicate rows ({duplicates / rows:.1%})")
    if timeline is None:
        notes.append("no date column found: forecasts, anomalies and period changes are skipped")
    else:
        days = next(c.summary["days"] for c in columns if c.name == timeline)
        if isinstance(days, int) and days < SHORT_HISTORY_DAYS:
            notes.append(f"only {days} days of history: forecasts will be rough")
    return tuple(notes)


def profile_dataset(df: pd.DataFrame) -> DatasetProfile:
    """Roles, summaries and data-quality warnings for every column."""
    if df.empty:
        raise ValueError("the dataset has no rows")
    columns = tuple(column_profile(df[name]) for name in df.columns)
    duplicates = int(df.duplicated().sum())
    timeline = date_column(columns)
    return DatasetProfile(
        rows=len(df),
        duplicate_rows=duplicates,
        columns=columns,
        date_column=timeline,
        kpi_candidates=kpi_candidates(columns),
        warnings=quality_warnings(len(df), duplicates, columns, timeline),
    )
