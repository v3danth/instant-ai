"""Reading datasets and saving analysis results: the package's only file I/O.

Results are stored as JSON so the API can return them as they are and a
person can open them; nothing here is pickled.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd

UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9_]")
# Spreadsheet exports often start with a byte-order mark; utf-8-sig drops it
# so the first column keeps its real name. Latin-1 accepts any byte.
ENCODINGS = ("utf-8-sig", "latin-1")


def read_dataset(path: str | Path) -> pd.DataFrame:
    """Load a CSV, tolerating the encodings spreadsheet exports use."""
    for encoding in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"{path} could not be read as text in any of {ENCODINGS}")


def jsonable(value: object) -> object:
    """Plain JSON types for dataclasses, enums, numpy and pandas values;
    NaN and infinity become null because JSON has no spelling for them."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set | frozenset | np.ndarray):
        return [jsonable(item) for item in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def result_filename(kind: str, kpi: str | None) -> str:
    """Where one analysis of one KPI is kept inside a project folder."""
    suffix = UNSAFE_FILENAME_CHARS.sub("", kpi) if kpi else "auto"
    return f"analysis_{kind}_{suffix}.json"


def save_result(path: str | Path, payload: object) -> None:
    Path(path).write_text(json.dumps(jsonable(payload), allow_nan=False), encoding="utf-8")


def load_result(path: str | Path) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))
