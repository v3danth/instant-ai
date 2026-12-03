"""Small deterministic sales dataset with real structure, so ranking and
clustering have something to find and tests stay fast."""

import io

import numpy as np
import pandas as pd

KPI = "Revenue"
KPI_LIST = ["Revenue", "Margin"]
CATEGORICAL = ["Region", "Channel", "Customer Type"]
NUMERIC_DRIVERS = ["Units", "Unit Price", "Discount", "Delivery Days"]
CONSTANT = "Currency"
DATE = "Order Date"


def sales_frame(rows: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    customer = rng.choice(["Retail", "Contractor", "Enterprise"], rows, p=[0.5, 0.3, 0.2])
    units = (
        rng.poisson(np.select([customer == "Retail", customer == "Contractor"], [6, 40], 180)) + 1
    )
    region = rng.choice(["North", "South", "East", "West"], rows)
    channel = rng.choice(["Dealer", "Online", "Distributor"], rows)
    price = rng.normal(500, 60, rows).round(2)
    discount = (
        (np.where(channel == "Distributor", 0.18, 0.08) + rng.normal(0, 0.02, rows))
        .clip(0, 0.4)
        .round(3)
    )
    revenue = (units * price * (1 - discount)).round(2)
    return pd.DataFrame(
        {
            DATE: pd.date_range("2024-01-01", periods=rows, freq="D").strftime("%Y-%m-%d"),
            "Region": region,
            "Channel": channel,
            "Customer Type": customer,
            "Units": units,
            "Unit Price": price,
            "Discount": discount,
            "Delivery Days": rng.integers(2, 10, rows),
            CONSTANT: "INR",
            "Revenue": revenue,
            "Margin": (revenue * rng.uniform(0.15, 0.35, rows)).round(2),
        }
    )


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode()


def driver_frame(rows: int = 120, seed: int = 3) -> tuple[pd.DataFrame, pd.Series]:
    """Numeric features where `strong` drives the target, `weak` barely does and
    `noise` does not, so every ranking method has one right answer to find."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(
        {
            "strong": rng.normal(0, 1, rows),
            "weak": rng.normal(0, 1, rows),
            "noise": rng.normal(0, 1, rows),
        }
    )
    y = 10 * x["strong"] + 0.5 * x["weak"] + rng.normal(0, 0.1, rows)
    return x, y.rename("target")


def two_blobs(rows_per_blob: int = 40, seed: int = 5) -> pd.DataFrame:
    """Two well-separated groups: any sound clustering finds exactly two."""
    rng = np.random.default_rng(seed)
    low = rng.normal(0, 0.1, (rows_per_blob, 2))
    high = rng.normal(10, 0.1, (rows_per_blob, 2))
    return pd.DataFrame(np.vstack([low, high]), columns=["f", "g"])


SIGNED_DRIVERS = ["neg_strong", "pos_medium", "pos_weak"]
NOISE_FEATURES = ["noise1", "noise2"]


def signed_drivers(seed: int = 0, rows: int = 2000) -> tuple[pd.DataFrame, pd.Series]:
    """Known truth with a negative driver: -10 * neg_strong + 3 * pos_medium + 1 * pos_weak.

    The strongest driver is negative on purpose: "drives the KPI" is about size,
    and a ranking that sorts by sign puts it last.
    """
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({name: rng.normal(size=rows) for name in SIGNED_DRIVERS + NOISE_FEATURES})
    y = -10 * x.neg_strong + 3 * x.pos_medium + 1 * x.pos_weak + rng.normal(0, 1, rows)
    return x, y.rename("target")


def importance_frame(values: list[float]) -> pd.DataFrame:
    """One ranking method's output: features f0, f1, ... with the given importances."""
    return pd.DataFrame({"Feature": [f"f{i}" for i in range(len(values))], "Importance": values})


def separated_groups(groups: int, seed: int = 0, rows_per_group: int = 60) -> pd.DataFrame:
    """`groups` tight clusters far apart: the right number of segments is `groups`."""
    rng = np.random.default_rng(seed)
    centres = rng.uniform(-20, 20, (groups, 2))
    points = np.vstack([rng.normal(c, 0.5, (rows_per_group, 2)) for c in centres])
    return pd.DataFrame(points, columns=["f", "g"])


def order_history(days: int = 730, seed: int = 0) -> pd.DataFrame:
    """Order-level sales with known structure, for forecasting.

    Orders per day follow a weekly and a yearly cycle; each order's revenue is
    Units * Unit Price * (1 - Discount). Discount is a rate (a deeper promotion
    every third month), Units and Revenue are amounts. A forecaster that is
    worth using must beat a flat recent average on this.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=days, freq="D")
    weekly = np.where(dates.dayofweek >= 5, 0.6, 1.1)
    yearly = 1 + 0.35 * np.sin(2 * np.pi * (dates.dayofyear - 80) / 365.25)
    orders_per_day = rng.poisson(8 * weekly * yearly)
    order_dates = np.repeat(dates, orders_per_day)
    n = len(order_dates)
    promo = np.isin(order_dates.month, [3, 6, 9, 12])
    units = rng.poisson(20, n) + 1
    price = rng.normal(500, 30, n).round(2)
    discount = (np.where(promo, 0.2, 0.08) + rng.normal(0, 0.02, n)).clip(0, 0.5).round(3)
    return pd.DataFrame(
        {
            DATE: order_dates.strftime("%Y-%m-%d"),
            "Region": rng.choice(["North", "South", "East", "West"], n),
            "Units": units,
            "Unit Price": price,
            "Discount": discount,
            KPI: (units * price * (1 - discount) * rng.normal(1, 0.05, n)).round(2),
        }
    )
