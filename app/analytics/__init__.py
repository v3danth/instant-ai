"""Automatic analysis of a tabular dataset around a KPI.

`run_analysis(kind, df, body)` is the one entry point the web layer needs;
`ANALYSES` lists the kinds. The building blocks are exported for callers
that want a single result as typed objects rather than JSON.
"""

from app.analytics.anomalies import Anomaly, find_anomalies
from app.analytics.catalog import ANALYSES, Analysis, Request, request_from, run_analysis
from app.analytics.changes import ChangeReport, period_change
from app.analytics.columns import DatasetProfile, Role, profile_dataset
from app.analytics.drivers import DriverReport, explain_kpi
from app.analytics.forecast import FORECASTERS, Forecast, forecast_kpi
from app.analytics.narrative import Insight
from app.analytics.segments import Segmentation, segment_kpi
from app.analytics.series import Grain, kpi_series
from app.analytics.storage import load_result, read_dataset, result_filename, save_result

__all__ = [
    "ANALYSES",
    "FORECASTERS",
    "Analysis",
    "Anomaly",
    "ChangeReport",
    "DatasetProfile",
    "DriverReport",
    "Forecast",
    "Grain",
    "Insight",
    "Request",
    "Role",
    "Segmentation",
    "explain_kpi",
    "find_anomalies",
    "forecast_kpi",
    "kpi_series",
    "load_result",
    "period_change",
    "profile_dataset",
    "read_dataset",
    "request_from",
    "result_filename",
    "run_analysis",
    "save_result",
    "segment_kpi",
]
