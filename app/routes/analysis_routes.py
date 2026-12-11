"""HTTP routes for the analyses in app.analytics.

One start route and one result route per entry in ANALYSES, built from the
table, so a new analysis is reachable as soon as it is listed there.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flask import Blueprint, jsonify, request
from flask.typing import ResponseReturnValue

from app.analytics import (
    ANALYSES,
    load_result,
    read_dataset,
    request_from,
    result_filename,
    run_analysis,
)
from app.decorator import project_validation_decorator, task_manager_decorator
from app.tasks import async_run_analysis
from app.utils.filename_utils import filename_raw_data_csv
from app.utils.os_utils import directory_project_path_full

analysis_routes = Blueprint("analysis_routes", __name__)


class BadRequest(ValueError):
    """A request the caller can fix; `status` is the HTTP code to answer with."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


@analysis_routes.errorhandler(BadRequest)
def bad_request(error: BadRequest) -> ResponseReturnValue:
    return jsonify({"error": str(error)}), error.status


def request_body() -> dict[str, Any]:
    """The JSON body, or an empty one for a GET with none."""
    body = request.get_json(silent=True)
    if body is None:
        return {}
    if not isinstance(body, dict):
        raise BadRequest("the request body must be a JSON object")
    return body


def segment_folder(project_id: str, body: dict[str, Any]) -> Path:
    """The project folder, or the segment folder `path` points at; it must
    hold a dataset."""
    path = body.get("path") or []
    if not isinstance(path, list) or not all(isinstance(p, int) for p in path):
        raise BadRequest(f"'path' must be a list of segment numbers, got {path!r}")
    try:
        folder = Path(directory_project_path_full(project_id, path))
    except ValueError as error:
        raise BadRequest(str(error)) from error
    if not (folder / filename_raw_data_csv()).is_file():
        missing = "Segment not found" if path else "Data set not uploaded"
        raise BadRequest(missing, status=404 if path else 400)
    return folder


def validated(body: dict[str, Any]) -> dict[str, Any]:
    try:
        request_from(body)
    except ValueError as error:
        raise BadRequest(str(error)) from error
    return body


@analysis_routes.route("/analyses", methods=["GET"])
def list_analyses() -> ResponseReturnValue:
    """The analyses on offer and what each one answers."""
    return jsonify(
        {"analyses": [{"name": a.name, "summary": a.summary} for a in ANALYSES.values()]}
    )


@analysis_routes.route("/<project_id>/dataset/profile", methods=["GET", "POST"])
@project_validation_decorator
def dataset_profile(project_id: str) -> ResponseReturnValue:
    """Column roles and data-quality warnings, computed on request: it is
    quick, and it is what the client needs to offer KPI and date choices."""
    folder = segment_folder(project_id, request_body())
    return jsonify(run_analysis("profile", read_dataset(folder / filename_raw_data_csv()), {}))


def start_analysis(kind: str, project_id: str, task_key: str, **_: object) -> ResponseReturnValue:
    body = validated(request_body())
    folder = segment_folder(project_id, body)
    task = async_run_analysis.apply_async(
        args=[kind, str(folder), body], kwargs={"project_id": project_id, "task_key": task_key}
    )
    started = {
        "message": f"{kind} analysis has started",
        "task_id": str(task.id),
        "project_id": project_id,
    }
    return jsonify(started), 202


def analysis_result(kind: str, project_id: str) -> ResponseReturnValue:
    body = request_body()
    kpi = body.get("kpi")
    stored = segment_folder(project_id, body) / result_filename(
        kind, kpi if isinstance(kpi, str) else None
    )
    if not stored.is_file():
        raise BadRequest(
            f"no {kind} result yet; start it with POST .../analysis/{kind}", status=404
        )
    return jsonify(load_result(stored))


def register(kind: str) -> None:
    """Add the start and result routes for one analysis."""

    @task_manager_decorator(f"analysis_{kind}")
    @project_validation_decorator
    def start(project_id: str, task_key: str = "", **extra: object) -> ResponseReturnValue:
        return start_analysis(kind, project_id, task_key, **extra)

    @project_validation_decorator
    def result(project_id: str) -> ResponseReturnValue:
        return analysis_result(kind, project_id)

    analysis_routes.add_url_rule(
        f"/<project_id>/analysis/{kind}", f"start_{kind}", start, methods=["POST"]
    )
    analysis_routes.add_url_rule(
        f"/<project_id>/analysis/{kind}/result", f"result_{kind}", result, methods=["GET", "POST"]
    )


for _kind in ANALYSES:
    register(_kind)
