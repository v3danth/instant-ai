"""The command line, tested through what it prints."""

import json

import pytest

from app.analytics import ANALYSES
from app.analytics.cli import FORMATS, build_parser, main
from tests.sample_data import KPI, sales_frame


@pytest.fixture
def csv(tmp_path):
    path = tmp_path / "sales.csv"
    sales_frame().to_csv(path, index=False)
    return str(path)


def test_no_arguments_prints_help_and_succeeds(capsys):
    assert main([]) == 0
    assert "examples:" in capsys.readouterr().out


def test_help_lists_every_analysis():
    help_text = build_parser().format_help()
    assert all(a.name in help_text and a.summary in help_text for a in ANALYSES.values())


def test_text_output_numbers_the_findings(csv, capsys):
    assert main([csv, "--analysis", "drivers", "--kpi", KPI, "--other-kpi", "Margin"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("1. [drivers] ")
    assert KPI in out


def test_json_output_parses(csv, capsys):
    assert main([csv, "--analysis", "profile", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["profile"]["rows"] == 400


@pytest.mark.parametrize("name", FORMATS)
def test_every_format_renders_a_result_without_findings(name):
    assert FORMATS[name]({"profile": {}})


def test_unknown_kpi_fails_with_exit_code_1(csv, capsys):
    assert main([csv, "--analysis", "drivers", "--kpi", "Nope"]) == 1
    assert capsys.readouterr().out == ""


def test_missing_file_fails_with_exit_code_1(tmp_path):
    assert main([str(tmp_path / "absent.csv")]) == 1


def test_unknown_analysis_is_rejected_by_the_parser(csv):
    with pytest.raises(SystemExit):
        main([csv, "--analysis", "horoscope"])
