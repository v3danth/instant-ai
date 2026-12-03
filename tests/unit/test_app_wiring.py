"""Logging setup and the Celery factory."""

import logging

import pytest
from flask import Flask, current_app

from app.logger_config import configure_logging
from app.utils.celery_utils import make_celery


@pytest.fixture
def root_logger():
    """configure_logging changes global state; put it back after each test."""
    root = logging.getLogger()
    saved = (
        root.level,
        list(root.handlers),
        logging.getLogger("werkzeug").level,
        logging.getLogger("celery").level,
    )
    yield root
    for handler in root.handlers[len(saved[1]) :]:
        handler.close()
    root.setLevel(saved[0])
    root.handlers[:] = saved[1]
    logging.getLogger("werkzeug").setLevel(saved[2])
    logging.getLogger("celery").setLevel(saved[3])


class TestConfigureLogging:
    def test_sets_levels_and_console(self, root_logger):
        before = len(root_logger.handlers)
        configure_logging("debug")
        assert (
            root_logger.level == logging.DEBUG
            and logging.getLogger("celery").level == logging.DEBUG
        )
        assert logging.getLogger("werkzeug").level == logging.ERROR
        assert len(root_logger.handlers) == before + 1

    def test_writes_to_log_file(self, root_logger, tmp_path):
        log_file = tmp_path / "app.log"
        configure_logging("INFO", str(log_file))
        logging.getLogger("x").info("hello")
        for handler in root_logger.handlers:
            handler.flush()
        assert "hello" in log_file.read_text()

    def test_unknown_level_raises(self, root_logger):
        with pytest.raises(ValueError):
            configure_logging("LOUD")


def flask_app(**config):
    app = Flask("wiring-test")
    app.config.update(
        CELERY_RESULT_BACKEND="cache+memory://", CELERY_BROKER_URL="memory://", **config
    )
    return app


class TestMakeCelery:
    def test_uses_app_broker_and_backend(self):
        celery = make_celery(flask_app())
        assert celery.conf.broker_url == "memory://"
        assert str(celery.conf.result_backend) == "cache+memory://"

    def test_tasks_run_inside_app_context(self):
        app = flask_app(MARKER="inside")
        celery = make_celery(app)

        @celery.task
        def read_marker():
            return current_app.config["MARKER"]

        assert read_marker() == "inside"

    def test_missing_broker_config_raises(self):
        with pytest.raises(KeyError):
            make_celery(Flask("no-config"))


class TestGenerateTaskKey:
    """The key is how a repeated request finds the task already running."""

    def test_ignores_argument_order(self):
        from app.tasks import generate_task_key

        assert generate_task_key(a=1, b=[1, 2]) == generate_task_key(b=[1, 2], a=1)

    def test_is_sha256_of_sorted_json(self):
        import hashlib
        import json

        from app.tasks import generate_task_key

        assert (
            generate_task_key(b=2, a=1)
            == hashlib.sha256(json.dumps({"a": 1, "b": 2}).encode()).hexdigest()
        )

    def test_different_params_give_different_keys(self):
        from app.tasks import generate_task_key

        assert generate_task_key(path=[0]) != generate_task_key(path=[1])

    def test_rejects_unserialisable_params(self):
        from app.tasks import generate_task_key

        with pytest.raises(TypeError):
            generate_task_key(when=object())
