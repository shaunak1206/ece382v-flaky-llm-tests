import importlib
import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import thundra.plugins.log.thundra_log_handler as thundra_log_handler


class DummySpan:
    def __init__(self, span_id):
        self.context = SimpleNamespace(span_id=span_id)


class DummyTracer:
    def __init__(self, active_span=None):
        self._active_span = active_span

    def get_active_span(self):
        return self._active_span


@pytest.fixture(autouse=True)
def reset_module_state(monkeypatch):
    """
    Ensure each test starts with a clean module-level logs list and a known tracer.
    """
    monkeypatch.setattr(
        thundra_log_handler,
        "logs",
        [],
        raising=False,
    )
    monkeypatch.setattr(
        thundra_log_handler.ThundraTracer,
        "get_instance",
        staticmethod(lambda: DummyTracer()),
        raising=False,
    )
    yield
    monkeypatch.setattr(thundra_log_handler, "logs", [], raising=False)


def make_record(
    name="test.logger",
    level=logging.INFO,
    msg="hello %s",
    args=("world",),
    created=1700000000.123,
):
    record = logging.LogRecord(
        name=name,
        level=level,
        pathname=__file__,
        lineno=123,
        msg=msg,
        args=args,
        exc_info=None,
    )
    record.created = created
    return record


def test_init_fetches_tracer_instance(monkeypatch):
    get_instance_mock = Mock(return_value=DummyTracer())
    monkeypatch.setattr(
        thundra_log_handler.ThundraTracer,
        "get_instance",
        staticmethod(get_instance_mock),
        raising=False,
    )

    handler = thundra_log_handler.ThundraLogHandler()

    assert handler.tracer is not None
    assert handler.tracer is get_instance_mock.return_value
    get_instance_mock.assert_called_once_with()


def test_init_resets_class_logs_attribute():
    thundra_log_handler.ThundraLogHandler.logs = ["old-value"]

    handler = thundra_log_handler.ThundraLogHandler()

    assert handler.logs == []
    assert thundra_log_handler.ThundraLogHandler.logs == []
    assert handler.tracer is not None


def test_emit_appends_one_log_to_module_list():
    handler = thundra_log_handler.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    record = make_record()

    handler.emit(record)

    assert len(thundra_log_handler.logs) == 1
    assert thundra_log_handler.logs[0]["logMessage"] == "hello world"


def test_emit_uses_formatter_output_in_log_message():
    handler = thundra_log_handler.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("prefix:%(name)s:%(message)s"))
    record = make_record(name="my.logger", msg="value=%d", args=(7,))

    handler.emit(record)

    assert thundra_log_handler.logs[0]["logMessage"] == "prefix:my.logger:value=7"


def test_emit_sets_span_id_from_active_span():
    tracer = DummyTracer(active_span=DummySpan("span-123"))
    handler = thundra_log_handler.ThundraLogHandler()
    handler.tracer = tracer
    handler.setFormatter(logging.Formatter("%(message)s"))
    record = make_record()

    handler.emit(record)

    assert thundra_log_handler.logs[0]["spanId"] == "span-123"


def test_emit_sets_empty_span_id_when_no_active_span():
    tracer = DummyTracer(active_span=None)
    handler = thundra_log_handler.ThundraLogHandler()
    handler.tracer = tracer
    handler.setFormatter(logging.Formatter("%(message)s"))
    record = make_record()

    handler.emit(record)

    assert thundra_log_handler.logs[0]["spanId"] == ""


def test_emit_sets_log_context_name_from_record_name():
    handler = thundra_log_handler.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    record = make_record(name="package.module.submodule")

    handler.emit(record)

    assert thundra_log_handler.logs[0]["logContextName"] == "package.module.submodule"


def test_emit_sets_log_timestamp_from_record_created_seconds():
    handler = thundra_log_handler.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    record = make_record(created=1234.56789)

    handler.emit(record)

    assert thundra_log_handler.logs[0]["logTimestamp"] == 1234567


def test_emit_sets_log_level_and_level_code_for_info():
    handler = thundra_log_handler.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    record = make_record(level=logging.INFO)

    handler.emit(record)

    log = thundra_log_handler.logs[0]
    assert log["logLevel"] == "INFO"
    assert log["logLevelCode"] == 2


@pytest.mark.parametrize(
    "level, expected_name, expected_code",
    [
        (logging.DEBUG, "DEBUG", 1),
        (logging.INFO, "INFO", 2),
        (logging.WARNING, "WARNING", 3),
        (logging.ERROR, "ERROR", 4),
        (logging.CRITICAL, "CRITICAL", 5),
    ],
)
def test_emit_log_level_code_for_standard_levels(level, expected_name, expected_code):
    handler = thundra_log_handler.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    record = make_record(level=level)

    handler.emit(record)

    log = thundra_log_handler.logs[0]
    assert log["logLevel"] == expected_name
    assert log["logLevelCode"] == expected_code


def test_emit_generates_uuid_string_id():
    handler = thundra_log_handler.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    record = make_record()

    handler.emit(record)

    log_id = thundra_log_handler.logs[0]["id"]
    assert isinstance(log_id, str)
    assert len(log_id) == 36
    assert log_id.count("-") == 4


def test_emit_multiple_times_appends_multiple_logs():
    handler = thundra_log_handler.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    handler.emit(make_record(msg="first"))
    handler.emit(make_record(msg="second"))

    assert len(thundra_log_handler.logs) == 2
    assert thundra_log_handler.logs[0]["logMessage"] == "first"
    assert thundra_log_handler.logs[1]["logMessage"] == "second"


def test_emit_uses_current_tracer_instance_after_reassignment():
    handler = thundra_log_handler.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    handler.tracer = DummyTracer(active_span=DummySpan("span-a"))

    handler.emit(make_record(msg="a"))
    handler.tracer = DummyTracer(active_span=DummySpan("span-b"))
    handler.emit(make_record(msg="b"))

    assert thundra_log_handler.logs[0]["spanId"] == "span-a"
    assert thundra_log_handler.logs[1]["spanId"] == "span-b"
