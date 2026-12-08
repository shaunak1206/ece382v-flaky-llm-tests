import logging
from types import SimpleNamespace

import pytest

import thundra.plugins.log.thundra_log_handler as log_handler_module
from thundra.plugins.log.thundra_log_handler import ThundraLogHandler


class DummyTracer:
    def __init__(self, span=None):
        self._span = span

    def get_active_span(self):
        return self._span


def make_handler(monkeypatch, span=None):
    tracer = DummyTracer(span=span)
    monkeypatch.setattr(
        log_handler_module.ThundraTracer,
        "get_instance",
        classmethod(lambda cls: tracer),
    )
    handler = ThundraLogHandler()
    return handler, tracer


def make_record(name="test.logger", level=logging.INFO, msg="hello %s", args=("world",)):
    record = logging.LogRecord(
        name=name,
        level=level,
        pathname=__file__,
        lineno=123,
        msg=msg,
        args=args,
        exc_info=None,
    )
    record.created = 1700000000.123
    return record


def test_init_sets_tracer_from_thundra_tracer(monkeypatch):
    handler, tracer = make_handler(monkeypatch)
    assert handler.tracer is tracer


def test_init_resets_class_logs_attribute(monkeypatch):
    ThundraLogHandler.logs = [{"old": "value"}]
    handler, _ = make_handler(monkeypatch)
    assert ThundraLogHandler.logs == []
    assert handler is not None


def test_emit_appends_single_log(monkeypatch):
    handler, _ = make_handler(monkeypatch)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: "fixed-uuid")
    record = make_record()

    handler.emit(record)

    assert len(log_handler_module.logs) == 1
    assert log_handler_module.logs[0]["id"] == "fixed-uuid"


def test_emit_uses_formatted_message(monkeypatch):
    handler, _ = make_handler(monkeypatch)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: "fixed-uuid")
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    record = make_record(msg="hello %s", args=("pytest",))

    handler.emit(record)

    assert log_handler_module.logs[-1]["logMessage"] == "INFO: hello pytest"


def test_emit_uses_record_name_as_context_name(monkeypatch):
    handler, _ = make_handler(monkeypatch)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: "fixed-uuid")
    record = make_record(name="my.custom.logger")

    handler.emit(record)

    assert log_handler_module.logs[-1]["logContextName"] == "my.custom.logger"


def test_emit_uses_record_created_in_milliseconds(monkeypatch):
    handler, _ = make_handler(monkeypatch)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: "fixed-uuid")
    record = make_record()
    record.created = 12.345

    handler.emit(record)

    assert log_handler_module.logs[-1]["logTimestamp"] == 12345


def test_emit_uses_level_name(monkeypatch):
    handler, _ = make_handler(monkeypatch)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: "fixed-uuid")
    record = make_record(level=logging.WARNING)

    handler.emit(record)

    assert log_handler_module.logs[-1]["logLevel"] == "WARNING"


def test_emit_uses_level_code_from_levelno(monkeypatch):
    handler, _ = make_handler(monkeypatch)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: "fixed-uuid")
    record = make_record(level=logging.ERROR)

    handler.emit(record)

    assert log_handler_module.logs[-1]["logLevelCode"] == 4


def test_emit_uses_empty_span_id_when_no_active_span(monkeypatch):
    handler, _ = make_handler(monkeypatch, span=None)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: "fixed-uuid")
    record = make_record()

    handler.emit(record)

    assert log_handler_module.logs[-1]["spanId"] == ""


def test_emit_uses_active_span_context_span_id(monkeypatch):
    span = SimpleNamespace(context=SimpleNamespace(span_id="span-123"))
    handler, _ = make_handler(monkeypatch, span=span)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: "fixed-uuid")
    record = make_record()

    handler.emit(record)

    assert log_handler_module.logs[-1]["spanId"] == "span-123"


def test_emit_stores_expected_keys(monkeypatch):
    handler, _ = make_handler(monkeypatch)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: "fixed-uuid")
    record = make_record()

    handler.emit(record)

    log = log_handler_module.logs[-1]
    assert set(log.keys()) == {
        "id",
        "spanId",
        "logMessage",
        "logContextName",
        "logTimestamp",
        "logLevel",
        "logLevelCode",
    }


def test_emit_generates_string_id(monkeypatch):
    handler, _ = make_handler(monkeypatch)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: "fixed-uuid")
    record = make_record()

    handler.emit(record)

    assert log_handler_module.logs[-1]["id"] == "fixed-uuid"
    assert isinstance(log_handler_module.logs[-1]["id"], str)


def test_multiple_emits_append_in_order(monkeypatch):
    handler, _ = make_handler(monkeypatch)
    ids = iter(["id-1", "id-2"])

    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: next(ids))

    handler.emit(make_record(msg="first"))
    handler.emit(make_record(msg="second"))

    assert [log["id"] for log in log_handler_module.logs[-2:]] == ["id-1", "id-2"]
    assert [log["logMessage"] for log in log_handler_module.logs[-2:]] == ["first", "second"]
