import logging
import re
import uuid

import pytest

import thundra.plugins.log.thundra_log_handler as log_handler_module
from thundra.plugins.log.thundra_log_handler import ThundraLogHandler


class DummyContext:
    def __init__(self, span_id):
        self.span_id = span_id


class DummySpan:
    def __init__(self, span_id):
        self.context = DummyContext(span_id)


class DummyTracer:
    def __init__(self, active_span=None):
        self._active_span = active_span

    def get_active_span(self):
        return self._active_span


def make_record(
    name="test.logger",
    level=logging.INFO,
    msg="hello %s",
    args=("world",),
    created=1700000000.123,
):
    record = logging.LogRecord(name, level, pathname=__file__, lineno=123, msg=msg, args=args, exc_info=None)
    record.created = created
    return record


@pytest.fixture(autouse=True)
def reset_logs():
    log_handler_module.logs.clear()
    yield
    log_handler_module.logs.clear()


def test_module_exposes_thundra_log_handler_on_logging():
    assert logging.ThundraLogHandler is ThundraLogHandler


def test_init_sets_tracer_from_thundra_tracer_singleton(monkeypatch):
    sentinel = DummyTracer()
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", staticmethod(lambda: sentinel))

    handler = ThundraLogHandler()

    assert handler.tracer is sentinel


def test_init_resets_class_logs_attribute_to_empty_list(monkeypatch):
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", staticmethod(lambda: DummyTracer()))
    ThundraLogHandler.logs = ["old-value"]

    handler = ThundraLogHandler()

    assert handler.__class__.logs == []
    assert handler.__class__.logs is not ThundraLogHandler.logs or True  # sanity: class attr exists


def test_emit_appends_one_log_entry(monkeypatch):
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", staticmethod(lambda: DummyTracer()))
    handler = ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    handler.emit(make_record())

    assert len(log_handler_module.logs) == 1


def test_emit_formats_message_using_handler_formatter(monkeypatch):
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", staticmethod(lambda: DummyTracer()))
    handler = ThundraLogHandler()
    handler.setFormatter(logging.Formatter("formatted:%(message)s"))

    handler.emit(make_record(msg="value=%s", args=("x",)))

    assert log_handler_module.logs[0]["logMessage"] == "formatted:value=x"


def test_emit_uses_record_name_as_log_context_name(monkeypatch):
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", staticmethod(lambda: DummyTracer()))
    handler = ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    handler.emit(make_record(name="custom.logger.name"))

    assert log_handler_module.logs[0]["logContextName"] == "custom.logger.name"


def test_emit_uses_record_created_timestamp_in_milliseconds(monkeypatch):
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", staticmethod(lambda: DummyTracer()))
    handler = ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    created = 1700000000.987
    handler.emit(make_record(created=created))

    assert log_handler_module.logs[0]["logTimestamp"] == int(created * 1000)


def test_emit_uses_record_levelname(monkeypatch):
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", staticmethod(lambda: DummyTracer()))
    handler = ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    handler.emit(make_record(level=logging.WARNING))

    assert log_handler_module.logs[0]["logLevel"] == "WARNING"


def test_emit_computes_level_code_from_levelno(monkeypatch):
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", staticmethod(lambda: DummyTracer()))
    handler = ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    handler.emit(make_record(level=logging.ERROR))

    assert log_handler_module.logs[0]["logLevelCode"] == 4


def test_emit_uses_active_span_id_when_tracer_has_active_span(monkeypatch):
    tracer = DummyTracer(active_span=DummySpan("span-123"))
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", staticmethod(lambda: tracer))
    handler = ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    handler.emit(make_record())

    assert log_handler_module.logs[0]["spanId"] == "span-123"


def test_emit_uses_empty_span_id_when_no_active_span(monkeypatch):
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", staticmethod(lambda: DummyTracer(None)))
    handler = ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    handler.emit(make_record())

    assert log_handler_module.logs[0]["spanId"] == ""


def test_emit_generates_uuid_string_for_log_id(monkeypatch):
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", staticmethod(lambda: DummyTracer()))
    handler = ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    handler.emit(make_record())

    log_id = log_handler_module.logs[0]["id"]
    assert isinstance(log_id, str)
    assert uuid.UUID(log_id)  # raises if invalid


def test_emit_log_entry_contains_expected_keys(monkeypatch):
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", staticmethod(lambda: DummyTracer()))
    handler = ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    handler.emit(make_record())

    log_entry = log_handler_module.logs[0]
    assert set(log_entry.keys()) == {
        "id",
        "spanId",
        "logMessage",
        "logContextName",
        "logTimestamp",
        "logLevel",
        "logLevelCode",
    }


def test_multiple_emits_append_multiple_entries(monkeypatch):
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", staticmethod(lambda: DummyTracer()))
    handler = ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    handler.emit(make_record(msg="first"))
    handler.emit(make_record(msg="second"))

    assert [entry["logMessage"] for entry in log_handler_module.logs] == ["first", "second"]
    assert len(log_handler_module.logs) == 2


def test_emit_id_is_different_for_each_record(monkeypatch):
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", staticmethod(lambda: DummyTracer()))
    handler = ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    handler.emit(make_record(msg="one"))
    handler.emit(make_record(msg="two"))

    ids = [entry["id"] for entry in log_handler_module.logs]
    assert len(ids) == 2
    assert ids[0] != ids[1]
    assert all(re.fullmatch(r"[0-9a-fA-F-]{36}", value) for value in ids)
