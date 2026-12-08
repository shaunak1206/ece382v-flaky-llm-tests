import logging
import uuid

import pytest

import thundra.plugins.log.thundra_log_handler as log_handler_module


class _DummyContext:
    def __init__(self, span_id):
        self.span_id = span_id


class _DummySpan:
    def __init__(self, span_id):
        self.context = _DummyContext(span_id)


class _DummyTracer:
    def __init__(self, active_span=None):
        self._active_span = active_span

    def get_active_span(self):
        return self._active_span


@pytest.fixture(autouse=True)
def clear_logs_and_restore(monkeypatch):
    # Reset module-level logs before each test.
    monkeypatch.setattr(log_handler_module, "logs", [], raising=False)
    # Keep class-level attribute in sync if it exists.
    monkeypatch.setattr(log_handler_module.ThundraLogHandler, "logs", [], raising=False)
    yield
    monkeypatch.setattr(log_handler_module, "logs", [], raising=False)
    monkeypatch.setattr(log_handler_module.ThundraLogHandler, "logs", [], raising=False)


def _make_record(name="test.logger", level=logging.INFO, msg="hello world", created=123.456):
    record = logging.LogRecord(name=name, level=level, pathname=__file__, lineno=10, msg=msg, args=(), exc_info=None)
    record.created = created
    return record


def test_init_sets_tracer_instance_and_resets_class_logs(monkeypatch):
    fake_tracer = _DummyTracer()
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", lambda: fake_tracer)

    log_handler_module.ThundraLogHandler.logs = ["existing"]
    handler = log_handler_module.ThundraLogHandler()

    assert handler.tracer is fake_tracer
    assert log_handler_module.ThundraLogHandler.logs == []
    assert isinstance(handler, logging.Handler)


def test_emit_appends_log_with_expected_fields(monkeypatch):
    fake_tracer = _DummyTracer(_DummySpan("span-123"))
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", lambda: fake_tracer)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: uuid.UUID(int=1))

    handler = log_handler_module.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s:%(message)s"))

    record = _make_record(name="my.logger", level=logging.WARNING, msg="danger", created=10.5)
    handler.emit(record)

    assert len(log_handler_module.logs) == 1
    log = log_handler_module.logs[0]
    assert log == {
        "id": str(uuid.UUID(int=1)),
        "spanId": "span-123",
        "logMessage": "WARNING:danger",
        "logContextName": "my.logger",
        "logTimestamp": 10500,
        "logLevel": "WARNING",
        "logLevelCode": 3,
    }


def test_emit_uses_empty_span_id_when_no_active_span(monkeypatch):
    fake_tracer = _DummyTracer(None)
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", lambda: fake_tracer)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: uuid.UUID(int=2))

    handler = log_handler_module.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    record = _make_record(level=logging.ERROR, msg="boom", created=1.0)
    handler.emit(record)

    assert log_handler_module.logs[0]["spanId"] == ""


def test_emit_uses_active_span_context_span_id(monkeypatch):
    fake_tracer = _DummyTracer(_DummySpan("abc-xyz"))
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", lambda: fake_tracer)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: uuid.UUID(int=3))

    handler = log_handler_module.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    handler.emit(_make_record(msg="msg"))
    assert log_handler_module.logs[0]["spanId"] == "abc-xyz"


def test_emit_formats_message_using_formatter(monkeypatch):
    fake_tracer = _DummyTracer(_DummySpan("s"))
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", lambda: fake_tracer)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: uuid.UUID(int=4))

    handler = log_handler_module.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(name)s|%(levelname)s|%(message)s"))

    handler.emit(_make_record(name="n", level=logging.INFO, msg="m"))
    assert log_handler_module.logs[0]["logMessage"] == "n|INFO|m"


def test_emit_uses_record_name_as_log_context_name(monkeypatch):
    fake_tracer = _DummyTracer(_DummySpan("s"))
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", lambda: fake_tracer)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: uuid.UUID(int=5))

    handler = log_handler_module.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    handler.emit(_make_record(name="custom.name"))
    assert log_handler_module.logs[0]["logContextName"] == "custom.name"


def test_emit_converts_created_to_milliseconds_integer(monkeypatch):
    fake_tracer = _DummyTracer(_DummySpan("s"))
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", lambda: fake_tracer)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: uuid.UUID(int=6))

    handler = log_handler_module.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    handler.emit(_make_record(created=12.3456))
    assert log_handler_module.logs[0]["logTimestamp"] == 12345


def test_emit_maps_levelname_and_level_code_for_debug(monkeypatch):
    fake_tracer = _DummyTracer(_DummySpan("s"))
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", lambda: fake_tracer)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: uuid.UUID(int=7))

    handler = log_handler_module.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    handler.emit(_make_record(level=logging.DEBUG))
    assert log_handler_module.logs[0]["logLevel"] == "DEBUG"
    assert log_handler_module.logs[0]["logLevelCode"] == 1


def test_emit_maps_level_code_for_info_warning_error_critical(monkeypatch):
    fake_tracer = _DummyTracer(_DummySpan("s"))
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", lambda: fake_tracer)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: uuid.UUID(int=8))

    handler = log_handler_module.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    for lvl, expected in [
        (logging.INFO, 2),
        (logging.WARNING, 3),
        (logging.ERROR, 4),
        (logging.CRITICAL, 5),
    ]:
        handler.emit(_make_record(level=lvl, msg="x"))
        assert log_handler_module.logs[-1]["logLevelCode"] == expected


def test_emit_generates_unique_id_each_time(monkeypatch):
    fake_tracer = _DummyTracer(_DummySpan("s"))
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", lambda: fake_tracer)

    ids = iter([uuid.UUID(int=9), uuid.UUID(int=10)])
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: next(ids))

    handler = log_handler_module.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    handler.emit(_make_record(msg="one"))
    handler.emit(_make_record(msg="two"))

    assert log_handler_module.logs[0]["id"] != log_handler_module.logs[1]["id"]
    assert log_handler_module.logs[0]["id"] == str(uuid.UUID(int=9))
    assert log_handler_module.logs[1]["id"] == str(uuid.UUID(int=10))


def test_emit_appends_to_module_level_logs_not_class_attribute(monkeypatch):
    fake_tracer = _DummyTracer(_DummySpan("s"))
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", lambda: fake_tracer)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: uuid.UUID(int=11))

    handler = log_handler_module.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))

    handler.emit(_make_record())
    assert len(log_handler_module.logs) == 1
    assert log_handler_module.ThundraLogHandler.logs == []


def test_emit_with_custom_formatter_uses_all_record_fields(monkeypatch):
    fake_tracer = _DummyTracer(_DummySpan("span"))
    monkeypatch.setattr(log_handler_module.ThundraTracer, "get_instance", lambda: fake_tracer)
    monkeypatch.setattr(log_handler_module.uuid, "uuid4", lambda: uuid.UUID(int=12))

    handler = log_handler_module.ThundraLogHandler()
    handler.setFormatter(logging.Formatter("%(name)s:%(levelname)s:%(message)s"))

    record = _make_record(name="a.b.c", level=logging.ERROR, msg="failure", created=99.001)
    handler.emit(record)

    log = log_handler_module.logs[0]
    assert log["logMessage"] == "a.b.c:ERROR:failure"
    assert log["logContextName"] == "a.b.c"
    assert log["logLevel"] == "ERROR"
    assert log["logTimestamp"] == 99001
