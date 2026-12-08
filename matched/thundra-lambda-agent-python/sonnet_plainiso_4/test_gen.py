import logging
import uuid
from unittest import mock

import pytest

import thundra.plugins.log.thundra_log_handler as handler_module
from thundra.plugins.log.thundra_log_handler import ThundraLogHandler


class FakeContext:
    def __init__(self, span_id):
        self.span_id = span_id


class FakeSpan:
    def __init__(self, span_id):
        self.context = FakeContext(span_id)


class FakeTracer:
    def __init__(self, span=None):
        self.span = span

    def get_active_span(self):
        return self.span


@pytest.fixture
def tracer():
    return FakeTracer()


@pytest.fixture
def handler(tracer):
    handler_module.logs.clear()
    with mock.patch.object(handler_module, "ThundraTracer") as tracer_cls:
        tracer_cls.get_instance.return_value = tracer
        h = ThundraLogHandler()
    yield h
    handler_module.logs.clear()


def make_record(msg="hello", level=logging.INFO, name="test.logger", args=None):
    return logging.LogRecord(
        name=name, level=level, pathname=__file__, lineno=10,
        msg=msg, args=args, exc_info=None,
    )


def test_init_uses_tracer_instance(handler, tracer):
    assert handler.tracer is tracer


def test_init_calls_get_instance():
    with mock.patch.object(handler_module, "ThundraTracer") as tracer_cls:
        h = ThundraLogHandler()
    tracer_cls.get_instance.assert_called_once_with()
    assert h.tracer is tracer_cls.get_instance.return_value


def test_init_resets_class_logs_attribute():
    ThundraLogHandler.logs = ["stale"]
    with mock.patch.object(handler_module, "ThundraTracer"):
        ThundraLogHandler()
    assert ThundraLogHandler.logs == []


def test_is_logging_handler_and_registered_on_logging():
    assert issubclass(ThundraLogHandler, logging.Handler)
    assert logging.ThundraLogHandler is ThundraLogHandler


def test_emit_appends_to_module_logs(handler):
    handler.emit(make_record())
    assert len(handler_module.logs) == 1


def test_emit_log_fields(handler):
    record = make_record(msg="some message", level=logging.WARNING, name="my.logger")
    handler.emit(record)
    log = handler_module.logs[0]
    assert log["logMessage"] == "some message"
    assert log["logContextName"] == "my.logger"
    assert log["logLevel"] == "WARNING"
    assert log["logLevelCode"] == 3
    assert set(log.keys()) == {
        "id", "spanId", "logMessage", "logContextName",
        "logTimestamp", "logLevel", "logLevelCode",
    }


def test_emit_span_id_empty_without_active_span(handler):
    handler.tracer.span = None
    handler.emit(make_record())
    assert handler_module.logs[0]["spanId"] == ""


def test_emit_span_id_from_active_span(handler):
    handler.tracer.span = FakeSpan("span-123")
    handler.emit(make_record())
    assert handler_module.logs[0]["spanId"] == "span-123"


def test_emit_id_is_valid_uuid_and_unique(handler):
    handler.emit(make_record())
    handler.emit(make_record())
    ids = [l["id"] for l in handler_module.logs]
    assert len(set(ids)) == 2
    for i in ids:
        assert str(uuid.UUID(i)) == i


def test_emit_timestamp_in_milliseconds(handler):
    record = make_record()
    record.created = 1234567890.123
    handler.emit(record)
    ts = handler_module.logs[0]["logTimestamp"]
    assert isinstance(ts, int)
    assert ts == int(1234567890.123 * 1000)


@pytest.mark.parametrize("level,name,code", [
    (logging.DEBUG, "DEBUG", 1),
    (logging.INFO, "INFO", 2),
    (logging.WARNING, "WARNING", 3),
    (logging.ERROR, "ERROR", 4),
    (logging.CRITICAL, "CRITICAL", 5),
])
def test_emit_level_mapping(handler, level, name, code):
    handler.emit(make_record(level=level))
    log = handler_module.logs[0]
    assert log["logLevel"] == name
    assert log["logLevelCode"] == code


def test_emit_custom_level_code_truncated(handler):
    record = make_record(level=25)
    handler.emit(record)
    assert handler_module.logs[0]["logLevelCode"] == 2
    assert isinstance(handler_module.logs[0]["logLevelCode"], int)


def test_emit_formats_message_args(handler):
    handler.emit(make_record(msg="hello %s, %d", args=("world", 5)))
    assert handler_module.logs[0]["logMessage"] == "hello world, 5"


def test_emit_uses_formatter(handler):
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    handler.emit(make_record(msg="formatted", level=logging.ERROR))
    assert handler_module.logs[0]["logMessage"] == "[ERROR] formatted"


def test_multiple_emits_preserve_order(handler):
    for i in range(3):
        handler.emit(make_record(msg="m%d" % i))
    assert [l["logMessage"] for l in handler_module.logs] == ["m0", "m1", "m2"]


def test_integration_with_logger_and_level_filter(handler):
    logger = logging.getLogger("thundra.test.integration")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    handler.setLevel(logging.WARNING)
    logger.addHandler(handler)
    try:
        logger.info("ignored")
        logger.error("kept %s", "msg")
    finally:
        logger.removeHandler(handler)
    assert len(handler_module.logs) == 1
    log = handler_module.logs[0]
    assert log["logMessage"] == "kept msg"
    assert log["logContextName"] == "thundra.test.integration"
    assert log["logLevel"] == "ERROR"
