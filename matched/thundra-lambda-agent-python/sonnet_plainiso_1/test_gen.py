import logging
import uuid
from unittest import mock

import pytest

from thundra.plugins.log import thundra_log_handler as mod
from thundra.plugins.log.thundra_log_handler import ThundraLogHandler


@pytest.fixture(autouse=True)
def clear_logs():
    mod.logs.clear()
    yield
    mod.logs.clear()


@pytest.fixture
def tracer():
    t = mock.Mock()
    t.get_active_span.return_value = None
    return t


@pytest.fixture
def handler(tracer):
    with mock.patch.object(mod, "ThundraTracer") as tracer_cls:
        tracer_cls.get_instance.return_value = tracer
        h = ThundraLogHandler()
    return h


def make_record(msg="hello", level=logging.INFO, name="test.logger", args=None):
    return logging.LogRecord(
        name=name, level=level, pathname=__file__, lineno=1,
        msg=msg, args=args, exc_info=None,
    )


def test_is_logging_handler_subclass():
    assert issubclass(ThundraLogHandler, logging.Handler)


def test_registered_on_logging_module():
    assert logging.ThundraLogHandler is ThundraLogHandler


def test_init_uses_tracer_instance(handler, tracer):
    assert handler.tracer is tracer


def test_init_resets_class_level_logs(tracer):
    ThundraLogHandler.logs = ["stale"]
    with mock.patch.object(mod, "ThundraTracer") as tracer_cls:
        tracer_cls.get_instance.return_value = tracer
        ThundraLogHandler()
    assert ThundraLogHandler.logs == []


def test_emit_appends_log_with_expected_fields(handler):
    record = make_record("hello world", logging.WARNING, "my.logger")
    handler.emit(record)

    assert len(mod.logs) == 1
    log = mod.logs[0]
    assert log["logMessage"] == "hello world"
    assert log["logContextName"] == "my.logger"
    assert log["logLevel"] == "WARNING"
    assert log["logLevelCode"] == 3
    assert set(log.keys()) == {
        "id", "spanId", "logMessage", "logContextName",
        "logTimestamp", "logLevel", "logLevelCode",
    }


def test_emit_timestamp_in_milliseconds(handler):
    record = make_record()
    record.created = 1600000000.5
    handler.emit(record)
    assert mod.logs[0]["logTimestamp"] == 1600000000500
    assert isinstance(mod.logs[0]["logTimestamp"], int)


def test_emit_span_id_from_active_span(handler, tracer):
    span = mock.Mock()
    span.context.span_id = "span-123"
    tracer.get_active_span.return_value = span
    handler.emit(make_record())
    assert mod.logs[0]["spanId"] == "span-123"


def test_emit_span_id_empty_without_active_span(handler, tracer):
    tracer.get_active_span.return_value = None
    handler.emit(make_record())
    assert mod.logs[0]["spanId"] == ""


def test_emit_id_is_valid_uuid(handler):
    handler.emit(make_record())
    log_id = mod.logs[0]["id"]
    assert str(uuid.UUID(log_id)) == log_id


def test_emit_ids_are_unique(handler):
    for _ in range(5):
        handler.emit(make_record())
    ids = [l["id"] for l in mod.logs]
    assert len(set(ids)) == 5


def test_emit_applies_formatter(handler):
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    handler.emit(make_record("boom", logging.ERROR))
    assert mod.logs[0]["logMessage"] == "[ERROR] boom"


def test_emit_formats_message_args(handler):
    handler.emit(make_record("value=%s num=%d", args=("x", 5)))
    assert mod.logs[0]["logMessage"] == "value=x num=5"


@pytest.mark.parametrize("level,name,code", [
    (logging.DEBUG, "DEBUG", 1),
    (logging.INFO, "INFO", 2),
    (logging.WARNING, "WARNING", 3),
    (logging.ERROR, "ERROR", 4),
    (logging.CRITICAL, "CRITICAL", 5),
])
def test_emit_level_name_and_code(handler, level, name, code):
    handler.emit(make_record(level=level))
    assert mod.logs[0]["logLevel"] == name
    assert mod.logs[0]["logLevelCode"] == code


def test_emit_custom_level_code_truncated(handler):
    handler.emit(make_record(level=25))
    assert mod.logs[0]["logLevelCode"] == 2


def test_emit_preserves_order(handler):
    for i in range(3):
        handler.emit(make_record("msg%d" % i))
    assert [l["logMessage"] for l in mod.logs] == ["msg0", "msg1", "msg2"]


def test_emit_writes_to_module_logs_not_class_attribute(handler):
    handler.emit(make_record())
    assert len(mod.logs) == 1
    assert ThundraLogHandler.logs == []


def test_integration_with_logger_and_handler_level(handler):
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

    assert len(mod.logs) == 1
    assert mod.logs[0]["logMessage"] == "kept msg"
    assert mod.logs[0]["logContextName"] == "thundra.test.integration"
    assert mod.logs[0]["logLevel"] == "ERROR"
