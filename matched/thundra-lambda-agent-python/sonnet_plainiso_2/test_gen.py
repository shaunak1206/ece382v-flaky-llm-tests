import logging
import uuid
from unittest import mock

import pytest

import thundra.plugins.log.thundra_log_handler as handler_module
from thundra.plugins.log.thundra_log_handler import ThundraLogHandler


@pytest.fixture
def tracer():
    mock_tracer = mock.MagicMock()
    mock_tracer.get_active_span.return_value = None
    return mock_tracer


@pytest.fixture
def handler(tracer):
    handler_module.logs.clear()
    with mock.patch.object(handler_module, "ThundraTracer") as tracer_cls:
        tracer_cls.get_instance.return_value = tracer
        h = ThundraLogHandler()
    yield h
    handler_module.logs.clear()


def make_record(msg="hello", args=None, level=logging.INFO, name="test.logger", exc_info=None):
    return logging.LogRecord(
        name=name,
        level=level,
        pathname=__file__,
        lineno=10,
        msg=msg,
        args=args,
        exc_info=exc_info,
    )


def make_span(span_id="span-123"):
    span = mock.MagicMock()
    span.context.span_id = span_id
    return span


def test_is_logging_handler_subclass(handler):
    assert isinstance(handler, logging.Handler)


def test_registered_on_logging_module():
    assert logging.ThundraLogHandler is ThundraLogHandler


def test_init_uses_tracer_instance(tracer):
    with mock.patch.object(handler_module, "ThundraTracer") as tracer_cls:
        tracer_cls.get_instance.return_value = tracer
        h = ThundraLogHandler()
    tracer_cls.get_instance.assert_called_once_with()
    assert h.tracer is tracer


def test_init_resets_class_logs_attribute(tracer):
    ThundraLogHandler.logs = ["stale"]
    with mock.patch.object(handler_module, "ThundraTracer") as tracer_cls:
        tracer_cls.get_instance.return_value = tracer
        ThundraLogHandler()
    assert ThundraLogHandler.logs == []


def test_emit_appends_single_log(handler):
    handler.emit(make_record())
    assert len(handler_module.logs) == 1


def test_emit_log_has_expected_keys(handler):
    handler.emit(make_record())
    assert set(handler_module.logs[0].keys()) == {
        "id", "spanId", "logMessage", "logContextName",
        "logTimestamp", "logLevel", "logLevelCode",
    }


def test_emit_without_active_span_has_empty_span_id(handler):
    handler.emit(make_record())
    assert handler_module.logs[0]["spanId"] == ""


def test_emit_with_active_span_uses_span_id(handler, tracer):
    tracer.get_active_span.return_value = make_span("abc-span")
    handler.emit(make_record())
    assert handler_module.logs[0]["spanId"] == "abc-span"


def test_emit_formats_message_with_args(handler):
    handler.emit(make_record(msg="value=%s count=%d", args=("x", 3)))
    assert handler_module.logs[0]["logMessage"] == "value=x count=3"


def test_emit_uses_handler_formatter(handler):
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    handler.emit(make_record(msg="formatted", level=logging.WARNING))
    assert handler_module.logs[0]["logMessage"] == "[WARNING] formatted"


def test_emit_context_name_is_logger_name(handler):
    handler.emit(make_record(name="my.custom.logger"))
    assert handler_module.logs[0]["logContextName"] == "my.custom.logger"


def test_emit_timestamp_is_millisecond_int(handler):
    record = make_record()
    record.created = 1500000000.123
    handler.emit(record)
    ts = handler_module.logs[0]["logTimestamp"]
    assert isinstance(ts, int)
    assert ts == int(1500000000.123 * 1000)


@pytest.mark.parametrize(
    "level,name,code",
    [
        (logging.DEBUG, "DEBUG", 1),
        (logging.INFO, "INFO", 2),
        (logging.WARNING, "WARNING", 3),
        (logging.ERROR, "ERROR", 4),
        (logging.CRITICAL, "CRITICAL", 5),
    ],
)
def test_emit_level_name_and_code(handler, level, name, code):
    handler.emit(make_record(level=level))
    log = handler_module.logs[0]
    assert log["logLevel"] == name
    assert log["logLevelCode"] == code
    assert isinstance(log["logLevelCode"], int)


def test_emit_id_is_unique_valid_uuid(handler):
    handler.emit(make_record())
    handler.emit(make_record())
    ids = [l["id"] for l in handler_module.logs]
    assert ids[0] != ids[1]
    for i in ids:
        assert str(uuid.UUID(i)) == i


def test_emit_preserves_order(handler):
    for i in range(3):
        handler.emit(make_record(msg="msg-%d" % i))
    assert [l["logMessage"] for l in handler_module.logs] == ["msg-0", "msg-1", "msg-2"]


def test_emit_includes_exception_text(handler):
    try:
        raise ValueError("boom")
    except ValueError:
        import sys
        handler.emit(make_record(msg="failed", level=logging.ERROR, exc_info=sys.exc_info()))
    message = handler_module.logs[0]["logMessage"]
    assert message.startswith("failed")
    assert "ValueError: boom" in message


def test_handler_attached_to_logger_collects_logs(handler, tracer):
    tracer.get_active_span.return_value = make_span("span-9")
    logger = logging.getLogger("thundra.test.end_to_end")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        logger.info("hello %s", "world")
        logger.error("bad")
    finally:
        logger.removeHandler(handler)
    logs = handler_module.logs
    assert len(logs) == 2
    assert logs[0]["logMessage"] == "hello world"
    assert logs[0]["logContextName"] == "thundra.test.end_to_end"
    assert logs[0]["spanId"] == "span-9"
    assert logs[1]["logLevel"] == "ERROR"


def test_handler_level_filters_records(handler):
    handler.setLevel(logging.WARNING)
    logger = logging.getLogger("thundra.test.level_filter")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        logger.info("ignored")
        logger.warning("kept")
    finally:
        logger.removeHandler(handler)
    assert [l["logMessage"] for l in handler_module.logs] == ["kept"]
