import logging
import uuid
from unittest import mock

import pytest

import thundra.plugins.log.thundra_log_handler as handler_module
from thundra.plugins.log.thundra_log_handler import ThundraLogHandler


@pytest.fixture(autouse=True)
def clean_logs():
    handler_module.logs.clear()
    yield
    handler_module.logs.clear()


@pytest.fixture
def tracer():
    with mock.patch.object(handler_module, "ThundraTracer") as tracer_cls:
        tracer_instance = mock.MagicMock()
        tracer_instance.get_active_span.return_value = None
        tracer_cls.get_instance.return_value = tracer_instance
        yield tracer_instance


@pytest.fixture
def handler(tracer):
    return ThundraLogHandler()


def make_record(msg="hello", level=logging.INFO, name="test.logger", args=None):
    return logging.LogRecord(
        name=name,
        level=level,
        pathname=__file__,
        lineno=10,
        msg=msg,
        args=args,
        exc_info=None,
    )


def make_span(span_id="span-123"):
    span = mock.MagicMock()
    span.context.span_id = span_id
    return span


def test_handler_is_logging_handler_subclass(handler):
    assert isinstance(handler, logging.Handler)


def test_handler_registered_on_logging_module():
    assert logging.ThundraLogHandler is ThundraLogHandler


def test_init_uses_tracer_singleton(tracer):
    h = ThundraLogHandler()
    assert h.tracer is tracer
    handler_module.ThundraTracer.get_instance.assert_called_once_with()


def test_init_resets_class_level_logs(tracer):
    ThundraLogHandler.logs = [{"x": 1}]
    ThundraLogHandler()
    assert ThundraLogHandler.logs == []


def test_emit_appends_entry_with_expected_keys(handler):
    handler.emit(make_record())
    assert len(handler_module.logs) == 1
    assert set(handler_module.logs[0].keys()) == {
        "id", "spanId", "logMessage", "logContextName",
        "logTimestamp", "logLevel", "logLevelCode",
    }


def test_emit_without_active_span_gives_empty_span_id(handler, tracer):
    tracer.get_active_span.return_value = None
    handler.emit(make_record())
    assert handler_module.logs[0]["spanId"] == ""


def test_emit_with_active_span_uses_span_id(handler, tracer):
    tracer.get_active_span.return_value = make_span("span-abc")
    handler.emit(make_record())
    assert handler_module.logs[0]["spanId"] == "span-abc"
    tracer.get_active_span.assert_called_once_with()


def test_emit_message_and_context_name(handler):
    handler.emit(make_record(msg="some message", name="my.context"))
    entry = handler_module.logs[0]
    assert entry["logMessage"] == "some message"
    assert entry["logContextName"] == "my.context"


def test_emit_formats_message_args(handler):
    handler.emit(make_record(msg="value=%s n=%d", args=("a", 5)))
    assert handler_module.logs[0]["logMessage"] == "value=a n=5"


def test_emit_uses_custom_formatter(handler):
    handler.setFormatter(logging.Formatter("%(levelname)s|%(name)s|%(message)s"))
    handler.emit(make_record(msg="msg", level=logging.WARNING, name="fmt"))
    assert handler_module.logs[0]["logMessage"] == "WARNING|fmt|msg"


def test_emit_timestamp_is_int_milliseconds(handler):
    record = make_record()
    record.created = 1500000000.1239
    handler.emit(record)
    ts = handler_module.logs[0]["logTimestamp"]
    assert isinstance(ts, int)
    assert ts == int(record.created * 1000)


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
    entry = handler_module.logs[0]
    assert entry["logLevel"] == name
    assert entry["logLevelCode"] == code
    assert isinstance(entry["logLevelCode"], int)


def test_emit_custom_level_code_truncated(handler):
    handler.emit(make_record(level=25))
    assert handler_module.logs[0]["logLevelCode"] == 2


def test_emit_ids_are_valid_unique_uuids(handler):
    handler.emit(make_record())
    handler.emit(make_record())
    id1, id2 = handler_module.logs[0]["id"], handler_module.logs[1]["id"]
    assert id1 != id2
    assert str(uuid.UUID(id1)) == id1
    assert str(uuid.UUID(id2)) == id2


def test_emit_preserves_order(handler):
    for i in range(3):
        handler.emit(make_record(msg="m%d" % i))
    assert [l["logMessage"] for l in handler_module.logs] == ["m0", "m1", "m2"]


def test_integration_with_logger(handler, tracer):
    tracer.get_active_span.return_value = make_span("sp-1")
    logger = logging.getLogger("thundra.test.integration")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        logger.error("boom %s", "x")
    finally:
        logger.removeHandler(handler)
    assert len(handler_module.logs) == 1
    entry = handler_module.logs[0]
    assert entry["logMessage"] == "boom x"
    assert entry["logContextName"] == "thundra.test.integration"
    assert entry["logLevel"] == "ERROR"
    assert entry["spanId"] == "sp-1"
