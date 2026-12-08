import logging
import uuid
from unittest import mock

import pytest

import thundra.plugins.log.thundra_log_handler as handler_module
from thundra.opentracing.tracer import ThundraTracer
from thundra.plugins.log.thundra_log_handler import ThundraLogHandler


def make_record(
    name="test.logger",
    level=logging.INFO,
    msg="hello %s",
    args=("world",),
    created=1700000000.5,
):
    record = logging.LogRecord(name, level, __file__, 10, msg, args, None)
    record.created = created
    return record


@pytest.fixture(autouse=True)
def clear_module_logs():
    handler_module.logs.clear()
    yield
    handler_module.logs.clear()


@pytest.fixture
def tracer():
    fake_tracer = mock.MagicMock()
    fake_tracer.get_active_span.return_value = None
    with mock.patch.object(
        ThundraTracer, "get_instance", return_value=fake_tracer
    ):
        yield fake_tracer


@pytest.fixture
def handler(tracer):
    h = ThundraLogHandler()
    yield h
    h.close()


def test_init_is_logging_handler(handler):
    assert isinstance(handler, logging.Handler)


def test_init_obtains_tracer_instance(tracer):
    with mock.patch.object(
        ThundraTracer, "get_instance", return_value=tracer
    ) as get_instance:
        h = ThundraLogHandler()
        try:
            get_instance.assert_called_once_with()
            assert h.tracer is tracer
        finally:
            h.close()


def test_init_resets_class_level_logs(handler):
    ThundraLogHandler.logs = [{"stale": True}]
    h = ThundraLogHandler()
    try:
        assert ThundraLogHandler.logs == []
    finally:
        h.close()


def test_logging_alias_is_registered():
    assert logging.ThundraLogHandler is ThundraLogHandler


def test_emit_appends_single_entry(handler):
    handler.emit(make_record())
    assert len(handler_module.logs) == 1


def test_emit_entry_has_expected_keys(handler):
    handler.emit(make_record())
    entry = handler_module.logs[0]
    assert set(entry.keys()) == {
        "id",
        "spanId",
        "logMessage",
        "logContextName",
        "logTimestamp",
        "logLevel",
        "logLevelCode",
    }


def test_emit_id_is_valid_uuid_string(handler):
    handler.emit(make_record())
    entry_id = handler_module.logs[0]["id"]
    assert isinstance(entry_id, str)
    parsed = uuid.UUID(entry_id)
    assert str(parsed) == entry_id


def test_emit_ids_are_unique(handler):
    for _ in range(5):
        handler.emit(make_record())
    ids = [entry["id"] for entry in handler_module.logs]
    assert len(set(ids)) == 5


def test_emit_message_uses_record_args(handler):
    handler.emit(make_record(msg="hello %s", args=("world",)))
    assert handler_module.logs[0]["logMessage"] == "hello world"


def test_emit_message_uses_custom_formatter(handler):
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    handler.emit(make_record(msg="ping", args=()))
    assert handler_module.logs[0]["logMessage"] == "[INFO] ping"


def test_emit_context_name_is_record_name(handler):
    handler.emit(make_record(name="my.service.module"))
    assert handler_module.logs[0]["logContextName"] == "my.service.module"


def test_emit_timestamp_is_milliseconds_int(handler):
    handler.emit(make_record(created=1700000000.5))
    timestamp = handler_module.logs[0]["logTimestamp"]
    assert isinstance(timestamp, int)
    assert timestamp == 1700000000500


def test_emit_log_level_is_level_name(handler):
    handler.emit(make_record(level=logging.ERROR, msg="boom", args=()))
    assert handler_module.logs[0]["logLevel"] == "ERROR"


@pytest.mark.parametrize(
    "level, expected_code",
    [
        (logging.DEBUG, 1),
        (logging.INFO, 2),
        (logging.WARNING, 3),
        (logging.ERROR, 4),
        (logging.CRITICAL, 5),
    ],
)
def test_emit_log_level_code_is_levelno_divided_by_ten(handler, level, expected_code):
    handler.emit(make_record(level=level, msg="m", args=()))
    assert handler_module.logs[0]["logLevelCode"] == expected_code


def test_emit_span_id_empty_when_no_active_span(handler, tracer):
    tracer.get_active_span.return_value = None
    handler.emit(make_record())
    assert handler_module.logs[0]["spanId"] == ""


def test_emit_span_id_from_active_span(handler, tracer):
    active_span = mock.MagicMock()
    active_span.context.span_id = "span-123"
    tracer.get_active_span.return_value = active_span
    handler.emit(make_record())
    assert handler_module.logs[0]["spanId"] == "span-123"


def test_emit_queries_active_span_each_time(handler, tracer):
    handler.emit(make_record())
    handler.emit(make_record())
    assert tracer.get_active_span.call_count == 2


def test_emit_preserves_order_of_entries(handler):
    handler.emit(make_record(msg="first", args=()))
    handler.emit(make_record(msg="second", args=()))
    handler.emit(make_record(msg="third", args=()))
    messages = [entry["logMessage"] for entry in handler_module.logs]
    assert messages == ["first", "second", "third"]


def test_handler_receives_records_from_standard_logger(handler):
    logger = logging.getLogger("thundra.test.integration")
    previous_level = logger.level
    previous_propagate = logger.propagate
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        logger.warning("value=%d", 7)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate

    assert len(handler_module.logs) == 1
    entry = handler_module.logs[0]
    assert entry["logMessage"] == "value=7"
    assert entry["logContextName"] == "thundra.test.integration"
    assert entry["logLevel"] == "WARNING"
    assert entry["logLevelCode"] == 3
