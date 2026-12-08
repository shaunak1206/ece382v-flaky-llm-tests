import logging
import uuid
from unittest import mock

import pytest

import thundra.plugins.log.thundra_log_handler as handler_module
from thundra.plugins.log.thundra_log_handler import ThundraLogHandler


def make_record(msg="hello", args=None, level=logging.INFO,
                name="test.logger", created=1700000000.5):
    record = logging.LogRecord(name, level, __file__, 10, msg, args, None)
    record.created = created
    return record


def make_span(span_id):
    span = mock.MagicMock()
    span.context.span_id = span_id
    return span


@pytest.fixture(autouse=True)
def clear_module_logs():
    handler_module.logs.clear()
    yield
    handler_module.logs.clear()


@pytest.fixture
def tracer():
    t = mock.MagicMock()
    t.get_active_span.return_value = None
    return t


@pytest.fixture
def patched_tracer(tracer):
    with mock.patch.object(
        handler_module.ThundraTracer, "get_instance", return_value=tracer
    ) as get_instance:
        yield get_instance, tracer


@pytest.fixture
def handler(patched_tracer):
    _, _ = patched_tracer
    h = ThundraLogHandler()
    yield h
    h.close()


def test_handler_is_logging_handler_subclass(handler):
    assert isinstance(handler, logging.Handler)


def test_init_fetches_tracer_instance(patched_tracer):
    get_instance, tracer = patched_tracer
    h = ThundraLogHandler()
    try:
        get_instance.assert_called_once_with()
        assert h.tracer is tracer
    finally:
        h.close()


def test_init_resets_class_level_logs_list(patched_tracer):
    ThundraLogHandler.logs = ["stale"]
    h = ThundraLogHandler()
    try:
        assert ThundraLogHandler.logs == []
    finally:
        h.close()


def test_logging_module_exposes_handler_class(handler):
    assert logging.ThundraLogHandler is ThundraLogHandler


def test_emit_appends_one_entry(handler):
    handler.emit(make_record())
    assert len(handler_module.logs) == 1


def test_emit_entry_contains_all_expected_keys(handler):
    handler.emit(make_record())
    entry = handler_module.logs[0]
    assert set(entry.keys()) == {
        "id", "spanId", "logMessage", "logContextName",
        "logTimestamp", "logLevel", "logLevelCode",
    }


def test_emit_id_is_valid_uuid_string(handler):
    handler.emit(make_record())
    entry_id = handler_module.logs[0]["id"]
    assert isinstance(entry_id, str)
    assert str(uuid.UUID(entry_id)) == entry_id


def test_emit_ids_are_unique_across_records(handler):
    for _ in range(5):
        handler.emit(make_record())
    ids = [entry["id"] for entry in handler_module.logs]
    assert len(set(ids)) == 5


def test_emit_span_id_from_active_span(handler, tracer):
    tracer.get_active_span.return_value = make_span("span-123")
    handler.emit(make_record())
    assert handler_module.logs[0]["spanId"] == "span-123"


def test_emit_span_id_empty_when_no_active_span(handler, tracer):
    tracer.get_active_span.return_value = None
    handler.emit(make_record())
    assert handler_module.logs[0]["spanId"] == ""


def test_emit_queries_tracer_for_active_span(handler, tracer):
    handler.emit(make_record())
    tracer.get_active_span.assert_called_once_with()


def test_emit_log_message_uses_default_formatter(handler):
    handler.emit(make_record(msg="value=%s", args=(42,)))
    assert handler_module.logs[0]["logMessage"] == "value=42"


def test_emit_log_message_uses_custom_formatter(handler):
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    handler.emit(make_record(msg="hello"))
    assert handler_module.logs[0]["logMessage"] == "[INFO] hello"


def test_emit_context_name_is_record_name(handler):
    handler.emit(make_record(name="my.app.module"))
    assert handler_module.logs[0]["logContextName"] == "my.app.module"


def test_emit_timestamp_is_epoch_milliseconds(handler):
    handler.emit(make_record(created=1700000000.5))
    assert handler_module.logs[0]["logTimestamp"] == 1700000000500


@pytest.mark.parametrize(
    "level, level_name",
    [
        (logging.DEBUG, "DEBUG"),
        (logging.INFO, "INFO"),
        (logging.WARNING, "WARNING"),
        (logging.ERROR, "ERROR"),
    ],
)
def test_emit_level_name(handler, level, level_name):
    handler.emit(make_record(level=level))
    assert handler_module.logs[0]["logLevel"] == level_name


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
def test_emit_level_code_is_levelno_divided_by_ten(handler, level, expected_code):
    handler.emit(make_record(level=level))
    assert handler_module.logs[0]["logLevelCode"] == expected_code


def test_emit_accumulates_entries_in_order(handler):
    handler.emit(make_record(msg="first"))
    handler.emit(make_record(msg="second"))
    messages = [entry["logMessage"] for entry in handler_module.logs]
    assert messages == ["first", "second"]


def test_handler_receives_records_from_logger(patched_tracer):
    _, tracer = patched_tracer
    tracer.get_active_span.return_value = make_span("span-xyz")
    h = ThundraLogHandler()
    logger = logging.getLogger("thundra.test.integration")
    previous_level = logger.level
    previous_propagate = logger.propagate
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(h)
    try:
        logger.warning("disk %s almost full", "sda1")
    finally:
        logger.removeHandler(h)
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate
        h.close()

    assert len(handler_module.logs) == 1
    entry = handler_module.logs[0]
    assert entry["logMessage"] == "disk sda1 almost full"
    assert entry["logContextName"] == "thundra.test.integration"
    assert entry["logLevel"] == "WARNING"
    assert entry["logLevelCode"] == 3
    assert entry["spanId"] == "span-xyz"
