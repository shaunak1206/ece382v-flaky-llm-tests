import logging
import time
import uuid
import pytest
from unittest import mock

from thundra.plugins.log import thundra_log_handler as tlog

@pytest.fixture(autouse=True)
def clear_logs():
    """Clears the logs list before each test."""
    tlog.logs.clear()
    yield
    tlog.logs.clear()

def test_logs_is_empty_before_emit():
    assert tlog.logs == []

def test_init_clears_logs_and_sets_tracer_instance(monkeypatch):
    # Patch ThundraTracer.get_instance to return a dummy tracer
    dummy_tracer = mock.Mock()
    monkeypatch.setattr(tlog.ThundraTracer, "get_instance", lambda: dummy_tracer)

    handler = tlog.ThundraLogHandler()
    # logs list cleared on init
    assert tlog.logs == []
    # tracer attribute is set
    assert handler.tracer is dummy_tracer

def test_emit_adds_one_log_entry(monkeypatch):
    dummy_span_context = mock.Mock(span_id="span123")
    dummy_active_span = mock.Mock(context=dummy_span_context)
    dummy_tracer = mock.Mock()
    dummy_tracer.get_active_span.return_value = dummy_active_span
    monkeypatch.setattr(tlog.ThundraTracer, "get_instance", lambda: dummy_tracer)

    handler = tlog.ThundraLogHandler()
    record = logging.LogRecord(
        name="testLogger",
        level=logging.INFO,
        pathname="",
        lineno=10,
        msg="test message",
        args=(),
        exc_info=None
    )
    # Provide a formatter so format(record) works
    handler.setFormatter(logging.Formatter('%(message)s'))

    handler.emit(record)
    assert len(tlog.logs) == 1
    log = tlog.logs[0]
    assert isinstance(uuid.UUID(log['id']), uuid.UUID)
    assert log['spanId'] == "span123"
    assert log['logMessage'] == "test message"
    assert log['logContextName'] == "testLogger"
    assert abs(log['logTimestamp'] - int(record.created * 1000)) < 5
    assert log['logLevel'] == "INFO"
    assert log['logLevelCode'] == int(logging.INFO / 10)

def test_emit_with_no_active_span(monkeypatch):
    dummy_tracer = mock.Mock()
    dummy_tracer.get_active_span.return_value = None
    monkeypatch.setattr(tlog.ThundraTracer, "get_instance", lambda: dummy_tracer)
    handler = tlog.ThundraLogHandler()

    record = logging.LogRecord(
        name="noSpanLogger",
        level=logging.ERROR,
        pathname="somepath",
        lineno=20,
        msg="error happened",
        args=(),
        exc_info=None
    )
    handler.setFormatter(logging.Formatter('%(message)s'))

    handler.emit(record)
    assert len(tlog.logs) == 1
    log = tlog.logs[0]
    assert log['spanId'] == ""
    assert log['logMessage'] == "error happened"
    assert log['logContextName'] == "noSpanLogger"
    assert log['logLevel'] == "ERROR"
    assert log['logLevelCode'] == int(logging.ERROR / 10)

def test_emit_formats_message_correctly():
    dummy_tracer = mock.Mock()
    dummy_tracer.get_active_span.return_value = None
    tlog.ThundraTracer.get_instance = lambda: dummy_tracer

    handler = tlog.ThundraLogHandler()
    # Use a formatter with extra fields
    formatter = logging.Formatter('prefix: %(message)s - line %(lineno)d')
    handler.setFormatter(formatter)

    record = logging.LogRecord(
        name="formatLogger",
        level=logging.DEBUG,
        pathname="",
        lineno=42,
        msg="some message",
        args=(),
        exc_info=None
    )

    handler.emit(record)
    assert tlog.logs[-1]['logMessage'] == "prefix: some message - line 42"

def test_emit_with_different_log_levels(monkeypatch):
    dummy_span_context = mock.Mock(span_id="spanX")
    dummy_active_span = mock.Mock(context=dummy_span_context)
    dummy_tracer = mock.Mock()
    dummy_tracer.get_active_span.return_value = dummy_active_span
    monkeypatch.setattr(tlog.ThundraTracer, "get_instance", lambda: dummy_tracer)

    handler = tlog.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    levels = [
        (logging.CRITICAL, "CRITICAL"),
        (logging.ERROR, "ERROR"),
        (logging.WARNING, "WARNING"),
        (logging.INFO, "INFO"),
        (logging.DEBUG, "DEBUG"),
        (logging.NOTSET, "NOTSET"),
    ]

    for level, name in levels:
        record = logging.LogRecord(
            name="levelLogger",
            level=level,
            pathname="",
            lineno=0,
            msg=f"msg {name}",
            args=(),
            exc_info=None
        )
        handler.emit(record)
        logged = tlog.logs[-1]
        assert logged['logLevel'] == name
        assert logged['logLevelCode'] == int(level / 10)

def test_emit_multiple_logs_appends(monkeypatch):
    dummy_tracer = mock.Mock()
    dummy_tracer.get_active_span.return_value = None
    tlog.ThundraTracer.get_instance = lambda: dummy_tracer

    handler = tlog.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    for i in range(5):
        record = logging.LogRecord(
            name="multiLogger",
            level=logging.INFO,
            pathname="",
            lineno=i,
            msg=f"message {i}",
            args=(),
            exc_info=None
        )
        handler.emit(record)

    assert len(tlog.logs) == 5
    messages = [log['logMessage'] for log in tlog.logs]
    assert messages == [f"message {i}" for i in range(5)]

def test_logs_list_is_shared_on_class(monkeypatch):
    dummy_tracer = mock.Mock()
    dummy_tracer.get_active_span.return_value = None
    tlog.ThundraTracer.get_instance = lambda: dummy_tracer

    handler1 = tlog.ThundraLogHandler()
    handler1.setFormatter(logging.Formatter('%(message)s'))
    record1 = logging.LogRecord(
        name="logger1", level=logging.INFO, pathname="", lineno=1, msg="msg1", args=(), exc_info=None
    )
    handler1.emit(record1)

    handler2 = tlog.ThundraLogHandler()
    handler2.setFormatter(logging.Formatter('%(message)s'))
    record2 = logging.LogRecord(
        name="logger2", level=logging.INFO, pathname="", lineno=2, msg="msg2", args=(), exc_info=None
    )
    handler2.emit(record2)

    # logs should contain both log entries, because class logs is shared
    assert len(tlog.logs) == 1  # Because second __init__ clears logs on new handler
    # But after second emit we should have only one log, as logs was cleared on second instantiation
    # So test correct behavior of logs clearing on init:
    # ON first handler creation logs cleared -> empty
    # emit log1 -> logs = 1 element
    # ON second handler creation logs cleared -> logs = empty again
    # emit log2 -> logs = 1 element again
    # So total logs = 1

    assert tlog.logs[0]['logMessage'] == "msg2"

def test_emit_generates_unique_ids(monkeypatch):
    dummy_tracer = mock.Mock()
    dummy_tracer.get_active_span.return_value = None
    tlog.ThundraTracer.get_instance = lambda: dummy_tracer

    handler = tlog.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    ids = set()
    for i in range(20):
        record = logging.LogRecord(
            name="uniqLogger",
            level=logging.INFO,
            pathname="",
            lineno=i,
            msg=f"test {i}",
            args=(),
            exc_info=None
        )
        handler.emit(record)
        ids.add(tlog.logs[-1]['id'])

    assert len(ids) == 20

def test_assigns_logLevelCode_as_int_division(monkeypatch):
    dummy_tracer = mock.Mock()
    dummy_tracer.get_active_span.return_value = None
    tlog.ThundraTracer.get_instance = lambda: dummy_tracer

    handler = tlog.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    # Using levelno that is not multiple of 10
    record = logging.LogRecord(
        name="testLoggerLevelCode",
        level=35,   # custom warning-ish level between WARNING(30) and ERROR(40)
        pathname="", lineno=1, msg="test", args=(), exc_info=None
    )

    handler.emit(record)
    log = tlog.logs[-1]
    assert log['logLevelCode'] == int(35 / 10)
    assert log['logLevel'] == logging.getLevelName(35)

def test_log_level_name_for_unknown_level(monkeypatch):
    dummy_tracer = mock.Mock()
    dummy_tracer.get_active_span.return_value = None
    tlog.ThundraTracer.get_instance = lambda: dummy_tracer

    handler = tlog.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    # Provide a LogRecord with a level that has no standard name
    record = logging.LogRecord(
        name="unknownLvlLogger",
        level=999,
        pathname="",
        lineno=0,
        msg="unknown level msg",
        args=(),
        exc_info=None
    )

    handler.emit(record)
    log = tlog.logs[-1]
    # logging.getLevelName returns numeric string if name not found
    # but record.levelname is set by LogRecord constructor differently, so we verify if type is string
    assert isinstance(log['logLevel'], str)
    assert log['logLevel'] == logging.getLevelName(999)
    assert log['logLevelCode'] == int(999 / 10)

def test_emit_handles_non_utf8_message(monkeypatch):
    dummy_tracer = mock.Mock()
    dummy_tracer.get_active_span.return_value = None
    tlog.ThundraTracer.get_instance = lambda: dummy_tracer

    handler = tlog.ThundraLogHandler()
    # Formatter just returns the msg field
    handler.setFormatter(logging.Formatter('%(message)s'))

    # Create record with bytes-like msg (simulate weird msg type)
    record = logging.LogRecord(
        name="binaryLogger",
        level=logging.INFO,
        pathname="", lineno=1,
        msg=b"binary\x80msg",
        args=(),
        exc_info=None
    )

    # Format(record) normally calls str(msg), which will convert bytes to str with repr
    handler.emit(record)
    log = tlog.logs[-1]
    assert "binary" in log['logMessage']

def test_thundra_log_handler_assigned_to_logging(monkeypatch):
    dummy_tracer = mock.Mock()
    dummy_tracer.get_active_span.return_value = None
    monkeypatch.setattr(tlog.ThundraTracer, "get_instance", lambda: dummy_tracer)
    # Confirm the attribute was assigned on logging module
    assert hasattr(logging, "ThundraLogHandler")
    assert issubclass(logging.ThundraLogHandler, logging.Handler)

def test_emit_timestamp_precision(monkeypatch):
    dummy_tracer = mock.Mock()
    dummy_tracer.get_active_span.return_value = None
    monkeypatch.setattr(tlog.ThundraTracer, "get_instance", lambda: dummy_tracer)

    handler = tlog.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    # create a record with specific created time
    created_time = 1234567.891234
    record = logging.LogRecord(
        name="timeLogger",
        level=logging.INFO,
        pathname="",
        lineno=1,
        msg="time test",
        args=(),
        exc_info=None
    )
    record.created = created_time

    handler.emit(record)
    logged = tlog.logs[-1]
    # logTimestamp should be created_time * 1000 rounded down to int
    assert logged['logTimestamp'] == int(created_time * 1000)

def test_emit_with_exception_info(monkeypatch):
    dummy_span_context = mock.Mock(span_id="spanEx")
    dummy_active_span = mock.Mock(context=dummy_span_context)
    dummy_tracer = mock.Mock()
    dummy_tracer.get_active_span.return_value = dummy_active_span
    monkeypatch.setattr(tlog.ThundraTracer, "get_instance", lambda: dummy_tracer)

    handler = tlog.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    try:
        1/0
    except ZeroDivisionError:
        import sys
        exc_info = sys.exc_info()

        record = logging.LogRecord(
            name="excLogger",
            level=logging.ERROR,
            pathname="",
            lineno=10,
            msg="exception happened",
            args=(),
            exc_info=exc_info
        )
        handler.emit(record)
        log = tlog.logs[-1]
        # The emitted log should contain the formatted message
        assert log['logMessage'] == "exception happened"
        assert log['logLevel'] == "ERROR"
        assert log['logLevelCode'] == int(logging.ERROR / 10)
        assert log['spanId'] == "spanEx"
