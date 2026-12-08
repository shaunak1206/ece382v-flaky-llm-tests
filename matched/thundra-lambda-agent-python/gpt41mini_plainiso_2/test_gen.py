import logging
import time
import uuid
import types
import pytest

from thundra.plugins.log import thundra_log_handler


class DummySpanContext:
    def __init__(self, span_id):
        self.span_id = span_id


class DummySpan:
    def __init__(self, span_id):
        self.context = DummySpanContext(span_id)


class DummyTracer:
    def __init__(self):
        self.active_span = None
        self.get_active_span_called = False

    def get_active_span(self):
        self.get_active_span_called = True
        return self.active_span


@pytest.fixture(autouse=True)
def clear_logs_and_patch_tracer(monkeypatch):
    # Clear the global logs list before each test
    thundra_log_handler.logs.clear()

    # Patch ThundraTracer.get_instance to return a controllable DummyTracer instance
    dummy_tracer = DummyTracer()
    monkeypatch.setattr(thundra_log_handler.ThundraTracer, "get_instance", lambda: dummy_tracer)
    yield dummy_tracer

    # Cleanup after test
    thundra_log_handler.logs.clear()


def create_log_record(name="testlogger", levelno=logging.INFO, msg="message", created=None):
    record = logging.LogRecord(name=name, level=levelno, pathname="path", lineno=1,
                               msg=msg, args=(), exc_info=None)
    # Override created to a specific time for predictability; use current if None
    record.created = created if created is not None else time.time()
    return record


def test_logs_is_cleared_on_handler_init(dummy_tracer):
    dummy_tracer.active_span = None

    thundra_log_handler.logs.append({'some': 'data'})
    assert len(thundra_log_handler.logs) > 0

    handler = thundra_log_handler.ThundraLogHandler()
    # Logs should be cleared on every handler init
    assert thundra_log_handler.logs == []
    # The tracer instance is from get_instance()
    assert handler.tracer is dummy_tracer


def test_emit_adds_log_with_active_span(monkeypatch, dummy_tracer):
    dummy_tracer.active_span = DummySpan("span1234")

    handler = thundra_log_handler.ThundraLogHandler()
    record = create_log_record(name="logger1", levelno=logging.ERROR, msg="error happened", created=1630000000.123)

    # Provide a simple formatter – default for LogRecord is record.getMessage()
    handler.setFormatter(logging.Formatter(fmt="Formatted: %(message)s"))

    handler.emit(record)

    # There should be one log entry
    assert len(thundra_log_handler.logs) == 1
    log = thundra_log_handler.logs[0]

    # Validate the id is a valid UUID string
    uuid_obj = uuid.UUID(log['id'])
    assert isinstance(uuid_obj, uuid.UUID)

    assert log['spanId'] == "span1234"
    assert log['logMessage'] == "Formatted: error happened"
    assert log['logContextName'] == "logger1"
    # logTimestamp should be record.created * 1000 as int
    assert log['logTimestamp'] == int(1630000000.123 * 1000)
    assert log['logLevel'] == "ERROR"
    assert log['logLevelCode'] == int(logging.ERROR / 10)


def test_emit_adds_log_with_no_active_span(dummy_tracer):
    dummy_tracer.active_span = None

    handler = thundra_log_handler.ThundraLogHandler()
    record = create_log_record(name="loggerNoSpan", levelno=logging.DEBUG, msg="debug message", created=1000.0)
    handler.setFormatter(logging.Formatter(fmt="%(message)s"))

    handler.emit(record)

    assert len(thundra_log_handler.logs) == 1
    log = thundra_log_handler.logs[0]
    assert log['spanId'] == ""  # empty if no active span
    assert log['logMessage'] == "debug message"
    assert log['logContextName'] == "loggerNoSpan"
    assert log['logTimestamp'] == 1000000
    assert log['logLevel'] == "DEBUG"
    assert log['logLevelCode'] == int(logging.DEBUG / 10)


def test_emit_without_formatter_uses_default_format(monkeypatch, dummy_tracer):
    dummy_tracer.active_span = DummySpan("s123")

    handler = thundra_log_handler.ThundraLogHandler()
    record = create_log_record(msg="msg no formatter", levelno=logging.WARNING)
    # Don't set formatter explicitly

    handler.emit(record)

    log = thundra_log_handler.logs[-1]
    # Default format returns record.getMessage() == record.msg if no args
    assert log['logMessage'] == "msg no formatter"
    assert log['logLevel'] == "WARNING"


def test_multiple_emit_calls_accumulate_logs(dummy_tracer):
    dummy_tracer.active_span = DummySpan("multi123")

    handler = thundra_log_handler.ThundraLogHandler()
    handler.setFormatter(logging.Formatter(fmt="%(message)s"))

    record1 = create_log_record(msg="first", levelno=logging.INFO)
    record2 = create_log_record(msg="second", levelno=logging.CRITICAL)
    record3 = create_log_record(msg="third", levelno=logging.ERROR)

    handler.emit(record1)
    handler.emit(record2)
    handler.emit(record3)

    assert len(thundra_log_handler.logs) == 3
    messages = [log["logMessage"] for log in thundra_log_handler.logs]
    assert messages == ["first", "second", "third"]

    levels = [log["logLevel"] for log in thundra_log_handler.logs]
    assert levels == ["INFO", "CRITICAL", "ERROR"]


def test_log_level_code_is_correct_for_various_levels(dummy_tracer):
    dummy_tracer.active_span = None
    handler = thundra_log_handler.ThundraLogHandler()
    for levelno, expected_code in [(logging.DEBUG, 0), (logging.INFO, 1), (logging.WARNING, 2),
                                   (logging.ERROR, 3), (logging.CRITICAL, 4)]:
        record = create_log_record(levelno=levelno, msg="test")
        handler.emit(record)
        log = thundra_log_handler.logs[-1]
        assert log["logLevelCode"] == expected_code


def test_emit_sets_logContextName_to_record_name(dummy_tracer):
    dummy_tracer.active_span = DummySpan("spanname")
    handler = thundra_log_handler.ThundraLogHandler()

    record = create_log_record(name="loggername", msg="msg")
    handler.emit(record)

    log = thundra_log_handler.logs[-1]
    assert log["logContextName"] == "loggername"


def test_emit_timestamp_is_int_milliseconds(dummy_tracer):
    dummy_tracer.active_span = None
    handler = thundra_log_handler.ThundraLogHandler()

    current_time = time.time()
    record = create_log_record(created=current_time)
    handler.emit(record)

    log = thundra_log_handler.logs[-1]
    # It must be int and equal to created * 1000 rounded down
    assert isinstance(log["logTimestamp"], int)
    assert log["logTimestamp"] == int(current_time * 1000)


def test_handler_is_instance_of_logging_handler(dummy_tracer):
    handler = thundra_log_handler.ThundraLogHandler()
    assert isinstance(handler, logging.Handler)


def test_thundra_log_handler_registered_in_logging(monkeypatch):
    # Re-import to ensure patching is visible
    monkeypatch.setattr(thundra_log_handler.ThundraTracer, "get_instance", lambda: DummyTracer())

    # The ThundraLogHandler is attached on logging module
    assert hasattr(logging, "ThundraLogHandler")
    assert logging.ThundraLogHandler is thundra_log_handler.ThundraLogHandler


def test_emit_handles_log_with_args(dummy_tracer):
    dummy_tracer.active_span = DummySpan("spanargs")

    handler = thundra_log_handler.ThundraLogHandler()
    handler.setFormatter(logging.Formatter(fmt="%(message)s"))
    record = create_log_record(msg="Value: %d", levelno=logging.INFO)
    # populate args for string interpolation
    record.args = (42,)
    handler.emit(record)
    log = thundra_log_handler.logs[-1]
    # The formatter uses the args so message should be formatted properly
    assert log['logMessage'] == "Value: 42"


def test_logs_do_not_share_between_handler_instances(dummy_tracer):
    dummy_tracer.active_span = None

    h1 = thundra_log_handler.ThundraLogHandler()
    h2 = thundra_log_handler.ThundraLogHandler()

    r1 = create_log_record(msg="msg1")
    r2 = create_log_record(msg="msg2")

    h1.emit(r1)
    assert len(thundra_log_handler.logs) == 1
    h2.emit(r2)
    # logs is global, cleared upon h2 init, so only second log remains
    assert len(thundra_log_handler.logs) == 1
    assert thundra_log_handler.logs[0]["logMessage"] == "msg2"


def test_emit_with_exception_info_in_record(dummy_tracer):
    dummy_tracer.active_span = DummySpan("spanex")

    handler = thundra_log_handler.ThundraLogHandler()
    handler.setFormatter(logging.Formatter(fmt="%(message)s"))

    record = create_log_record(msg="message with exc", levelno=logging.ERROR)
    record.exc_info = (ValueError, ValueError("err"), None)

    # emit simply formats record and appends; exc_info is ignored in custom emit
    handler.emit(record)
    log = thundra_log_handler.logs[-1]
    assert "message with exc" in log['logMessage']


def test_emit_with_large_log_level_number(monkeypatch, dummy_tracer):
    dummy_tracer.active_span = DummySpan("largelvl")
    handler = thundra_log_handler.ThundraLogHandler()

    # Create a custom level number (e.g. 35)
    record = create_log_record(levelno=35, msg="unusual level")

    handler.emit(record)
    log = thundra_log_handler.logs[-1]
    # logLevel is string representation of nonstandard level (logging doesn't have name for 35)
    assert log['logLevel'] == "Level 35" or isinstance(log['logLevel'], str)
    # logLevelCode must be 3 (35 // 10)
    assert log['logLevelCode'] == 3


def test_emit_creates_unique_log_ids(dummy_tracer):
    dummy_tracer.active_span = None
    handler = thundra_log_handler.ThundraLogHandler()
    handler.setFormatter(logging.Formatter(fmt="%(message)s"))

    record = create_log_record(msg="msg 1")
    handler.emit(record)

    record2 = create_log_record(msg="msg 2")
    handler.emit(record2)

    ids = [log['id'] for log in thundra_log_handler.logs]
    assert ids[0] != ids[1]
    for id_str in ids:
        uuid.UUID(id_str)  # valid UUIDs


def test_log_level_code_integer_division(monkeypatch, dummy_tracer):
    dummy_tracer.active_span = None
    handler = thundra_log_handler.ThundraLogHandler()

    # Test non-standard level that is not divisible by 10
    record = create_log_record(levelno=27, msg="level 27")
    handler.emit(record)
    log = thundra_log_handler.logs[-1]
    assert log["logLevelCode"] == 2  # 27//10


def test_emit_log_contextname_is_logger_name(monkeypatch, dummy_tracer):
    dummy_tracer.active_span = DummySpan('spanX')
    handler = thundra_log_handler.ThundraLogHandler()
    record = create_log_record(name="customlogger", msg="hello")
    handler.emit(record)
    assert thundra_log_handler.logs[-1]['logContextName'] == "customlogger"
