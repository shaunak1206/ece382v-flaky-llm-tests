import logging
import time
import uuid

import pytest

from thundra.plugins.log import thundra_log_handler as tlh
from thundra.opentracing.tracer import ThundraTracer

class DummyContext:
    def __init__(self, span_id):
        self.span_id = span_id

class DummySpan:
    def __init__(self, span_id):
        self.context = DummyContext(span_id)

class DummyTracer:
    def __init__(self):
        self._active_span = None

    def get_active_span(self):
        return self._active_span

    def set_active_span(self, span):
        self._active_span = span

@pytest.fixture(autouse=True)
def clear_logs_and_patch_tracer(monkeypatch):
    # Clear logs before each test
    tlh.logs.clear()

    # Patch ThundraTracer.get_instance to return a dummy tracer we control
    dummy_tracer = DummyTracer()
    monkeypatch.setattr(tlh.ThundraTracer, "get_instance", lambda: dummy_tracer)
    yield dummy_tracer
    # Cleanup (if needed)
    tlh.logs.clear()

def make_log_record(name="testLogger", level=logging.INFO, msg="test message"):
    record = logging.LogRecord(
        name,
        level,
        pathname="some_path",
        lineno=42,
        msg=msg,
        args=None,
        exc_info=None,
    )
    # Emulate a realistic creation time
    record.created = time.time()
    return record

def test_init_clears_logs_and_sets_tracer(clear_logs_and_patch_tracer):
    dummy_tracer = clear_logs_and_patch_tracer
    # Add something to logs to test clearing
    tlh.logs.append({"dummy": "value"})
    handler = tlh.ThundraLogHandler()
    assert tlh.logs == []
    # Check tracer is set and is the one we patched
    assert handler.tracer is dummy_tracer

def test_emit_appends_log_entry_with_active_span(monkeypatch, clear_logs_and_patch_tracer):
    dummy_tracer = clear_logs_and_patch_tracer
    span_id = "fakeSpanId123"
    dummy_tracer.set_active_span(DummySpan(span_id))

    handler = tlh.ThundraLogHandler()
    record = make_log_record("myLogger", logging.WARNING, "a warning message")

    # Set a formatter for consistent output
    handler.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))

    handler.emit(record)
    assert len(tlh.logs) == 1
    log = tlh.logs[0]
    assert log["spanId"] == span_id
    assert log["logMessage"] == f"WARNING: a warning message"
    assert log["logContextName"] == "myLogger"
    assert isinstance(log["id"], str)
    assert uuid.UUID(log["id"])  # valid UUID
    # logTimestamp is int milliseconds
    assert isinstance(log["logTimestamp"], int)
    # Should be approximately record.created * 1000
    assert abs(log["logTimestamp"] - int(record.created * 1000)) < 1000
    # Level name and code
    assert log["logLevel"] == "WARNING"
    assert log["logLevelCode"] == int(logging.WARNING / 10)

def test_emit_with_no_active_span_sets_spanid_empty(clear_logs_and_patch_tracer):
    dummy_tracer = clear_logs_and_patch_tracer
    dummy_tracer.set_active_span(None)
    handler = tlh.ThundraLogHandler()
    record = make_log_record(level=logging.ERROR, msg="error here")
    handler.emit(record)
    log = tlh.logs[-1]
    assert log["spanId"] == ""
    assert log["logMessage"].endswith("error here")
    assert log["logLevel"] == "ERROR"
    assert log["logLevelCode"] == int(logging.ERROR / 10)

def test_emit_multiple_logs_appended(clear_logs_and_patch_tracer):
    dummy_tracer = clear_logs_and_patch_tracer
    dummy_tracer.set_active_span(DummySpan("span1"))
    handler = tlh.ThundraLogHandler()

    for i in range(5):
        record = make_log_record(msg=f"message {i}")
        handler.emit(record)

    assert len(tlh.logs) == 5
    messages = [log["logMessage"] for log in tlh.logs]
    for i in range(5):
        assert f"message {i}" in messages[i]

def test_emit_logLevelCode_integer_division(clear_logs_and_patch_tracer):
    dummy_tracer = clear_logs_and_patch_tracer
    dummy_tracer.set_active_span(DummySpan("spanX"))
    handler = tlh.ThundraLogHandler()

    rec = make_log_record(level=25, msg="custom level")
    handler.emit(rec)
    log = tlh.logs[-1]

    # logLevelCode is levelno divided by 10, integer division
    assert log["logLevelCode"] == 2  # 25/10 = 2.5 -> int cast == 2

def test_id_in_logs_is_unique(clear_logs_and_patch_tracer):
    dummy_tracer = clear_logs_and_patch_tracer
    dummy_tracer.set_active_span(DummySpan("spanUniq"))
    handler = tlh.ThundraLogHandler()

    record1 = make_log_record(msg="first")
    record2 = make_log_record(msg="second")
    handler.emit(record1)
    handler.emit(record2)
    ids = [log["id"] for log in tlh.logs[-2:]]
    assert len(ids) == 2
    assert ids[0] != ids[1]
    for id_str in ids:
        # Validate UUID format
        uuid.UUID(id_str)

def test_log_timestamp_is_int_and_close_to_created(clear_logs_and_patch_tracer):
    dummy_tracer = clear_logs_and_patch_tracer
    dummy_tracer.set_active_span(DummySpan("spanTime"))
    handler = tlh.ThundraLogHandler()

    record = make_log_record()
    handler.emit(record)
    log = tlh.logs[-1]

    now_ms = int(time.time() * 1000)
    # Should be not in future, and not too far past (within 5000 ms)
    assert type(log["logTimestamp"]) is int
    assert 0 <= now_ms - log["logTimestamp"] < 5000

@pytest.mark.parametrize("level, expected_levelname", [
    (logging.CRITICAL, "CRITICAL"),
    (logging.ERROR, "ERROR"),
    (logging.WARNING, "WARNING"),
    (logging.INFO, "INFO"),
    (logging.DEBUG, "DEBUG"),
    (logging.NOTSET, "NOTSET"),
])
def test_log_levelname_and_levelcode_parametrized(level, expected_levelname, clear_logs_and_patch_tracer):
    dummy_tracer = clear_logs_and_patch_tracer
    dummy_tracer.set_active_span(DummySpan("paramSpan"))
    handler = tlh.ThundraLogHandler()

    record = make_log_record(level=level, msg=f"level {expected_levelname}")
    handler.emit(record)
    log = tlh.logs[-1]

    assert log["logLevel"] == expected_levelname
    assert log["logLevelCode"] == int(level / 10)

def test_emit_uses_handler_formatter(clear_logs_and_patch_tracer):
    dummy_tracer = clear_logs_and_patch_tracer
    dummy_tracer.set_active_span(DummySpan("fmtSpan"))
    handler = tlh.ThundraLogHandler()

    # Custom formatter that prefixes message with 'FMT: '
    formatter = logging.Formatter("FMT: %(message)s")
    handler.setFormatter(formatter)
    record = make_log_record(msg="fmt message")

    handler.emit(record)
    log = tlh.logs[-1]
    assert log["logMessage"].startswith("FMT: ")
    assert "fmt message" in log["logMessage"]

def test_emit_without_formatter_defaults_to_message(clear_logs_and_patch_tracer):
    dummy_tracer = clear_logs_and_patch_tracer
    dummy_tracer.set_active_span(DummySpan("noFmtSpan"))
    handler = tlh.ThundraLogHandler()
    record = make_log_record(msg="plain message")
    # no formatter set explicitly
    handler.emit(record)
    last_log = tlh.logs[-1]
    # The formatted message should be the original message by default
    assert last_log["logMessage"] == "plain message"

def test_logging_thundra_log_handler_added_to_logging_module():
    # The code assigns ThundraLogHandler to logging.ThundraLogHandler
    assert hasattr(logging, "ThundraLogHandler")
    assert logging.ThundraLogHandler is tlh.ThundraLogHandler

def test_emit_handles_exception_info_none(clear_logs_and_patch_tracer):
    """
    LogRecord.exc_info is None by default in make_log_record.
    Just ensure emit works without error when exc_info is None.
    """
    dummy_tracer = clear_logs_and_patch_tracer
    dummy_tracer.set_active_span(DummySpan("excspan"))
    handler = tlh.ThundraLogHandler()
    record = make_log_record(msg="exception test")
    record.exc_info = None  # explicit
    handler.emit(record)
    assert tlh.logs[-1]["logMessage"].endswith("exception test")

def test_emit_with_custom_logger_name(clear_logs_and_patch_tracer):
    dummy_tracer = clear_logs_and_patch_tracer
    dummy_tracer.set_active_span(DummySpan("loggerNameSpan"))
    handler = tlh.ThundraLogHandler()
    record = make_log_record(name="custom.logger", msg="logger name test")
    handler.emit(record)
    assert tlh.logs[-1]["logContextName"] == "custom.logger"

def test_emit_preserves_level_even_if_record_levelname_overridden(clear_logs_and_patch_tracer):
    # If record.levelname is overridden, emit uses it as is
    dummy_tracer = clear_logs_and_patch_tracer
    dummy_tracer.set_active_span(DummySpan("levelNameOverride"))
    handler = tlh.ThundraLogHandler()

    record = make_log_record(level=logging.ERROR, msg="level name override test")
    record.levelname = "OVERRIDE_LEVEL"
    handler.emit(record)
    log = tlh.logs[-1]
    assert log["logLevel"] == "OVERRIDE_LEVEL"
    assert log["logLevelCode"] == int(logging.ERROR / 10)

def test_emit_called_with_incorrect_record_type_raises_attribute_error(clear_logs_and_patch_tracer):
    # Emit expects a LogRecord object with certain attributes,
    # providing a wrong object should raise AttributeError naturally.
    dummy_tracer = clear_logs_and_patch_tracer
    dummy_tracer.set_active_span(DummySpan("badRecord"))
    handler = tlh.ThundraLogHandler()

    class NotALogRecord:
        pass

    with pytest.raises(AttributeError):
        handler.emit(NotALogRecord())
