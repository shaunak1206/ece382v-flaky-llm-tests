import logging
import time
import types
import uuid
import pytest
from thundra.plugins.log import thundra_log_handler as tlogh


class DummySpanContext:
    def __init__(self, span_id):
        self.span_id = span_id


class DummySpan:
    def __init__(self, span_id):
        self.context = DummySpanContext(span_id)


class DummyTracer:
    def __init__(self):
        self._active_span = None

    def get_active_span(self):
        return self._active_span

    def set_active_span(self, span):
        self._active_span = span


@pytest.fixture(autouse=True)
def setup_clear_logs_and_tracer(monkeypatch):
    # Clear logs before each test
    tlogh.logs.clear()

    # Patch ThundraTracer.get_instance to return our dummy tracer
    dummy_tracer = DummyTracer()
    monkeypatch.setattr(tlogh.ThundraTracer, "get_instance", lambda: dummy_tracer)
    yield dummy_tracer
    # cleanup after test
    tlogh.logs.clear()


def test_thundra_log_handler_inherits_logging_handler():
    handler = tlogh.ThundraLogHandler()
    assert isinstance(handler, logging.Handler)


def test_logs_is_cleared_on_init(setup_clear_logs_and_tracer):
    # append dummy log beforehand
    tlogh.logs.append({"dummy": True})
    # Instantiate handler, should clear logs
    handler = tlogh.ThundraLogHandler()
    assert tlogh.logs == []


def test_tracer_instance_is_set_on_init(setup_clear_logs_and_tracer):
    tracer = setup_clear_logs_and_tracer
    handler = tlogh.ThundraLogHandler()
    assert handler.tracer is tracer


def make_log_record(name="testLogger", lvl=logging.INFO, msg="hello", created=None):
    # created is seconds since epoch float; use current time if None
    if created is None:
        created = time.time()
    return logging.LogRecord(
        name=name,
        level=lvl,
        pathname="dummy_path",
        lineno=10,
        msg=msg,
        args=(),
        exc_info=None,
        func=None,
        sinfo=None,
    )


def test_emit_adds_log_entry_with_active_span(setup_clear_logs_and_tracer):
    tracer = setup_clear_logs_and_tracer
    span_id = 12345
    tracer.set_active_span(DummySpan(span_id))

    handler = tlogh.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    record = make_log_record(msg="my message", lvl=logging.WARNING)
    before_len = len(tlogh.logs)

    handler.emit(record)
    after_len = len(tlogh.logs)
    assert after_len == before_len + 1

    log_entry = tlogh.logs[-1]
    assert isinstance(log_entry['id'], str)
    uuid.UUID(log_entry['id'])  # must be valid UUID string

    assert log_entry['spanId'] == span_id
    assert log_entry['logMessage'] == "my message"
    assert log_entry['logContextName'] == 'testLogger'
    # timestamp is int and close to record.created * 1000
    expected_timestamp = int(record.created * 1000)
    assert abs(log_entry['logTimestamp'] - expected_timestamp) < 10
    assert log_entry['logLevel'] == 'WARNING'
    # logLevelCode is integer levelno / 10 truncated int
    assert log_entry['logLevelCode'] == record.levelno // 10


def test_emit_adds_log_entry_without_active_span(setup_clear_logs_and_tracer):
    tracer = setup_clear_logs_and_tracer
    tracer.set_active_span(None)

    handler = tlogh.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    record = make_log_record(msg="no span", lvl=logging.ERROR)
    handler.emit(record)
    log_entry = tlogh.logs[-1]
    assert log_entry['spanId'] == ''
    assert log_entry['logMessage'] == "no span"
    assert log_entry['logLevel'] == 'ERROR'
    assert log_entry['logLevelCode'] == record.levelno // 10


def test_emit_uses_formatter_if_set(setup_clear_logs_and_tracer):
    tracer = setup_clear_logs_and_tracer
    tracer.set_active_span(None)

    handler = tlogh.ThundraLogHandler()
    fmt = logging.Formatter('LOG: %(levelname)s - %(message)s')
    handler.setFormatter(fmt)

    record = make_log_record(msg="formatted message", lvl=logging.DEBUG)
    handler.emit(record)
    log_entry = tlogh.logs[-1]

    # logMessage should match formatted output
    expected_message = fmt.format(record)
    assert log_entry['logMessage'] == expected_message


def test_emit_defaults_to_record_msg_without_formatter(setup_clear_logs_and_tracer):
    tracer = setup_clear_logs_and_tracer
    tracer.set_active_span(None)

    handler = tlogh.ThundraLogHandler()
    # Do NOT set formatter

    record = make_log_record(msg="simple message", lvl=logging.INFO)
    handler.emit(record)
    log_entry = tlogh.logs[-1]

    # Since no formatter, should default to record.getMessage() (the format() call)
    assert log_entry['logMessage'] == record.getMessage()


def test_logs_accumulate_multiple_emits(setup_clear_logs_and_tracer):
    tracer = setup_clear_logs_and_tracer
    tracer.set_active_span(DummySpan(42))
    handler = tlogh.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    for i in range(3):
        rec = make_log_record(msg=f"msg{i}", lvl=logging.INFO)
        handler.emit(rec)

    assert len(tlogh.logs) == 3
    messages = [e['logMessage'] for e in tlogh.logs]
    assert messages == [f"msg{i}" for i in range(3)]


def test_log_level_codes_match_standard_levels(setup_clear_logs_and_tracer):
    tracer = setup_clear_logs_and_tracer
    tracer.set_active_span(DummySpan(7))
    handler = tlogh.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    # test levels and expected codes
    levels = {
        logging.CRITICAL: 5,
        logging.ERROR: 4,
        logging.WARNING: 3,
        logging.INFO: 2,
        logging.DEBUG: 1,
        logging.NOTSET: 0,
    }

    for lvl, expected_code in levels.items():
        rec = make_log_record(msg=f"lvl{lvl}", lvl=lvl)
        handler.emit(rec)
        last_log = tlogh.logs[-1]
        assert last_log['logLevelCode'] == expected_code


def test_emit_generates_unique_ids(setup_clear_logs_and_tracer):
    tracer = setup_clear_logs_and_tracer
    tracer.set_active_span(DummySpan(99))
    handler = tlogh.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    ids = set()
    for _ in range(15):
        rec = make_log_record(msg="id test")
        handler.emit(rec)
        ids.add(tlogh.logs[-1]['id'])

    # All ids must be unique
    assert len(ids) == 15


def test_log_timestamp_precision_and_type(setup_clear_logs_and_tracer):
    tracer = setup_clear_logs_and_tracer
    tracer.set_active_span(None)
    handler = tlogh.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    rec = make_log_record()
    handler.emit(rec)
    ts = tlogh.logs[-1]['logTimestamp']
    assert isinstance(ts, int)
    # timestamp should be reasonable (within a 2 second window from current time * 1000)
    now_ms = int(time.time() * 1000)
    assert abs(ts - now_ms) < 2000


def test_emit_handles_record_with_unicode_message(setup_clear_logs_and_tracer):
    tracer = setup_clear_logs_and_tracer
    tracer.set_active_span(DummySpan(888))
    handler = tlogh.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    uni_msg = "Unicode test: üñîçødê 😊"
    record = make_log_record(msg=uni_msg)
    handler.emit(record)
    log_entry = tlogh.logs[-1]
    assert log_entry['logMessage'] == uni_msg


def test_emit_handles_empty_message(setup_clear_logs_and_tracer):
    tracer = setup_clear_logs_and_tracer
    tracer.set_active_span(None)
    handler = tlogh.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    record = make_log_record(msg="")
    handler.emit(record)
    log_entry = tlogh.logs[-1]
    assert log_entry['logMessage'] == ""


def test_logging_module_has_thundra_log_handler_class():
    # Verify the patching to logging module
    assert hasattr(logging, "ThundraLogHandler")
    assert logging.ThundraLogHandler is tlogh.ThundraLogHandler


def test_emit_does_not_mutate_record(setup_clear_logs_and_tracer):
    tracer = setup_clear_logs_and_tracer
    tracer.set_active_span(DummySpan(1))

    handler = tlogh.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    record = make_log_record(msg="immutable test")
    orig_created = record.created
    orig_msg = record.msg

    handler.emit(record)
    # record should not be changed by emit
    assert record.created == orig_created
    assert record.msg == orig_msg


def test_emit_with_custom_logger_name(setup_clear_logs_and_tracer):
    tracer = setup_clear_logs_and_tracer
    tracer.set_active_span(DummySpan(55))

    handler = tlogh.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    record = make_log_record(name="customLogger", msg="custom logger")
    handler.emit(record)

    log_entry = tlogh.logs[-1]
    assert log_entry['logContextName'] == "customLogger"


def test_init_multiple_handlers_resets_logs(setup_clear_logs_and_tracer):
    tracer = setup_clear_logs_and_tracer
    tlogh.logs.append({"dummy": True})
    handler1 = tlogh.ThundraLogHandler()
    assert tlogh.logs == []

    tlogh.logs.append({"dummy": True})
    handler2 = tlogh.ThundraLogHandler()
    assert tlogh.logs == []


def test_emit_logs_levels_with_fractional_levelno(setup_clear_logs_and_tracer):
    # Create record with a level number not multiple of 10
    tracer = setup_clear_logs_and_tracer
    tracer.set_active_span(DummySpan(345))
    handler = tlogh.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    # manually create record with levelno 35 for example
    rec = make_log_record(msg="fractional level", lvl=35)
    # we must override levelno, because make_log_record sets levelno by lvl param
    rec.levelno = 35
    rec.levelname = "LEVEL35"

    handler.emit(rec)
    log_entry = tlogh.logs[-1]
    # level code is int division by 10 truncated
    assert log_entry['logLevelCode'] == 3
    assert log_entry['logLevel'] == "LEVEL35"


def test_emit_handles_exception_info_in_record(setup_clear_logs_and_tracer):
    tracer = setup_clear_logs_and_tracer
    tracer.set_active_span(DummySpan(777))
    handler = tlogh.ThundraLogHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))

    record = make_log_record(msg="exception test")
    record.exc_info = (ValueError, ValueError("err"), None)
    handler.emit(record)
    # exc_info is not used by emit, so logMessage is unchanged
    log_entry = tlogh.logs[-1]
    assert log_entry['logMessage'] == "exception test"


def test_emit_multiple_handlers_do_not_share_logs(monkeypatch):
    # Patch get_instance to return different tracer per handler
    tracer1 = DummyTracer()
    tracer1.set_active_span(DummySpan(1))
    tracer2 = DummyTracer()
    tracer2.set_active_span(DummySpan(2))

    # Patch get_instance to return tracer1 first, then tracer2
    get_instance_calls = []

    def get_instance_side_effect():
        if len(get_instance_calls) == 0:
            get_instance_calls.append(1)
            return tracer1
        else:
            return tracer2

    monkeypatch.setattr(tlogh.ThundraTracer, "get_instance", get_instance_side_effect)
    # Create first handler: logs resets once
    handler1 = tlogh.ThundraLogHandler()
    handler1.setFormatter(logging.Formatter('%(message)s'))
    rec1 = make_log_record(msg="first handler")
    handler1.emit(rec1)

    # Create second handler: logs resets again
    handler2 = tlogh.ThundraLogHandler()
    handler2.setFormatter(logging.Formatter('%(message)s'))
    rec2 = make_log_record(msg="second handler")
    handler2.emit(rec2)

    # Because logs are a module-level list, after second handler creation logs reset
    # And emit of second handler appends one log only
    assert len(tlogh.logs) == 1
    assert tlogh.logs[0]['logMessage'] == "second handler"
