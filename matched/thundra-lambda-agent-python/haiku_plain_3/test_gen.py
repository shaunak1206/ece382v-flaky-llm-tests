import logging
import uuid

import pytest

from thundra.plugins.log import thundra_log_handler as handler_module
from thundra.plugins.log.thundra_log_handler import ThundraLogHandler


class FakeContext:
    def __init__(self, span_id):
        self.span_id = span_id


class FakeSpan:
    def __init__(self, span_id):
        self.context = FakeContext(span_id)


class FakeTracer:
    def __init__(self):
        self.active_span = None
        self.get_active_span_calls = 0

    def get_active_span(self):
        self.get_active_span_calls += 1
        return self.active_span


class FakeTracerFactory:
    instance = None
    call_count = 0

    @staticmethod
    def get_instance():
        FakeTracerFactory.call_count += 1
        return FakeTracerFactory.instance


def make_record(level=logging.INFO, msg="hello", args=None, name="test.logger"):
    return logging.LogRecord(
        name=name,
        level=level,
        pathname=__file__,
        lineno=10,
        msg=msg,
        args=args,
        exc_info=None,
    )


@pytest.fixture
def fake_tracer(monkeypatch):
    tracer = FakeTracer()
    FakeTracerFactory.instance = tracer
    FakeTracerFactory.call_count = 0
    monkeypatch.setattr(handler_module, "ThundraTracer", FakeTracerFactory)
    return tracer


@pytest.fixture
def module_logs(monkeypatch):
    collected = []
    monkeypatch.setattr(handler_module, "logs", collected)
    return collected


@pytest.fixture
def handler(fake_tracer, module_logs):
    return ThundraLogHandler()


def test_is_logging_handler_subclass():
    assert issubclass(ThundraLogHandler, logging.Handler)


def test_registered_on_logging_module():
    assert logging.ThundraLogHandler is ThundraLogHandler


def test_init_obtains_tracer_from_singleton(handler, fake_tracer):
    assert FakeTracerFactory.call_count == 1
    assert handler.tracer is fake_tracer


def test_init_resets_class_level_logs(fake_tracer, module_logs):
    ThundraLogHandler.logs = ["stale"]
    ThundraLogHandler()
    assert ThundraLogHandler.logs == []


def test_emit_appends_one_entry(handler, module_logs):
    handler.emit(make_record())
    assert len(module_logs) == 1
    assert isinstance(module_logs[0], dict)


def test_emit_entry_contains_all_expected_keys(handler, module_logs):
    handler.emit(make_record())
    expected = {
        "id", "spanId", "logMessage", "logContextName",
        "logTimestamp", "logLevel", "logLevelCode",
    }
    assert set(module_logs[0].keys()) == expected


def test_emit_id_is_valid_uuid4_string(handler, module_logs):
    handler.emit(make_record())
    parsed = uuid.UUID(module_logs[0]["id"])
    assert parsed.version == 4


def test_emit_generates_unique_ids(handler, module_logs):
    handler.emit(make_record())
    handler.emit(make_record())
    assert module_logs[0]["id"] != module_logs[1]["id"]


def test_span_id_taken_from_active_span(handler, fake_tracer, module_logs):
    fake_tracer.active_span = FakeSpan("span-xyz")
    handler.emit(make_record())
    assert module_logs[0]["spanId"] == "span-xyz"


def test_span_id_empty_string_when_no_active_span(handler, fake_tracer, module_logs):
    fake_tracer.active_span = None
    handler.emit(make_record())
    assert module_logs[0]["spanId"] == ""


def test_get_active_span_queried_on_each_emit(handler, fake_tracer, module_logs):
    handler.emit(make_record())
    handler.emit(make_record())
    assert fake_tracer.get_active_span_calls == 2


def test_log_message_without_formatter_uses_record_message(handler, module_logs):
    handler.emit(make_record(msg="value is %d", args=(5,)))
    assert module_logs[0]["logMessage"] == "value is 5"


def test_log_message_uses_configured_formatter(handler, module_logs):
    handler.setFormatter(logging.Formatter("%(levelname)s:%(message)s"))
    handler.emit(make_record(level=logging.WARNING, msg="careful"))
    assert module_logs[0]["logMessage"] == "WARNING:careful"


def test_log_context_name_matches_record_name(handler, module_logs):
    handler.emit(make_record(name="my.custom.logger"))
    assert module_logs[0]["logContextName"] == "my.custom.logger"


def test_log_timestamp_is_integer_milliseconds(handler, module_logs):
    record = make_record()
    record.created = 1700000000.123
    handler.emit(record)
    entry = module_logs[0]
    assert isinstance(entry["logTimestamp"], int)
    assert entry["logTimestamp"] == int(record.created * 1000)


def test_log_level_name_matches_record(handler, module_logs):
    handler.emit(make_record(level=logging.ERROR))
    assert module_logs[0]["logLevel"] == "ERROR"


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
def test_log_level_code_is_levelno_divided_by_ten(handler, module_logs, level, expected_code):
    handler.emit(make_record(level=level))
    assert module_logs[0]["logLevelCode"] == expected_code


def test_entries_accumulate_in_emit_order(handler, module_logs):
    handler.emit(make_record(msg="first"))
    handler.emit(make_record(msg="second"))
    handler.emit(make_record(msg="third"))
    messages = [entry["logMessage"] for entry in module_logs]
    assert messages == ["first", "second", "third"]


def test_works_end_to_end_with_real_logger(handler, module_logs):
    logger = logging.getLogger("thundra.tests.log_handler.integration")
    previous_level = logger.level
    previous_propagate = logger.propagate
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        logger.warning("disk at %d%%", 91)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate

    assert len(module_logs) == 1
    entry = module_logs[0]
    assert entry["logMessage"] == "disk at 91%"
    assert entry["logLevel"] == "WARNING"
    assert entry["logLevelCode"] == 3
    assert entry["logContextName"] == "thundra.tests.log_handler.integration"
