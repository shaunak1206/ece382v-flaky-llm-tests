import logging
import uuid
from unittest.mock import MagicMock, patch

import pytest

from thundra.plugins.log import thundra_log_handler as handler_module
from thundra.plugins.log.thundra_log_handler import ThundraLogHandler

EXPECTED_KEYS = {
    'id',
    'spanId',
    'logMessage',
    'logContextName',
    'logTimestamp',
    'logLevel',
    'logLevelCode',
}


@pytest.fixture(autouse=True)
def clear_module_logs():
    handler_module.logs.clear()
    yield
    handler_module.logs.clear()


@pytest.fixture
def tracer_mock():
    with patch.object(handler_module, 'ThundraTracer') as tracer_cls:
        tracer = MagicMock(name='tracer')
        tracer.get_active_span.return_value = None
        tracer_cls.get_instance.return_value = tracer
        tracer_cls.tracer = tracer
        yield tracer


@pytest.fixture
def handler(tracer_mock):
    h = ThundraLogHandler()
    yield h
    h.close()


def make_record(msg='hello', level=logging.INFO, name='test.logger',
                args=None, created=None):
    record = logging.LogRecord(name, level, __file__, 10, msg, args, None)
    if created is not None:
        record.created = created
    return record


def make_span(span_id):
    span = MagicMock(name='span')
    span.context.span_id = span_id
    return span


def test_module_registers_handler_on_logging_module():
    assert logging.ThundraLogHandler is ThundraLogHandler


def test_handler_is_logging_handler_subclass():
    assert issubclass(ThundraLogHandler, logging.Handler)


def test_init_fetches_tracer_singleton(tracer_mock):
    handler = ThundraLogHandler()
    try:
        handler_module.ThundraTracer.get_instance.assert_called_once_with()
        assert handler.tracer is tracer_mock
    finally:
        handler.close()


def test_init_resets_class_level_logs_attribute(tracer_mock):
    ThundraLogHandler.logs = ['stale']
    handler = ThundraLogHandler()
    try:
        assert ThundraLogHandler.logs == []
    finally:
        handler.close()


def test_emit_appends_exactly_one_entry(handler):
    handler.emit(make_record())
    assert len(handler_module.logs) == 1


def test_emit_entries_accumulate_in_order(handler):
    handler.emit(make_record('first'))
    handler.emit(make_record('second'))
    handler.emit(make_record('third'))
    messages = [entry['logMessage'] for entry in handler_module.logs]
    assert messages == ['first', 'second', 'third']


def test_emit_entry_has_exactly_expected_keys(handler):
    handler.emit(make_record())
    assert set(handler_module.logs[0].keys()) == EXPECTED_KEYS


def test_emit_id_is_valid_uuid4_string(handler):
    handler.emit(make_record())
    parsed = uuid.UUID(handler_module.logs[0]['id'])
    assert parsed.version == 4
    assert str(parsed) == handler_module.logs[0]['id']


def test_each_emit_gets_unique_id(handler):
    handler.emit(make_record())
    handler.emit(make_record())
    assert handler_module.logs[0]['id'] != handler_module.logs[1]['id']


def test_span_id_taken_from_active_span(handler, tracer_mock):
    tracer_mock.get_active_span.return_value = make_span('span-123')
    handler.emit(make_record())
    assert handler_module.logs[0]['spanId'] == 'span-123'


def test_span_id_is_empty_string_without_active_span(handler, tracer_mock):
    tracer_mock.get_active_span.return_value = None
    handler.emit(make_record())
    assert handler_module.logs[0]['spanId'] == ''


def test_emit_queries_tracer_for_active_span(handler, tracer_mock):
    handler.emit(make_record())
    tracer_mock.get_active_span.assert_called_once_with()


def test_log_message_uses_default_formatter_with_args(handler):
    handler.emit(make_record(msg='value %s', args=('x',)))
    assert handler_module.logs[0]['logMessage'] == 'value x'


def test_log_message_uses_configured_formatter(handler):
    handler.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))
    handler.emit(make_record(msg='hi', level=logging.ERROR))
    assert handler_module.logs[0]['logMessage'] == '[ERROR] hi'


def test_log_context_name_is_record_name(handler):
    handler.emit(make_record(name='my.app.module'))
    assert handler_module.logs[0]['logContextName'] == 'my.app.module'


def test_log_timestamp_is_integer_milliseconds(handler):
    handler.emit(make_record(created=1700000000.5))
    timestamp = handler_module.logs[0]['logTimestamp']
    assert isinstance(timestamp, int)
    assert timestamp == 1700000000500


def test_log_level_is_record_level_name(handler):
    handler.emit(make_record(level=logging.WARNING))
    assert handler_module.logs[0]['logLevel'] == 'WARNING'


@pytest.mark.parametrize(
    'level, expected_code',
    [
        (logging.DEBUG, 1),
        (logging.INFO, 2),
        (logging.WARNING, 3),
        (logging.ERROR, 4),
        (logging.CRITICAL, 5),
    ],
)
def test_log_level_code_is_levelno_divided_by_ten(handler, level, expected_code):
    handler.emit(make_record(level=level))
    assert handler_module.logs[0]['logLevelCode'] == expected_code


def test_log_level_code_truncates_non_multiple_of_ten(handler):
    handler.emit(make_record(level=25))
    assert handler_module.logs[0]['logLevelCode'] == 2


def test_emit_through_logger_records_entry(handler):
    logger = logging.getLogger('thundra.test.integration')
    original_propagate = logger.propagate
    original_level = logger.level
    logger.addHandler(handler)
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    try:
        logger.warning('count=%d', 5)
    finally:
        logger.removeHandler(handler)
        logger.propagate = original_propagate
        logger.setLevel(original_level)

    assert len(handler_module.logs) == 1
    entry = handler_module.logs[0]
    assert entry['logMessage'] == 'count=5'
    assert entry['logContextName'] == 'thundra.test.integration'
    assert entry['logLevel'] == 'WARNING'
    assert entry['logLevelCode'] == 3
