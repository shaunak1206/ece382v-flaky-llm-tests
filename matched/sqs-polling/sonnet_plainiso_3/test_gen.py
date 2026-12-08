import pytest
from unittest import mock

import sqs_polling.sqs_polling as mod
from sqs_polling.sqs_polling import _receive, _execute


QUEUE_URL = "https://sqs.us-east-1.amazonaws.com/123456789012/test-queue"


@pytest.fixture
def fake_sqs():
    return mock.MagicMock()


@pytest.fixture
def patched_session(fake_sqs):
    with mock.patch.object(mod, "_get_session", return_value=fake_sqs) as getter:
        yield getter, fake_sqs


def make_message(body="hello", handle="rh-1"):
    return {"Body": body, "ReceiptHandle": handle, "MessageId": "id-" + handle}


# ---------------- _receive ----------------

def test_receive_returns_messages(fake_sqs):
    msgs = [make_message("a", "1")]
    fake_sqs.receive_message.return_value = {"Messages": msgs}
    result = _receive(fake_sqs, QUEUE_URL, 300)
    assert result == msgs


def test_receive_returns_empty_list_when_no_messages_key(fake_sqs):
    fake_sqs.receive_message.return_value = {"ResponseMetadata": {}}
    assert _receive(fake_sqs, QUEUE_URL, 300) == []


def test_receive_calls_sqs_with_default_max_messages(fake_sqs):
    fake_sqs.receive_message.return_value = {}
    _receive(fake_sqs, QUEUE_URL, 120)
    fake_sqs.receive_message.assert_called_once_with(
        QueueUrl=QUEUE_URL,
        MaxNumberOfMessages=1,
        VisibilityTimeout=120,
    )


def test_receive_custom_max_number_of_messages(fake_sqs):
    fake_sqs.receive_message.return_value = {}
    _receive(fake_sqs, QUEUE_URL, 30, max_number_of_messages=5)
    fake_sqs.receive_message.assert_called_once_with(
        QueueUrl=QUEUE_URL,
        MaxNumberOfMessages=5,
        VisibilityTimeout=30,
    )


def test_receive_returns_new_list_copy(fake_sqs):
    msgs = [make_message("a", "1"), make_message("b", "2")]
    fake_sqs.receive_message.return_value = {"Messages": msgs}
    result = _receive(fake_sqs, QUEUE_URL, 300)
    assert result == msgs
    assert result is not msgs


def test_receive_multiple_messages_preserve_order(fake_sqs):
    msgs = [make_message(str(i), str(i)) for i in range(4)]
    fake_sqs.receive_message.return_value = {"Messages": msgs}
    result = _receive(fake_sqs, QUEUE_URL, 300, max_number_of_messages=4)
    assert [m["Body"] for m in result] == ["0", "1", "2", "3"]


def test_receive_propagates_exceptions(fake_sqs):
    fake_sqs.receive_message.side_effect = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        _receive(fake_sqs, QUEUE_URL, 300)


# ---------------- _execute ----------------

def test_execute_calls_callback_with_body_only(patched_session):
    _, sqs = patched_session
    cb = mock.Mock(return_value=False)
    _execute(None, QUEUE_URL, cb, None, [make_message("body1")], True)
    cb.assert_called_once_with("body1")
    sqs.delete_message.assert_not_called()


def test_execute_passes_whole_message_when_extract_body_false(patched_session):
    msg = make_message("body1")
    cb = mock.Mock(return_value=False)
    _execute(None, QUEUE_URL, cb, None, [msg], False)
    cb.assert_called_once_with(msg)


def test_execute_dict_callback_args_as_kwargs(patched_session):
    cb = mock.Mock(return_value=False)
    _execute(None, QUEUE_URL, cb, {"x": 1, "y": "z"}, [make_message("b")], True)
    cb.assert_called_once_with("b", x=1, y="z")


def test_execute_list_callback_args_as_positional(patched_session):
    cb = mock.Mock(return_value=False)
    _execute(None, QUEUE_URL, cb, [1, 2], [make_message("b")], True)
    cb.assert_called_once_with("b", 1, 2)


def test_execute_tuple_callback_args_as_positional(patched_session):
    cb = mock.Mock(return_value=False)
    _execute(None, QUEUE_URL, cb, (3, 4), [make_message("b")], True)
    cb.assert_called_once_with("b", 3, 4)


def test_execute_deletes_message_when_callback_returns_true(patched_session):
    getter, sqs = patched_session
    profile = {"region_name": "us-east-1"}
    cb = mock.Mock(return_value=True)
    _execute(profile, QUEUE_URL, cb, None, [make_message("b", "handle-9")], True)
    getter.assert_called_once_with(profile)
    sqs.delete_message.assert_called_once_with(QueueUrl=QUEUE_URL, ReceiptHandle="handle-9")


def test_execute_does_not_delete_when_callback_returns_false(patched_session):
    getter, sqs = patched_session
    cb = mock.Mock(return_value=False)
    _execute(None, QUEUE_URL, cb, None, [make_message()], True)
    sqs.delete_message.assert_not_called()
    getter.assert_not_called()


@pytest.mark.parametrize("bad", [None, 1, 0, "True", [], object()])
def test_execute_raises_type_error_for_non_bool(patched_session, bad):
    _, sqs = patched_session
    cb = mock.Mock(return_value=bad)
    with pytest.raises(TypeError):
        _execute(None, QUEUE_URL, cb, None, [make_message()], True)
    sqs.delete_message.assert_not_called()


def test_execute_processes_multiple_messages_in_order(patched_session):
    _, sqs = patched_session
    results = {"m1": True, "m2": False, "m3": True}
    cb = mock.Mock(side_effect=lambda body: results[body])
    msgs = [make_message("m1", "r1"), make_message("m2", "r2"), make_message("m3", "r3")]
    _execute(None, QUEUE_URL, cb, None, msgs, True)
    assert [c.args[0] for c in cb.call_args_list] == ["m1", "m2", "m3"]
    assert sqs.delete_message.call_args_list == [
        mock.call(QueueUrl=QUEUE_URL, ReceiptHandle="r1"),
        mock.call(QueueUrl=QUEUE_URL, ReceiptHandle="r3"),
    ]


def test_execute_stops_after_type_error(patched_session):
    _, sqs = patched_session
    cb = mock.Mock(side_effect=[True, "bad", True])
    msgs = [make_message("a", "r1"), make_message("b", "r2"), make_message("c", "r3")]
    with pytest.raises(TypeError):
        _execute(None, QUEUE_URL, cb, None, msgs, True)
    assert cb.call_count == 2
    sqs.delete_message.assert_called_once_with(QueueUrl=QUEUE_URL, ReceiptHandle="r1")


def test_execute_empty_messages_does_nothing(patched_session):
    getter, sqs = patched_session
    cb = mock.Mock()
    _execute(None, QUEUE_URL, cb, None, [], True)
    cb.assert_not_called()
    getter.assert_not_called()
    sqs.delete_message.assert_not_called()


def test_execute_callback_exception_propagates(patched_session):
    _, sqs = patched_session
    cb = mock.Mock(side_effect=ValueError("fail"))
    with pytest.raises(ValueError):
        _execute(None, QUEUE_URL, cb, None, [make_message()], True)
    sqs.delete_message.assert_not_called()
