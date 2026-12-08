import pytest
from unittest import mock

import sqs_polling.sqs_polling as mod
from sqs_polling.sqs_polling import _receive, _execute


QUEUE_URL = "https://sqs.us-east-1.amazonaws.com/123456789012/test-queue"


def make_message(body="hello", receipt="rh-1"):
    return {"Body": body, "ReceiptHandle": receipt, "MessageId": "id-" + receipt}


@pytest.fixture
def sqs():
    client = mock.MagicMock()
    return client


@pytest.fixture(autouse=True)
def patch_session(sqs):
    with mock.patch.object(mod, "_get_session", return_value=sqs) as m:
        yield m


# ---------------- _receive ----------------

def test_receive_returns_messages_list():
    client = mock.MagicMock()
    msgs = [make_message("a", "1")]
    client.receive_message.return_value = {"Messages": msgs}
    assert _receive(client, QUEUE_URL, 300) == msgs


def test_receive_returns_empty_when_no_messages_key():
    client = mock.MagicMock()
    client.receive_message.return_value = {"ResponseMetadata": {}}
    assert _receive(client, QUEUE_URL, 300) == []


def test_receive_returns_empty_for_empty_response():
    client = mock.MagicMock()
    client.receive_message.return_value = {}
    assert _receive(client, QUEUE_URL, 300) == []


def test_receive_calls_with_expected_default_arguments():
    client = mock.MagicMock()
    client.receive_message.return_value = {}
    _receive(client, QUEUE_URL, 120)
    client.receive_message.assert_called_once_with(
        QueueUrl=QUEUE_URL, MaxNumberOfMessages=1, VisibilityTimeout=120
    )


def test_receive_custom_max_number_of_messages():
    client = mock.MagicMock()
    client.receive_message.return_value = {}
    _receive(client, QUEUE_URL, 30, max_number_of_messages=5)
    client.receive_message.assert_called_once_with(
        QueueUrl=QUEUE_URL, MaxNumberOfMessages=5, VisibilityTimeout=30
    )


def test_receive_returns_new_list_not_same_object():
    client = mock.MagicMock()
    original = [make_message()]
    client.receive_message.return_value = {"Messages": original}
    result = _receive(client, QUEUE_URL, 300)
    assert result == original
    assert result is not original


def test_receive_multiple_messages_preserved_in_order():
    client = mock.MagicMock()
    msgs = [make_message("a", "1"), make_message("b", "2"), make_message("c", "3")]
    client.receive_message.return_value = {"Messages": msgs}
    result = _receive(client, QUEUE_URL, 300)
    assert [m["Body"] for m in result] == ["a", "b", "c"]


def test_receive_propagates_client_exception():
    client = mock.MagicMock()
    client.receive_message.side_effect = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        _receive(client, QUEUE_URL, 300)


# ---------------- _execute ----------------

def test_execute_passes_body_when_extract_body_true(sqs):
    cb = mock.Mock(return_value=False)
    _execute(None, QUEUE_URL, cb, None, [make_message("payload")], True)
    cb.assert_called_once_with("payload")


def test_execute_passes_whole_message_when_extract_body_false(sqs):
    cb = mock.Mock(return_value=False)
    msg = make_message("payload")
    _execute(None, QUEUE_URL, cb, None, [msg], False)
    cb.assert_called_once_with(msg)


def test_execute_dict_callback_args_as_kwargs(sqs):
    cb = mock.Mock(return_value=False)
    _execute(None, QUEUE_URL, cb, {"x": 1, "y": 2}, [make_message("b")], True)
    cb.assert_called_once_with("b", x=1, y=2)


def test_execute_list_callback_args_as_positional(sqs):
    cb = mock.Mock(return_value=False)
    _execute(None, QUEUE_URL, cb, [1, 2], [make_message("b")], True)
    cb.assert_called_once_with("b", 1, 2)


def test_execute_tuple_callback_args_as_positional(sqs):
    cb = mock.Mock(return_value=False)
    _execute(None, QUEUE_URL, cb, (3, 4), [make_message("b")], True)
    cb.assert_called_once_with("b", 3, 4)


def test_execute_deletes_message_when_callback_returns_true(sqs, patch_session):
    cb = mock.Mock(return_value=True)
    profile = {"region_name": "us-east-1"}
    _execute(profile, QUEUE_URL, cb, None, [make_message("b", "receipt-9")], True)
    patch_session.assert_called_with(profile)
    sqs.delete_message.assert_called_once_with(QueueUrl=QUEUE_URL, ReceiptHandle="receipt-9")


def test_execute_does_not_delete_when_callback_returns_false(sqs, patch_session):
    cb = mock.Mock(return_value=False)
    _execute(None, QUEUE_URL, cb, None, [make_message()], True)
    sqs.delete_message.assert_not_called()
    patch_session.assert_not_called()


@pytest.mark.parametrize("bad", [None, 1, 0, "True", [], object()])
def test_execute_raises_type_error_for_non_bool_return(sqs, bad):
    cb = mock.Mock(return_value=bad)
    with pytest.raises(TypeError):
        _execute(None, QUEUE_URL, cb, None, [make_message()], True)
    sqs.delete_message.assert_not_called()


def test_execute_processes_multiple_messages_and_deletes_selectively(sqs):
    results = {"a": True, "b": False, "c": True}
    cb = mock.Mock(side_effect=lambda body: results[body])
    msgs = [make_message("a", "ra"), make_message("b", "rb"), make_message("c", "rc")]
    _execute(None, QUEUE_URL, cb, None, msgs, True)
    assert cb.call_count == 3
    deleted = [c.kwargs["ReceiptHandle"] for c in sqs.delete_message.call_args_list]
    assert deleted == ["ra", "rc"]


def test_execute_stops_on_type_error_for_later_messages(sqs):
    cb = mock.Mock(side_effect=[True, "bad", True])
    msgs = [make_message("a", "ra"), make_message("b", "rb"), make_message("c", "rc")]
    with pytest.raises(TypeError):
        _execute(None, QUEUE_URL, cb, None, msgs, True)
    assert cb.call_count == 2
    sqs.delete_message.assert_called_once_with(QueueUrl=QUEUE_URL, ReceiptHandle="ra")


def test_execute_empty_messages_does_nothing(sqs):
    cb = mock.Mock(return_value=True)
    _execute(None, QUEUE_URL, cb, None, [], True)
    cb.assert_not_called()
    sqs.delete_message.assert_not_called()


def test_execute_propagates_callback_exception(sqs):
    cb = mock.Mock(side_effect=ValueError("fail"))
    with pytest.raises(ValueError):
        _execute(None, QUEUE_URL, cb, None, [make_message()], True)
    sqs.delete_message.assert_not_called()
