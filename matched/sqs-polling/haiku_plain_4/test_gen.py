import pytest
from unittest.mock import MagicMock, Mock

import sqs_polling.sqs_polling as mod
from sqs_polling.sqs_polling import _execute, _receive


PROFILE = {"region_name": "us-east-1"}
QUEUE_URL = "https://sqs.us-east-1.amazonaws.com/123456789012/test-queue"


def make_message(body="hello", receipt="rh-1", message_id="m-1"):
    return {"Body": body, "ReceiptHandle": receipt, "MessageId": message_id}


@pytest.fixture
def sqs(monkeypatch):
    client = MagicMock(name="sqs_client")
    monkeypatch.setattr(mod, "_get_session", lambda aws_profile_dict: client)
    return client


# ---------------------------------------------------------------- _receive

def test_receive_returns_messages_when_present(sqs):
    msgs = [make_message("a", "rh-a"), make_message("b", "rh-b")]
    sqs.receive_message.return_value = {"Messages": msgs}

    result = _receive(sqs, QUEUE_URL, 30)

    assert result == msgs


def test_receive_returns_empty_list_when_no_messages_key(sqs):
    sqs.receive_message.return_value = {}

    assert _receive(sqs, QUEUE_URL, 30) == []


def test_receive_returns_empty_list_when_messages_is_empty(sqs):
    sqs.receive_message.return_value = {"Messages": []}

    assert _receive(sqs, QUEUE_URL, 30) == []


def test_receive_returns_new_list_not_the_response_list(sqs):
    raw = [make_message()]
    sqs.receive_message.return_value = {"Messages": raw}

    result = _receive(sqs, QUEUE_URL, 30)

    assert result is not raw
    assert result == raw


def test_receive_calls_client_once_with_queue_url_and_visibility_timeout(sqs):
    sqs.receive_message.return_value = {}

    _receive(sqs, QUEUE_URL, 42)

    sqs.receive_message.assert_called_once_with(
        QueueUrl=QUEUE_URL,
        MaxNumberOfMessages=1,
        VisibilityTimeout=42,
    )


def test_receive_default_max_number_of_messages_is_one(sqs):
    sqs.receive_message.return_value = {}

    _receive(sqs, QUEUE_URL, 300)

    kwargs = sqs.receive_message.call_args.kwargs
    assert kwargs["MaxNumberOfMessages"] == 1


def test_receive_passes_custom_max_number_of_messages(sqs):
    sqs.receive_message.return_value = {}

    _receive(sqs, QUEUE_URL, 300, max_number_of_messages=5)

    kwargs = sqs.receive_message.call_args.kwargs
    assert kwargs["MaxNumberOfMessages"] == 5


def test_receive_propagates_client_exceptions(sqs):
    sqs.receive_message.side_effect = RuntimeError("network down")

    with pytest.raises(RuntimeError, match="network down"):
        _receive(sqs, QUEUE_URL, 30)


# ---------------------------------------------------------------- _execute

def test_execute_calls_callback_with_body_and_deletes_when_true(sqs):
    callback = Mock(return_value=True)
    msg = make_message("payload", "rh-x")

    _execute(PROFILE, QUEUE_URL, callback, None, [msg], True)

    callback.assert_called_once_with("payload")
    sqs.delete_message.assert_called_once_with(QueueUrl=QUEUE_URL, ReceiptHandle="rh-x")


def test_execute_passes_whole_message_when_extract_body_false(sqs):
    callback = Mock(return_value=True)
    msg = make_message("payload", "rh-y")

    _execute(PROFILE, QUEUE_URL, callback, None, [msg], False)

    callback.assert_called_once_with(msg)
    sqs.delete_message.assert_called_once_with(QueueUrl=QUEUE_URL, ReceiptHandle="rh-y")


def test_execute_callback_args_none_calls_with_body_only(sqs):
    callback = Mock(return_value=True)

    _execute(PROFILE, QUEUE_URL, callback, None, [make_message("body")], True)

    callback.assert_called_once_with("body")


def test_execute_callback_args_list_passed_positionally(sqs):
    callback = Mock(return_value=True)

    _execute(PROFILE, QUEUE_URL, callback, [1, "two"], [make_message("body")], True)

    callback.assert_called_once_with("body", 1, "two")


def test_execute_callback_args_tuple_passed_positionally(sqs):
    callback = Mock(return_value=True)

    _execute(PROFILE, QUEUE_URL, callback, (3, 4), [make_message("body")], True)

    callback.assert_called_once_with("body", 3, 4)


def test_execute_callback_args_dict_passed_as_kwargs(sqs):
    callback = Mock(return_value=True)

    _execute(PROFILE, QUEUE_URL, callback, {"retries": 2, "tag": "x"},
             [make_message("body")], True)

    callback.assert_called_once_with("body", retries=2, tag="x")


def test_execute_does_not_delete_when_callback_returns_false(sqs):
    callback = Mock(return_value=False)

    _execute(PROFILE, QUEUE_URL, callback, None, [make_message()], True)

    callback.assert_called_once()
    sqs.delete_message.assert_not_called()


@pytest.mark.parametrize("bad_return", [None, 0, 1, "yes", [], {}])
def test_execute_raises_type_error_for_non_bool_return(sqs, bad_return):
    callback = Mock(return_value=bad_return)

    with pytest.raises(TypeError, match="must return bool"):
        _execute(PROFILE, QUEUE_URL, callback, None, [make_message()], True)

    sqs.delete_message.assert_not_called()


def test_execute_with_no_messages_does_nothing(sqs):
    callback = Mock(return_value=True)

    _execute(PROFILE, QUEUE_URL, callback, None, [], True)

    callback.assert_not_called()
    sqs.delete_message.assert_not_called()


def test_execute_processes_all_messages_in_order_and_deletes_each(sqs):
    callback = Mock(return_value=True)
    msgs = [make_message("one", "rh-1"), make_message("two", "rh-2"), make_message("three", "rh-3")]

    _execute(PROFILE, QUEUE_URL, callback, None, msgs, True)

    assert [c.args[0] for c in callback.call_args_list] == ["one", "two", "three"]
    assert [c.kwargs["ReceiptHandle"] for c in sqs.delete_message.call_args_list] == ["rh-1", "rh-2", "rh-3"]


def test_execute_deletes_only_messages_callback_accepted(sqs):
    results = {"keep-me": False, "delete-me": True}
    callback = Mock(side_effect=lambda body: results[body])
    msgs = [make_message("keep-me", "rh-keep"), make_message("delete-me", "rh-del")]

    _execute(PROFILE, QUEUE_URL, callback, None, msgs, True)

    sqs.delete_message.assert_called_once_with(QueueUrl=QUEUE_URL, ReceiptHandle="rh-del")


def test_execute_callback_exception_propagates_and_skips_remaining(sqs):
    callback = Mock(side_effect=[True, ValueError("boom"), True])
    msgs = [make_message("a", "rh-a"), make_message("b", "rh-b"), make_message("c", "rh-c")]

    with pytest.raises(ValueError, match="boom"):
        _execute(PROFILE, QUEUE_URL, callback, None, msgs, True)

    assert callback.call_count == 2
    sqs.delete_message.assert_called_once_with(QueueUrl=QUEUE_URL, ReceiptHandle="rh-a")


def test_execute_gets_session_with_aws_profile_dict(monkeypatch):
    client = MagicMock(name="sqs_client")
    get_session = Mock(return_value=client)
    monkeypatch.setattr(mod, "_get_session", get_session)
    callback = Mock(return_value=True)

    _execute(PROFILE, QUEUE_URL, callback, None, [make_message("b", "rh-z")], True)

    get_session.assert_called_once_with(PROFILE)
    client.delete_message.assert_called_once_with(QueueUrl=QUEUE_URL, ReceiptHandle="rh-z")
