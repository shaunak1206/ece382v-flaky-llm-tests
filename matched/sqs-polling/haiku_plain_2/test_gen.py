import pytest
from unittest.mock import MagicMock, patch

from sqs_polling.sqs_polling import _execute, _receive

MODULE = "sqs_polling.sqs_polling"
QUEUE_URL = "https://sqs.us-east-1.amazonaws.com/123456789012/test-queue"


def make_message(body, receipt, message_id="msg-id"):
    return {"MessageId": message_id, "Body": body, "ReceiptHandle": receipt}


@pytest.fixture
def sqs_client():
    return MagicMock(name="sqs_client")


@pytest.fixture
def session(sqs_client):
    """Patch _get_session so no real boto3 client is created."""
    with patch(f"{MODULE}._get_session", return_value=sqs_client) as get_session:
        yield get_session


# ---------------------------------------------------------------------------
# _receive
# ---------------------------------------------------------------------------

def test_receive_returns_messages_from_response(sqs_client):
    msgs = [make_message("a", "r1"), make_message("b", "r2")]
    sqs_client.receive_message.return_value = {"Messages": msgs}

    result = _receive(sqs_client, QUEUE_URL, 60)

    assert result == msgs


def test_receive_returns_empty_list_when_messages_key_missing(sqs_client):
    sqs_client.receive_message.return_value = {}

    assert _receive(sqs_client, QUEUE_URL, 60) == []


def test_receive_returns_empty_list_when_messages_key_is_empty(sqs_client):
    sqs_client.receive_message.return_value = {"Messages": []}

    assert _receive(sqs_client, QUEUE_URL, 60) == []


def test_receive_calls_receive_message_with_default_max_messages(sqs_client):
    sqs_client.receive_message.return_value = {}

    _receive(sqs_client, QUEUE_URL, 120)

    sqs_client.receive_message.assert_called_once_with(
        QueueUrl=QUEUE_URL,
        MaxNumberOfMessages=1,
        VisibilityTimeout=120,
    )


def test_receive_passes_custom_max_number_of_messages(sqs_client):
    sqs_client.receive_message.return_value = {}

    _receive(sqs_client, QUEUE_URL, 30, max_number_of_messages=10)

    sqs_client.receive_message.assert_called_once_with(
        QueueUrl=QUEUE_URL,
        MaxNumberOfMessages=10,
        VisibilityTimeout=30,
    )


def test_receive_returns_new_list_not_response_list(sqs_client):
    msgs = [make_message("a", "r1")]
    sqs_client.receive_message.return_value = {"Messages": msgs}

    result = _receive(sqs_client, QUEUE_URL, 60)

    assert result is not msgs
    assert result == msgs


def test_receive_propagates_client_errors(sqs_client):
    sqs_client.receive_message.side_effect = RuntimeError("network down")

    with pytest.raises(RuntimeError, match="network down"):
        _receive(sqs_client, QUEUE_URL, 60)


# ---------------------------------------------------------------------------
# _execute
# ---------------------------------------------------------------------------

def test_execute_passes_body_to_callback_when_extract_body_true(session):
    callback = MagicMock(return_value=False)
    message = make_message("hello", "r1")

    _execute(None, QUEUE_URL, callback, None, [message], True)

    callback.assert_called_once_with("hello")


def test_execute_passes_whole_message_when_extract_body_false(session):
    callback = MagicMock(return_value=False)
    message = make_message("hello", "r1")

    _execute(None, QUEUE_URL, callback, None, [message], False)

    callback.assert_called_once_with(message)


def test_execute_unpacks_dict_callback_args_as_kwargs(session):
    callback = MagicMock(return_value=False)

    _execute(None, QUEUE_URL, callback, {"x": 1, "y": "two"},
             [make_message("body", "r1")], True)

    callback.assert_called_once_with("body", x=1, y="two")


def test_execute_unpacks_list_callback_args_positionally(session):
    callback = MagicMock(return_value=False)

    _execute(None, QUEUE_URL, callback, [1, "two"],
             [make_message("body", "r1")], True)

    callback.assert_called_once_with("body", 1, "two")


def test_execute_unpacks_tuple_callback_args_positionally(session):
    callback = MagicMock(return_value=False)

    _execute(None, QUEUE_URL, callback, (3, 4),
             [make_message("body", "r1")], True)

    callback.assert_called_once_with("body", 3, 4)


def test_execute_calls_callback_with_body_only_when_args_none(session):
    callback = MagicMock(return_value=False)

    _execute(None, QUEUE_URL, callback, None,
             [make_message("body", "r1")], True)

    callback.assert_called_once_with("body")


def test_execute_deletes_message_when_callback_returns_true(session, sqs_client):
    callback = MagicMock(return_value=True)

    _execute(None, QUEUE_URL, callback, None,
             [make_message("body", "receipt-1")], True)

    sqs_client.delete_message.assert_called_once_with(
        QueueUrl=QUEUE_URL,
        ReceiptHandle="receipt-1",
    )


def test_execute_does_not_delete_when_callback_returns_false(session, sqs_client):
    callback = MagicMock(return_value=False)

    _execute(None, QUEUE_URL, callback, None,
             [make_message("body", "receipt-1")], True)

    sqs_client.delete_message.assert_not_called()
    session.assert_not_called()


@pytest.mark.parametrize("bad_return", [None, "yes", 1, 0, []])
def test_execute_raises_type_error_for_non_bool_return(session, bad_return):
    callback = MagicMock(return_value=bad_return)

    with pytest.raises(TypeError, match="must return bool"):
        _execute(None, QUEUE_URL, callback, None,
                 [make_message("body", "r1")], True)


def test_execute_does_not_delete_on_non_bool_return(session, sqs_client):
    callback = MagicMock(return_value=None)

    with pytest.raises(TypeError):
        _execute(None, QUEUE_URL, callback, None,
                 [make_message("body", "r1")], True)

    sqs_client.delete_message.assert_not_called()


def test_execute_stops_at_non_bool_and_skips_remaining_messages(session, sqs_client):
    callback = MagicMock(side_effect=[True, None, True])
    messages = [
        make_message("m1", "r1"),
        make_message("m2", "r2"),
        make_message("m3", "r3"),
    ]

    with pytest.raises(TypeError):
        _execute(None, QUEUE_URL, callback, None, messages, True)

    assert callback.call_count == 2
    sqs_client.delete_message.assert_called_once_with(
        QueueUrl=QUEUE_URL,
        ReceiptHandle="r1",
    )


def test_execute_processes_messages_in_order_and_deletes_only_true(session, sqs_client):
    callback = MagicMock(side_effect=[True, False, True])
    messages = [
        make_message("m1", "r1"),
        make_message("m2", "r2"),
        make_message("m3", "r3"),
    ]

    _execute(None, QUEUE_URL, callback, None, messages, True)

    assert callback.call_args_list == [call("m1"), call("m2"), call("m3")]
    assert sqs_client.delete_message.call_args_list == [
        call(QueueUrl=QUEUE_URL, ReceiptHandle="r1"),
        call(QueueUrl=QUEUE_URL, ReceiptHandle="r3"),
    ]


def test_execute_does_nothing_for_empty_messages(session, sqs_client):
    callback = MagicMock(return_value=True)

    _execute(None, QUEUE_URL, callback, None, [], True)

    callback.assert_not_called()
    session.assert_not_called()
    sqs_client.delete_message.assert_not_called()


def test_execute_propagates_callback_exception(session, sqs_client):
    callback = MagicMock(side_effect=ValueError("bad message"))

    with pytest.raises(ValueError, match="bad message"):
        _execute(None, QUEUE_URL, callback, None,
                 [make_message("body", "r1")], True)

    sqs_client.delete_message.assert_not_called()


def test_execute_propagates_delete_message_error(session, sqs_client):
    callback = MagicMock(return_value=True)
    sqs_client.delete_message.side_effect = RuntimeError("delete failed")

    with pytest.raises(RuntimeError, match="delete failed"):
        _execute(None, QUEUE_URL, callback, None,
                 [make_message("body", "r1")], True)


def test_execute_gets_session_from_aws_profile_dict_when_deleting(session, sqs_client):
    profile = {"region_name": "us-west-2"}
    callback = MagicMock(return_value=True)

    _execute(profile, QUEUE_URL, callback, None,
             [make_message("body", "r1")], True)

    session.assert_called_once_with(profile)
    sqs_client.delete_message.assert_called_once_with(
        QueueUrl=QUEUE_URL,
        ReceiptHandle="r1",
    )
