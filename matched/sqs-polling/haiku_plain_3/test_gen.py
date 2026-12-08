import itertools
from unittest.mock import MagicMock, call

import pytest

import sqs_polling.sqs_polling as mod
from sqs_polling.sqs_polling import _execute, _receive


QUEUE_URL = "https://sqs.us-east-1.amazonaws.com/123456789012/test-queue"


@pytest.fixture
def sqs():
    return MagicMock(name="sqs_client")


@pytest.fixture
def patched_session(monkeypatch, sqs):
    """Replace _get_session so _execute never touches boto3 or the global cache."""
    get_session = MagicMock(name="_get_session", return_value=sqs)
    monkeypatch.setattr(mod, "_get_session", get_session)
    return get_session


def make_message(body="hello", receipt="receipt-1", message_id="msg-1"):
    return {
        "MessageId": message_id,
        "ReceiptHandle": receipt,
        "Body": body,
    }


# ---------------------------------------------------------------------------
# _receive
# ---------------------------------------------------------------------------

def test_receive_calls_receive_message_with_default_max_messages(sqs):
    sqs.receive_message.return_value = {}

    _receive(sqs, QUEUE_URL, 300)

    sqs.receive_message.assert_called_once_with(
        QueueUrl=QUEUE_URL,
        MaxNumberOfMessages=1,
        VisibilityTimeout=300,
    )


def test_receive_passes_custom_max_number_of_messages(sqs):
    sqs.receive_message.return_value = {}

    _receive(sqs, QUEUE_URL, 60, max_number_of_messages=10)

    sqs.receive_message.assert_called_once_with(
        QueueUrl=QUEUE_URL,
        MaxNumberOfMessages=10,
        VisibilityTimeout=60,
    )


def test_receive_passes_visibility_timeout_through(sqs):
    sqs.receive_message.return_value = {}

    _receive(sqs, QUEUE_URL, 0)

    _, kwargs = sqs.receive_message.call_args
    assert kwargs["VisibilityTimeout"] == 0


def test_receive_returns_messages_from_response(sqs):
    messages = [make_message(body="a", receipt="r1"), make_message(body="b", receipt="r2")]
    sqs.receive_message.return_value = {"Messages": messages}

    result = _receive(sqs, QUEUE_URL, 300)

    assert result == messages


def test_receive_returns_empty_list_when_messages_key_missing(sqs):
    sqs.receive_message.return_value = {"ResponseMetadata": {"HTTPStatusCode": 200}}

    result = _receive(sqs, QUEUE_URL, 300)

    assert result == []


def test_receive_returns_empty_list_when_messages_is_empty(sqs):
    sqs.receive_message.return_value = {"Messages": []}

    result = _receive(sqs, QUEUE_URL, 300)

    assert result == []


def test_receive_returns_a_new_list_not_the_response_list(sqs):
    original = [make_message()]
    sqs.receive_message.return_value = {"Messages": original}

    result = _receive(sqs, QUEUE_URL, 300)

    assert result is not original
    assert result == original


def test_receive_preserves_message_order(sqs):
    messages = [make_message(message_id=f"m{i}", receipt=f"r{i}") for i in range(5)]
    sqs.receive_message.return_value = {"Messages": messages}

    result = _receive(sqs, QUEUE_URL, 300, max_number_of_messages=5)

    assert [m["MessageId"] for m in result] == ["m0", "m1", "m2", "m3", "m4"]


def test_receive_propagates_client_exception(sqs):
    sqs.receive_message.side_effect = RuntimeError("network down")

    with pytest.raises(RuntimeError, match="network down"):
        _receive(sqs, QUEUE_URL, 300)


# ---------------------------------------------------------------------------
# _execute
# ---------------------------------------------------------------------------

def test_execute_calls_callback_with_body_only_when_no_args(patched_session, sqs):
    callback = MagicMock(return_value=False)
    messages = [make_message(body="payload")]

    _execute({"region_name": "us-east-1"}, QUEUE_URL, callback, None, messages, True)

    callback.assert_called_once_with("payload")


def test_execute_passes_dict_callback_args_as_kwargs(patched_session, sqs):
    callback = MagicMock(return_value=False)
    messages = [make_message(body="payload")]

    _execute({}, QUEUE_URL, callback, {"retries": 3, "verbose": True}, messages, True)

    callback.assert_called_once_with("payload", retries=3, verbose=True)


def test_execute_passes_list_callback_args_as_positional(patched_session, sqs):
    callback = MagicMock(return_value=False)
    messages = [make_message(body="payload")]

    _execute({}, QUEUE_URL, callback, [1, "two"], messages, True)

    callback.assert_called_once_with("payload", 1, "two")


def test_execute_passes_tuple_callback_args_as_positional(patched_session, sqs):
    callback = MagicMock(return_value=False)
    messages = [make_message(body="payload")]

    _execute({}, QUEUE_URL, callback, ("x", "y"), messages, True)

    callback.assert_called_once_with("payload", "x", "y")


def test_execute_ignores_unsupported_callback_args_type(patched_session, sqs):
    callback = MagicMock(return_value=False)
    messages = [make_message(body="payload")]

    _execute({}, QUEUE_URL, callback, "not-supported", messages, True)

    callback.assert_called_once_with("payload")


def test_execute_passes_whole_message_when_extract_body_false(patched_session, sqs):
    callback = MagicMock(return_value=False)
    message = make_message(body="payload")

    _execute({}, QUEUE_URL, callback, None, [message], False)

    callback.assert_called_once_with(message)


def test_execute_deletes_message_when_callback_returns_true(patched_session, sqs):
    callback = MagicMock(return_value=True)
    message = make_message(receipt="handle-123")

    _execute({"region_name": "us-east-1"}, QUEUE_URL, callback, None, [message], True)

    sqs.delete_message.assert_called_once_with(QueueUrl=QUEUE_URL, ReceiptHandle="handle-123")


def test_execute_does_not_delete_when_callback_returns_false(patched_session, sqs):
    callback = MagicMock(return_value=False)

    _execute({}, QUEUE_URL, callback, None, [make_message()], True)

    sqs.delete_message.assert_not_called()
    patched_session.assert_not_called()


def test_execute_raises_type_error_when_callback_returns_none(patched_session, sqs):
    callback = MagicMock(return_value=None)

    with pytest.raises(TypeError, match="must return bool"):
        _execute({}, QUEUE_URL, callback, None, [make_message()], True)

    sqs.delete_message.assert_not_called()


def test_execute_raises_type_error_for_truthy_non_bool(patched_session, sqs):
    callback = MagicMock(return_value=1)

    with pytest.raises(TypeError, match="must return bool"):
        _execute({}, QUEUE_URL, callback, None, [make_message()], True)

    sqs.delete_message.assert_not_called()


def test_execute_does_nothing_for_empty_messages(patched_session, sqs):
    callback = MagicMock(return_value=True)

    _execute({}, QUEUE_URL, callback, None, [], True)

    callback.assert_not_called()
    patched_session.assert_not_called()
    sqs.delete_message.assert_not_called()


def test_execute_processes_messages_in_order_and_deletes_each(patched_session, sqs):
    callback = MagicMock(return_value=True)
    messages = [
        make_message(body="a", receipt="r-a"),
        make_message(body="b", receipt="r-b"),
        make_message(body="c", receipt="r-c"),
    ]

    _execute({}, QUEUE_URL, callback, None, messages, True)

    assert callback.call_args_list == [call("a"), call("b"), call("c")]
    assert sqs.delete_message.call_args_list == [
        call(QueueUrl=QUEUE_URL, ReceiptHandle="r-a"),
        call(QueueUrl=QUEUE_URL, ReceiptHandle="r-b"),
        call(QueueUrl=QUEUE_URL, ReceiptHandle="r-c"),
    ]


def test_execute_deletes_only_messages_callback_approved(patched_session, sqs):
    results = itertools.cycle([True, False])
    callback = MagicMock(side_effect=lambda body: next(results))
    messages = [make_message(body=f"m{i}", receipt=f"r{i}") for i in range(4)]

    _execute({}, QUEUE_URL, callback, None, messages, True)

    assert sqs.delete_message.call_args_list == [
        call(QueueUrl=QUEUE_URL, ReceiptHandle="r0"),
        call(QueueUrl=QUEUE_URL, ReceiptHandle="r2"),
    ]


def test_execute_callback_exception_propagates_and_stops_processing(patched_session, sqs):
    callback = MagicMock(side_effect=[True, ValueError("boom"), True])
    messages = [
        make_message(body="a", receipt="r-a"),
        make_message(body="b", receipt="r-b"),
        make_message(body="c", receipt="r-c"),
    ]

    with pytest.raises(ValueError, match="boom"):
        _execute({}, QUEUE_URL, callback, None, messages, True)

    # First message was deleted before the failure; the failing and later ones were not.
    sqs.delete_message.assert_called_once_with(QueueUrl=QUEUE_URL, ReceiptHandle="r-a")
    assert callback.call_count == 2


def test_execute_fetches_session_with_aws_profile_dict(monkeypatch, sqs):
    profile = {"region_name": "eu-west-1"}
    get_session = MagicMock(return_value=sqs)
    monkeypatch.setattr(mod, "_get_session", get_session)
    callback = MagicMock(return_value=True)

    _execute(profile, QUEUE_URL, callback, None, [make_message()], True)

    get_session.assert_called_once_with(profile)
