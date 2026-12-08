from unittest import mock

import pytest

import sqs_polling.sqs_polling as sp


QUEUE_URL = "https://sqs.us-east-1.amazonaws.com/123456789012/test-queue"


def make_message(body="hello", handle="rh-1"):
    return {"MessageId": "id-" + handle, "ReceiptHandle": handle, "Body": body}


@pytest.fixture(autouse=True)
def reset_session():
    original = sp._session
    sp._session = None
    yield
    sp._session = original


# ---------------------------- _receive ----------------------------

def test_receive_returns_messages_from_response():
    sqs = mock.Mock()
    msgs = [make_message("a", "r1")]
    sqs.receive_message.return_value = {"Messages": msgs}

    result = sp._receive(sqs, QUEUE_URL, 300)

    assert result == msgs


def test_receive_returns_empty_list_when_no_messages_key():
    sqs = mock.Mock()
    sqs.receive_message.return_value = {"ResponseMetadata": {}}

    assert sp._receive(sqs, QUEUE_URL, 300) == []


def test_receive_calls_sqs_with_default_max_number_of_messages():
    sqs = mock.Mock()
    sqs.receive_message.return_value = {}

    sp._receive(sqs, QUEUE_URL, 120)

    sqs.receive_message.assert_called_once_with(
        QueueUrl=QUEUE_URL,
        MaxNumberOfMessages=1,
        VisibilityTimeout=120,
    )


def test_receive_passes_custom_max_number_of_messages():
    sqs = mock.Mock()
    sqs.receive_message.return_value = {}

    sp._receive(sqs, QUEUE_URL, 30, max_number_of_messages=5)

    sqs.receive_message.assert_called_once_with(
        QueueUrl=QUEUE_URL,
        MaxNumberOfMessages=5,
        VisibilityTimeout=30,
    )


def test_receive_returns_new_list_not_same_object():
    sqs = mock.Mock()
    msgs = [make_message()]
    sqs.receive_message.return_value = {"Messages": msgs}

    result = sp._receive(sqs, QUEUE_URL, 300)

    assert result == msgs
    assert result is not msgs


def test_receive_multiple_messages_preserves_order():
    sqs = mock.Mock()
    msgs = [make_message("a", "r1"), make_message("b", "r2"), make_message("c", "r3")]
    sqs.receive_message.return_value = {"Messages": msgs}

    result = sp._receive(sqs, QUEUE_URL, 300)

    assert [m["Body"] for m in result] == ["a", "b", "c"]


def test_receive_propagates_sqs_exception():
    sqs = mock.Mock()
    sqs.receive_message.side_effect = RuntimeError("boom")

    with pytest.raises(RuntimeError):
        sp._receive(sqs, QUEUE_URL, 300)


# ---------------------------- _execute ----------------------------

def test_execute_extracts_body_and_deletes_when_true():
    sqs = mock.Mock()
    callback = mock.Mock(return_value=True)
    msg = make_message("payload", "handle-x")

    with mock.patch.object(sp, "_get_session", return_value=sqs):
        sp._execute(None, QUEUE_URL, callback, None, [msg], True)

    callback.assert_called_once_with("payload")
    sqs.delete_message.assert_called_once_with(QueueUrl=QUEUE_URL, ReceiptHandle="handle-x")


def test_execute_passes_whole_message_when_extract_body_false():
    sqs = mock.Mock()
    callback = mock.Mock(return_value=True)
    msg = make_message("payload", "h")

    with mock.patch.object(sp, "_get_session", return_value=sqs):
        sp._execute(None, QUEUE_URL, callback, None, [msg], False)

    callback.assert_called_once_with(msg)


def test_execute_does_not_delete_when_callback_returns_false():
    sqs = mock.Mock()
    callback = mock.Mock(return_value=False)

    with mock.patch.object(sp, "_get_session", return_value=sqs) as gs:
        sp._execute(None, QUEUE_URL, callback, None, [make_message()], True)

    callback.assert_called_once()
    sqs.delete_message.assert_not_called()
    gs.assert_not_called()


def test_execute_dict_callback_args_as_kwargs():
    callback = mock.Mock(return_value=False)

    sp._execute(None, QUEUE_URL, callback, {"a": 1, "b": 2}, [make_message("x")], True)

    callback.assert_called_once_with("x", a=1, b=2)


def test_execute_list_callback_args_as_positional():
    callback = mock.Mock(return_value=False)

    sp._execute(None, QUEUE_URL, callback, [1, 2], [make_message("x")], True)

    callback.assert_called_once_with("x", 1, 2)


def test_execute_tuple_callback_args_as_positional():
    callback = mock.Mock(return_value=False)

    sp._execute(None, QUEUE_URL, callback, (3, 4), [make_message("x")], True)

    callback.assert_called_once_with("x", 3, 4)


def test_execute_non_bool_return_raises_type_error():
    sqs = mock.Mock()
    callback = mock.Mock(return_value=1)

    with mock.patch.object(sp, "_get_session", return_value=sqs):
        with pytest.raises(TypeError):
            sp._execute(None, QUEUE_URL, callback, None, [make_message()], True)

    sqs.delete_message.assert_not_called()


def test_execute_none_return_raises_type_error():
    callback = mock.Mock(return_value=None)

    with pytest.raises(TypeError, match="must return bool"):
        sp._execute(None, QUEUE_URL, callback, None, [make_message()], True)


def test_execute_processes_multiple_messages_and_deletes_each():
    sqs = mock.Mock()
    seen = []

    def callback(body):
        seen.append(body)
        return True

    msgs = [make_message("a", "r1"), make_message("b", "r2")]

    with mock.patch.object(sp, "_get_session", return_value=sqs):
        sp._execute(None, QUEUE_URL, callback, None, msgs, True)

    assert seen == ["a", "b"]
    assert sqs.delete_message.call_args_list == [
        mock.call(QueueUrl=QUEUE_URL, ReceiptHandle="r1"),
        mock.call(QueueUrl=QUEUE_URL, ReceiptHandle="r2"),
    ]


def test_execute_stops_after_error_on_first_message():
    callback = mock.Mock(side_effect=[ValueError("bad"), True])
    msgs = [make_message("a", "r1"), make_message("b", "r2")]

    with pytest.raises(ValueError):
        sp._execute(None, QUEUE_URL, callback, None, msgs, True)

    assert callback.call_count == 1


def test_execute_empty_messages_does_nothing():
    callback = mock.Mock()

    sp._execute(None, QUEUE_URL, callback, None, [], True)

    callback.assert_not_called()


def test_execute_uses_aws_profile_dict_for_session():
    sqs = mock.Mock()
    callback = mock.Mock(return_value=True)
    profile = {"region_name": "ap-northeast-1"}

    with mock.patch.object(sp, "_get_session", return_value=sqs) as gs:
        sp._execute(profile, QUEUE_URL, callback, None, [make_message()], True)

    gs.assert_called_once_with(profile)


def test_execute_creates_boto3_client_via_get_session_when_deleting():
    fake_client = mock.Mock()
    callback = mock.Mock(return_value=True)

    with mock.patch.object(sp.boto3, "client", return_value=fake_client) as client:
        sp._execute({"region_name": "us-east-1"}, QUEUE_URL, callback, None,
                    [make_message("b", "rh")], True)

    client.assert_called_once_with(region_name="us-east-1", service_name="sqs")
    fake_client.delete_message.assert_called_once_with(QueueUrl=QUEUE_URL, ReceiptHandle="rh")
