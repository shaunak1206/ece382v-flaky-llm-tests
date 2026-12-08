import builtins
import types
import pytest
from unittest.mock import MagicMock, patch
import sqs_polling.sqs_polling as sqs_polling


def make_message(body="test", receipt_handle="rhandle"):
    return {"Body": body, "ReceiptHandle": receipt_handle}


@pytest.fixture(autouse=True)
def reset_session():
    # reset global _session before each test
    sqs_polling._session = None
    yield
    sqs_polling._session = None


def test__receive_returns_messages_when_present():
    sqs = MagicMock()
    messages = [make_message()]
    sqs.receive_message.return_value = {"Messages": messages}

    received = sqs_polling._receive(sqs, "url", 10)
    assert received == messages
    sqs.receive_message.assert_called_once_with(
        QueueUrl="url", MaxNumberOfMessages=1, VisibilityTimeout=10
    )


def test__receive_returns_empty_list_when_no_messages():
    sqs = MagicMock()
    sqs.receive_message.return_value = {}

    received = sqs_polling._receive(sqs, "url", 10)
    assert received == []


def test__execute_calls_callback_with_body_and_args_dict():
    callback = MagicMock(return_value=True)
    messages = [make_message()]
    callback_args = {"a": 1, "b": 2}

    with patch("sqs_polling.sqs_polling._get_session", return_value=MagicMock()) as mock_get_session:
        sqs_polling._execute({}, "url", callback, callback_args, messages, extract_body=True)
        callback.assert_called_once_with("test", a=1, b=2)
        mock_get_session.return_value.delete_message.assert_called_once_with(
            QueueUrl="url", ReceiptHandle=messages[0]["ReceiptHandle"]
        )


def test__execute_calls_callback_with_body_and_args_list():
    callback = MagicMock(return_value=True)
    messages = [make_message()]
    callback_args = [1, 2]

    with patch("sqs_polling.sqs_polling._get_session", return_value=MagicMock()) as mock_get_session:
        sqs_polling._execute({}, "url", callback, callback_args, messages, extract_body=True)
        callback.assert_called_once_with("test", 1, 2)
        mock_get_session.return_value.delete_message.assert_called_once_with(
            QueueUrl="url", ReceiptHandle=messages[0]["ReceiptHandle"]
        )


def test__execute_calls_callback_with_body_and_no_args():
    callback = MagicMock(return_value=True)
    messages = [make_message()]
    callback_args = None

    with patch("sqs_polling.sqs_polling._get_session", return_value=MagicMock()) as mock_get_session:
        sqs_polling._execute({}, "url", callback, callback_args, messages, extract_body=True)
        callback.assert_called_once_with("test")
        mock_get_session.return_value.delete_message.assert_called_once_with(
            QueueUrl="url", ReceiptHandle=messages[0]["ReceiptHandle"]
        )


def test__execute_does_not_delete_when_callback_returns_false():
    callback = MagicMock(return_value=False)
    messages = [make_message()]
    callback_args = None

    with patch("sqs_polling.sqs_polling._get_session") as mock_get_session:
        sqs_polling._execute({}, "url", callback, callback_args, messages, extract_body=True)
        callback.assert_called_once_with("test")
        mock_get_session.assert_not_called()


@pytest.mark.parametrize("extract_body", [True, False])
def test__execute_passes_correct_message_part_to_callback(extract_body):
    callback = MagicMock(return_value=True)
    msg = make_message()
    messages = [msg]
    callback_args = None

    with patch("sqs_polling.sqs_polling._get_session") as mock_get_session:
        sqs_mock = MagicMock()
        mock_get_session.return_value = sqs_mock
        sqs_polling._execute({}, "url", callback, callback_args, messages, extract_body=extract_body)

        if extract_body:
            callback.assert_called_once_with(msg["Body"])
        else:
            callback.assert_called_once_with(msg)
        sqs_mock.delete_message.assert_called_once_with(
            QueueUrl="url", ReceiptHandle=msg["ReceiptHandle"]
        )


def test__execute_raises_typeerror_if_callback_returns_non_bool():
    callback = MagicMock(return_value="not bool")
    messages = [make_message()]

    with pytest.raises(TypeError):
        sqs_polling._execute({}, "url", callback, None, messages, extract_body=True)


def test__get_session_caches_session():
    fake_client = MagicMock()
    with patch("boto3.client", return_value=fake_client) as mock_boto_client:
        # first call creates session
        s1 = sqs_polling._get_session({"region_name": "us-east-1"})
        assert s1 == fake_client
        mock_boto_client.assert_called_once()
        # second call returns cached session, no boto3.client call
        s2 = sqs_polling._get_session({"region_name": "us-east-1"})
        assert s2 == fake_client
        mock_boto_client.assert_called_once()


def test__get_session_adds_service_name_to_dict():
    called_kwargs = {}

    def fake_client(**kwargs):
        nonlocal called_kwargs
        called_kwargs = kwargs
        return MagicMock()

    with patch("boto3.client", side_effect=fake_client):
        sqs_polling._session = None
        sqs_polling._get_session({"region_name": "us-east-1"})
        assert called_kwargs.get("service_name") == "sqs"
        assert called_kwargs.get("region_name") == "us-east-1"


def test__get_session_uses_default_dict_when_none_passed():
    called_kwargs = {}

    def fake_client(**kwargs):
        nonlocal called_kwargs
        called_kwargs = kwargs
        return MagicMock()

    with patch("boto3.client", side_effect=fake_client):
        sqs_polling._session = None
        sqs_polling._get_session(None)
        assert called_kwargs == {"service_name": "sqs"}


def test__poll_submits_to_executor_when_messages_available():
    loop = MagicMock()
    executor = MagicMock()
    callback = MagicMock()
    callback_args = None
    aws_profile_dict = None
    queue_url = "url"

    messages = [make_message()]
    with patch("sqs_polling.sqs_polling._get_session") as mock_get_session, \
            patch("sqs_polling.sqs_polling._receive", return_value=messages) as mock_receive, \
            patch("sqs_polling.sqs_polling._execute") as mock_execute:

        sqs_polling._poll(loop, executor, callback, callback_args, aws_profile_dict,
                          queue_url, True, 10, 1.5)

        mock_receive.assert_called_once()
        # _execute should be submitted to executor
        executor.submit.assert_called_once_with(
            sqs_polling._execute, aws_profile_dict, queue_url, callback, callback_args, messages, True
        )
        # call_later should be scheduled for another poll call
        loop.call_later.assert_called_once()
        args = loop.call_later.call_args[0]
        # interval_seconds is first arg
        assert args[0] == 1.5
        # next function to call is _poll
        assert args[1] == sqs_polling._poll


def test__poll_does_not_submit_to_executor_when_no_messages():
    loop = MagicMock()
    executor = MagicMock()
    callback = MagicMock()
    callback_args = None
    aws_profile_dict = None
    queue_url = "url"

    with patch("sqs_polling.sqs_polling._get_session") as mock_get_session, \
            patch("sqs_polling.sqs_polling._receive", return_value=[]) as mock_receive, \
            patch("sqs_polling.sqs_polling._execute") as mock_execute:

        sqs_polling._poll(loop, executor, callback, callback_args, aws_profile_dict,
                          queue_url, True, 10, 1.5)

        mock_receive.assert_called_once()
        executor.submit.assert_not_called()
        loop.call_later.assert_called_once()


def test__poll_propagates_exceptions_in_receive(monkeypatch):
    loop = MagicMock()
    executor = MagicMock()
    callback = MagicMock()
    callback_args = None
    aws_profile_dict = None
    queue_url = "url"

    def raise_exc(*args, **kwargs):
        raise RuntimeError("fail")

    monkeypatch.setattr(sqs_polling, "_get_session", MagicMock())
    monkeypatch.setattr(sqs_polling, "_receive", raise_exc)
    # _execute should not be called

    with pytest.raises(RuntimeError):
        sqs_polling._poll(loop, executor, callback, callback_args, aws_profile_dict,
                          queue_url, True, 10, 1.5)


def test__execute_multiple_messages_delete_when_callable_true():
    callback = MagicMock(side_effect=[True, False, True])
    messages = [
        make_message(body="m1", receipt_handle="rh1"),
        make_message(body="m2", receipt_handle="rh2"),
        make_message(body="m3", receipt_handle="rh3"),
    ]
    with patch("sqs_polling.sqs_polling._get_session") as mock_get_session:
        mock_sqs = MagicMock()
        mock_get_session.return_value = mock_sqs

        sqs_polling._execute({}, "url", callback, None, messages, extract_body=True)

        assert callback.call_count == 3
        mock_sqs.delete_message.assert_any_call(QueueUrl="url", ReceiptHandle="rh1")
        mock_sqs.delete_message.assert_any_call(QueueUrl="url", ReceiptHandle="rh3")
        assert mock_sqs.delete_message.call_count == 2


def test__execute_callback_args_tuple_is_unpacked():
    callback = MagicMock(return_value=True)
    messages = [make_message()]
    callback_args = (1, 2)

    with patch("sqs_polling.sqs_polling._get_session", return_value=MagicMock()) as mock_get_session:
        sqs_polling._execute({}, "url", callback, callback_args, messages, extract_body=True)
        callback.assert_called_once_with("test", 1, 2)


def test__execute_callback_args_list_is_unpacked():
    callback = MagicMock(return_value=True)
    messages = [make_message()]
    callback_args = [3, 4]

    with patch("sqs_polling.sqs_polling._get_session", return_value=MagicMock()) as mock_get_session:
        sqs_polling._execute({}, "url", callback, callback_args, messages, extract_body=True)
        callback.assert_called_once_with("test", 3, 4)
