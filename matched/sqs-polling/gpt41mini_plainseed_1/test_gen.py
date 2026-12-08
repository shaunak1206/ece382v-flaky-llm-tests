import pytest
from unittest.mock import MagicMock, patch
from sqs_polling import sqs_polling


def make_message(body="test", receipt_handle="rh"):
    return {"MessageId": "id", "ReceiptHandle": receipt_handle, "Body": body}


# Tests for _receive


def test_receive_returns_messages_when_present():
    sqs = MagicMock()
    sqs.receive_message.return_value = {
        "Messages": [make_message(), make_message(body="2")]
    }
    messages = sqs_polling._receive(sqs, "url", 10, max_number_of_messages=2)
    assert len(messages) == 2
    assert all("Body" in m for m in messages)


def test_receive_returns_empty_list_when_no_messages():
    sqs = MagicMock()
    sqs.receive_message.return_value = {}
    messages = sqs_polling._receive(sqs, "url", 10)
    assert messages == []


def test_receive_passes_parameters_properly():
    sqs = MagicMock()
    sqs.receive_message.return_value = {}
    sqs_polling._receive(sqs, "queue-url", 123, max_number_of_messages=7)
    sqs.receive_message.assert_called_once_with(
        QueueUrl="queue-url",
        MaxNumberOfMessages=7,
        VisibilityTimeout=123,
    )


# Tests for _execute


def callback_return_true(body):
    return True


def callback_return_false(body):
    return False


def callback_return_nonbool(body):
    return "yes"


def test_execute_calls_callback_with_body_by_default():
    msg = make_message(body="mybody")
    cb = MagicMock(return_value=True)
    with patch("sqs_polling.sqs_polling._get_session") as mock_session:
        mock_sqs = MagicMock()
        mock_session.return_value = mock_sqs
        sqs_polling._execute(None, "url", cb, None, [msg], extract_body=True)
    cb.assert_called_once_with("mybody")
    mock_sqs.delete_message.assert_called_once_with(QueueUrl="url", ReceiptHandle=msg["ReceiptHandle"])


def test_execute_calls_callback_with_message_if_extract_body_false():
    msg = make_message(body="mybody")
    cb = MagicMock(return_value=True)
    with patch("sqs_polling.sqs_polling._get_session") as mock_session:
        mock_sqs = MagicMock()
        mock_session.return_value = mock_sqs
        sqs_polling._execute(None, "url", cb, None, [msg], extract_body=False)
    cb.assert_called_once_with(msg)
    mock_sqs.delete_message.assert_called_once_with(QueueUrl="url", ReceiptHandle=msg["ReceiptHandle"])


@pytest.mark.parametrize("args_type", [dict, tuple, list])
def test_execute_passes_callback_args_correctly(args_type):
    msg = make_message()

    def cb(*args, **kwargs):
        return True

    cb_mock = MagicMock(side_effect=cb)

    callback_args = None
    if args_type is dict:
        callback_args = {"foo": 42, "bar": "baz"}
    elif args_type is tuple:
        callback_args = ("a", "b")
    else:
        callback_args = ["x", "y"]

    with patch("sqs_polling.sqs_polling._get_session") as mock_session:
        mock_sqs = MagicMock()
        mock_session.return_value = mock_sqs
        sqs_polling._execute(None, "url", cb_mock, callback_args, [msg], extract_body=True)

    if args_type is dict:
        cb_mock.assert_called_once_with(msg["Body"], **callback_args)
    else:
        cb_mock.assert_called_once_with(msg["Body"], *callback_args)

    mock_sqs.delete_message.assert_called_once_with(QueueUrl="url", ReceiptHandle=msg["ReceiptHandle"])


def test_execute_does_not_delete_if_callback_returns_false():
    msg = make_message()
    cb = MagicMock(return_value=False)
    with patch("sqs_polling.sqs_polling._get_session") as mock_session:
        sqs = MagicMock()
        mock_session.return_value = sqs
        sqs_polling._execute(None, "url", cb, None, [msg], extract_body=True)
    cb.assert_called_once()
    sqs.delete_message.assert_not_called()


def test_execute_raises_typeerror_if_callback_returns_nonbool():
    msg = make_message()
    cb = MagicMock(return_value="yes")
    with pytest.raises(TypeError):
        sqs_polling._execute(None, "url", cb, None, [msg], extract_body=True)


def test_execute_deletes_only_messages_where_callback_returns_true():
    msg1 = make_message(receipt_handle="rh1")
    msg2 = make_message(receipt_handle="rh2")

    def cb(body):
        return body == "keep"

    msg1["Body"] = "keep"
    msg2["Body"] = "del"

    with patch("sqs_polling.sqs_polling._get_session") as mock_session:
        sqs = MagicMock()
        mock_session.return_value = sqs
        sqs_polling._execute(None, "url", cb, None, [msg1, msg2], extract_body=True)

    sqs.delete_message.assert_called_once_with(QueueUrl="url", ReceiptHandle=msg1["ReceiptHandle"])


# Additional tests for _get_session and _poll can help coverage of mentioned code indirectly.

def test_get_session_creates_client_with_provided_dict():
    sqs_polling._session = None
    d = {"region_name": "us-east-1", "aws_access_key_id": "foo"}
    with patch("boto3.client") as mock_client:
        mock_client.return_value = "client"
        client = sqs_polling._get_session(d.copy())
        mock_client.assert_called_once_with(service_name="sqs", region_name="us-east-1", aws_access_key_id="foo")
        assert client == "client"


def test_get_session_creates_client_with_none_dict():
    sqs_polling._session = None
    with patch("boto3.client") as mock_client:
        mock_client.return_value = "client"
        client = sqs_polling._get_session(None)
        mock_client.assert_called_once_with(service_name="sqs")
        assert client == "client"


def test_get_session_reuses_existing_client():
    sqs_polling._session = "exists"
    client = sqs_polling._get_session(None)
    assert client == "exists"


@pytest.mark.asyncio
@patch("sqs_polling.sqs_polling._get_session")
@patch("sqs_polling.sqs_polling._receive")
@patch("sqs_polling.sqs_polling._execute")
def test_poll_receives_and_executes(mock_execute, mock_receive, mock_get_session, event_loop):
    mock_sqs = MagicMock()
    mock_get_session.return_value = mock_sqs

    # Setup mock_receive to return one message
    msg = make_message()
    mock_receive.return_value = [msg]

    # Use ThreadPoolExecutor with 1 worker
    from concurrent.futures import ThreadPoolExecutor

    callback = MagicMock(return_value=True)
    callback_args = None

    loop = event_loop
    executor = ThreadPoolExecutor(max_workers=1)

    # Patch loop.call_later to run only once, avoid infinite recursion
    with patch.object(loop, "call_later") as call_later_mock:
        def call_later_side(interval, func, *args, **kwargs):
            # don't actually schedule call_later to avoid infinite loop; just run once
            return None
        call_later_mock.side_effect = call_later_side

        sqs_polling._poll(
            loop, executor, callback, callback_args, None, "url",
            extract_body=True, visibility_timeout=10, interval_seconds=0.1
        )

    mock_receive.assert_called_once_with(mock_sqs, "url", 10)
    mock_execute.assert_called_once_with(
        None, "url", callback, callback_args, [msg], True
    )


@pytest.mark.asyncio
@patch("sqs_polling.sqs_polling._get_session")
@patch("sqs_polling.sqs_polling._receive")
@patch("sqs_polling.sqs_polling._execute")
def test_poll_does_not_execute_when_no_messages(mock_execute, mock_receive, mock_get_session, event_loop):
    mock_sqs = MagicMock()
    mock_get_session.return_value = mock_sqs

    mock_receive.return_value = []

    from concurrent.futures import ThreadPoolExecutor

    callback = MagicMock()
    callback_args = None

    loop = event_loop
    executor = ThreadPoolExecutor(max_workers=1)

    with patch.object(loop, "call_later") as call_later_mock:
        call_later_mock.side_effect = lambda *a, **k: None
        sqs_polling._poll(
            loop, executor, callback, callback_args, None, "url",
            extract_body=True, visibility_timeout=10, interval_seconds=0.1
        )

    mock_execute.assert_not_called()


def test_sqs_polling_calls_event_loop_methods(monkeypatch):
    # Patch ThreadPoolExecutor, asyncio event loop
    executor_enter = MagicMock()
    executor_exit = MagicMock()

    class DummyExecutor:
        def __enter__(self):
            executor_enter()
            return self

        def __exit__(self, *args):
            executor_exit()

        def submit(self, fn, *args, **kwargs):
            # simulate immediate call for testing
            return None

    monkeypatch.setattr(sqs_polling, "ThreadPoolExecutor", lambda max_workers: DummyExecutor())
    monkeypatch.setattr(sqs_polling, "ProcessPoolExecutor", lambda max_workers: DummyExecutor())

    call_soon_called = {}

    class DummyLoop:
        def call_soon(self, fn, *args, **kwargs):
            call_soon_called["called"] = True
            # Do not run fn to avoid infinite loop
        def run_forever(self):
            call_soon_called["run"] = True
        def close(self):
            call_soon_called["closed"] = True

    monkeypatch.setattr(sqs_polling.asyncio, "get_event_loop", lambda: DummyLoop())
    # Call with process_worker False (thread executor)
    sqs_polling.sqs_polling("foo", lambda x: True)
    assert call_soon_called["called"] is True
    assert call_soon_called["run"] is True
    assert call_soon_called["closed"] is True

    call_soon_called.clear()
    # Call with process_worker True (process executor)
    sqs_polling.sqs_polling("foo", lambda x: True, process_worker=True)
    assert call_soon_called["called"] is True
    assert call_soon_called["run"] is True
    assert call_soon_called["closed"] is True
