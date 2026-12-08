import sqs_polling.sqs_polling as mod
from unittest import mock

import pytest


def _client_with_messages(messages):
    client = mock.MagicMock()
    client.receive_message.return_value = {"Messages": messages} if messages is not None else {}
    return client


# ---------------------------------------------------------------------------
# _receive
# ---------------------------------------------------------------------------

def test_receive_calls_receive_message_with_default_arguments():
    client = _client_with_messages([])

    mod._receive(client, "https://sqs.example/queue", 300)

    client.receive_message.assert_called_once_with(
        QueueUrl="https://sqs.example/queue",
        MaxNumberOfMessages=1,
        VisibilityTimeout=300,
    )


def test_receive_passes_custom_max_number_of_messages():
    client = _client_with_messages([])

    mod._receive(client, "url", 60, max_number_of_messages=10)

    client.receive_message.assert_called_once_with(
        QueueUrl="url",
        MaxNumberOfMessages=10,
        VisibilityTimeout=60,
    )


def test_receive_returns_messages_when_present():
    msgs = [{"Body": "a", "ReceiptHandle": "r1"}, {"Body": "b", "ReceiptHandle": "r2"}]
    client = _client_with_messages(msgs)

    result = mod._receive(client, "url", 300, max_number_of_messages=2)

    assert result == msgs


def test_receive_returns_empty_list_when_messages_key_missing():
    client = mock.MagicMock()
    client.receive_message.return_value = {"ResponseMetadata": {"HTTPStatusCode": 200}}

    result = mod._receive(client, "url", 300)

    assert result == []


def test_receive_returns_empty_list_when_response_is_empty():
    client = mock.MagicMock()
    client.receive_message.return_value = {}

    result = mod._receive(client, "url", 300)

    assert result == []


def test_receive_returns_empty_list_when_messages_is_empty_list():
    client = _client_with_messages([])

    result = mod._receive(client, "url", 300)

    assert result == []


def test_receive_returns_a_new_list_not_the_response_object():
    msgs = [{"Body": "a", "ReceiptHandle": "r1"}]
    client = _client_with_messages(msgs)

    result = mod._receive(client, "url", 300)

    assert isinstance(result, list)
    assert result is not msgs


def test_receive_preserves_message_order():
    msgs = [{"Body": str(i), "ReceiptHandle": f"r{i}"} for i in range(5)]
    client = _client_with_messages(msgs)

    result = mod._receive(client, "url", 300, max_number_of_messages=5)

    assert [m["Body"] for m in result] == ["0", "1", "2", "3", "4"]


def test_receive_propagates_client_exceptions():
    client = mock.MagicMock()
    client.receive_message.side_effect = RuntimeError("network down")

    with pytest.raises(RuntimeError, match="network down"):
        mod._receive(client, "url", 300)


# ---------------------------------------------------------------------------
# _execute
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_client(monkeypatch):
    client = mock.MagicMock()
    monkeypatch.setattr(mod, "_get_session", lambda profile: client)
    return client


def _msg(body, handle="handle-1"):
    return {"Body": body, "ReceiptHandle": handle}


def test_execute_with_no_messages_does_not_call_callback_or_delete(fake_client):
    callback = mock.Mock(return_value=True)

    mod._execute(None, "url", callback, None, [], True)

    callback.assert_not_called()
    fake_client.delete_message.assert_not_called()


def test_execute_passes_body_string_when_extract_body_true(fake_client):
    callback = mock.Mock(return_value=False)

    mod._execute(None, "url", callback, None, [_msg("hello")], True)

    callback.assert_called_once_with("hello")


def test_execute_passes_full_message_when_extract_body_false(fake_client):
    callback = mock.Mock(return_value=False)
    message = _msg("hello", "h-42")

    mod._execute(None, "url", callback, None, [message], False)

    callback.assert_called_once_with(message)


def test_execute_unpacks_dict_callback_args_as_kwargs(fake_client):
    callback = mock.Mock(return_value=False)

    mod._execute(None, "url", callback, {"x": 1, "y": "two"}, [_msg("body")], True)

    callback.assert_called_once_with("body", x=1, y="two")


def test_execute_unpacks_list_callback_args_as_positional(fake_client):
    callback = mock.Mock(return_value=False)

    mod._execute(None, "url", callback, [1, "two"], [_msg("body")], True)

    callback.assert_called_once_with("body", 1, "two")


def test_execute_unpacks_tuple_callback_args_as_positional(fake_client):
    callback = mock.Mock(return_value=False)

    mod._execute(None, "url", callback, (1, "two"), [_msg("body")], True)

    callback.assert_called_once_with("body", 1, "two")


def test_execute_calls_callback_with_body_only_when_callback_args_none(fake_client):
    callback = mock.Mock(return_value=False)

    mod._execute(None, "url", callback, None, [_msg("body")], True)

    callback.assert_called_once_with("body")


def test_execute_deletes_message_when_callback_returns_true(fake_client):
    callback = mock.Mock(return_value=True)

    mod._execute({"region_name": "us-east-1"}, "https://q", callback, None,
                 [_msg("body", "receipt-xyz")], True)

    fake_client.delete_message.assert_called_once_with(
        QueueUrl="https://q", ReceiptHandle="receipt-xyz"
    )


def test_execute_does_not_delete_when_callback_returns_false(fake_client):
    callback = mock.Mock(return_value=False)

    mod._execute(None, "url", callback, None, [_msg("body")], True)

    fake_client.delete_message.assert_not_called()


def test_execute_raises_type_error_when_callback_returns_truthy_non_bool(fake_client):
    callback = mock.Mock(return_value=1)

    with pytest.raises(TypeError, match="must return bool"):
        mod._execute(None, "url", callback, None, [_msg("body")], True)

    fake_client.delete_message.assert_not_called()


def test_execute_raises_type_error_when_callback_returns_none(fake_client):
    callback = mock.Mock(return_value=None)

    with pytest.raises(TypeError, match="must return bool"):
        mod._execute(None, "url", callback, None, [_msg("body")], True)

    fake_client.delete_message.assert_not_called()


def test_execute_processes_multiple_messages_and_deletes_only_deletable(fake_client):
    results = {"a": True, "b": False, "c": True}
    callback = mock.Mock(side_effect=lambda body: results[body])
    messages = [_msg("a", "ha"), _msg("b", "hb"), _msg("c", "hc")]

    mod._execute(None, "url", callback, None, messages, True)

    assert [c.args[0] for c in callback.call_args_list] == ["a", "b", "c"]
    assert fake_client.delete_message.call_args_list == [
        mock.call(QueueUrl="url", ReceiptHandle="ha"),
        mock.call(QueueUrl="url", ReceiptHandle="hc"),
    ]


def test_execute_propagates_callback_exception_and_stops_processing(fake_client):
    callback = mock.Mock(side_effect=ValueError("boom"))
    messages = [_msg("first", "h1"), _msg("second", "h2")]

    with pytest.raises(ValueError, match="boom"):
        mod._execute(None, "url", callback, None, messages, True)

    assert callback.call_count == 1
    fake_client.delete_message.assert_not_called()


def test_execute_gets_session_with_profile_only_when_deleting(monkeypatch):
    client = mock.MagicMock()
    get_session = mock.Mock(return_value=client)
    monkeypatch.setattr(mod, "_get_session", get_session)
    profile = {"region_name": "eu-west-1"}

    mod._execute(profile, "url", mock.Mock(return_value=False), None, [_msg("x")], True)
    get_session.assert_not_called()

    mod._execute(profile, "url", mock.Mock(return_value=True), None, [_msg("x")], True)
    get_session.assert_called_once_with(profile)
    client.delete_message.assert_called_once()
