import pytest

import sqs_polling.sqs_polling as mod


class DummySQS:
    def __init__(self, response=None):
        self.response = response or {}
        self.receive_calls = []
        self.delete_calls = []

    def receive_message(self, **kwargs):
        self.receive_calls.append(kwargs)
        return self.response

    def delete_message(self, **kwargs):
        self.delete_calls.append(kwargs)


def make_message(body="payload", receipt_handle="rh-1", extra=None):
    msg = {"Body": body, "ReceiptHandle": receipt_handle}
    if extra:
        msg.update(extra)
    return msg


def test_receive_returns_messages_and_calls_sqs_with_expected_params():
    sqs = DummySQS(response={"Messages": [make_message(), make_message(body="b2")]})

    result = mod._receive(sqs, "queue-url", visibility_timeout=123)

    assert result == [make_message(), make_message(body="b2")]
    assert sqs.receive_calls == [
        {
            "QueueUrl": "queue-url",
            "MaxNumberOfMessages": 1,
            "VisibilityTimeout": 123,
        }
    ]


def test_receive_returns_empty_list_when_response_has_no_messages_key():
    sqs = DummySQS(response={"ResponseMetadata": {"HTTPStatusCode": 200}})

    result = mod._receive(sqs, "queue-url", visibility_timeout=55)

    assert result == []


def test_receive_returns_empty_list_when_messages_is_empty():
    sqs = DummySQS(response={"Messages": []})

    result = mod._receive(sqs, "queue-url", visibility_timeout=55)

    assert result == []


def test_receive_respects_max_number_of_messages_argument():
    sqs = DummySQS(response={"Messages": [make_message()]})

    result = mod._receive(sqs, "queue-url", visibility_timeout=55, max_number_of_messages=10)

    assert result == [make_message()]
    assert sqs.receive_calls[0]["MaxNumberOfMessages"] == 10


def test_execute_extract_body_true_and_none_callback_args_deletes_message_when_callback_returns_true(monkeypatch):
    sqs = DummySQS()
    monkeypatch.setattr(mod, "_get_session", lambda aws_profile_dict: sqs)

    seen = []

    def callback(body):
        seen.append(body)
        return True

    messages = [make_message(body="hello", receipt_handle="rh-1")]

    mod._execute({"region_name": "us-east-1"}, "queue-url", callback, None, messages, True)

    assert seen == ["hello"]
    assert sqs.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh-1"}
    ]


def test_execute_extract_body_false_passes_full_message(monkeypatch):
    sqs = DummySQS()
    monkeypatch.setattr(mod, "_get_session", lambda aws_profile_dict: sqs)

    seen = []

    def callback(message):
        seen.append(message)
        return True

    message = make_message(body="hello", receipt_handle="rh-1", extra={"X": 1})

    mod._execute(None, "queue-url", callback, None, [message], False)

    assert seen == [message]
    assert sqs.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh-1"}
    ]


def test_execute_with_dict_callback_args_passes_kwargs(monkeypatch):
    sqs = DummySQS()
    monkeypatch.setattr(mod, "_get_session", lambda aws_profile_dict: sqs)

    seen = []

    def callback(body, *, suffix, upper=False):
        seen.append((body, suffix, upper))
        return True

    message = make_message(body="hello", receipt_handle="rh-1")

    mod._execute(None, "queue-url", callback, {"suffix": "!", "upper": True}, [message], True)

    assert seen == [("hello", "!", True)]
    assert sqs.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh-1"}
    ]


def test_execute_with_tuple_callback_args_passes_positional_args(monkeypatch):
    sqs = DummySQS()
    monkeypatch.setattr(mod, "_get_session", lambda aws_profile_dict: sqs)

    seen = []

    def callback(body, a, b):
        seen.append((body, a, b))
        return True

    message = make_message(body="hello", receipt_handle="rh-1")

    mod._execute(None, "queue-url", callback, ("x", "y"), [message], True)

    assert seen == [("hello", "x", "y")]
    assert sqs.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh-1"}
    ]


def test_execute_with_list_callback_args_passes_positional_args(monkeypatch):
    sqs = DummySQS()
    monkeypatch.setattr(mod, "_get_session", lambda aws_profile_dict: sqs)

    seen = []

    def callback(body, a, b):
        seen.append((body, a, b))
        return True

    message = make_message(body="hello", receipt_handle="rh-1")

    mod._execute(None, "queue-url", callback, ["x", "y"], [message], True)

    assert seen == [("hello", "x", "y")]
    assert sqs.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh-1"}
    ]


def test_execute_does_not_delete_when_callback_returns_false(monkeypatch):
    sqs = DummySQS()
    monkeypatch.setattr(mod, "_get_session", lambda aws_profile_dict: sqs)

    def callback(body):
        return False

    message = make_message(body="hello", receipt_handle="rh-1")

    mod._execute(None, "queue-url", callback, None, [message], True)

    assert sqs.delete_calls == []


def test_execute_raises_type_error_when_callback_returns_non_bool(monkeypatch):
    sqs = DummySQS()
    monkeypatch.setattr(mod, "_get_session", lambda aws_profile_dict: sqs)

    def callback(body):
        return "not-a-bool"

    message = make_message(body="hello", receipt_handle="rh-1")

    with pytest.raises(TypeError, match="must return bool"):
        mod._execute(None, "queue-url", callback, None, [message], True)

    assert sqs.delete_calls == []


def test_execute_processes_multiple_messages_and_deletes_only_true_results(monkeypatch):
    sqs = DummySQS()
    monkeypatch.setattr(mod, "_get_session", lambda aws_profile_dict: sqs)

    seen = []

    def callback(body):
        seen.append(body)
        return body == "delete-me"

    messages = [
        make_message(body="delete-me", receipt_handle="rh-1"),
        make_message(body="keep-me", receipt_handle="rh-2"),
    ]

    mod._execute(None, "queue-url", callback, None, messages, True)

    assert seen == ["delete-me", "keep-me"]
    assert sqs.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh-1"}
    ]


def test_execute_uses_aws_profile_dict_when_deleting(monkeypatch):
    sqs = DummySQS()
    captured = {}

    def fake_get_session(aws_profile_dict):
        captured["aws_profile_dict"] = aws_profile_dict
        return sqs

    monkeypatch.setattr(mod, "_get_session", fake_get_session)

    def callback(body):
        return True

    message = make_message(body="hello", receipt_handle="rh-1")
    aws_profile_dict = {"region_name": "us-west-2"}

    mod._execute(aws_profile_dict, "queue-url", callback, None, [message], True)

    assert captured["aws_profile_dict"] == aws_profile_dict
    assert sqs.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh-1"}
    ]


def test_execute_does_not_call_delete_when_callback_returns_false_for_all_messages(monkeypatch):
    sqs = DummySQS()
    monkeypatch.setattr(mod, "_get_session", lambda aws_profile_dict: sqs)

    def callback(body, prefix):
        return False

    messages = [
        make_message(body="a", receipt_handle="rh-1"),
        make_message(body="b", receipt_handle="rh-2"),
        make_message(body="c", receipt_handle="rh-3"),
    ]

    mod._execute(None, "queue-url", callback, ("p",), messages, True)

    assert sqs.delete_calls == []


def test_execute_passes_message_dict_when_extract_body_false_and_tuple_args(monkeypatch):
    sqs = DummySQS()
    monkeypatch.setattr(mod, "_get_session", lambda aws_profile_dict: sqs)

    seen = []

    def callback(message, x):
        seen.append((message, x))
        return True

    message = make_message(body="hello", receipt_handle="rh-1", extra={"n": 7})

    mod._execute(None, "queue-url", callback, ("arg",), [message], False)

    assert seen == [(
        message,
        "arg",
    )]
    assert sqs.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh-1"}
    ]
