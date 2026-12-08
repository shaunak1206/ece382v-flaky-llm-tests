import pytest

import sqs_polling.sqs_polling as sp


class FakeSQS:
    def __init__(self, response=None):
        self.response = response or {}
        self.receive_calls = []
        self.delete_calls = []

    def receive_message(self, **kwargs):
        self.receive_calls.append(kwargs)
        return self.response

    def delete_message(self, **kwargs):
        self.delete_calls.append(kwargs)
        return {}


@pytest.fixture(autouse=True)
def reset_session():
    original = sp._session
    sp._session = None
    yield
    sp._session = original


def test_receive_returns_messages_list_when_present():
    sqs = FakeSQS(
        {
            "Messages": [
                {"Body": "a", "ReceiptHandle": "r1"},
                {"Body": "b", "ReceiptHandle": "r2"},
            ]
        }
    )
    messages = sp._receive(sqs, "queue-url", visibility_timeout=11)

    assert messages == [
        {"Body": "a", "ReceiptHandle": "r1"},
        {"Body": "b", "ReceiptHandle": "r2"},
    ]
    assert sqs.receive_calls == [
        {"QueueUrl": "queue-url", "MaxNumberOfMessages": 1, "VisibilityTimeout": 11}
    ]


def test_receive_returns_empty_list_when_no_messages_key():
    sqs = FakeSQS({"ResponseMetadata": {"HTTPStatusCode": 200}})
    messages = sp._receive(sqs, "queue-url", visibility_timeout=99)

    assert messages == []
    assert sqs.receive_calls == [
        {"QueueUrl": "queue-url", "MaxNumberOfMessages": 1, "VisibilityTimeout": 99}
    ]


def test_receive_uses_custom_max_number_of_messages():
    sqs = FakeSQS({"Messages": []})
    messages = sp._receive(sqs, "queue-url", visibility_timeout=5, max_number_of_messages=3)

    assert messages == []
    assert sqs.receive_calls == [
        {"QueueUrl": "queue-url", "MaxNumberOfMessages": 3, "VisibilityTimeout": 5}
    ]


def test_execute_extract_body_true_passes_message_body_and_deletes_when_true():
    sqs = FakeSQS()
    sp._session = sqs

    seen = []

    def callback(body):
        seen.append(body)
        return True

    messages = [{"Body": "hello", "ReceiptHandle": "rh-1"}]
    sp._execute({"region_name": "us-east-1"}, "queue-url", callback, None, messages, True)

    assert seen == ["hello"]
    assert sqs.delete_calls == [{"QueueUrl": "queue-url", "ReceiptHandle": "rh-1"}]


def test_execute_extract_body_false_passes_whole_message():
    sqs = FakeSQS()
    sp._session = sqs

    seen = []

    def callback(body):
        seen.append(body)
        return True

    message = {"Body": "hello", "ReceiptHandle": "rh-1", "Extra": 123}
    sp._execute(None, "queue-url", callback, None, [message], False)

    assert seen == [message]
    assert sqs.delete_calls == [{"QueueUrl": "queue-url", "ReceiptHandle": "rh-1"}]


def test_execute_with_dict_callback_args_expands_kwargs():
    sqs = FakeSQS()
    sp._session = sqs

    calls = []

    def callback(body, x=None, y=None):
        calls.append((body, x, y))
        return True

    sp._execute(None, "queue-url", callback, {"x": 1, "y": 2}, [{"Body": "b", "ReceiptHandle": "r"}], True)

    assert calls == [("b", 1, 2)]
    assert sqs.delete_calls == [{"QueueUrl": "queue-url", "ReceiptHandle": "r"}]


def test_execute_with_tuple_callback_args_expands_positional_args():
    sqs = FakeSQS()
    sp._session = sqs

    calls = []

    def callback(body, x, y):
        calls.append((body, x, y))
        return True

    sp._execute(None, "queue-url", callback, (1, 2), [{"Body": "b", "ReceiptHandle": "r"}], True)

    assert calls == [("b", 1, 2)]
    assert sqs.delete_calls == [{"QueueUrl": "queue-url", "ReceiptHandle": "r"}]


def test_execute_with_list_callback_args_expands_positional_args():
    sqs = FakeSQS()
    sp._session = sqs

    calls = []

    def callback(body, x, y):
        calls.append((body, x, y))
        return True

    sp._execute(None, "queue-url", callback, [1, 2], [{"Body": "b", "ReceiptHandle": "r"}], True)

    assert calls == [("b", 1, 2)]
    assert sqs.delete_calls == [{"QueueUrl": "queue-url", "ReceiptHandle": "r"}]


def test_execute_does_not_delete_when_callback_returns_false():
    sqs = FakeSQS()
    sp._session = sqs

    def callback(body):
        return False

    sp._execute(None, "queue-url", callback, None, [{"Body": "b", "ReceiptHandle": "r"}], True)

    assert sqs.delete_calls == []


def test_execute_raises_type_error_when_callback_returns_non_bool():
    sqs = FakeSQS()
    sp._session = sqs

    def callback(body):
        return "not-a-bool"

    with pytest.raises(TypeError, match=r"`callback` function must return bool"):
        sp._execute(None, "queue-url", callback, None, [{"Body": "b", "ReceiptHandle": "r"}], True)

    assert sqs.delete_calls == []


def test_execute_processes_multiple_messages_independently():
    sqs = FakeSQS()
    sp._session = sqs

    seen = []

    def callback(body):
        seen.append(body)
        return True

    messages = [
        {"Body": "one", "ReceiptHandle": "r1"},
        {"Body": "two", "ReceiptHandle": "r2"},
    ]
    sp._execute(None, "queue-url", callback, None, messages, True)

    assert seen == ["one", "two"]
    assert sqs.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "r1"},
        {"QueueUrl": "queue-url", "ReceiptHandle": "r2"},
    ]


def test_execute_reuses_existing_session_for_multiple_deletions(monkeypatch):
    sqs = FakeSQS()
    sp._session = sqs

    def callback(body):
        return True

    sp._execute(None, "queue-url", callback, None,
                [{"Body": "a", "ReceiptHandle": "r1"}, {"Body": "b", "ReceiptHandle": "r2"}], True)

    assert len(sqs.delete_calls) == 2
    assert sqs.delete_calls[0]["ReceiptHandle"] == "r1"
    assert sqs.delete_calls[1]["ReceiptHandle"] == "r2"


def test_get_session_initializes_client_only_once(monkeypatch):
    created = []

    def fake_client(**kwargs):
        created.append(kwargs)
        return {"client": len(created)}

    monkeypatch.setattr(sp.boto3, "client", fake_client)
    sp._session = None

    first = sp._get_session({"region_name": "us-west-2"})
    second = sp._get_session({"region_name": "eu-west-1"})

    assert first is second
    assert created == [{"region_name": "us-west-2", "service_name": "sqs"}]


def test_get_session_uses_default_service_name_when_profile_is_none(monkeypatch):
    captured = {}

    def fake_client(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(sp.boto3, "client", fake_client)
    sp._session = None

    session = sp._get_session(None)

    assert session is not None
    assert captured == {"service_name": "sqs"}


def test_execute_with_empty_messages_performs_no_callbacks_or_deletes():
    sqs = FakeSQS()
    sp._session = sqs

    called = []

    def callback(body):
        called.append(body)
        return True

    sp._execute(None, "queue-url", callback, None, [], True)

    assert called == []
    assert sqs.delete_calls == []
