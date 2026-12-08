import pytest

import sqs_polling.sqs_polling as sp


class DummySQS:
    def __init__(self, receive_response=None):
        self.receive_response = receive_response or {}
        self.receive_calls = []
        self.delete_calls = []

    def receive_message(self, **kwargs):
        self.receive_calls.append(kwargs)
        return self.receive_response

    def delete_message(self, **kwargs):
        self.delete_calls.append(kwargs)


@pytest.fixture(autouse=True)
def reset_session():
    original = sp._session
    sp._session = None
    yield
    sp._session = original


def test_receive_returns_empty_list_when_no_messages():
    sqs = DummySQS(receive_response={})

    messages = sp._receive(sqs, "queue-url", visibility_timeout=123)

    assert messages == []
    assert sqs.receive_calls == [
        {
            "QueueUrl": "queue-url",
            "MaxNumberOfMessages": 1,
            "VisibilityTimeout": 123,
        }
    ]


def test_receive_returns_messages_when_present():
    expected = [{"Body": "a", "ReceiptHandle": "rh1"}]
    sqs = DummySQS(receive_response={"Messages": expected})

    messages = sp._receive(sqs, "queue-url", visibility_timeout=45)

    assert messages == expected
    assert messages is not expected
    assert sqs.receive_calls[0]["QueueUrl"] == "queue-url"
    assert sqs.receive_calls[0]["VisibilityTimeout"] == 45


def test_receive_returns_copy_of_response_messages_list():
    response_messages = [{"Body": "x", "ReceiptHandle": "r"}]
    sqs = DummySQS(receive_response={"Messages": response_messages})

    messages = sp._receive(sqs, "queue-url", visibility_timeout=1)

    assert messages == response_messages
    assert messages is not response_messages
    response_messages.append({"Body": "y", "ReceiptHandle": "r2"})
    assert len(messages) == 1


def test_execute_extracts_body_and_deletes_when_callback_returns_true():
    messages = [{"Body": "hello", "ReceiptHandle": "rh1"}]
    calls = []

    def callback(body):
        calls.append(body)
        return True

    sp._session = DummySQS()
    sp._execute(None, "queue-url", callback, None, messages, extract_body=True)

    assert calls == ["hello"]
    assert sp._session.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh1"}
    ]


def test_execute_passes_full_message_when_extract_body_false():
    message = {"Body": "hello", "ReceiptHandle": "rh1"}
    seen = []

    def callback(body):
        seen.append(body)
        return True

    sp._session = DummySQS()
    sp._execute(None, "queue-url", callback, None, [message], extract_body=False)

    assert seen == [message]
    assert sp._session.delete_calls[0]["ReceiptHandle"] == "rh1"


def test_execute_with_tuple_callback_args():
    calls = []

    def callback(body, a, b):
        calls.append((body, a, b))
        return True

    sp._session = DummySQS()
    sp._execute(None, "queue-url", callback, (1, 2), [{"Body": "x", "ReceiptHandle": "rh"}], True)

    assert calls == [("x", 1, 2)]
    assert sp._session.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh"}
    ]


def test_execute_with_list_callback_args():
    calls = []

    def callback(body, a, b):
        calls.append((body, a, b))
        return True

    sp._session = DummySQS()
    sp._execute(None, "queue-url", callback, [1, 2], [{"Body": "x", "ReceiptHandle": "rh"}], True)

    assert calls == [("x", 1, 2)]
    assert sp._session.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh"}
    ]


def test_execute_with_dict_callback_args():
    calls = []

    def callback(body, *, flag, count):
        calls.append((body, flag, count))
        return True

    sp._session = DummySQS()
    sp._execute(
        None,
        "queue-url",
        callback,
        {"flag": True, "count": 3},
        [{"Body": "x", "ReceiptHandle": "rh"}],
        True,
    )

    assert calls == [("x", True, 3)]
    assert sp._session.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh"}
    ]


def test_execute_does_not_delete_when_callback_returns_false():
    calls = []

    def callback(body):
        calls.append(body)
        return False

    sp._session = DummySQS()
    sp._execute(None, "queue-url", callback, None, [{"Body": "x", "ReceiptHandle": "rh"}], True)

    assert calls == ["x"]
    assert sp._session.delete_calls == []


def test_execute_raises_type_error_when_callback_returns_non_bool():
    def callback(body):
        return "yes"

    sp._session = DummySQS()

    with pytest.raises(TypeError, match="must return bool"):
        sp._execute(None, "queue-url", callback, None, [{"Body": "x", "ReceiptHandle": "rh"}], True)

    assert sp._session.delete_calls == []


def test_execute_processes_multiple_messages_and_deletes_only_true_results():
    seen = []

    def callback(body):
        seen.append(body)
        return body != "skip"

    sp._session = DummySQS()
    messages = [
        {"Body": "keep", "ReceiptHandle": "rh1"},
        {"Body": "skip", "ReceiptHandle": "rh2"},
        {"Body": "keep2", "ReceiptHandle": "rh3"},
    ]

    sp._execute(None, "queue-url", callback, None, messages, True)

    assert seen == ["keep", "skip", "keep2"]
    assert sp._session.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh1"},
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh3"},
    ]


def test_execute_uses_session_for_each_deleted_message_when_session_is_none_initially(monkeypatch):
    created = []

    def fake_client(**kwargs):
        created.append(kwargs)
        return DummySQS()

    monkeypatch.setattr(sp.boto3, "client", fake_client)

    def callback(body):
        return True

    sp._session = None
    sp._execute(
        {"region_name": "us-east-1"},
        "queue-url",
        callback,
        None,
        [{"Body": "x", "ReceiptHandle": "rh"}],
        True,
    )

    assert created == [{"region_name": "us-east-1", "service_name": "sqs"}]


def test_execute_reuses_existing_session_for_multiple_messages(monkeypatch):
    sqs = DummySQS()
    sp._session = sqs

    def callback(body):
        return True

    sp._execute(None, "queue-url", callback, None, [
        {"Body": "a", "ReceiptHandle": "rh1"},
        {"Body": "b", "ReceiptHandle": "rh2"},
    ], True)

    assert len(sqs.delete_calls) == 2
    assert sqs.delete_calls[0]["ReceiptHandle"] == "rh1"
    assert sqs.delete_calls[1]["ReceiptHandle"] == "rh2"
