import pytest
from unittest import mock

from sqs_polling import sqs_polling as sp


QUEUE_URL = "https://sqs.us-east-1.amazonaws.com/123456789012/test-queue"


class FakeSQS:
    def __init__(self, response=None):
        self.response = response if response is not None else {}
        self.receive_calls = []
        self.deleted = []

    def receive_message(self, **kwargs):
        self.receive_calls.append(kwargs)
        return self.response

    def delete_message(self, **kwargs):
        self.deleted.append(kwargs)


@pytest.fixture(autouse=True)
def reset_session():
    sp._session = None
    yield
    sp._session = None


def make_message(body="hello", handle="rh-1"):
    return {"Body": body, "ReceiptHandle": handle, "MessageId": "id-" + handle}


# ---------- _receive ----------

def test_receive_returns_messages():
    msgs = [make_message("a", "1")]
    sqs = FakeSQS({"Messages": msgs})
    assert sp._receive(sqs, QUEUE_URL, 300) == msgs


def test_receive_returns_empty_list_when_no_messages_key():
    sqs = FakeSQS({"ResponseMetadata": {}})
    assert sp._receive(sqs, QUEUE_URL, 300) == []


def test_receive_passes_parameters_with_default_max():
    sqs = FakeSQS({})
    sp._receive(sqs, QUEUE_URL, 123)
    assert sqs.receive_calls == [{
        "QueueUrl": QUEUE_URL,
        "MaxNumberOfMessages": 1,
        "VisibilityTimeout": 123,
    }]


def test_receive_custom_max_number_of_messages():
    sqs = FakeSQS({})
    sp._receive(sqs, QUEUE_URL, 30, max_number_of_messages=7)
    assert sqs.receive_calls[0]["MaxNumberOfMessages"] == 7


def test_receive_returns_new_list_copy():
    msgs = [make_message("a", "1"), make_message("b", "2")]
    sqs = FakeSQS({"Messages": msgs})
    result = sp._receive(sqs, QUEUE_URL, 300)
    assert result == msgs
    assert result is not msgs


def test_receive_propagates_client_exception():
    sqs = mock.Mock()
    sqs.receive_message.side_effect = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        sp._receive(sqs, QUEUE_URL, 300)


# ---------- _execute ----------

def test_execute_extracts_body_and_deletes_when_true():
    sqs = FakeSQS()
    sp._session = sqs
    cb = mock.Mock(return_value=True)
    msg = make_message("payload", "rh-x")
    sp._execute(None, QUEUE_URL, cb, None, [msg], True)
    cb.assert_called_once_with("payload")
    assert sqs.deleted == [{"QueueUrl": QUEUE_URL, "ReceiptHandle": "rh-x"}]


def test_execute_passes_whole_message_when_extract_body_false():
    sqs = FakeSQS()
    sp._session = sqs
    cb = mock.Mock(return_value=False)
    msg = make_message("payload", "rh-x")
    sp._execute(None, QUEUE_URL, cb, None, [msg], False)
    cb.assert_called_once_with(msg)


def test_execute_does_not_delete_when_callback_returns_false():
    sqs = FakeSQS()
    sp._session = sqs
    cb = mock.Mock(return_value=False)
    sp._execute(None, QUEUE_URL, cb, None, [make_message()], True)
    assert sqs.deleted == []


def test_execute_dict_callback_args_as_kwargs():
    sqs = FakeSQS()
    sp._session = sqs
    cb = mock.Mock(return_value=False)
    sp._execute(None, QUEUE_URL, cb, {"a": 1, "b": 2}, [make_message("m")], True)
    cb.assert_called_once_with("m", a=1, b=2)


def test_execute_list_callback_args_as_positional():
    sqs = FakeSQS()
    sp._session = sqs
    cb = mock.Mock(return_value=False)
    sp._execute(None, QUEUE_URL, cb, [1, 2], [make_message("m")], True)
    cb.assert_called_once_with("m", 1, 2)


def test_execute_tuple_callback_args_as_positional():
    sqs = FakeSQS()
    sp._session = sqs
    cb = mock.Mock(return_value=False)
    sp._execute(None, QUEUE_URL, cb, ("x", "y"), [make_message("m")], True)
    cb.assert_called_once_with("m", "x", "y")


def test_execute_non_bool_return_raises_type_error():
    sqs = FakeSQS()
    sp._session = sqs
    cb = mock.Mock(return_value="yes")
    with pytest.raises(TypeError):
        sp._execute(None, QUEUE_URL, cb, None, [make_message()], True)
    assert sqs.deleted == []


def test_execute_none_return_raises_type_error():
    sp._session = FakeSQS()

    def cb(body):
        return None

    with pytest.raises(TypeError):
        sp._execute(None, QUEUE_URL, cb, None, [make_message()], True)


def test_execute_int_return_raises_type_error():
    sp._session = FakeSQS()
    with pytest.raises(TypeError):
        sp._execute(None, QUEUE_URL, lambda b: 1, None, [make_message()], True)


def test_execute_processes_multiple_messages_and_deletes_selectively():
    sqs = FakeSQS()
    sp._session = sqs
    msgs = [make_message("a", "1"), make_message("b", "2"), make_message("c", "3")]
    results = {"a": True, "b": False, "c": True}
    seen = []

    def cb(body):
        seen.append(body)
        return results[body]

    sp._execute(None, QUEUE_URL, cb, None, msgs, True)
    assert seen == ["a", "b", "c"]
    assert [d["ReceiptHandle"] for d in sqs.deleted] == ["1", "3"]


def test_execute_stops_after_type_error():
    sqs = FakeSQS()
    sp._session = sqs
    calls = []

    def cb(body):
        calls.append(body)
        return "bad" if body == "b" else True

    msgs = [make_message("a", "1"), make_message("b", "2"), make_message("c", "3")]
    with pytest.raises(TypeError):
        sp._execute(None, QUEUE_URL, cb, None, msgs, True)
    assert calls == ["a", "b"]
    assert [d["ReceiptHandle"] for d in sqs.deleted] == ["1"]


def test_execute_empty_messages_does_nothing():
    cb = mock.Mock()
    sp._execute(None, QUEUE_URL, cb, None, [], True)
    cb.assert_not_called()


def test_execute_creates_session_with_profile_when_deleting():
    fake = FakeSQS()
    with mock.patch.object(sp.boto3, "client", return_value=fake) as client:
        sp._execute({"region_name": "us-west-2"}, QUEUE_URL,
                    lambda b: True, None, [make_message("m", "rh")], True)
    client.assert_called_once_with(region_name="us-west-2", service_name="sqs")
    assert fake.deleted == [{"QueueUrl": QUEUE_URL, "ReceiptHandle": "rh"}]


def test_execute_does_not_create_session_when_nothing_deleted():
    with mock.patch.object(sp.boto3, "client") as client:
        sp._execute(None, QUEUE_URL, lambda b: False, None, [make_message()], True)
    client.assert_not_called()
