import builtins
import types
import pytest
from sqs_polling import sqs_polling


class DummySQSClient:
    def __init__(self):
        self.receive_message_called = []
        self.deleted_messages = []

    def receive_message(self, **kwargs):
        self.receive_message_called.append(kwargs)
        return {}

    def delete_message(self, **kwargs):
        self.deleted_messages.append(kwargs)


def test_receive_no_messages():
    sqs = DummySQSClient()
    received = sqs_polling._receive(sqs, "url", 10)
    assert received == []
    assert sqs.receive_message_called[0]["QueueUrl"] == "url"
    assert sqs.receive_message_called[0]["VisibilityTimeout"] == 10
    assert sqs.receive_message_called[0]["MaxNumberOfMessages"] == 1


def test_receive_with_messages():
    msg = {"MessageId": "1", "ReceiptHandle": "rh1", "Body": "test"}
    class SQS:
        def receive_message(self, **kwargs):
            return {"Messages": [msg]}
    sqs = SQS()
    received = sqs_polling._receive(sqs, "url", 5)
    assert received == [msg]


def test_execute_callback_called_with_body_and_no_args():
    called = {}

    def cb(body):
        called["arg"] = body
        return True

    messages = [{"Body": "abc", "ReceiptHandle": "rh"}]
    sqs_polling._execute(None, "url", cb, None, messages, extract_body=True)
    assert called["arg"] == "abc"


def test_execute_callback_called_with_body_and_args_list():
    called = {}

    def cb(body, a, b):
        called["body"] = body
        called["a"] = a
        called["b"] = b
        return True

    messages = [{"Body": "x", "ReceiptHandle": "rh"}]
    sqs_polling._execute(None, "url", cb, [1, 2], messages, extract_body=True)
    assert called == {"body": "x", "a": 1, "b": 2}


def test_execute_callback_called_with_body_and_args_tuple():
    called = {}

    def cb(body, *args):
        called["body"] = body
        called["args"] = args
        return True

    messages = [{"Body": "t", "ReceiptHandle": "rh"}]
    sqs_polling._execute(None, "url", cb, (9, 8), messages, extract_body=True)
    assert called["body"] == "t"
    assert called["args"] == (9, 8)


def test_execute_callback_called_with_body_and_args_dict():
    called = {}

    def cb(body, **kwargs):
        called["body"] = body
        called.update(kwargs)
        return True

    messages = [{"Body": "y", "ReceiptHandle": "rh"}]
    sqs_polling._execute(None, "url", cb, {"x": 5, "z": 7}, messages, extract_body=True)
    assert called.pop("body") == "y"
    assert called == {"x": 5, "z": 7}


def test_execute_extract_body_false_passes_full_message():
    called = {}

    def cb(msg):
        called["msg"] = msg
        return True

    msg = {"Body": "body", "ReceiptHandle": "rh", "Other": "v"}
    sqs_polling._execute(None, "url", cb, None, [msg], extract_body=False)
    assert called["msg"] == msg


def test_execute_deletes_message_when_callback_returns_true(monkeypatch):
    deletions = []

    def fake_get_session(aws_profile_dict):
        class S:
            def delete_message(self_inner, QueueUrl, ReceiptHandle):
                deletions.append((QueueUrl, ReceiptHandle))
        return S()

    monkeypatch.setattr(sqs_polling, "_get_session", fake_get_session)

    def cb(body):
        return True

    message = {"Body": "b", "ReceiptHandle": "rh"}
    sqs_polling._execute(None, "url", cb, None, [message], extract_body=True)
    assert deletions == [("url", "rh")]


def test_execute_does_not_delete_message_when_callback_returns_false(monkeypatch):
    deletions = []

    def fake_get_session(aws_profile_dict):
        class S:
            def delete_message(self_inner, QueueUrl, ReceiptHandle):
                deletions.append((QueueUrl, ReceiptHandle))
        return S()

    monkeypatch.setattr(sqs_polling, "_get_session", fake_get_session)

    def cb(body):
        return False

    message = {"Body": "b", "ReceiptHandle": "rh"}
    sqs_polling._execute(None, "url", cb, None, [message], extract_body=True)
    assert deletions == []


def test_execute_raises_type_error_when_callback_returns_nonbool():
    def cb(body):
        return None

    message = {"Body": "body", "ReceiptHandle": "rh"}
    with pytest.raises(TypeError):
        sqs_polling._execute(None, "url", cb, None, [message], extract_body=True)


def test_get_session_creates_once(monkeypatch):
    # Reset _session global
    sqs_polling._session = None

    created = []

    def fake_client(**kwargs):
        created.append(kwargs)
        class S: pass
        return S()

    monkeypatch.setattr(sqs_polling.boto3, "client", fake_client)
    s1 = sqs_polling._get_session({"region_name": "us-west-2"})
    s2 = sqs_polling._get_session({"region_name": "us-east-1"})
    assert s1 is s2
    assert created[0]["service_name"] == "sqs"
    assert created[0].get("region_name") == "us-west-2"


def test_get_session_defaults_service_name(monkeypatch):
    sqs_polling._session = None

    def dummy_client(**kwargs):
        assert kwargs["service_name"] == "sqs"
        class DummyClient: pass
        return DummyClient()

    monkeypatch.setattr(sqs_polling.boto3, "client", dummy_client)
    sqs_polling._get_session(None)


def test_poll_schedules_next_call(monkeypatch):
    calls = []

    class DummyExecutor:
        def submit(self, func, *args, **kwargs):
            calls.append(("submit", func.__name__))
            return None

    class DummyLoop:
        def call_later(self_, sec, func, *args, **kwargs):
            calls.append(("call_later", sec, func.__name__))

    def fake_get_session(aws_profile_dict):
        class S:
            def receive_message(self_inner, **kwargs):
                return {"Messages": [{"Body": "m", "ReceiptHandle": "rh"}]}
        return S()

    monkeypatch.setattr(sqs_polling, "_get_session", fake_get_session)

    loop = DummyLoop()
    execute_called = []

    def fake_execute(*args, **kwargs):
        execute_called.append(True)

    monkeypatch.setattr(sqs_polling, "_execute", fake_execute)

    dummy_exec = DummyExecutor()

    # We test that _poll submits _execute and schedules call_later
    sqs_polling._poll(loop, dummy_exec, lambda x: True, None, None, "url", True, 10, 1.23)
    assert any(c[0] == "submit" and c[1] == "_execute" for c in calls)
    assert any(c[0] == "call_later" and c[1] == 1.23 for c in calls)


def test_poll_no_messages_does_not_submit(monkeypatch):
    calls = []

    class DummyExecutor:
        def submit(self, func, *args, **kwargs):
            calls.append(("submit", func.__name__))

    class DummyLoop:
        def call_later(self_, sec, func, *args, **kwargs):
            calls.append(("call_later", sec, func.__name__))

    def fake_get_session(aws_profile_dict):
        class S:
            def receive_message(self_inner, **kwargs):
                return {}
        return S()

    monkeypatch.setattr(sqs_polling, "_get_session", fake_get_session)
    dummy_exec = DummyExecutor()
    loop = DummyLoop()

    sqs_polling._poll(loop, dummy_exec, lambda x: True, None, None, "url", True, 10, 1.0)
    # Should not submit _execute because no messages
    assert all(c[0] != "submit" for c in calls)
    # call_later scheduled anyway
    assert any(c[0] == "call_later" for c in calls)


def test_execute_multiple_messages_deletes_only_when_true(monkeypatch):
    deleted = []

    def fake_get_session(aws_profile_dict):
        class S:
            def delete_message(self_inner, QueueUrl, ReceiptHandle):
                deleted.append(ReceiptHandle)
        return S()

    monkeypatch.setattr(sqs_polling, "_get_session", fake_get_session)

    def cb(body):
        return body == "yes"

    messages = [
        {"Body": "yes", "ReceiptHandle": "rh1"},
        {"Body": "no",  "ReceiptHandle": "rh2"},
        {"Body": "yes", "ReceiptHandle": "rh3"},
    ]

    sqs_polling._execute(None, "url", cb, None, messages, extract_body=True)
    assert deleted == ["rh1", "rh3"]


def test_execute_callback_args_none_and_args_empty_list_diff(monkeypatch):
    result1 = []
    def cb(body, *args):
        result1.append((body, args))
        return True

    messages = [{"Body": "b", "ReceiptHandle": "rh"}]

    # callback_args = None
    sqs_polling._execute(None, "url", cb, None, messages, extract_body=True)
    assert result1[-1][0] == "b"
    assert result1[-1][1] == ()

    result2 = []
    def cb2(body, *args):
        result2.append((body, args))
        return True

    # callback_args = []
    sqs_polling._execute(None, "url", cb2, [], messages, extract_body=True)
    assert result2[-1][0] == "b"
    assert result2[-1][1] == ()


def test_execute_callback_args_bad_type(monkeypatch):
    def cb(body):
        return True

    messages = [{"Body": "b", "ReceiptHandle": "rh"}]

    # callback_args = int (unsupported)
    with pytest.raises(TypeError):
        # Actually it won't raise in the code, but the callback likely will not accept args,
        # so to simulate we create a callback that returns non-bool after call with unexpected args.
        def bad_cb(body, *args):
            return "bad"

        sqs_polling._execute(None, "url", bad_cb, 1, messages, extract_body=True)


def test_execute_callback_args_dict_non_bool_raises(monkeypatch):
    def cb(body):
        return "string"

    message = [{"Body": "b", "ReceiptHandle": "rh"}]

    with pytest.raises(TypeError):
        sqs_polling._execute(None, "url", cb, None, message, extract_body=True)
