import pytest

import sqs_polling.sqs_polling as mod


class FakeSQS:
    def __init__(self, receive_response=None):
        self.receive_response = receive_response or {}
        self.receive_calls = []
        self.delete_calls = []

    def receive_message(self, **kwargs):
        self.receive_calls.append(kwargs)
        return self.receive_response

    def delete_message(self, **kwargs):
        self.delete_calls.append(kwargs)


def setup_function():
    mod._session = None


def test_receive_returns_messages_when_present():
    sqs = FakeSQS(
        receive_response={"Messages": [{"Body": "a"}, {"Body": "b"}]}
    )

    messages = mod._receive(sqs, "queue-url", visibility_timeout=12)

    assert messages == [{"Body": "a"}, {"Body": "b"}]
    assert sqs.receive_calls == [
        {
            "QueueUrl": "queue-url",
            "MaxNumberOfMessages": 1,
            "VisibilityTimeout": 12,
        }
    ]


def test_receive_returns_empty_list_when_no_messages_key():
    sqs = FakeSQS(receive_response={"ResponseMetadata": {"HTTPStatusCode": 200}})

    messages = mod._receive(sqs, "queue-url", visibility_timeout=99)

    assert messages == []
    assert sqs.receive_calls == [
        {
            "QueueUrl": "queue-url",
            "MaxNumberOfMessages": 1,
            "VisibilityTimeout": 99,
        }
    ]


def test_receive_uses_custom_max_number_of_messages():
    sqs = FakeSQS(receive_response={"Messages": []})

    messages = mod._receive(
        sqs, "queue-url", visibility_timeout=5, max_number_of_messages=10
    )

    assert messages == []
    assert sqs.receive_calls == [
        {
            "QueueUrl": "queue-url",
            "MaxNumberOfMessages": 10,
            "VisibilityTimeout": 5,
        }
    ]


def test_execute_with_extract_body_true_and_no_callback_args_deletes_message():
    fake_sqs = FakeSQS()
    callback_calls = []

    def callback(body):
        callback_calls.append(body)
        return True

    mod._get_session = lambda aws_profile_dict: fake_sqs

    messages = [{"Body": "hello", "ReceiptHandle": "rh-1"}]
    mod._execute({}, "queue-url", callback, None, messages, extract_body=True)

    assert callback_calls == ["hello"]
    assert fake_sqs.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh-1"}
    ]


def test_execute_with_extract_body_false_passes_full_message_to_callback():
    fake_sqs = FakeSQS()
    callback_calls = []

    def callback(message):
        callback_calls.append(message)
        return True

    mod._get_session = lambda aws_profile_dict: fake_sqs

    message = {"Body": "hello", "ReceiptHandle": "rh-1", "Extra": 123}
    mod._execute({}, "queue-url", callback, None, [message], extract_body=False)

    assert callback_calls == [message]
    assert fake_sqs.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh-1"}
    ]


def test_execute_with_dict_callback_args_uses_keyword_arguments():
    fake_sqs = FakeSQS()
    received = []

    def callback(body, *, x, y):
        received.append((body, x, y))
        return True

    mod._get_session = lambda aws_profile_dict: fake_sqs

    mod._execute(
        {},
        "queue-url",
        callback,
        {"x": 1, "y": 2},
        [{"Body": "body", "ReceiptHandle": "rh-1"}],
        extract_body=True,
    )

    assert received == [("body", 1, 2)]
    assert fake_sqs.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh-1"}
    ]


def test_execute_with_list_callback_args_unpacks_positional_arguments():
    fake_sqs = FakeSQS()
    received = []

    def callback(body, a, b):
        received.append((body, a, b))
        return True

    mod._get_session = lambda aws_profile_dict: fake_sqs

    mod._execute(
        {},
        "queue-url",
        callback,
        [10, 20],
        [{"Body": "body", "ReceiptHandle": "rh-1"}],
        extract_body=True,
    )

    assert received == [("body", 10, 20)]
    assert fake_sqs.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh-1"}
    ]


def test_execute_with_tuple_callback_args_unpacks_positional_arguments():
    fake_sqs = FakeSQS()
    received = []

    def callback(body, a, b):
        received.append((body, a, b))
        return True

    mod._get_session = lambda aws_profile_dict: fake_sqs

    mod._execute(
        {},
        "queue-url",
        callback,
        (10, 20),
        [{"Body": "body", "ReceiptHandle": "rh-1"}],
        extract_body=True,
    )

    assert received == [("body", 10, 20)]
    assert fake_sqs.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh-1"}
    ]


def test_execute_does_not_delete_message_when_callback_returns_false():
    fake_sqs = FakeSQS()

    def callback(body):
        return False

    mod._get_session = lambda aws_profile_dict: fake_sqs

    mod._execute(
        {},
        "queue-url",
        callback,
        None,
        [{"Body": "body", "ReceiptHandle": "rh-1"}],
        extract_body=True,
    )

    assert fake_sqs.delete_calls == []


def test_execute_deletes_only_messages_returned_true_in_multiple_messages():
    fake_sqs = FakeSQS()
    seen = []

    def callback(body):
        seen.append(body)
        return body != "skip"

    mod._get_session = lambda aws_profile_dict: fake_sqs

    messages = [
        {"Body": "keep", "ReceiptHandle": "rh-1"},
        {"Body": "skip", "ReceiptHandle": "rh-2"},
        {"Body": "keep2", "ReceiptHandle": "rh-3"},
    ]
    mod._execute({}, "queue-url", callback, None, messages, extract_body=True)

    assert seen == ["keep", "skip", "keep2"]
    assert fake_sqs.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh-1"},
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh-3"},
    ]


def test_execute_raises_typeerror_when_callback_returns_non_bool():
    fake_sqs = FakeSQS()

    def callback(body):
        return "not-a-bool"

    mod._get_session = lambda aws_profile_dict: fake_sqs

    with pytest.raises(TypeError, match="must return bool"):
        mod._execute(
            {},
            "queue-url",
            callback,
            None,
            [{"Body": "body", "ReceiptHandle": "rh-1"}],
            extract_body=True,
        )

    assert fake_sqs.delete_calls == []


def test_execute_stops_processing_after_typeerror_on_second_message():
    fake_sqs = FakeSQS()
    seen = []

    def callback(body):
        seen.append(body)
        return True if body == "first" else 123

    mod._get_session = lambda aws_profile_dict: fake_sqs

    messages = [
        {"Body": "first", "ReceiptHandle": "rh-1"},
        {"Body": "second", "ReceiptHandle": "rh-2"},
    ]

    with pytest.raises(TypeError):
        mod._execute({}, "queue-url", callback, None, messages, extract_body=True)

    assert seen == ["first", "second"]
    assert fake_sqs.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh-1"}
    ]


def test_execute_passes_aws_profile_dict_to_get_session_for_deletion():
    fake_sqs = FakeSQS()
    seen_profile_dicts = []

    def fake_get_session(aws_profile_dict):
        seen_profile_dicts.append(aws_profile_dict)
        return fake_sqs

    mod._get_session = fake_get_session

    def callback(body):
        return True

    profile = {"region_name": "us-east-1"}
    mod._execute(
        profile,
        "queue-url",
        callback,
        None,
        [{"Body": "body", "ReceiptHandle": "rh-1"}],
        extract_body=True,
    )

    assert seen_profile_dicts == [profile]
    assert fake_sqs.delete_calls == [
        {"QueueUrl": "queue-url", "ReceiptHandle": "rh-1"}
    ]
