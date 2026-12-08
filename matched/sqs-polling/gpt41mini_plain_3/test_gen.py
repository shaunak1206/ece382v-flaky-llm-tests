import pytest
from unittest.mock import Mock, patch, call
from sqs_polling.sqs_polling import _receive, _execute


@pytest.fixture
def sqs_mock():
    return Mock()


@pytest.fixture
def message_body():
    return "test body"


@pytest.fixture
def message():
    return {"Body": "msg body", "ReceiptHandle": "handle1"}


@pytest.fixture
def messages():
    return [
        {"Body": "msg1", "ReceiptHandle": "handle1"},
        {"Body": "msg2", "ReceiptHandle": "handle2"}
    ]


def test_receive_returns_messages_when_present(sqs_mock, messages):
    sqs_mock.receive_message.return_value = {"Messages": messages}
    result = _receive(sqs_mock, "some_url", 30)
    assert result == messages
    sqs_mock.receive_message.assert_called_once_with(
        QueueUrl="some_url",
        MaxNumberOfMessages=1,
        VisibilityTimeout=30,
    )


def test_receive_returns_empty_list_when_no_messages(sqs_mock):
    sqs_mock.receive_message.return_value = {}
    result = _receive(sqs_mock, "url", 10)
    assert result == []
    sqs_mock.receive_message.assert_called_once()


def test_receive_respects_max_number_of_messages_arg(sqs_mock):
    sqs_mock.receive_message.return_value = {"Messages": []}
    _receive(sqs_mock, "url", 20, max_number_of_messages=5)
    sqs_mock.receive_message.assert_called_once_with(
        QueueUrl="url",
        MaxNumberOfMessages=5,
        VisibilityTimeout=20,
    )


def test_execute_calls_callback_with_body_when_extract_true(messages):
    callback = Mock(return_value=True)
    aws_profile_dict = {}
    queue_url = "url"

    # Patch _get_session and sqs.delete_message
    with patch("sqs_polling.sqs_polling._get_session") as get_session_mock:
        sqs_mock = Mock()
        get_session_mock.return_value = sqs_mock

        _execute(aws_profile_dict, queue_url, callback, None, messages, extract_body=True)

        expected_calls = [call(m["Body"]) for m in messages]
        callback.assert_has_calls(expected_calls, any_order=False)

        # delete_message should be called for each message as callback returns True
        expected_delete_calls = [
            call(QueueUrl=queue_url, ReceiptHandle=m["ReceiptHandle"]) for m in messages
        ]
        sqs_mock.delete_message.assert_has_calls(expected_delete_calls, any_order=False)


def test_execute_calls_callback_with_full_message_when_extract_false(messages):
    callback = Mock(return_value=True)
    aws_profile_dict = {}
    queue_url = "url"

    with patch("sqs_polling.sqs_polling._get_session") as get_session_mock:
        sqs_mock = Mock()
        get_session_mock.return_value = sqs_mock

        _execute(aws_profile_dict, queue_url, callback, None, messages, extract_body=False)

        expected_calls = [call(m) for m in messages]
        callback.assert_has_calls(expected_calls, any_order=False)

        expected_delete_calls = [
            call(QueueUrl=queue_url, ReceiptHandle=m["ReceiptHandle"]) for m in messages
        ]
        sqs_mock.delete_message.assert_has_calls(expected_delete_calls, any_order=False)


def test_execute_passes_callback_args_as_dict(messages):
    callback = Mock(return_value=True)
    callback_args = {"key": "value"}
    aws_profile_dict = {}
    queue_url = "url"

    with patch("sqs_polling.sqs_polling._get_session") as get_session_mock:
        sqs_mock = Mock()
        get_session_mock.return_value = sqs_mock

        _execute(aws_profile_dict, queue_url, callback, callback_args, messages, extract_body=True)

        for message in messages:
            callback.assert_any_call(message["Body"], **callback_args)

        # delete_message called for each
        assert sqs_mock.delete_message.call_count == len(messages)


@pytest.mark.parametrize("arg_type, args_passed", [
    (list, ["arg1", "arg2"]),
    (tuple, ("arg1", "arg2")),
])
def test_execute_passes_callback_args_as_sequence(messages, arg_type, args_passed):
    callback = Mock(return_value=True)
    callback_args = arg_type(args_passed)
    aws_profile_dict = {}
    queue_url = "url"

    with patch("sqs_polling.sqs_polling._get_session") as get_session_mock:
        sqs_mock = Mock()
        get_session_mock.return_value = sqs_mock

        _execute(aws_profile_dict, queue_url, callback, callback_args, messages, extract_body=True)

        for message in messages:
            callback.assert_any_call(message["Body"], *args_passed)

        assert sqs_mock.delete_message.call_count == len(messages)


def test_execute_raises_type_error_when_callback_returns_non_bool(messages):
    callback = Mock(return_value="not_bool")
    aws_profile_dict = {}
    queue_url = "url"

    with patch("sqs_polling.sqs_polling._get_session"):
        with pytest.raises(TypeError) as excinfo:
            _execute(aws_profile_dict, queue_url, callback, None, messages, extract_body=True)
        assert "`callback` function must return bool" in str(excinfo.value)


def test_execute_does_not_delete_when_callback_returns_false(messages):
    callback = Mock(return_value=False)
    aws_profile_dict = {}
    queue_url = "url"

    with patch("sqs_polling.sqs_polling._get_session") as get_session_mock:
        sqs_mock = Mock()
        get_session_mock.return_value = sqs_mock

        _execute(aws_profile_dict, queue_url, callback, None, messages, extract_body=True)

        callback_calls = [call(m["Body"]) for m in messages]
        callback.assert_has_calls(callback_calls, any_order=False)

        # delete_message should never be called
        sqs_mock.delete_message.assert_not_called()


def test_execute_calls_delete_message_only_for_true_callback_returns():
    messages = [
        {"Body": "m1", "ReceiptHandle": "handle1"},
        {"Body": "m2", "ReceiptHandle": "handle2"},
        {"Body": "m3", "ReceiptHandle": "handle3"},
    ]

    # Callback returns True for first and last, False for middle
    def callback(body):
        return body in ("m1", "m3")

    aws_profile_dict = {}
    queue_url = "url"

    with patch("sqs_polling.sqs_polling._get_session") as get_session_mock:
        sqs_mock = Mock()
        get_session_mock.return_value = sqs_mock

        _execute(aws_profile_dict, queue_url, callback, None, messages, extract_body=True)

        expected_delete_calls = [
            call(QueueUrl=queue_url, ReceiptHandle="handle1"),
            call(QueueUrl=queue_url, ReceiptHandle="handle3"),
        ]
        sqs_mock.delete_message.assert_has_calls(expected_delete_calls)
        assert sqs_mock.delete_message.call_count == 2


def test_execute_callback_returns_false_and_true_combined(messages):
    # Alternate True/False returns from callback
    cb_values = [True, False]
    callback = Mock(side_effect=cb_values)
    aws_profile_dict = {}
    queue_url = "url"

    with patch("sqs_polling.sqs_polling._get_session") as get_session_mock:
        sqs_mock = Mock()
        get_session_mock.return_value = sqs_mock

        # Only first message deletes, second no
        _execute(aws_profile_dict, queue_url, callback, None, messages, extract_body=True)

        callback_calls = [call(m["Body"]) for m in messages[:2]]
        callback.assert_has_calls(callback_calls, any_order=False)

        sqs_mock.delete_message.assert_called_once_with(
            QueueUrl=queue_url, ReceiptHandle=messages[0]["ReceiptHandle"]
        )


def test_execute_callback_no_args(messages):
    callback = Mock(return_value=True)
    aws_profile_dict = {}
    queue_url = "url"

    with patch("sqs_polling.sqs_polling._get_session") as get_session_mock:
        sqs_mock = Mock()
        get_session_mock.return_value = sqs_mock

        _execute(aws_profile_dict, queue_url, callback, None, messages, extract_body=True)

        for message in messages:
            callback.assert_any_call(message["Body"])


def test_execute_callback_args_none_and_extract_false(messages):
    callback = Mock(return_value=True)
    aws_profile_dict = {}
    queue_url = "url"

    with patch("sqs_polling.sqs_polling._get_session") as get_session_mock:
        sqs_mock = Mock()
        get_session_mock.return_value = sqs_mock

        _execute(aws_profile_dict, queue_url, callback, None, messages, extract_body=False)

        for msg in messages:
            callback.assert_any_call(msg)

        assert sqs_mock.delete_message.call_count == len(messages)
