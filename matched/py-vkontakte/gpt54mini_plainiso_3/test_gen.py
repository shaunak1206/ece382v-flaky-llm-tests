import pytest

from vk.messages import Message


class DummySession:
    def __init__(self, response=None):
        self.calls = []
        self.response = response if response is not None else {}

    def fetch(self, method, **kwargs):
        self.calls.append((method, kwargs))
        return self.response


def test_from_json_sets_expected_attributes_and_session():
    session = DummySession()
    message_json = {
        "id": 1,
        "user_id": 2,
        "from_id": 3,
        "date": 4,
        "read_state": 1,
        "out": 0,
        "title": "Hello",
        "body": "World",
        "geo": {"type": "point"},
        "attachments": ["a"],
        "fwd_messages": [{"id": 9}],
        "emoji": 1,
        "important": 0,
        "deleted": 0,
        "random_id": 123,
        "update_time": 999,
    }

    message = Message.from_json(session, message_json)

    assert message.id == 1
    assert message.user_id == 2
    assert message.from_id == 3
    assert message.date == 4
    assert message.read_state == 1
    assert message.out == 0
    assert message.title == "Hello"
    assert message.body == "World"
    assert message.geo == {"type": "point"}
    assert message.attachments == ["a"]
    assert message.fwd_messages == [{"id": 9}]
    assert message.emoji == 1
    assert message.important == 0
    assert message.deleted == 0
    assert message.random_id == 123
    assert message.update_time == 999
    assert message._session is session


def test_from_json_missing_keys_default_to_none():
    session = DummySession()
    message = Message.from_json(session, {})

    assert message.id is None
    assert message.user_id is None
    assert message.from_id is None
    assert message.date is None
    assert message.read_state is None
    assert message.out is None
    assert message.title is None
    assert message.body is None
    assert message.geo is None
    assert message.attachments is None
    assert message.fwd_messages is None
    assert message.emoji is None
    assert message.important is None
    assert message.deleted is None
    assert message.random_id is None
    assert message.update_time is None
    assert message._session is session


def test_from_json_returns_message_instance():
    session = DummySession()
    message = Message.from_json(session, {"id": 10})

    assert isinstance(message, Message)


def test_send_message_requires_message_or_images():
    session = DummySession()

    with pytest.raises(AssertionError):
        Message._send_message(session, user_id=42)


def test_send_message_with_text_only_calls_fetch_without_attachment(monkeypatch):
    session = DummySession()
    monkeypatch.setattr("vk.messages.random.randint", lambda a, b: 123456)

    result = Message._send_message(session, user_id=99, message="hi")

    assert result is None
    assert session.calls == [
        (
            "messages.send",
            {
                "user_id": 99,
                "message": "hi",
                "attachment": None,
                "random_id": 123456,
            },
        )
    ]


def test_send_message_with_images_uses_photo_upload_and_passes_attachments(monkeypatch):
    session = DummySession()
    image_files = ["image1.jpg", "image2.jpg"]
    monkeypatch.setattr("vk.messages.random.randint", lambda a, b: 77)

    upload_calls = []

    def fake_upload(session_arg, user_id_arg, image_files_arg):
        upload_calls.append((session_arg, user_id_arg, image_files_arg))
        return ["photo1", "photo2"]

    monkeypatch.setattr("vk.messages.Photo._upload_messages_photos_for_group", fake_upload)

    Message._send_message(session, user_id=5, image_files=image_files)

    assert upload_calls == [(session, 5, image_files)]
    assert session.calls == [
        (
            "messages.send",
            {
                "user_id": 5,
                "message": None,
                "attachment": ["photo1", "photo2"],
                "random_id": 77,
            },
        )
    ]


def test_send_message_with_both_text_and_images_includes_both(monkeypatch):
    session = DummySession()
    monkeypatch.setattr("vk.messages.random.randint", lambda a, b: 1)
    monkeypatch.setattr(
        "vk.messages.Photo._upload_messages_photos_for_group",
        lambda session_arg, user_id_arg, image_files_arg: ["att"],
    )

    Message._send_message(session, user_id=7, message="hello", image_files=["a.png"])

    assert session.calls[0][0] == "messages.send"
    assert session.calls[0][1]["user_id"] == 7
    assert session.calls[0][1]["message"] == "hello"
    assert session.calls[0][1]["attachment"] == ["att"]
    assert session.calls[0][1]["random_id"] == 1


def test_send_message_random_id_is_within_expected_range(monkeypatch):
    session = DummySession()
    seen = {}

    def fake_randint(a, b):
        seen["args"] = (a, b)
        return 555

    monkeypatch.setattr("vk.messages.random.randint", fake_randint)

    Message._send_message(session, user_id=1, message="x")

    assert seen["args"] == (1, 10 ** 6)
    assert session.calls[0][1]["random_id"] == 555


def test_set_typing_calls_fetch_with_expected_arguments():
    session = DummySession()

    Message.set_typing(session, user_id=321)

    assert session.calls == [
        ("messages.setActivity", {"user_id": 321, "type": "typing"})
    ]


def test_get_dialog_calls_fetch_with_flags():
    session = DummySession(response={"items": []})

    result = Message.get_dialog(session, unread=True, important=False, unanswered=True)

    assert session.calls == [
        (
            "messages.getDialogs",
            {"unread": True, "important": False, "unanswered": True},
        )
    ]
    assert list(result) == []


def test_get_dialog_returns_generator_not_list():
    session = DummySession(response={"items": []})

    result = Message.get_dialog(session)

    assert hasattr(result, "__iter__")
    assert not isinstance(result, list)


def test_get_dialog_lazily_converts_items_to_messages(monkeypatch):
    session = DummySession(response={"items": [{"message": {"id": 1}}, {"message": {"id": 2}}]})

    calls = []

    def fake_from_json(cls, session_arg, message_json):
        calls.append((session_arg, message_json))
        return f"message-{message_json['id']}"

    monkeypatch.setattr(Message, "from_json", classmethod(fake_from_json))

    generator = Message.get_dialog(session)
    assert calls == []

    assert list(generator) == ["message-1", "message-2"]
    assert calls == [
        (session, {"id": 1}),
        (session, {"id": 2}),
    ]


def test_get_dialog_uses_message_key_from_each_dialog_item(monkeypatch):
    session = DummySession(response={"items": [{"message": {"id": 10, "body": "a"}}]})

    captured = []

    def fake_from_json(cls, session_arg, message_json):
        captured.append(message_json)
        return Message()

    monkeypatch.setattr(Message, "from_json", classmethod(fake_from_json))

    list(Message.get_dialog(session))

    assert captured == [{"id": 10, "body": "a"}]


def test_get_dialog_propagates_fetch_response_items(monkeypatch):
    items = [{"message": {"id": 1}}, {"message": {"id": 2}}, {"message": {"id": 3}}]
    session = DummySession(response={"items": items})

    monkeypatch.setattr(Message, "from_json", classmethod(lambda cls, s, mj: mj["id"]))

    assert list(Message.get_dialog(session)) == [1, 2, 3]
