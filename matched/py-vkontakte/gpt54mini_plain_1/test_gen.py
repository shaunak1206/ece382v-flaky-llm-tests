import pytest

from vk.messages import Message


class DummySession:
    def __init__(self, response=None):
        self.calls = []
        self.response = response

    def fetch(self, method, **kwargs):
        self.calls.append((method, kwargs))
        if callable(self.response):
            return self.response(method, kwargs)
        return self.response


def test_from_json_populates_all_known_fields_and_session():
    session = DummySession()
    payload = {
        "id": 1,
        "user_id": 2,
        "from_id": 3,
        "date": 4,
        "read_state": 1,
        "out": 0,
        "title": "Hello",
        "body": "World",
        "geo": {"lat": 1.0, "long": 2.0},
        "attachments": [{"type": "photo"}],
        "fwd_messages": [{"id": 7}],
        "emoji": 1,
        "important": 0,
        "deleted": 0,
        "random_id": 99,
        "update_time": 12345,
    }

    message = Message.from_json(session, payload)

    assert message.id == 1
    assert message.user_id == 2
    assert message.from_id == 3
    assert message.date == 4
    assert message.read_state == 1
    assert message.out == 0
    assert message.title == "Hello"
    assert message.body == "World"
    assert message.geo == {"lat": 1.0, "long": 2.0}
    assert message.attachments == [{"type": "photo"}]
    assert message.fwd_messages == [{"id": 7}]
    assert message.emoji == 1
    assert message.important == 0
    assert message.deleted == 0
    assert message.random_id == 99
    assert getattr(message, "update_time") == 12345
    assert message._session is session


def test_from_json_uses_none_for_missing_fields():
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
    assert getattr(message, "update_time") is None
    assert message._session is session


def test_from_json_does_not_mutate_input_payload():
    session = DummySession()
    payload = {"id": 10, "body": "text"}
    original = dict(payload)

    Message.from_json(session, payload)

    assert payload == original


def test_from_json_returns_message_instance():
    session = DummySession()
    message = Message.from_json(session, {"id": 123})

    assert isinstance(message, Message)


def test_send_message_with_text_only_calls_fetch_with_message_and_random_id(monkeypatch):
    session = DummySession(response=555)
    monkeypatch.setattr("vk.messages.random.randint", lambda a, b: 42)

    result = Message._send_message(session, user_id=7, message="hi")

    assert result == 555
    assert session.calls == [
        (
            "messages.send",
            {
                "user_id": 7,
                "message": "hi",
                "attachment": None,
                "random_id": 42,
            },
        )
    ]


def test_send_message_with_images_uses_photo_upload_result(monkeypatch):
    session = DummySession(response=777)
    monkeypatch.setattr("vk.messages.random.randint", lambda a, b: 100)

    uploaded = ["photo123_456", "photo789_012"]

    def fake_upload(session_arg, user_id_arg, image_files_arg):
        assert session_arg is session
        assert user_id_arg == 99
        assert image_files_arg == ["a.jpg", "b.png"]
        return uploaded

    monkeypatch.setattr("vk.messages.Photo._upload_messages_photos_for_group", fake_upload)

    result = Message._send_message(session, user_id=99, image_files=["a.jpg", "b.png"])

    assert result == 777
    assert session.calls == [
        (
            "messages.send",
            {
                "user_id": 99,
                "message": None,
                "attachment": uploaded,
                "random_id": 100,
            },
        )
    ]


def test_send_message_with_text_and_images_prefers_uploaded_attachments(monkeypatch):
    session = DummySession(response="ok")
    monkeypatch.setattr("vk.messages.random.randint", lambda a, b: 9)

    def fake_upload(session_arg, user_id_arg, image_files_arg):
        return ["attachment_from_upload"]

    monkeypatch.setattr("vk.messages.Photo._upload_messages_photos_for_group", fake_upload)

    Message._send_message(session, user_id=5, message="hello", image_files=["img.jpg"])

    assert session.calls[0][1]["message"] == "hello"
    assert session.calls[0][1]["attachment"] == ["attachment_from_upload"]


def test_send_message_asserts_when_no_message_and_no_images():
    session = DummySession()

    with pytest.raises(AssertionError):
        Message._send_message(session, user_id=1)


def test_send_message_allows_empty_string_message_when_images_present(monkeypatch):
    session = DummySession(response=1)
    monkeypatch.setattr("vk.messages.random.randint", lambda a, b: 1)
    monkeypatch.setattr(
        "vk.messages.Photo._upload_messages_photos_for_group",
        lambda session_arg, user_id_arg, image_files_arg: ["att"],
    )

    Message._send_message(session, user_id=1, message="", image_files=["x.jpg"])

    assert session.calls[0][1]["message"] == ""


def test_set_typing_calls_fetch_with_expected_method_and_payload():
    session = DummySession()

    Message.set_typing(session, user_id=321)

    assert session.calls == [
        (
            "messages.setActivity",
            {
                "user_id": 321,
                "type": "typing",
            },
        )
    ]


def test_set_typing_returns_none():
    session = DummySession()

    result = Message.set_typing(session, user_id=1)

    assert result is None


def test_get_dialog_calls_fetch_with_default_flags():
    session = DummySession(response={"items": []})

    result = Message.get_dialog(session)

    assert isinstance(result, type((x for x in [])))
    assert session.calls == [
        (
            "messages.getDialogs",
            {
                "unread": False,
                "important": False,
                "unanswered": False,
            },
        )
    ]
    assert list(result) == []


def test_get_dialog_passes_custom_flags():
    session = DummySession(response={"items": []})

    Message.get_dialog(session, unread=True, important=True, unanswered=False)

    assert session.calls == [
        (
            "messages.getDialogs",
            {
                "unread": True,
                "important": True,
                "unanswered": False,
            },
        )
    ]


def test_get_dialog_yields_message_objects_from_items(monkeypatch):
    session = DummySession(
        response={
            "items": [
                {"message": {"id": 1, "body": "one"}},
                {"message": {"id": 2, "body": "two"}},
            ]
        }
    )

    result = list(Message.get_dialog(session))

    assert len(result) == 2
    assert all(isinstance(item, Message) for item in result)
    assert [item.id for item in result] == [1, 2]
    assert [item.body for item in result] == ["one", "two"]
    assert result[0]._session is session
    assert result[1]._session is session


def test_get_dialog_is_lazy_and_does_not_call_from_json_until_iterated(monkeypatch):
    session = DummySession(response={"items": [{"message": {"id": 1}}]})
    called = {"count": 0}

    original_from_json = Message.from_json

    def tracking_from_json(cls, session_arg, message_json):
        called["count"] += 1
        return original_from_json(session_arg, message_json)

    monkeypatch.setattr(Message, "from_json", classmethod(tracking_from_json))

    generator = Message.get_dialog(session)
    assert called["count"] == 0

    first = next(iter(generator))
    assert isinstance(first, Message)
    assert called["count"] == 1
    assert first.id == 1
