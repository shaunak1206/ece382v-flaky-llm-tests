import pytest

import vk.messages as messages_module
from vk.messages import Message


class DummySession:
    def __init__(self, response=None):
        self.calls = []
        self.response = response or {}

    def fetch(self, method, **kwargs):
        self.calls.append((method, kwargs))
        return self.response


def test_from_json_sets_all_fields_and_session():
    session = object()
    payload = {
        "id": 1,
        "user_id": 2,
        "from_id": 3,
        "date": 4,
        "read_state": 1,
        "out": 0,
        "title": "hello",
        "body": "world",
        "geo": {"lat": 1},
        "attachments": ["a"],
        "fwd_messages": ["f"],
        "emoji": 1,
        "important": 0,
        "deleted": 0,
        "random_id": 999,
        "update_time": 12345,
    }

    message = Message.from_json(session, payload)

    assert message.id == 1
    assert message.user_id == 2
    assert message.from_id == 3
    assert message.date == 4
    assert message.read_state == 1
    assert message.out == 0
    assert message.title == "hello"
    assert message.body == "world"
    assert message.geo == {"lat": 1}
    assert message.attachments == ["a"]
    assert message.fwd_messages == ["f"]
    assert message.emoji == 1
    assert message.important == 0
    assert message.deleted == 0
    assert message.random_id == 999
    assert message.update_time == 12345
    assert message._session is session


def test_from_json_defaults_missing_fields_to_none():
    message = Message.from_json("session", {})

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
    assert message._session == "session"


def test_from_json_ignores_extra_keys():
    payload = {"id": 10, "extra": "ignored"}
    message = Message.from_json(None, payload)

    assert message.id == 10
    assert not hasattr(message, "extra")


def test_send_message_with_text_only_calls_fetch_with_message_and_random_id(monkeypatch):
    session = DummySession()
    monkeypatch.setattr(messages_module.random, "randint", lambda a, b: 424242)

    result = Message._send_message(session, 7, message="hi")

    assert result is None
    assert session.calls == [
        (
            "messages.send",
            {
                "user_id": 7,
                "message": "hi",
                "attachment": None,
                "random_id": 424242,
            },
        )
    ]


def test_send_message_with_images_uploads_photos_and_sends_attachments(monkeypatch):
    session = DummySession()
    uploaded = ["photo1_1", "photo2_2"]

    monkeypatch.setattr(messages_module.random, "randint", lambda a, b: 123)
    monkeypatch.setattr(
        messages_module.Photo,
        "_upload_messages_photos_for_group",
        staticmethod(lambda sess, user_id, image_files: uploaded),
    )

    Message._send_message(session, 99, image_files=["file1.jpg", "file2.jpg"])

    assert session.calls == [
        (
            "messages.send",
            {
                "user_id": 99,
                "message": None,
                "attachment": uploaded,
                "random_id": 123,
            },
        )
    ]


def test_send_message_with_text_and_images_passes_both(monkeypatch):
    session = DummySession()
    uploaded = ["photo_1"]

    monkeypatch.setattr(messages_module.random, "randint", lambda a, b: 1)
    monkeypatch.setattr(
        messages_module.Photo,
        "_upload_messages_photos_for_group",
        staticmethod(lambda sess, user_id, image_files: uploaded),
    )

    Message._send_message(session, 5, message="hello", image_files=["x.png"])

    assert session.calls[0][0] == "messages.send"
    assert session.calls[0][1]["user_id"] == 5
    assert session.calls[0][1]["message"] == "hello"
    assert session.calls[0][1]["attachment"] == uploaded
    assert session.calls[0][1]["random_id"] == 1


def test_send_message_asserts_when_no_message_or_images():
    session = DummySession()

    with pytest.raises(AssertionError):
        Message._send_message(session, 1)


def test_send_message_does_not_upload_photos_when_image_files_is_none(monkeypatch):
    session = DummySession()

    def fail_upload(*args, **kwargs):
        pytest.fail("upload should not be called")

    monkeypatch.setattr(
        messages_module.Photo,
        "_upload_messages_photos_for_group",
        staticmethod(fail_upload),
    )
    monkeypatch.setattr(messages_module.random, "randint", lambda a, b: 11)

    Message._send_message(session, 3, message="only text")

    assert session.calls[0][1]["attachment"] is None


def test_set_typing_calls_fetch_with_expected_arguments():
    session = DummySession()

    result = Message.set_typing(session, 77)

    assert result is None
    assert session.calls == [
        ("messages.setActivity", {"user_id": 77, "type": "typing"})
    ]


def test_get_dialog_calls_fetch_with_default_flags():
    response = {"items": []}
    session = DummySession(response=response)

    dialogs = Message.get_dialog(session)
    assert list(dialogs) == []

    assert session.calls == [
        (
            "messages.getDialogs",
            {"unread": False, "important": False, "unanswered": False},
        )
    ]


def test_get_dialog_passes_custom_flags():
    session = DummySession(response={"items": []})

    list(Message.get_dialog(session, unread=True, important=True, unanswered=True))

    assert session.calls == [
        (
            "messages.getDialogs",
            {"unread": True, "important": True, "unanswered": True},
        )
    ]


def test_get_dialog_returns_generator_of_message_objects():
    session = DummySession(
        response={
            "items": [
                {"message": {"id": 1, "body": "one"}},
                {"message": {"id": 2, "body": "two"}},
            ]
        }
    )

    dialogs = Message.get_dialog(session)
    items = list(dialogs)

    assert len(items) == 2
    assert all(isinstance(item, Message) for item in items)
    assert [m.id for m in items] == [1, 2]
    assert [m.body for m in items] == ["one", "two"]
    assert [m._session for m in items] == [session, session]


def test_get_dialog_with_empty_items_returns_empty_iterator():
    session = DummySession(response={"items": []})

    dialogs = Message.get_dialog(session)

    assert next(iter(dialogs), None) is None


def test_get_dialog_uses_message_key_from_each_item():
    session = DummySession(
        response={
            "items": [
                {"message": {"id": 10, "from_id": 20}},
                {"message": {"id": 11, "from_id": 21}},
            ]
        }
    )

    result = list(Message.get_dialog(session))

    assert [msg.id for msg in result] == [10, 11]
    assert [msg.from_id for msg in result] == [20, 21]


def test_message_instance_has_expected_slots():
    slots = set(Message.__slots__)

    expected = {
        "id",
        "user_id",
        "from_id",
        "date",
        "read_state",
        "out",
        "title",
        "body",
        "geo",
        "attachments",
        "fwd_messages",
        "emoji",
        "important",
        "deleted",
        "random_id",
        "_session",
    }

    assert slots == expected
