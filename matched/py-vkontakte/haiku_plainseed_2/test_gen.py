import random
import types

import pytest

from vk.messages import Message
from vk.photos import Photo


class FakeSession:
    """Minimal stand-in for the VK session: records fetch calls and returns canned responses."""

    def __init__(self, response=None):
        self.response = response
        self.calls = []

    def fetch(self, method, **params):
        self.calls.append((method, params))
        return self.response


FULL_MESSAGE_JSON = {
    "id": 42,
    "user_id": 100,
    "from_id": 200,
    "date": 1700000000,
    "read_state": 1,
    "out": 0,
    "title": "Title",
    "body": "Hello",
    "geo": {"type": "point"},
    "attachments": [{"type": "photo"}],
    "fwd_messages": [],
    "emoji": True,
    "important": False,
    "deleted": False,
    "random_id": 7,
    "update_time": 1700000100,
}


def test_from_json_maps_all_fields():
    session = FakeSession()
    message = Message.from_json(session, FULL_MESSAGE_JSON)

    assert message.id == 42
    assert message.user_id == 100
    assert message.from_id == 200
    assert message.date == 1700000000
    assert message.read_state == 1
    assert message.out == 0
    assert message.title == "Title"
    assert message.body == "Hello"
    assert message.geo == {"type": "point"}
    assert message.attachments == [{"type": "photo"}]
    assert message.fwd_messages == []
    assert message.emoji is True
    assert message.important is False
    assert message.deleted is False
    assert message.random_id == 7


def test_from_json_stores_session():
    session = FakeSession()
    message = Message.from_json(session, FULL_MESSAGE_JSON)
    assert message._session is session


def test_from_json_missing_keys_become_none():
    message = Message.from_json(FakeSession(), {"id": 1})

    assert message.id == 1
    assert message.user_id is None
    assert message.from_id is None
    assert message.body is None
    assert message.attachments is None
    assert message.random_id is None


def test_from_json_returns_new_instance_each_call():
    session = FakeSession()
    first = Message.from_json(session, {"id": 1})
    second = Message.from_json(session, {"id": 2})

    assert first is not second
    assert first.id == 1
    assert second.id == 2


def test_from_json_returns_message_instance():
    message = Message.from_json(FakeSession(), {"id": 5})
    assert isinstance(message, Message)


def test_send_message_text_only_calls_fetch_with_expected_params(monkeypatch):
    session = FakeSession(response=999)
    monkeypatch.setattr(random, "randint", lambda a, b: 123)

    result = Message._send_message(session, 55, message="hi")

    assert result == 999
    assert len(session.calls) == 1
    method, params = session.calls[0]
    assert method == "messages.send"
    assert params["user_id"] == 55
    assert params["message"] == "hi"
    assert params["attachment"] is None
    assert params["random_id"] == 123


def test_send_message_random_id_is_generated_in_expected_range(monkeypatch):
    seen = {}

    def fake_randint(low, high):
        seen["args"] = (low, high)
        return 5

    monkeypatch.setattr(random, "randint", fake_randint)
    session = FakeSession(response=1)

    Message._send_message(session, 1, message="x")

    assert seen["args"] == (1, 10 ** 6)
    assert session.calls[0][1]["random_id"] == 5


def test_send_message_with_images_uploads_and_attaches(monkeypatch):
    upload_calls = []

    def fake_upload(session, user_id, image_files):
        upload_calls.append((session, user_id, image_files))
        return "photo1_2,photo1_3"

    monkeypatch.setattr(Photo, "_upload_messages_photos_for_group", fake_upload)
    session = FakeSession(response=10)
    images = ["a.jpg", "b.jpg"]

    result = Message._send_message(session, 77, message="pics", image_files=images)

    assert result == 10
    assert upload_calls == [(session, 77, images)]
    params = session.calls[0][1]
    assert params["attachment"] == "photo1_2,photo1_3"
    assert params["message"] == "pics"
    assert params["user_id"] == 77


def test_send_message_without_images_does_not_upload(monkeypatch):
    def fail_upload(*args, **kwargs):
        raise AssertionError("upload should not be called")

    monkeypatch.setattr(Photo, "_upload_messages_photos_for_group", fail_upload)
    session = FakeSession(response=3)

    Message._send_message(session, 1, message="text only")

    assert session.calls[0][1]["attachment"] is None


def test_send_message_images_only_without_text(monkeypatch):
    monkeypatch.setattr(
        Photo, "_upload_messages_photos_for_group",
        lambda session, user_id, image_files: "photo9_9",
    )
    session = FakeSession(response=4)

    result = Message._send_message(session, 8, image_files=["c.png"])

    assert result == 4
    params = session.calls[0][1]
    assert params["message"] is None
    assert params["attachment"] == "photo9_9"


def test_send_message_raises_when_no_message_and_no_images():
    session = FakeSession(response=0)
    with pytest.raises(AssertionError):
        Message._send_message(session, 1)
    assert session.calls == []


def test_send_message_raises_on_empty_message_and_empty_images():
    session = FakeSession(response=0)
    with pytest.raises(AssertionError):
        Message._send_message(session, 1, message="", image_files=[])
    assert session.calls == []


def test_set_typing_calls_fetch_with_typing_activity():
    session = FakeSession(response=1)

    result = Message.set_typing(session, 314)

    assert result is None
    assert session.calls == [
        ("messages.setActivity", {"user_id": 314, "type": "typing"}),
    ]


def test_get_dialog_default_flags_are_false():
    session = FakeSession(response={"items": []})

    Message.get_dialog(session)

    method, params = session.calls[0]
    assert method == "messages.getDialogs"
    assert params == {"unread": False, "important": False, "unanswered": False}


def test_get_dialog_passes_flags_through():
    session = FakeSession(response={"items": []})

    Message.get_dialog(session, unread=True, important=True, unanswered=True)

    params = session.calls[0][1]
    assert params == {"unread": True, "important": True, "unanswered": True}


def test_get_dialog_returns_generator_of_messages():
    items = [
        {"message": {"id": 1, "body": "first"}},
        {"message": {"id": 2, "body": "second"}},
    ]
    session = FakeSession(response={"items": items})

    result = Message.get_dialog(session)

    assert isinstance(result, types.GeneratorType)
    messages = list(result)
    assert [m.id for m in messages] == [1, 2]
    assert [m.body for m in messages] == ["first", "second"]
    assert all(isinstance(m, Message) for m in messages)
    assert all(m._session is session for m in messages)


def test_get_dialog_with_no_items_yields_nothing():
    session = FakeSession(response={"items": []})
    assert list(Message.get_dialog(session)) == []
