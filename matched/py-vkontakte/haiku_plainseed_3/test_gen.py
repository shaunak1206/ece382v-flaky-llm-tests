import random
import types
from unittest import mock

import pytest

from vk import messages as messages_module
from vk.messages import Message
from vk.photos import Photo


class FakeSession:
    def __init__(self, response=None):
        self.response = response
        self.calls = []

    def fetch(self, method, **params):
        self.calls.append((method, params))
        return self.response


FULL_MESSAGE_JSON = {
    "id": 10,
    "user_id": 20,
    "from_id": 30,
    "date": 1700000000,
    "read_state": 1,
    "out": 0,
    "title": "Title",
    "body": "Hello",
    "geo": {"type": "point"},
    "attachments": [{"type": "photo"}],
    "fwd_messages": [],
    "emoji": 1,
    "important": 0,
    "deleted": 0,
    "random_id": 555,
    "update_time": 1700000001,
}


@pytest.fixture
def fixed_randint(monkeypatch):
    calls = []

    def fake_randint(a, b):
        calls.append((a, b))
        return 42

    monkeypatch.setattr(messages_module.random, "randint", fake_randint)
    return calls


def test_from_json_maps_all_fields():
    session = FakeSession()
    message = Message.from_json(session, FULL_MESSAGE_JSON)

    assert message.id == 10
    assert message.user_id == 20
    assert message.from_id == 30
    assert message.date == 1700000000
    assert message.read_state == 1
    assert message.out == 0
    assert message.title == "Title"
    assert message.body == "Hello"
    assert message.geo == {"type": "point"}
    assert message.attachments == [{"type": "photo"}]
    assert message.fwd_messages == []
    assert message.emoji == 1
    assert message.important == 0
    assert message.deleted == 0
    assert message.random_id == 555


def test_from_json_returns_message_instance():
    message = Message.from_json(FakeSession(), FULL_MESSAGE_JSON)
    assert isinstance(message, Message)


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


def test_from_json_empty_dict_all_none():
    message = Message.from_json(FakeSession(), {})

    assert message.id is None
    assert message.body is None
    assert message.date is None


def test_from_json_does_not_mutate_input():
    payload = dict(FULL_MESSAGE_JSON)
    snapshot = dict(payload)
    Message.from_json(FakeSession(), payload)
    assert payload == snapshot


def test_send_message_requires_message_or_images():
    session = FakeSession()
    with pytest.raises(AssertionError):
        Message._send_message(session, 1)
    assert session.calls == []


def test_send_message_text_only_calls_fetch(fixed_randint):
    session = FakeSession(response=99)
    result = Message._send_message(session, 7, message="hi")

    assert result == 99
    assert len(session.calls) == 1
    method, params = session.calls[0]
    assert method == "messages.send"
    assert params["user_id"] == 7
    assert params["message"] == "hi"
    assert params["attachment"] is None
    assert params["random_id"] == 42


def test_send_message_random_id_range_is_1_to_million(fixed_randint):
    Message._send_message(FakeSession(), 1, message="x")
    assert fixed_randint == [(1, 10 ** 6)]


def test_send_message_with_images_uploads_and_attaches(monkeypatch, fixed_randint):
    upload = mock.MagicMock(return_value=["photo1", "photo2"])
    monkeypatch.setattr(Photo, "_upload_messages_photos_for_group", upload)
    session = FakeSession(response=5)

    result = Message._send_message(session, 3, message="pics", image_files=["a.jpg", "b.jpg"])

    upload.assert_called_once_with(session, 3, ["a.jpg", "b.jpg"])
    method, params = session.calls[0]
    assert method == "messages.send"
    assert params["attachment"] == ["photo1", "photo2"]
    assert result == 5


def test_send_message_images_without_text(monkeypatch, fixed_randint):
    upload = mock.MagicMock(return_value=["photo1"])
    monkeypatch.setattr(Photo, "_upload_messages_photos_for_group", upload)
    session = FakeSession()

    Message._send_message(session, 3, image_files=["a.jpg"])

    _, params = session.calls[0]
    assert params["message"] is None
    assert params["attachment"] == ["photo1"]


def test_send_message_empty_image_list_skips_upload(monkeypatch, fixed_randint):
    upload = mock.MagicMock()
    monkeypatch.setattr(Photo, "_upload_messages_photos_for_group", upload)
    session = FakeSession()

    Message._send_message(session, 3, message="text", image_files=[])

    upload.assert_not_called()
    _, params = session.calls[0]
    assert params["attachment"] is None


def test_set_typing_calls_fetch_with_typing_type():
    session = FakeSession()
    Message.set_typing(session, 12)

    assert session.calls == [("messages.setActivity", {"user_id": 12, "type": "typing"})]


def test_set_typing_returns_none():
    assert Message.set_typing(FakeSession(), 12) is None


def test_get_dialog_default_flags_are_false():
    session = FakeSession(response={"items": []})
    Message.get_dialog(session)

    method, params = session.calls[0]
    assert method == "messages.getDialogs"
    assert params == {"unread": False, "important": False, "unanswered": False}


def test_get_dialog_passes_flags_through():
    session = FakeSession(response={"items": []})
    Message.get_dialog(session, unread=True, important=True, unanswered=True)

    _, params = session.calls[0]
    assert params == {"unread": True, "important": True, "unanswered": True}


def test_get_dialog_returns_generator_of_messages():
    session = FakeSession(response={"items": [{"message": FULL_MESSAGE_JSON}]})
    result = Message.get_dialog(session)

    assert isinstance(result, types.GeneratorType)
    items = list(result)
    assert len(items) == 1
    assert isinstance(items[0], Message)
    assert items[0].id == 10
    assert items[0].body == "Hello"


def test_get_dialog_fetches_eagerly_before_iteration():
    session = FakeSession(response={"items": []})
    Message.get_dialog(session)
    assert len(session.calls) == 1


def test_get_dialog_empty_items_yields_nothing():
    session = FakeSession(response={"items": []})
    assert list(Message.get_dialog(session)) == []


def test_get_dialog_attaches_session_to_each_message():
    second = dict(FULL_MESSAGE_JSON, id=11)
    session = FakeSession(response={"items": [{"message": FULL_MESSAGE_JSON}, {"message": second}]})

    messages = list(Message.get_dialog(session))

    assert [m.id for m in messages] == [10, 11]
    assert all(m._session is session for m in messages)
