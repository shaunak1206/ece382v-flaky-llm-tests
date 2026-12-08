import inspect
import os
import sys

import pytest

# Make sure the project root (where the `vk` package lives) is importable.
_ROOT = os.getcwd()
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vk import messages as messages_module  # noqa: E402
from vk.messages import Message  # noqa: E402
from vk.photos import Photo  # noqa: E402


class FakeSession:
    """Minimal stand-in for the VK session: records fetch() calls and returns canned data."""

    def __init__(self, responses=None):
        self.responses = responses or {}
        self.calls = []

    def fetch(self, method, **kwargs):
        self.calls.append((method, kwargs))
        return self.responses.get(method)


FULL_MESSAGE_JSON = {
    'id': 42,
    'user_id': 100,
    'from_id': 200,
    'date': 1700000000,
    'read_state': 1,
    'out': 0,
    'title': 'Hello',
    'body': 'Hi there',
    'geo': {'type': 'point'},
    'attachments': [{'type': 'photo'}],
    'fwd_messages': [],
    'emoji': True,
    'important': False,
    'deleted': 0,
    'random_id': 7,
    'update_time': 1700000100,
}


def test_from_json_returns_message_instance():
    msg = Message.from_json(FakeSession(), FULL_MESSAGE_JSON)
    assert isinstance(msg, Message)


def test_from_json_maps_all_fields():
    msg = Message.from_json(FakeSession(), FULL_MESSAGE_JSON)
    assert msg.id == 42
    assert msg.user_id == 100
    assert msg.from_id == 200
    assert msg.date == 1700000000
    assert msg.read_state == 1
    assert msg.out == 0
    assert msg.title == 'Hello'
    assert msg.body == 'Hi there'
    assert msg.geo == {'type': 'point'}
    assert msg.attachments == [{'type': 'photo'}]
    assert msg.fwd_messages == []
    assert msg.emoji is True
    assert msg.important is False
    assert msg.deleted == 0
    assert msg.random_id == 7


def test_from_json_stores_session():
    session = FakeSession()
    msg = Message.from_json(session, FULL_MESSAGE_JSON)
    assert msg._session is session


def test_from_json_missing_keys_become_none():
    msg = Message.from_json(FakeSession(), {'id': 1})
    assert msg.id == 1
    assert msg.body is None
    assert msg.user_id is None
    assert msg.attachments is None
    assert msg.geo is None


def test_from_json_ignores_unknown_keys():
    msg = Message.from_json(FakeSession(), {'id': 5, 'totally_unknown': 'x'})
    assert msg.id == 5


def test_from_json_does_not_mutate_input():
    payload = dict(FULL_MESSAGE_JSON)
    snapshot = dict(payload)
    Message.from_json(FakeSession(), payload)
    assert payload == snapshot


def test_send_message_requires_message_or_images():
    with pytest.raises(AssertionError):
        Message._send_message(FakeSession(), 1)


def test_send_message_text_only_calls_messages_send(monkeypatch):
    monkeypatch.setattr(messages_module.random, "randint", lambda a, b: 123)
    session = FakeSession({"messages.send": 555})

    result = Message._send_message(session, 10, message="hello")

    assert result == 555
    assert len(session.calls) == 1
    method, kwargs = session.calls[0]
    assert method == "messages.send"
    assert kwargs["user_id"] == 10
    assert kwargs["message"] == "hello"
    assert kwargs["attachment"] is None
    assert kwargs["random_id"] == 123


def test_send_message_random_id_range(monkeypatch):
    seen = {}

    def fake_randint(a, b):
        seen["args"] = (a, b)
        return 1

    monkeypatch.setattr(messages_module.random, "randint", fake_randint)
    Message._send_message(FakeSession({"messages.send": 1}), 10, message="x")

    assert seen["args"] == (1, 10 ** 6)


def test_send_message_uploads_images_and_attaches(monkeypatch):
    upload_calls = []

    def fake_upload(session, user_id, image_files):
        upload_calls.append((session, user_id, image_files))
        return ["photo1_2", "photo1_3"]

    monkeypatch.setattr(Photo, "_upload_messages_photos_for_group", fake_upload)
    monkeypatch.setattr(messages_module.random, "randint", lambda a, b: 9)

    session = FakeSession({"messages.send": 77})
    files = ["a.jpg", "b.jpg"]
    result = Message._send_message(session, 11, message="pics", image_files=files)

    assert result == 77
    assert upload_calls == [(session, 11, files)]
    _, kwargs = session.calls[0]
    assert kwargs["attachment"] == ["photo1_2", "photo1_3"]
    assert kwargs["message"] == "pics"


def test_send_message_images_only_allows_none_message(monkeypatch):
    monkeypatch.setattr(
        Photo, "_upload_messages_photos_for_group", lambda s, u, f: ["photo9_9"]
    )
    monkeypatch.setattr(messages_module.random, "randint", lambda a, b: 2)

    session = FakeSession({"messages.send": 3})
    result = Message._send_message(session, 12, image_files=["x.png"])

    assert result == 3
    _, kwargs = session.calls[0]
    assert kwargs["message"] is None
    assert kwargs["attachment"] == ["photo9_9"]


def test_send_message_empty_image_list_skips_upload(monkeypatch):
    def should_not_be_called(s, u, f):
        raise AssertionError("upload must not be called for empty image list")

    monkeypatch.setattr(Photo, "_upload_messages_photos_for_group", should_not_be_called)
    monkeypatch.setattr(messages_module.random, "randint", lambda a, b: 4)

    session = FakeSession({"messages.send": 8})
    Message._send_message(session, 13, message="just text", image_files=[])

    _, kwargs = session.calls[0]
    assert kwargs["attachment"] is None


def test_set_typing_calls_set_activity():
    session = FakeSession()
    Message.set_typing(session, 99)

    assert session.calls == [("messages.setActivity", {"user_id": 99, "type": "typing"})]


def test_set_typing_returns_none():
    assert Message.set_typing(FakeSession(), 5) is None


def test_get_dialog_default_flags_passed():
    session = FakeSession({"messages.getDialogs": {"items": []}})
    Message.get_dialog(session)

    method, kwargs = session.calls[0]
    assert method == "messages.getDialogs"
    assert kwargs == {"unread": False, "important": False, "unanswered": False}


def test_get_dialog_custom_flags_passed():
    session = FakeSession({"messages.getDialogs": {"items": []}})
    Message.get_dialog(session, unread=True, important=True, unanswered=True)

    _, kwargs = session.calls[0]
    assert kwargs == {"unread": True, "important": True, "unanswered": True}


def test_get_dialog_returns_generator():
    session = FakeSession({"messages.getDialogs": {"items": []}})
    result = Message.get_dialog(session)
    assert inspect.isgenerator(result)


def test_get_dialog_yields_messages_bound_to_session():
    items = [
        {"message": {"id": 1, "body": "first"}},
        {"message": {"id": 2, "body": "second"}},
    ]
    session = FakeSession({"messages.getDialogs": {"items": items}})

    msgs = list(Message.get_dialog(session))

    assert [m.id for m in msgs] == [1, 2]
    assert [m.body for m in msgs] == ["first", "second"]
    assert all(m._session is session for m in msgs)


def test_get_dialog_empty_items_yields_nothing():
    session = FakeSession({"messages.getDialogs": {"items": []}})
    assert list(Message.get_dialog(session)) == []


def test_get_dialog_is_lazy(monkeypatch):
    calls = []
    original = Message.from_json.__func__

    def recording_from_json(cls, session, message_json):
        calls.append(message_json)
        return original(cls, session, message_json)

    monkeypatch.setattr(Message, "from_json", classmethod(recording_from_json))

    items = [{"message": {"id": 1}}, {"message": {"id": 2}}]
    session = FakeSession({"messages.getDialogs": {"items": items}})

    gen = Message.get_dialog(session)
    assert calls == []

    next(gen)
    assert len(calls) == 1
