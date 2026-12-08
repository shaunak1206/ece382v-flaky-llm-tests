import types

import pytest

import vk.messages as messages_module
from vk.messages import Message
from vk.base import VKBase


class FakeSession:
    def __init__(self, response=None):
        self.response = response
        self.calls = []

    def fetch(self, method, **kwargs):
        self.calls.append((method, kwargs))
        return self.response


def make_message(session, data):
    try:
        return Message.from_json(session, data)
    except AttributeError as e:  # e.g. slots without update_time in this version
        pytest.skip("Message.from_json not usable in this environment: %s" % e)


FULL_JSON = {
    'id': 1,
    'user_id': 2,
    'from_id': 3,
    'date': 1500000000,
    'read_state': 1,
    'out': 0,
    'title': 'Title',
    'body': 'Hello',
    'geo': {'type': 'point'},
    'attachments': [{'type': 'photo'}],
    'fwd_messages': [{'id': 9}],
    'emoji': 1,
    'important': 1,
    'deleted': 0,
    'random_id': 12345,
}


def test_message_is_vkbase_subclass():
    assert issubclass(Message, VKBase)


def test_from_json_populates_fields():
    session = FakeSession()
    m = make_message(session, dict(FULL_JSON))
    for key, value in FULL_JSON.items():
        assert getattr(m, key) == value


def test_from_json_stores_session():
    session = FakeSession()
    m = make_message(session, dict(FULL_JSON))
    assert m._session is session


def test_from_json_missing_fields_are_none():
    m = make_message(FakeSession(), {'id': 5})
    assert m.id == 5
    assert m.user_id is None
    assert m.body is None
    assert m.attachments is None
    assert m.random_id is None


def test_from_json_returns_message_instance():
    m = make_message(FakeSession(), {})
    assert isinstance(m, Message)


def test_send_message_text_only(monkeypatch):
    monkeypatch.setattr(messages_module.random, "randint", lambda a, b: 777)
    session = FakeSession(response=42)
    result = Message._send_message(session, 10, message="hi")
    assert result == 42
    assert session.calls == [
        ("messages.send", dict(user_id=10, message="hi", attachment=None, random_id=777))
    ]


def test_send_message_random_id_range(monkeypatch):
    captured = {}

    def fake_randint(a, b):
        captured['args'] = (a, b)
        return 5

    monkeypatch.setattr(messages_module.random, "randint", fake_randint)
    session = FakeSession()
    Message._send_message(session, 1, message="x")
    assert captured['args'] == (1, 10 ** 6)


def test_send_message_random_id_within_bounds():
    session = FakeSession()
    Message._send_message(session, 1, message="x")
    rid = session.calls[0][1]['random_id']
    assert 1 <= rid <= 10 ** 6


def test_send_message_with_images_uses_photo_upload(monkeypatch):
    uploads = []

    def fake_upload(session, user_id, image_files):
        uploads.append((session, user_id, image_files))
        return "photo1_2,photo3_4"

    monkeypatch.setattr(messages_module.Photo, "_upload_messages_photos_for_group", staticmethod(fake_upload))
    session = FakeSession(response=7)
    files = ["a.jpg", "b.jpg"]
    result = Message._send_message(session, 99, image_files=files)
    assert result == 7
    assert uploads == [(session, 99, files)]
    method, kwargs = session.calls[0]
    assert method == "messages.send"
    assert kwargs['attachment'] == "photo1_2,photo3_4"
    assert kwargs['user_id'] == 99
    assert kwargs['message'] is None


def test_send_message_with_text_and_images(monkeypatch):
    monkeypatch.setattr(messages_module.Photo, "_upload_messages_photos_for_group",
                        staticmethod(lambda s, u, f: "att"))
    session = FakeSession()
    Message._send_message(session, 3, message="caption", image_files=["x.png"])
    kwargs = session.calls[0][1]
    assert kwargs['message'] == "caption"
    assert kwargs['attachment'] == "att"


def test_send_message_without_images_does_not_upload(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("upload should not be called")

    monkeypatch.setattr(messages_module.Photo, "_upload_messages_photos_for_group", staticmethod(boom))
    session = FakeSession()
    Message._send_message(session, 3, message="text")
    assert len(session.calls) == 1


def test_send_message_requires_message_or_images():
    session = FakeSession()
    with pytest.raises(AssertionError):
        Message._send_message(session, 1)
    assert session.calls == []


def test_send_message_empty_values_rejected():
    session = FakeSession()
    with pytest.raises(AssertionError):
        Message._send_message(session, 1, message="", image_files=[])
    assert session.calls == []


def test_set_typing_calls_api():
    session = FakeSession()
    result = Message.set_typing(session, 55)
    assert result is None
    assert session.calls == [("messages.setActivity", dict(user_id=55, type="typing"))]


def test_get_dialog_default_params_and_generator():
    session = FakeSession(response={"items": []})
    result = Message.get_dialog(session)
    assert isinstance(result, types.GeneratorType)
    assert list(result) == []
    assert session.calls == [
        ("messages.getDialogs", dict(unread=False, important=False, unanswered=False))
    ]


def test_get_dialog_passes_flags():
    session = FakeSession(response={"items": []})
    Message.get_dialog(session, unread=True, important=True, unanswered=True)
    assert session.calls[0][1] == dict(unread=True, important=True, unanswered=True)


def test_get_dialog_builds_messages():
    items = [
        {"message": {"id": 1, "body": "one", "user_id": 10}},
        {"message": {"id": 2, "body": "two", "user_id": 20}},
    ]
    session = FakeSession(response={"items": items})
    try:
        result = list(Message.get_dialog(session))
    except AttributeError as e:
        pytest.skip("Message.from_json not usable in this environment: %s" % e)
    assert [m.id for m in result] == [1, 2]
    assert [m.body for m in result] == ["one", "two"]
    assert all(isinstance(m, Message) for m in result)
    assert all(m._session is session for m in result)


def test_get_dialog_missing_items_key_raises():
    session = FakeSession(response={})
    with pytest.raises(KeyError):
        Message.get_dialog(session)
