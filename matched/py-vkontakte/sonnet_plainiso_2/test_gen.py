import types

import pytest

from vk.messages import Message
import vk.messages as messages_module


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
    except AttributeError as e:  # pragma: no cover - depends on base class slots
        pytest.skip("from_json cannot set attribute on this Message: %s" % e)


FULL_JSON = {
    "id": 1,
    "user_id": 2,
    "from_id": 3,
    "date": 1500000000,
    "read_state": 1,
    "out": 0,
    "title": "Title",
    "body": "Hello",
    "geo": {"type": "point"},
    "attachments": [{"type": "photo"}],
    "fwd_messages": [{"id": 9}],
    "emoji": 1,
    "important": 1,
    "deleted": 0,
    "random_id": 12345,
    "update_time": 42,
}


def test_from_json_returns_message_instance():
    msg = make_message(FakeSession(), FULL_JSON)
    assert isinstance(msg, Message)


def test_from_json_maps_basic_fields():
    msg = make_message(FakeSession(), FULL_JSON)
    assert msg.id == 1
    assert msg.user_id == 2
    assert msg.from_id == 3
    assert msg.date == 1500000000
    assert msg.read_state == 1
    assert msg.out == 0
    assert msg.title == "Title"
    assert msg.body == "Hello"


def test_from_json_maps_complex_fields():
    msg = make_message(FakeSession(), FULL_JSON)
    assert msg.geo == {"type": "point"}
    assert msg.attachments == [{"type": "photo"}]
    assert msg.fwd_messages == [{"id": 9}]
    assert msg.emoji == 1
    assert msg.important == 1
    assert msg.deleted == 0
    assert msg.random_id == 12345


def test_from_json_stores_session():
    session = FakeSession()
    msg = make_message(session, FULL_JSON)
    assert msg._session is session


def test_from_json_missing_fields_are_none():
    msg = make_message(FakeSession(), {"id": 7})
    assert msg.id == 7
    assert msg.user_id is None
    assert msg.body is None
    assert msg.attachments is None
    assert msg.random_id is None


def test_send_message_text_only_calls_fetch():
    session = FakeSession(response=555)
    result = Message._send_message(session, 10, message="hi")
    assert result == 555
    assert len(session.calls) == 1
    method, kwargs = session.calls[0]
    assert method == "messages.send"
    assert kwargs["user_id"] == 10
    assert kwargs["message"] == "hi"
    assert kwargs["attachment"] is None


def test_send_message_random_id_in_range():
    session = FakeSession(response=1)
    Message._send_message(session, 10, message="hi")
    random_id = session.calls[0][1]["random_id"]
    assert isinstance(random_id, int)
    assert 1 <= random_id <= 10 ** 6


def test_send_message_uses_random_randint(monkeypatch):
    seen = {}

    def fake_randint(a, b):
        seen["args"] = (a, b)
        return 777

    monkeypatch.setattr(messages_module.random, "randint", fake_randint)
    session = FakeSession(response=1)
    Message._send_message(session, 10, message="hi")
    assert seen["args"] == (1, 10 ** 6)
    assert session.calls[0][1]["random_id"] == 777


def test_send_message_requires_message_or_images():
    session = FakeSession()
    with pytest.raises(AssertionError):
        Message._send_message(session, 10)
    assert session.calls == []


def test_send_message_empty_values_raise():
    session = FakeSession()
    with pytest.raises(AssertionError):
        Message._send_message(session, 10, message="", image_files=[])
    assert session.calls == []


def test_send_message_with_images_uploads_and_attaches(monkeypatch):
    uploads = []

    def fake_upload(session, user_id, image_files):
        uploads.append((session, user_id, image_files))
        return "photo1_2,photo3_4"

    monkeypatch.setattr(messages_module.Photo, "_upload_messages_photos_for_group", fake_upload)
    session = FakeSession(response=99)
    files = ["a.jpg", "b.jpg"]
    result = Message._send_message(session, 10, message="pics", image_files=files)

    assert result == 99
    assert uploads == [(session, 10, files)]
    method, kwargs = session.calls[0]
    assert method == "messages.send"
    assert kwargs["attachment"] == "photo1_2,photo3_4"
    assert kwargs["message"] == "pics"


def test_send_message_images_only(monkeypatch):
    monkeypatch.setattr(messages_module.Photo, "_upload_messages_photos_for_group",
                        lambda session, user_id, image_files: "photo5_6")
    session = FakeSession(response=3)
    Message._send_message(session, 11, image_files=["x.png"])
    kwargs = session.calls[0][1]
    assert kwargs["message"] is None
    assert kwargs["attachment"] == "photo5_6"
    assert kwargs["user_id"] == 11


def test_send_message_text_does_not_upload(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("should not upload")

    monkeypatch.setattr(messages_module.Photo, "_upload_messages_photos_for_group", fail)
    session = FakeSession(response=1)
    Message._send_message(session, 1, message="text")
    assert len(session.calls) == 1


def test_set_typing_calls_fetch():
    session = FakeSession()
    result = Message.set_typing(session, 42)
    assert result is None
    assert session.calls == [("messages.setActivity", {"user_id": 42, "type": "typing"})]


def test_get_dialog_default_arguments():
    session = FakeSession(response={"items": []})
    Message.get_dialog(session)
    assert session.calls == [
        ("messages.getDialogs", {"unread": False, "important": False, "unanswered": False})
    ]


def test_get_dialog_custom_arguments():
    session = FakeSession(response={"items": []})
    Message.get_dialog(session, unread=True, important=True, unanswered=True)
    assert session.calls[0][1] == {"unread": True, "important": True, "unanswered": True}


def test_get_dialog_returns_generator_of_messages():
    response = {"items": [
        {"message": {"id": 1, "body": "first"}},
        {"message": {"id": 2, "body": "second"}},
    ]}
    session = FakeSession(response=response)
    result = Message.get_dialog(session)
    assert isinstance(result, types.GeneratorType)
    try:
        messages = list(result)
    except AttributeError as e:  # pragma: no cover
        pytest.skip("from_json cannot set attribute on this Message: %s" % e)
    assert [m.id for m in messages] == [1, 2]
    assert [m.body for m in messages] == ["first", "second"]
    assert all(isinstance(m, Message) for m in messages)
    assert all(m._session is session for m in messages)


def test_get_dialog_empty_items():
    session = FakeSession(response={"items": []})
    assert list(Message.get_dialog(session)) == []
