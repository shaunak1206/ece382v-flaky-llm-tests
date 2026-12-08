import pytest
from vk.messages import Message
from types import SimpleNamespace


class DummySession:
    def __init__(self):
        self.calls = []

    def fetch(self, method, **kwargs):
        self.calls.append((method, kwargs))
        if method == "messages.send":
            return 123  # dummy message_id
        if method == "messages.getDialogs":
            return self._dialogs_response
        if method == "messages.setActivity":
            return None
        return None


class DummyPhoto:
    uploaded = None

    @staticmethod
    def _upload_messages_photos_for_group(session, user_id, image_files):
        DummyPhoto.uploaded = (session, user_id, image_files)
        return "photo_attachment_str"


def make_message_json(full=False, missing_fields=()):
    base = {
        "id": 1,
        "user_id": 100,
        "from_id": 200,
        "date": 1234567890,
        "read_state": 0,
        "out": 1,
        "title": "Hi",
        "body": "Hello there",
        "geo": {"type": "point", "coordinates": "55.7522 37.6156"},
        "attachments": [{"type": "photo", "photo": {"id": 10}}],
        "fwd_messages": [{"id": 2, "body": "Forwarded"}],
        "emoji": True,
        "important": False,
        "deleted": 0,
        "random_id": 42,
        "update_time": 1234567891,
    }
    if not full:
        # Remove some fields
        for k in ["title", "geo", "fwd_messages", "emoji", "important", "deleted", "random_id", "update_time"]:
            base.pop(k, None)
    for k in missing_fields:
        base.pop(k, None)
    return base


def test_from_json_all_fields_present_and_session_set():
    session = DummySession()
    json_data = make_message_json(full=True)
    msg = Message.from_json(session, json_data)
    # Check attributes and session
    for key, val in json_data.items():
        assert getattr(msg, key) == val
    assert msg._session is session


def test_from_json_some_fields_missing_or_none():
    session = DummySession()
    json_data = make_message_json(full=True, missing_fields=["body", "attachments", "fwd_messages", "emoji"])
    msg = Message.from_json(session, json_data)
    assert msg.body is None
    assert msg.attachments is None
    assert msg.fwd_messages is None
    assert msg.emoji is None


def test_send_message_with_only_text(monkeypatch):
    session = DummySession()

    # Patch Photo._upload_messages_photos_for_group to avoid actual call
    monkeypatch.setattr('vk.messages.Photo', DummyPhoto)

    msg_text = "hello"
    message_id = Message._send_message(session, user_id=123, message=msg_text)
    # Photo upload shouldn't be called
    assert DummyPhoto.uploaded is None
    # Check fetch call recorded
    called_method, called_kwargs = session.calls[-1]
    assert called_method == "messages.send"
    assert called_kwargs["user_id"] == 123
    assert called_kwargs["message"] == msg_text
    assert "random_id" in called_kwargs
    assert called_kwargs["attachment"] is None
    assert message_id == 123


def test_send_message_with_only_images(monkeypatch):
    session = DummySession()
    monkeypatch.setattr('vk.messages.Photo', DummyPhoto)
    image_files = ["image1.png", "image2.jpg"]

    message_id = Message._send_message(session, user_id=321, image_files=image_files)
    # Photo upload should be called with correct args
    assert DummyPhoto.uploaded == (session, 321, image_files)
    # Check fetch call arguments
    called_method, called_kwargs = session.calls[-1]
    assert called_method == "messages.send"
    assert called_kwargs["user_id"] == 321
    assert called_kwargs["message"] is None
    assert called_kwargs["attachment"] == "photo_attachment_str"
    assert "random_id" in called_kwargs
    assert message_id == 123


def test_send_message_with_text_and_images(monkeypatch):
    session = DummySession()
    monkeypatch.setattr('vk.messages.Photo', DummyPhoto)
    image_files = ["img.png"]

    message_id = Message._send_message(session, user_id=999, message="Hey!", image_files=image_files)
    assert DummyPhoto.uploaded == (session, 999, image_files)
    called_method, called_kwargs = session.calls[-1]
    assert called_kwargs["message"] == "Hey!"
    assert called_kwargs["attachment"] == "photo_attachment_str"
    assert message_id == 123


def test_send_message_assert_raises_when_no_message_no_images():
    session = DummySession()
    with pytest.raises(AssertionError):
        Message._send_message(session, user_id=1)


def test_set_typing_calls_session_fetch():
    session = DummySession()
    Message.set_typing(session, user_id=101)
    assert session.calls[-1][0] == "messages.setActivity"
    kwargs = session.calls[-1][1]
    assert kwargs["user_id"] == 101
    assert kwargs["type"] == "typing"


def test_get_dialog_returns_generator_of_Message(monkeypatch):
    session = DummySession()
    # Setup dummy response (2 dialogs)
    session._dialogs_response = {
        "items": [
            {"message": make_message_json(full=False)},
            {"message": make_message_json(full=True)},
        ]
    }

    # Patch Message.from_json to monitor calls
    original_from_json = Message.from_json
    call_args = []

    def dummy_from_json(ses, json_):
        call_args.append((ses, json_))
        return original_from_json(ses, json_)

    monkeypatch.setattr(Message, "from_json", dummy_from_json)

    gen = Message.get_dialog(session, unread=True, important=False, unanswered=True)
    msgs = list(gen)
    # Should produce two Message objects
    assert len(msgs) == 2
    # from_json called twice with correct session and json data dicts
    assert all(isinstance(m, Message) for m in msgs)
    assert all(call[0] is session for call in call_args)
    # The jsons used are from the dialogs response
    assert call_args[0][1] == session._dialogs_response["items"][0]["message"]
    assert call_args[1][1] == session._dialogs_response["items"][1]["message"]


def test_get_dialog_passes_correct_flags_to_fetch():
    session = DummySession()
    session._dialogs_response = {"items": []}
    Message.get_dialog(session, unread=True, important=True, unanswered=True)
    method, kwargs = session.calls[-1]
    assert method == "messages.getDialogs"
    assert kwargs["unread"] is True
    assert kwargs["important"] is True
    assert kwargs["unanswered"] is True


def test_message_slots_immutable_and_correct_fields():
    # Test that Message has only expected __slots__ and no __dict__
    m = Message()
    slots = getattr(m, '__slots__', None)
    expected_slots = ('id', 'user_id', 'from_id', 'date', 'read_state', 'out', 'title', 'body', 'geo', 'attachments',
                      'fwd_messages', 'emoji', 'important', 'deleted', 'random_id', '_session')
    assert slots == expected_slots
    # __dict__ should not exist because __slots__ defined
    with pytest.raises(AttributeError):
        _ = m.__dict__


def test_from_json_sets_none_for_missing_fields():
    session = DummySession()
    json_data = {}
    msg = Message.from_json(session, json_data)
    for slot in Message.__slots__:
        # Except _session, all slots should exist and be None if not given
        if slot != "_session":
            assert getattr(msg, slot) is None
    assert msg._session is session


def test_send_message_random_id_in_range(monkeypatch):
    session = DummySession()
    monkeypatch.setattr('vk.messages.Photo', DummyPhoto)
    captured_random_id = []

    import random as randmod

    def fake_randint(a, b):
        # Return fixed value but enforce range
        assert a == 1
        assert b == 10**6
        return 555555

    monkeypatch.setattr(randmod, 'randint', fake_randint)
    # Patch vk.messages.random as well
    monkeypatch.setattr('vk.messages.random', randmod)

    Message._send_message(session, user_id=7, message="hello")
    _, kwargs = session.calls[-1]
    # random_id as patched
    assert kwargs["random_id"] == 555555


def test_send_message_passes_correct_params_without_images(monkeypatch):
    session = DummySession()
    monkeypatch.setattr('vk.messages.Photo', DummyPhoto)
    msg = "Sample message"
    Message._send_message(session, user_id=42, message=msg)
    method, kwargs = session.calls[-1]
    assert method == "messages.send"
    assert kwargs["user_id"] == 42
    assert kwargs["message"] == msg
    assert kwargs["attachment"] is None


def test_send_message_passes_correct_params_with_images(monkeypatch):
    session = DummySession()
    monkeypatch.setattr('vk.messages.Photo', DummyPhoto)
    imgs = ["img.png"]
    Message._send_message(session, user_id=42, message=None, image_files=imgs)
    method, kwargs = session.calls[-1]
    assert method == "messages.send"
    assert kwargs["user_id"] == 42
    assert kwargs["message"] is None
    assert kwargs["attachment"] == "photo_attachment_str"


def test_set_typing_multiple_calls():
    session = DummySession()
    for uid in [1, 2, 3]:
        Message.set_typing(session, user_id=uid)
        method, kwargs = session.calls[-1]
        assert method == "messages.setActivity"
        assert kwargs["user_id"] == uid
        assert kwargs["type"] == "typing"
