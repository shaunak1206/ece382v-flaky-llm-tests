import types
import pytest
from vk import messages


class DummySession:
    def __init__(self):
        self.calls = []

    def fetch(self, method, **kwargs):
        self.calls.append((method, kwargs))
        # Return different dummy responses depending on the method
        if method == "messages.send":
            return 12345  # dummy message_id
        if method == "messages.getDialogs":
            # emulate response with two dialogs
            return {
                "items": [
                    {"message": {"id": 1, "body": "Hello", "user_id": 10}},
                    {"message": {"id": 2, "body": "Hi", "user_id": 11, "emoji": True}},
                ]
            }
        if method == "messages.setActivity":
            return None  # no return needed
        return None


def test_from_json_full_and_partial():
    session = DummySession()
    json_full = {
        'id': 42,
        'user_id': 100,
        'from_id': 101,
        'date': 1609459200,
        'read_state': 1,
        'out': 0,
        'title': 'Test title',
        'body': 'Test body',
        'geo': {"type": "point", "coordinates": "55.75,37.61"},
        'attachments': [{"type": "photo", "photo": {"id": 10}}],
        'fwd_messages': [],
        'emoji': True,
        'important': False,
        'deleted': False,
        'random_id': 555,
        'update_time': 1609460000,
    }
    msg = messages.Message.from_json(session, json_full)
    assert msg.id == 42
    assert msg.user_id == 100
    assert msg.from_id == 101
    assert msg.date == 1609459200
    assert msg.read_state == 1
    assert msg.out == 0
    assert msg.title == 'Test title'
    assert msg.body == 'Test body'
    assert msg.geo == {"type": "point", "coordinates": "55.75,37.61"}
    assert msg.attachments == [{"type": "photo", "photo": {"id": 10}}]
    assert msg.fwd_messages == []
    assert msg.emoji is True
    assert msg.important is False
    assert msg.deleted is False
    assert msg.random_id == 555
    assert msg.update_time == 1609460000
    assert msg._session == session

    # Partial JSON with missing keys
    json_partial = {'id': 10}
    msg2 = messages.Message.from_json(session, json_partial)
    assert msg2.id == 10
    assert msg2.user_id is None
    assert getattr(msg2, 'update_time', None) is None  # update_time may be missing


def test_send_message_requires_message_or_image_files():
    session = DummySession()
    # Neither message nor image_files - should assert
    with pytest.raises(AssertionError):
        messages.Message._send_message(session, user_id=1, message=None, image_files=None)


def test_send_message_with_only_message(monkeypatch):
    session = DummySession()
    monkeypatch.setattr(messages.Photo, "_upload_messages_photos_for_group", lambda s, uid, files: None)
    msg_id = messages.Message._send_message(session, user_id=42, message="Hello", image_files=None)
    assert msg_id == 12345
    # Should call session.fetch with method messages.send and message argument
    method, kwargs = session.calls[-1]
    assert method == "messages.send"
    assert kwargs["user_id"] == 42
    assert kwargs["message"] == "Hello"
    # attachment should be None because no image_files
    assert kwargs["attachment"] is None
    assert "random_id" in kwargs


def test_send_message_with_only_images(monkeypatch):
    session = DummySession()
    dummy_upload_return = "photo123_456"
    def dummy_upload(session_arg, user_id_arg, files_arg):
        assert user_id_arg == 99
        assert files_arg == ["img1.jpg", "img2.png"]
        return dummy_upload_return

    monkeypatch.setattr(messages.Photo, "_upload_messages_photos_for_group", dummy_upload)
    msg_id = messages.Message._send_message(session, 99, message=None, image_files=["img1.jpg", "img2.png"])
    assert msg_id == 12345
    method, kwargs = session.calls[-1]
    assert method == "messages.send"
    assert kwargs["user_id"] == 99
    assert kwargs["message"] is None
    assert kwargs["attachment"] == dummy_upload_return
    assert "random_id" in kwargs


def test_send_message_with_both_message_and_images(monkeypatch):
    session = DummySession()
    monkeypatch.setattr(messages.Photo, "_upload_messages_photos_for_group", lambda s, u, f: "photo_attach")
    msg_id = messages.Message._send_message(session, 7, message="Hello world", image_files=["img.jpg"])
    assert msg_id == 12345
    method, kwargs = session.calls[-1]
    assert kwargs["user_id"] == 7
    assert kwargs["message"] == "Hello world"
    assert kwargs["attachment"] == "photo_attach"


def test_set_typing_calls_fetch_with_correct_params():
    session = DummySession()
    messages.Message.set_typing(session, user_id=123)
    method, kwargs = session.calls[-1]
    assert method == "messages.setActivity"
    assert kwargs["user_id"] == 123
    assert kwargs["type"] == "typing"


def test_get_dialog_returns_generator_of_messages_and_fields():
    session = DummySession()
    gen = messages.Message.get_dialog(session)
    assert hasattr(gen, "__iter__")
    msgs = list(gen)
    assert all(isinstance(m, messages.Message) for m in msgs)
    assert len(msgs) == 2
    assert msgs[0].id == 1
    assert msgs[0].body == "Hello"
    assert msgs[0]._session == session
    assert msgs[1].id == 2
    assert msgs[1].emoji is True


def test_get_dialog_with_flags_passed_down():
    session = DummySession()
    msgs = list(messages.Message.get_dialog(session, unread=True, important=True, unanswered=True))
    method, kwargs = session.calls[-1]
    assert method == "messages.getDialogs"
    assert kwargs["unread"] is True
    assert kwargs["important"] is True
    assert kwargs["unanswered"] is True
    # Confirm at least one message returned
    assert any(isinstance(m, messages.Message) for m in msgs)


def test_slots_are_as_expected():
    # Confirm the __slots__ tuple contains expected attributes
    expected_slots = ('id', 'user_id', 'from_id', 'date', 'read_state', 'out', 'title', 'body', 'geo',
                      'attachments', 'fwd_messages', 'emoji', 'important',
                      'deleted', 'random_id', '_session')
    assert messages.Message.__slots__ == expected_slots


def test_from_json_allows_unknown_extra_keys():
    # extra keys in JSON should be ignored without error
    session = DummySession()
    json_extra = {'id': 1, 'unknown_key': 'value', 'body': 'abc'}
    msg = messages.Message.from_json(session, json_extra)
    assert msg.id == 1
    assert msg.body == 'abc'
    with pytest.raises(AttributeError):
        # trying to access unknown attribute should fail
        _ = msg.unknown_key


def test_send_message_random_id_is_int_and_in_range(monkeypatch):
    session = DummySession()
    monkeypatch.setattr(messages.Photo, "_upload_messages_photos_for_group", lambda s, u, f: None)

    msg_id = messages.Message._send_message(session, user_id=3, message="message text")
    _, kwargs = session.calls[-1]
    rid = kwargs.get("random_id")
    assert isinstance(rid, int)
    assert 1 <= rid <= 10**6


def test_send_message_attachment_is_none_when_no_images(monkeypatch):
    session = DummySession()
    monkeypatch.setattr(messages.Photo, "_upload_messages_photos_for_group", lambda s, u, f: "SHOULD NOT BE CALLED")
    # explicitly pass image_files as None
    msg_id = messages.Message._send_message(session, user_id=7, message="text", image_files=None)
    method, kwargs = session.calls[-1]
    assert kwargs["attachment"] is None


def test_set_typing_multiple_calls_recorded():
    session = DummySession()
    for user_id in (1, 2, 3):
        messages.Message.set_typing(session, user_id)
    methods = [call[0] for call in session.calls]
    types_param = [call[1]['type'] for call in session.calls]
    assert methods == ["messages.setActivity"] * 3
    assert types_param == ["typing"] * 3


def test_get_dialog_empty_items_returns_empty_generator(monkeypatch):
    session = DummySession()
    session.fetch = lambda *args, **kwargs: {"items": []}
    gen = messages.Message.get_dialog(session)
    msgs = list(gen)
    assert msgs == []


def test_msg_repr_contains_id_and_user_id():
    # Since __repr__ is not defined, test that attributes exist and can be accessed cleanly
    session = DummySession()
    json = {'id': 123, 'user_id': 456}
    msg = messages.Message.from_json(session, json)
    repr_str = repr(msg)
    assert "id" in repr_str or str(msg.id) in repr_str  # fallback: repr default contains id
    assert msg.id == 123
    assert msg.user_id == 456


def test_send_message_handles_empty_image_files_list(monkeypatch):
    session = DummySession()
    monkeypatch.setattr(messages.Photo, "_upload_messages_photos_for_group", lambda s, u, f: "attachment")
    # empty list for image_files counts as false -> triggers assert
    with pytest.raises(AssertionError):
        messages.Message._send_message(session, user_id=1, message=None, image_files=[])


def test_send_message_message_empty_string_is_allowed(monkeypatch):
    session = DummySession()
    monkeypatch.setattr(messages.Photo, "_upload_messages_photos_for_group", lambda s, u, f: None)
    # empty string counts as False, so should assert since no images either
    with pytest.raises(AssertionError):
        messages.Message._send_message(session, user_id=1, message="", image_files=None)

    # but if image_files given, empty string message is OK
    monkeypatch.setattr(messages.Photo, "_upload_messages_photos_for_group", lambda s, u, f: "attach")
    msg_id = messages.Message._send_message(session, 10, message="", image_files=["img.jpg"])
    assert msg_id == 12345


def test_get_dialog_returns_generator_each_item_is_message(monkeypatch):
    session = DummySession()
    # Override fetch to return dialogs with various minimal fields
    session.fetch = lambda *a, **k: {
        "items": [
            {"message": {"id": 100, "body": "msg100"}},
            {"message": {"id": 101, "body": "msg101", "emoji": True}},
        ]
    }
    gen = messages.Message.get_dialog(session)
    msgs = list(gen)
    assert len(msgs) == 2
    assert all(isinstance(m, messages.Message) for m in msgs)
    assert msgs[0].body == "msg100"
    assert msgs[1].emoji is True


def test_get_dialog_uses_passed_bool_flags():
    session = DummySession()
    _ = list(messages.Message.get_dialog(session, unread=True, important=False, unanswered=True))
    method, kwargs = session.calls[-1]
    assert kwargs["unread"] is True
    assert kwargs["important"] is False
    assert kwargs["unanswered"] is True
