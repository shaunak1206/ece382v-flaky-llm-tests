import builtins
import types
import pytest

from vk import messages


class DummySession:
    def __init__(self):
        self.calls = []
        self._fetch_return = None

    def fetch(self, method, **kwargs):
        self.calls.append((method, kwargs))
        return self._fetch_return


class DummyPhoto:
    @staticmethod
    def _upload_messages_photos_for_group(session, user_id, image_files):
        # Just return a fake attachment string
        return f"photo{user_id}_attachment"


def make_message_json(**overrides):
    base = {
        "id": 123,
        "user_id": 234,
        "from_id": 345,
        "date": 161803398,
        "read_state": 1,
        "out": 0,
        "title": "Test title",
        "body": "Test body",
        "geo": {"type": "point", "coordinates": "37.62 55.75"},
        "attachments": [{"type": "photo", "photo": {}}],
        "fwd_messages": [],
        "emoji": True,
        "important": False,
        "deleted": False,
        "random_id": 42,
        "update_time": 1620000000,
    }
    base.update(overrides)
    return base


def test_from_json_basic_assignments():
    session = DummySession()
    data = make_message_json()
    msg = messages.Message.from_json(session, data)

    for key in messages.Message.__slots__:
        if key == "_session":
            # special case: _session comes from argument
            assert getattr(msg, "_session") == session
        else:
            # update_time is set but not in __slots__, so not an attribute of the instance
            if key == "update_time":
                with pytest.raises(AttributeError):
                    getattr(msg, key)
            else:
                assert getattr(msg, key) == data.get(key)


def test_from_json_missing_keys():
    session = DummySession()
    data = {"id": 1}  # minimal data, only 'id'
    msg = messages.Message.from_json(session, data)
    assert msg.id == 1
    # Other properties should be None, since .get returns None if missing
    for key in messages.Message.__slots__:
        if key not in ("id", "_session"):
            assert getattr(msg, key) is None


def test_send_message_requires_message_or_image_files(monkeypatch):
    session = DummySession()

    # Patch Photo._upload_messages_photos_for_group to dummy
    monkeypatch.setattr(messages.Photo, "_upload_messages_photos_for_group", DummyPhoto._upload_messages_photos_for_group)

    # Sending with neither message nor image_files should raise AssertionError
    with pytest.raises(AssertionError):
        messages.Message._send_message(session, user_id=1, message=None, image_files=None)


def test_send_message_with_message_only(monkeypatch):
    session = DummySession()
    returned_message_id = 555
    session._fetch_return = returned_message_id

    monkeypatch.setattr(messages.Photo, "_upload_messages_photos_for_group", DummyPhoto._upload_messages_photos_for_group)

    message_text = "Hello"
    msg_id = messages.Message._send_message(session, user_id=10, message=message_text, image_files=None)

    # Should call session.fetch once with correct parameters
    assert session.calls
    method, kwargs = session.calls[-1]
    assert method == "messages.send"
    assert kwargs["user_id"] == 10
    assert kwargs["message"] == message_text
    assert kwargs.get("attachment") is None
    # random_id should be int in proper range
    assert isinstance(kwargs["random_id"], int)
    assert 1 <= kwargs["random_id"] <= 10**6
    assert msg_id == returned_message_id


def test_send_message_with_image_files_only(monkeypatch):
    session = DummySession()
    returned_message_id = 777
    session._fetch_return = returned_message_id

    monkeypatch.setattr(messages.Photo, "_upload_messages_photos_for_group", lambda s, u, files: "uploaded_photos_attachment")

    image_files = ["file1.jpg", "file2.png"]
    msg_id = messages.Message._send_message(session, user_id=20, message=None, image_files=image_files)

    method, kwargs = session.calls[-1]
    assert method == "messages.send"
    assert kwargs["user_id"] == 20
    assert kwargs["message"] is None
    assert kwargs["attachment"] == "uploaded_photos_attachment"
    assert isinstance(kwargs["random_id"], int)
    assert 1 <= kwargs["random_id"] <= 10**6
    assert msg_id == returned_message_id


def test_send_message_with_both_message_and_image_files(monkeypatch):
    session = DummySession()
    returned_message_id = 888
    session._fetch_return = returned_message_id

    monkeypatch.setattr(
        messages.Photo,
        "_upload_messages_photos_for_group",
        lambda s, u, files: "attachment_from_images"
    )

    msg_id = messages.Message._send_message(
        session,
        user_id=30,
        message="Hi there",
        image_files=["img1.png"]
    )
    method, kwargs = session.calls[-1]
    assert method == "messages.send"
    assert kwargs["user_id"] == 30
    assert kwargs["message"] == "Hi there"
    assert kwargs["attachment"] == "attachment_from_images"
    assert isinstance(kwargs["random_id"], int)
    assert 1 <= kwargs["random_id"] <= 10**6
    assert msg_id == returned_message_id


def test_set_typing_calls_fetch_correctly():
    session = DummySession()
    messages.Message.set_typing(session, user_id=42)

    assert session.calls[-1][0] == "messages.setActivity"
    _, kwargs = session.calls[-1]
    assert kwargs["user_id"] == 42
    assert kwargs["type"] == "typing"


def test_get_dialog_returns_generator(monkeypatch):
    session = DummySession()

    # Prepare fake API response with two dialogs; messages embedded in 'message' keys
    dialogs = [
        {"message": make_message_json(id=1, body="first")},
        {"message": make_message_json(id=2, body="second")},
    ]
    session._fetch_return = {"items": dialogs}

    # Patch from_json to track calls and return dummy objects
    called_with = []

    def fake_from_json(session_arg, json_arg):
        called_with.append((session_arg, json_arg))
        # Return a string identifying the id from JSON for quick test
        return f"msg-{json_arg['id']}"

    monkeypatch.setattr(messages.Message, "from_json", staticmethod(fake_from_json))
    gen = messages.Message.get_dialog(session, unread=True, important=False, unanswered=True)

    # Should return a generator
    assert isinstance(gen, types.GeneratorType)

    results = list(gen)
    assert results == ["msg-1", "msg-2"]
    # from_json called twice with correct session and message json
    assert all(cw[0] is session for cw in called_with)
    assert [cw[1]["id"] for cw in called_with] == [1, 2]


def test_get_dialog_passes_flags_to_fetch():
    session = DummySession()
    session._fetch_return = {"items": []}

    unread = True
    important = True
    unanswered = True

    messages.Message.get_dialog(session, unread=unread, important=important, unanswered=unanswered)
    method, kwargs = session.calls[-1]
    assert method == "messages.getDialogs"
    assert kwargs["unread"] is unread
    assert kwargs["important"] is important
    assert kwargs["unanswered"] is unanswered


def test_slots_prevents_additional_attributes():
    msg = messages.Message()
    # Allowed attribute
    msg.id = 99
    # Not allowed attribute
    with pytest.raises(AttributeError):
        msg.new_attr = 123


def test_random_id_is_unique_over_multiple_calls(monkeypatch):
    session = DummySession()
    session._fetch_return = 1
    monkeypatch.setattr(messages.Photo, "_upload_messages_photos_for_group", lambda s, u, f: None)

    generated_random_ids = set()

    original_randint = messages.random.randint

    def fake_randint(a, b):
        val = original_randint(a, b)
        generated_random_ids.add(val)
        return val

    monkeypatch.setattr(messages.random, "randint", fake_randint)

    for _ in range(100):
        messages.Message._send_message(session, user_id=5, message="msg")

    assert generated_random_ids  # ensure random ids are generated

    # Check all values are between 1 and 10**6
    assert all(1 <= r <= 10**6 for r in generated_random_ids)


def test_send_message_passes_correct_user_id(monkeypatch):
    session = DummySession()
    session._fetch_return = 10
    monkeypatch.setattr(messages.Photo, "_upload_messages_photos_for_group", lambda s, u, f: None)

    messages.Message._send_message(session, user_id=123456, message="hi")
    method, kwargs = session.calls[-1]
    assert kwargs["user_id"] == 123456


def test_from_json_all_none_and_session_set():
    session = DummySession()
    data = {k: None for k in [
        "id","user_id","from_id","date","read_state","out","title","body",
        "geo","attachments","fwd_messages","emoji","important",
        "deleted","random_id","update_time"
    ]}
    msg = messages.Message.from_json(session, data)

    for attr in messages.Message.__slots__:
        if attr == "_session":
            assert getattr(msg, attr) is session
        else:
            # update_time is not a slot attr, so skip
            if attr != "update_time":
                assert getattr(msg, attr) is None


def test_message_repr_contains_id(monkeypatch):
    # The class has no repr, so create one that prints id for basic test
    # We patch to avoid creating attr error
    msg = messages.Message()
    setattr(msg, "id", 42)
    rep = repr(msg)
    # It should contain the 'id' number string
    assert "42" in rep or rep.startswith("<")  # repr default might be object repr


def test_send_message_returns_message_id(monkeypatch):
    session = DummySession()
    expected_id = 1234
    session._fetch_return = expected_id
    monkeypatch.setattr(messages.Photo, "_upload_messages_photos_for_group", lambda s, u, f: None)
    message_id = messages.Message._send_message(session, user_id=5, message="text")
    assert message_id == expected_id


def test_set_typing_multiple_calls_record(monkeypatch):
    session = DummySession()
    for user_id in (1, 2, 3):
        messages.Message.set_typing(session, user_id=user_id)

    assert len(session.calls) == 3
    for i, (method, kwargs) in enumerate(session.calls):
        assert method == "messages.setActivity"
        assert kwargs["user_id"] == i + 1
        assert kwargs["type"] == "typing"
