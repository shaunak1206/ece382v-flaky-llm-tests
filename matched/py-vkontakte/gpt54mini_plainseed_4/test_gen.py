import pytest

from vk.messages import Message


class DummySession:
    def __init__(self, response=None):
        self.calls = []
        self.response = response if response is not None else {}

    def fetch(self, method, **kwargs):
        self.calls.append((method, kwargs))
        return self.response


def test_from_json_sets_basic_fields_and_session():
    session = object()
    payload = {
        "id": 10,
        "user_id": 20,
        "from_id": 30,
        "date": 40,
        "read_state": 1,
        "out": 0,
        "title": "Hello",
        "body": "World",
        "geo": {"lat": 1.0, "long": 2.0},
        "attachments": ["a"],
        "fwd_messages": ["fwd"],
        "emoji": 1,
        "important": 0,
        "deleted": 0,
        "random_id": 999,
        "update_time": 12345,
    }

    message = Message.from_json(session, payload)

    assert isinstance(message, Message)
    assert message.id == 10
    assert message.user_id == 20
    assert message.from_id == 30
    assert message.date == 40
    assert message.read_state == 1
    assert message.out == 0
    assert message.title == "Hello"
    assert message.body == "World"
    assert message.geo == {"lat": 1.0, "long": 2.0}
    assert message.attachments == ["a"]
    assert message.fwd_messages == ["fwd"]
    assert message.emoji == 1
    assert message.important == 0
    assert message.deleted == 0
    assert message.random_id == 999
    assert message.update_time == 12345
    assert message._session is session


def test_from_json_uses_get_for_missing_keys_and_defaults_to_none():
    session = object()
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
    assert getattr(message, "update_time", None) is None
    assert message._session is session


def test_from_json_does_not_require_all_message_fields():
    session = object()
    payload = {"id": 1, "body": "only body"}
    message = Message.from_json(session, payload)

    assert message.id == 1
    assert message.body == "only body"
    assert message.user_id is None
    assert message.title is None
    assert message.attachments is None


def test_send_message_requires_message_or_image_files():
    session = DummySession()

    with pytest.raises(AssertionError):
        Message._send_message(session, user_id=5)


def test_send_message_with_text_only_calls_fetch_with_random_id_and_no_attachment(monkeypatch):
    session = DummySession(response=123)

    monkeypatch.setattr("vk.messages.random.randint", lambda a, b: 777)

    result = Message._send_message(session, user_id=42, message="hi")

    assert result == 123
    assert session.calls == [
        (
            "messages.send",
            {"user_id": 42, "message": "hi", "attachment": None, "random_id": 777},
        )
    ]


def test_send_message_with_images_uploads_photos_and_passes_attachment(monkeypatch):
    session = DummySession(response=321)
    uploaded = ["photo1_1", "photo2_2"]

    monkeypatch.setattr("vk.messages.random.randint", lambda a, b: 888)
    monkeypatch.setattr(
        "vk.messages.Photo._upload_messages_photos_for_group",
        lambda s, uid, files: uploaded,
    )

    result = Message._send_message(session, user_id=99, image_files=["f1.jpg", "f2.jpg"])

    assert result == 321
    assert session.calls == [
        (
            "messages.send",
            {"user_id": 99, "message": None, "attachment": uploaded, "random_id": 888},
        )
    ]


def test_send_message_with_both_text_and_images_prefers_uploaded_attachments(monkeypatch):
    session = DummySession(response=555)
    uploaded = ["photo_uploaded"]

    monkeypatch.setattr("vk.messages.random.randint", lambda a, b: 1)
    monkeypatch.setattr(
        "vk.messages.Photo._upload_messages_photos_for_group",
        lambda s, uid, files: uploaded,
    )

    result = Message._send_message(session, user_id=7, message="hello", image_files=["img.png"])

    assert result == 555
    method, kwargs = session.calls[0]
    assert method == "messages.send"
    assert kwargs["user_id"] == 7
    assert kwargs["message"] == "hello"
    assert kwargs["attachment"] == uploaded
    assert kwargs["random_id"] == 1


def test_send_message_passes_user_id_to_photo_upload(monkeypatch):
    session = DummySession(response=1)
    seen = {}

    def fake_upload(s, uid, files):
        seen["session"] = s
        seen["user_id"] = uid
        seen["files"] = files
        return ["attachment"]

    monkeypatch.setattr("vk.messages.random.randint", lambda a, b: 2)
    monkeypatch.setattr("vk.messages.Photo._upload_messages_photos_for_group", fake_upload)

    Message._send_message(session, user_id=123, image_files=["a.png"])

    assert seen["session"] is session
    assert seen["user_id"] == 123
    assert seen["files"] == ["a.png"]


def test_set_typing_calls_fetch_with_expected_method_and_parameters():
    session = DummySession()

    Message.set_typing(session, user_id=17)

    assert session.calls == [
        ("messages.setActivity", {"user_id": 17, "type": "typing"})
    ]


def test_get_dialog_calls_fetch_with_filters_and_returns_generator():
    items = [{"message": {"id": 1}}, {"message": {"id": 2}}]
    session = DummySession(response={"items": items})

    gen = Message.get_dialog(session, unread=True, important=False, unanswered=True)

    assert hasattr(gen, "__iter__")
    assert session.calls == [
        (
            "messages.getDialogs",
            {"unread": True, "important": False, "unanswered": True},
        )
    ]


def test_get_dialog_yields_message_instances_from_items(monkeypatch):
    session = DummySession(response={"items": [{"message": {"id": 1}}, {"message": {"id": 2}}]})

    def fake_from_json(cls, s, msg_json):
        msg = Message()
        msg.id = msg_json["id"]
        msg._session = s
        return msg

    monkeypatch.setattr(Message, "from_json", classmethod(fake_from_json))

    results = list(Message.get_dialog(session))

    assert [m.id for m in results] == [1, 2]
    assert all(isinstance(m, Message) for m in results)
    assert all(m._session is session for m in results)


def test_get_dialog_is_lazy_and_does_not_call_from_json_until_iterated(monkeypatch):
    session = DummySession(response={"items": [{"message": {"id": 10}}]})
    called = {"count": 0}

    def fake_from_json(cls, s, msg_json):
        called["count"] += 1
        msg = Message()
        msg.id = msg_json["id"]
        return msg

    monkeypatch.setattr(Message, "from_json", classmethod(fake_from_json))

    gen = Message.get_dialog(session)
    assert called["count"] == 0

    first = next(gen)
    assert first.id == 10
    assert called["count"] == 1


def test_get_dialog_raises_keyerror_when_items_missing():
    session = DummySession(response={"wrong_key": []})

    with pytest.raises(KeyError):
        list(Message.get_dialog(session))


def test_get_dialog_propagates_message_items_through_from_json(monkeypatch):
    session = DummySession(response={"items": [{"message": {"id": 4, "body": "x"}}]})

    seen = {}

    def fake_from_json(cls, s, msg_json):
        seen["session"] = s
        seen["payload"] = msg_json
        msg = Message()
        msg.id = msg_json["id"]
        msg.body = msg_json["body"]
        return msg

    monkeypatch.setattr(Message, "from_json", classmethod(fake_from_json))

    result = list(Message.get_dialog(session))

    assert len(result) == 1
    assert result[0].id == 4
    assert result[0].body == "x"
    assert seen["session"] is session
    assert seen["payload"] == {"id": 4, "body": "x"}
