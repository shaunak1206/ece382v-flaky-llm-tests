import types

import pytest

import vk.messages as messages_module
from vk.messages import Message
from vk.photos import Photo


class FakeSession:
    """Minimal stand-in for the API session that records fetch() calls."""

    def __init__(self, responses=None):
        self.calls = []
        self._responses = responses or {}

    def fetch(self, method, **kwargs):
        self.calls.append((method, kwargs))
        return self._responses.get(method)


@pytest.fixture
def session():
    return FakeSession()


@pytest.fixture
def full_message_json():
    return {
        'id': 42,
        'user_id': 100,
        'from_id': 200,
        'date': 1700000000,
        'read_state': 1,
        'out': 0,
        'title': 'Title',
        'body': 'Hello',
        'geo': {'type': 'point'},
        'attachments': [{'type': 'photo'}],
        'fwd_messages': [{'id': 7}],
        'emoji': True,
        'important': False,
        'deleted': 0,
        'random_id': 555,
        'update_time': 1700000100,
    }


# ---------------------------------------------------------------------------
# from_json
# ---------------------------------------------------------------------------

def test_from_json_returns_message_instance(session):
    message = Message.from_json(session, {'id': 1})
    assert isinstance(message, Message)


def test_from_json_maps_all_fields(session, full_message_json):
    message = Message.from_json(session, full_message_json)

    assert message.id == 42
    assert message.user_id == 100
    assert message.from_id == 200
    assert message.date == 1700000000
    assert message.read_state == 1
    assert message.out == 0
    assert message.title == 'Title'
    assert message.body == 'Hello'
    assert message.geo == {'type': 'point'}
    assert message.attachments == [{'type': 'photo'}]
    assert message.fwd_messages == [{'id': 7}]
    assert message.emoji is True
    assert message.important is False
    assert message.deleted == 0
    assert message.random_id == 555
    assert message.update_time == 1700000100


def test_from_json_stores_session(session):
    message = Message.from_json(session, {'id': 1})
    assert message._session is session


def test_from_json_missing_keys_become_none(session):
    message = Message.from_json(session, {})

    assert message.id is None
    assert message.user_id is None
    assert message.body is None
    assert message.attachments is None
    assert message.update_time is None


def test_from_json_ignores_unknown_keys(session):
    message = Message.from_json(session, {'id': 9, 'unknown_field': 'x'})
    assert message.id == 9
    assert not hasattr(message, 'unknown_field')


def test_from_json_creates_new_instance_each_call(session):
    first = Message.from_json(session, {'id': 1})
    second = Message.from_json(session, {'id': 2})
    assert first is not second
    assert first.id == 1
    assert second.id == 2


# ---------------------------------------------------------------------------
# _send_message
# ---------------------------------------------------------------------------

def test_send_message_requires_message_or_images(session):
    with pytest.raises(AssertionError):
        Message._send_message(session, 1)


def test_send_message_empty_string_without_images_fails(session):
    with pytest.raises(AssertionError):
        Message._send_message(session, 1, message="")


def test_send_message_text_calls_messages_send(session):
    Message._send_message(session, 5, message="hi")

    assert len(session.calls) == 1
    method, kwargs = session.calls[0]
    assert method == "messages.send"
    assert kwargs["user_id"] == 5
    assert kwargs["message"] == "hi"
    assert kwargs["attachment"] is None


def test_send_message_random_id_within_range(session):
    Message._send_message(session, 5, message="hi")

    _, kwargs = session.calls[0]
    assert 1 <= kwargs["random_id"] <= 10 ** 6


def test_send_message_uses_randint_one_to_million(session, monkeypatch):
    received = []

    def fake_randint(a, b):
        received.append((a, b))
        return 12345

    monkeypatch.setattr(messages_module.random, "randint", fake_randint)

    Message._send_message(session, 5, message="hi")

    assert received == [(1, 10 ** 6)]
    assert session.calls[0][1]["random_id"] == 12345


def test_send_message_returns_fetch_result():
    session = FakeSession(responses={"messages.send": 777})
    result = Message._send_message(session, 5, message="hi")
    assert result == 777


def test_send_message_with_images_uploads_and_attaches(session, monkeypatch):
    uploads = []

    def fake_upload(sess, user_id, image_files):
        uploads.append((sess, user_id, image_files))
        return "photo1_2"

    monkeypatch.setattr(Photo, "_upload_messages_photos_for_group", fake_upload)

    images = ["a.jpg", "b.jpg"]
    Message._send_message(session, 8, image_files=images)

    assert uploads == [(session, 8, images)]
    _, kwargs = session.calls[0]
    assert kwargs["attachment"] == "photo1_2"
    assert kwargs["message"] is None


def test_send_message_with_text_and_images(session, monkeypatch):
    monkeypatch.setattr(
        Photo, "_upload_messages_photos_for_group",
        lambda sess, user_id, image_files: "photo9_9",
    )

    Message._send_message(session, 3, message="caption", image_files=["x.png"])

    _, kwargs = session.calls[0]
    assert kwargs["message"] == "caption"
    assert kwargs["attachment"] == "photo9_9"


def test_send_message_empty_image_list_skips_upload(session, monkeypatch):
    def fail_upload(*args, **kwargs):
        raise AssertionError("upload should not be called")

    monkeypatch.setattr(Photo, "_upload_messages_photos_for_group", fail_upload)

    Message._send_message(session, 2, message="text", image_files=[])

    assert session.calls[0][1]["attachment"] is None


# ---------------------------------------------------------------------------
# set_typing
# ---------------------------------------------------------------------------

def test_set_typing_calls_set_activity(session):
    Message.set_typing(session, 11)

    assert session.calls == [
        ("messages.setActivity", {"user_id": 11, "type": "typing"})
    ]


def test_set_typing_returns_none(session):
    assert Message.set_typing(session, 11) is None


# ---------------------------------------------------------------------------
# get_dialog
# ---------------------------------------------------------------------------

def test_get_dialog_default_flags_are_false(session):
    session._responses["messages.getDialogs"] = {"items": []}

    Message.get_dialog(session)

    method, kwargs = session.calls[0]
    assert method == "messages.getDialogs"
    assert kwargs == {"unread": False, "important": False, "unanswered": False}


def test_get_dialog_passes_flags_through(session):
    session._responses["messages.getDialogs"] = {"items": []}

    Message.get_dialog(session, unread=True, important=True, unanswered=True)

    _, kwargs = session.calls[0]
    assert kwargs == {"unread": True, "important": True, "unanswered": True}


def test_get_dialog_yields_messages(session):
    session._responses["messages.getDialogs"] = {
        "items": [
            {"message": {"id": 1, "body": "first"}},
            {"message": {"id": 2, "body": "second"}},
        ]
    }

    result = list(Message.get_dialog(session))

    assert all(isinstance(m, Message) for m in result)
    assert [m.id for m in result] == [1, 2]
    assert [m.body for m in result] == ["first", "second"]


def test_get_dialog_returns_generator(session):
    session._responses["messages.getDialogs"] = {"items": []}

    result = Message.get_dialog(session)

    assert isinstance(result, types.GeneratorType)


def test_get_dialog_empty_items_yields_nothing(session):
    session._responses["messages.getDialogs"] = {"items": []}

    assert list(Message.get_dialog(session)) == []


def test_get_dialog_messages_share_session(session):
    session._responses["messages.getDialogs"] = {
        "items": [{"message": {"id": 1}}, {"message": {"id": 2}}]
    }

    for message in Message.get_dialog(session):
        assert message._session is session
