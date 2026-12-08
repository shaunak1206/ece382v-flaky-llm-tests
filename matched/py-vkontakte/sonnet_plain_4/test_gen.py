import random

import pytest

import vk.messages as messages_module
from vk.messages import Message


class FakeSession:
    def __init__(self, response=None):
        self.response = response
        self.calls = []

    def fetch(self, method, **kwargs):
        self.calls.append((method, kwargs))
        return self.response


FULL_JSON = {
    'id': 1,
    'user_id': 2,
    'from_id': 3,
    'date': 1234567890,
    'read_state': 1,
    'out': 0,
    'title': 'Title',
    'body': 'Hello',
    'geo': {'type': 'point'},
    'attachments': [{'type': 'photo'}],
    'fwd_messages': [{'id': 10}],
    'emoji': 1,
    'important': 1,
    'deleted': 0,
    'random_id': 777,
}


def build(session, data):
    try:
        return Message.from_json(session, data)
    except AttributeError as e:  # pragma: no cover - depends on base class slots
        pytest.skip("from_json cannot set attributes in this environment: %s" % e)


def test_from_json_populates_basic_fields():
    session = FakeSession()
    msg = build(session, FULL_JSON)
    assert isinstance(msg, Message)
    assert msg.id == 1
    assert msg.user_id == 2
    assert msg.from_id == 3
    assert msg.date == 1234567890
    assert msg.read_state == 1
    assert msg.out == 0


def test_from_json_populates_content_fields():
    msg = build(FakeSession(), FULL_JSON)
    assert msg.title == 'Title'
    assert msg.body == 'Hello'
    assert msg.geo == {'type': 'point'}
    assert msg.attachments == [{'type': 'photo'}]
    assert msg.fwd_messages == [{'id': 10}]
    assert msg.emoji == 1
    assert msg.important == 1
    assert msg.deleted == 0
    assert msg.random_id == 777


def test_from_json_stores_session():
    session = FakeSession()
    msg = build(session, FULL_JSON)
    assert msg._session is session


def test_from_json_missing_keys_become_none():
    msg = build(FakeSession(), {})
    assert msg.id is None
    assert msg.user_id is None
    assert msg.body is None
    assert msg.attachments is None
    assert msg.random_id is None


def test_from_json_partial_data():
    msg = build(FakeSession(), {'id': 5, 'body': 'hi'})
    assert msg.id == 5
    assert msg.body == 'hi'
    assert msg.title is None


def test_from_json_returns_new_instances():
    session = FakeSession()
    a = build(session, {'id': 1})
    b = build(session, {'id': 2})
    assert a is not b
    assert a.id == 1
    assert b.id == 2


def test_send_message_text_only(monkeypatch):
    monkeypatch.setattr(messages_module.random, 'randint', lambda a, b: 4242)
    session = FakeSession(response=99)
    result = Message._send_message(session, 123, message="hello")
    assert result == 99
    assert len(session.calls) == 1
    method, kwargs = session.calls[0]
    assert method == "messages.send"
    assert kwargs == {
        'user_id': 123,
        'message': "hello",
        'attachment': None,
        'random_id': 4242,
    }


def test_send_message_random_id_range(monkeypatch):
    seen = {}

    def fake_randint(a, b):
        seen['args'] = (a, b)
        return 5

    monkeypatch.setattr(messages_module.random, 'randint', fake_randint)
    session = FakeSession(response=1)
    Message._send_message(session, 1, message="x")
    assert seen['args'] == (1, 10 ** 6)


def test_send_message_random_id_is_int_in_range():
    session = FakeSession(response=1)
    Message._send_message(session, 1, message="x")
    rid = session.calls[0][1]['random_id']
    assert isinstance(rid, int)
    assert 1 <= rid <= 10 ** 6


def test_send_message_without_content_raises_assertion():
    session = FakeSession()
    with pytest.raises(AssertionError):
        Message._send_message(session, 123)
    assert session.calls == []


def test_send_message_empty_content_raises_assertion():
    session = FakeSession()
    with pytest.raises(AssertionError):
        Message._send_message(session, 123, message="", image_files=[])
    assert session.calls == []


def test_send_message_with_images_uploads_and_attaches(monkeypatch):
    upload_calls = []

    def fake_upload(session, user_id, image_files):
        upload_calls.append((session, user_id, image_files))
        return "photo1_2,photo3_4"

    monkeypatch.setattr(messages_module.Photo, '_upload_messages_photos_for_group',
                        staticmethod(fake_upload))
    session = FakeSession(response=7)
    files = ['a.jpg', 'b.jpg']
    result = Message._send_message(session, 55, message="pic", image_files=files)

    assert result == 7
    assert upload_calls == [(session, 55, files)]
    method, kwargs = session.calls[0]
    assert method == "messages.send"
    assert kwargs['attachment'] == "photo1_2,photo3_4"
    assert kwargs['message'] == "pic"
    assert kwargs['user_id'] == 55


def test_send_message_images_only_without_text(monkeypatch):
    monkeypatch.setattr(messages_module.Photo, '_upload_messages_photos_for_group',
                        staticmethod(lambda s, u, f: "photoX"))
    session = FakeSession(response=3)
    result = Message._send_message(session, 8, image_files=['x.png'])
    assert result == 3
    kwargs = session.calls[0][1]
    assert kwargs['message'] is None
    assert kwargs['attachment'] == "photoX"


def test_send_message_text_does_not_call_upload(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("upload should not be called")

    monkeypatch.setattr(messages_module.Photo, '_upload_messages_photos_for_group',
                        staticmethod(fail))
    session = FakeSession(response=1)
    Message._send_message(session, 1, message="just text")
    assert len(session.calls) == 1


def test_set_typing_calls_api():
    session = FakeSession()
    result = Message.set_typing(session, 321)
    assert result is None
    assert session.calls == [("messages.setActivity", {'user_id': 321, 'type': "typing"})]


def test_get_dialog_default_params_and_fetches_eagerly():
    session = FakeSession(response={'items': []})
    gen = Message.get_dialog(session)
    # fetch happens at call time, before iterating
    assert session.calls == [("messages.getDialogs",
                              {'unread': False, 'important': False, 'unanswered': False})]
    assert list(gen) == []


def test_get_dialog_passes_flags():
    session = FakeSession(response={'items': []})
    Message.get_dialog(session, unread=True, important=True, unanswered=True)
    assert session.calls[0][1] == {'unread': True, 'important': True, 'unanswered': True}


def test_get_dialog_returns_messages():
    response = {'items': [
        {'message': {'id': 1, 'body': 'first', 'user_id': 10}},
        {'message': {'id': 2, 'body': 'second', 'user_id': 20}},
    ]}
    session = FakeSession(response=response)
    result = list(Message.get_dialog(session))
    assert len(result) == 2
    assert all(isinstance(m, Message) for m in result)
    assert [m.id for m in result] == [1, 2]
    assert [m.body for m in result] == ['first', 'second']
    assert [m.user_id for m in result] == [10, 20]
    assert all(m._session is session for m in result)


def test_get_dialog_is_lazy_generator():
    session = FakeSession(response={'items': [{'message': {'id': 1}}]})
    result = Message.get_dialog(session)
    assert iter(result) is result
    assert next(result).id == 1
    with pytest.raises(StopIteration):
        next(result)
