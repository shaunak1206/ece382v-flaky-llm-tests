import types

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
    'date': 1500000000,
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
    'random_id': 42,
    'update_time': 1500000001,
}


def test_from_json_returns_message_instance():
    session = FakeSession()
    msg = Message.from_json(session, dict(FULL_JSON))
    assert isinstance(msg, Message)


def test_from_json_basic_fields():
    msg = Message.from_json(FakeSession(), dict(FULL_JSON))
    assert msg.id == 1
    assert msg.user_id == 2
    assert msg.from_id == 3
    assert msg.date == 1500000000
    assert msg.read_state == 1
    assert msg.out == 0


def test_from_json_text_fields():
    msg = Message.from_json(FakeSession(), dict(FULL_JSON))
    assert msg.title == 'Title'
    assert msg.body == 'Hello'


def test_from_json_complex_fields():
    msg = Message.from_json(FakeSession(), dict(FULL_JSON))
    assert msg.geo == {'type': 'point'}
    assert msg.attachments == [{'type': 'photo'}]
    assert msg.fwd_messages == [{'id': 10}]


def test_from_json_flag_fields():
    msg = Message.from_json(FakeSession(), dict(FULL_JSON))
    assert msg.emoji == 1
    assert msg.important == 1
    assert msg.deleted == 0
    assert msg.random_id == 42


def test_from_json_update_time():
    msg = Message.from_json(FakeSession(), dict(FULL_JSON))
    assert msg.update_time == 1500000001


def test_from_json_stores_session():
    session = FakeSession()
    msg = Message.from_json(session, dict(FULL_JSON))
    assert msg._session is session


def test_from_json_missing_keys_are_none():
    msg = Message.from_json(FakeSession(), {'id': 5})
    assert msg.id == 5
    for name in ('user_id', 'from_id', 'date', 'read_state', 'out', 'title',
                 'body', 'geo', 'attachments', 'fwd_messages', 'emoji',
                 'important', 'deleted', 'random_id', 'update_time'):
        assert getattr(msg, name) is None


def test_from_json_empty_dict():
    msg = Message.from_json(FakeSession(), {})
    assert msg.id is None
    assert msg.body is None


def test_send_message_text_only(monkeypatch):
    monkeypatch.setattr(messages_module.random, 'randint', lambda a, b: 777)
    session = FakeSession(response=123)
    result = Message._send_message(session, 55, message='hi')
    assert result == 123
    assert session.calls == [(
        'messages.send',
        {'user_id': 55, 'message': 'hi', 'attachment': None, 'random_id': 777},
    )]


def test_send_message_random_id_range(monkeypatch):
    captured = {}

    def fake_randint(a, b):
        captured['args'] = (a, b)
        return 5

    monkeypatch.setattr(messages_module.random, 'randint', fake_randint)
    session = FakeSession(response=1)
    Message._send_message(session, 1, message='x')
    assert captured['args'] == (1, 10 ** 6)


def test_send_message_with_images_uploads_and_attaches(monkeypatch):
    upload_calls = []

    def fake_upload(session, user_id, image_files):
        upload_calls.append((session, user_id, image_files))
        return 'photo1_2,photo3_4'

    monkeypatch.setattr(messages_module.Photo, '_upload_messages_photos_for_group',
                        staticmethod(fake_upload))
    session = FakeSession(response=9)
    files = ['a.jpg', 'b.jpg']
    result = Message._send_message(session, 7, message='pics', image_files=files)

    assert result == 9
    assert upload_calls == [(session, 7, files)]
    method, kwargs = session.calls[0]
    assert method == 'messages.send'
    assert kwargs['attachment'] == 'photo1_2,photo3_4'
    assert kwargs['message'] == 'pics'
    assert kwargs['user_id'] == 7


def test_send_message_images_without_text(monkeypatch):
    monkeypatch.setattr(messages_module.Photo, '_upload_messages_photos_for_group',
                        staticmethod(lambda s, u, f: 'att'))
    session = FakeSession(response=3)
    Message._send_message(session, 7, image_files=['a.jpg'])
    _, kwargs = session.calls[0]
    assert kwargs['message'] is None
    assert kwargs['attachment'] == 'att'


def test_send_message_requires_content():
    session = FakeSession()
    with pytest.raises(AssertionError):
        Message._send_message(session, 1)
    assert session.calls == []


def test_send_message_does_not_upload_without_images(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError('should not be called')

    monkeypatch.setattr(messages_module.Photo, '_upload_messages_photos_for_group',
                        staticmethod(boom))
    session = FakeSession(response=1)
    Message._send_message(session, 1, message='text', image_files=[])
    assert session.calls[0][1]['attachment'] is None


def test_set_typing_calls_api():
    session = FakeSession()
    result = Message.set_typing(session, 99)
    assert result is None
    assert session.calls == [
        ('messages.setActivity', {'user_id': 99, 'type': 'typing'})
    ]


def test_get_dialog_default_params():
    session = FakeSession(response={'items': []})
    list(Message.get_dialog(session))
    assert session.calls == [(
        'messages.getDialogs',
        {'unread': False, 'important': False, 'unanswered': False},
    )]


def test_get_dialog_custom_params():
    session = FakeSession(response={'items': []})
    list(Message.get_dialog(session, unread=True, important=True, unanswered=True))
    _, kwargs = session.calls[0]
    assert kwargs == {'unread': True, 'important': True, 'unanswered': True}


def test_get_dialog_returns_messages_generator():
    response = {'items': [
        {'message': {'id': 1, 'body': 'one'}},
        {'message': {'id': 2, 'body': 'two'}},
    ]}
    session = FakeSession(response=response)
    result = Message.get_dialog(session)
    assert isinstance(result, types.GeneratorType)
    msgs = list(result)
    assert [m.id for m in msgs] == [1, 2]
    assert [m.body for m in msgs] == ['one', 'two']
    assert all(isinstance(m, Message) for m in msgs)
    assert all(m._session is session for m in msgs)


def test_get_dialog_empty():
    session = FakeSession(response={'items': []})
    assert list(Message.get_dialog(session)) == []
