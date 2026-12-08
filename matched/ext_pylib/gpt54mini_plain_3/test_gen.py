import os
import types

import pytest

from ext_pylib.files.node import Node


class DummyStat:
    def __init__(self, mode=0, uid=0, gid=0):
        self.st_mode = mode
        self.st_uid = uid
        self.st_gid = gid


@pytest.fixture
def node():
    return Node({'path': '/tmp/example.txt', 'perms': 0o644, 'owner': 'alice', 'group': 'staff'})


def test_init_stub_sets_path_none_when_missing():
    n = Node({})
    assert n.path is None
    assert str(n) == '<files.Node:stub>'


def test_str_and_repr_for_normal_node(node):
    assert str(node) == '/tmp/example.txt'
    assert repr(node) == "Node({'path' : '/tmp/example.txt', 'perms' : 0o644, 'owner' : 'alice', 'group' : 'staff'})"


def test_add_and_radd_use_stringified_path(node):
    assert node + '.bak' == '/tmp/example.txt.bak'
    assert 'prefix:' + node == 'prefix:/tmp/example.txt'


def test_get_atts_dict_and_string(node):
    atts = node.get_atts()
    assert atts == {
        'path': '/tmp/example.txt',
        'perms': 0o644,
        'owner': 'alice',
        'group': 'staff',
    }

    s = node.get_atts(string=True)
    assert "'path' : '/tmp/example.txt'" in s
    assert "'perms' : 0o644" in s
    assert "'owner' : 'alice'" in s
    assert "'group' : 'staff'" in s


def test_path_setter_normalizes_double_slashes():
    n = Node({'path': '/tmp//dir///file.txt'})
    assert n.path == '/tmp/dir/file.txt'


def test_path_setter_rejects_empty_and_invalid_chars():
    n = Node()
    with pytest.raises(ValueError):
        n.path = ''
    with pytest.raises(ValueError):
        n.path = '/tmp/bad$name'


def test_name_property_handles_trailing_slash_and_none():
    assert Node({'path': '/tmp/dir/file.txt'}).name == 'file.txt'
    assert Node({'path': '/tmp/dir/'}).name == 'dir'
    assert Node({}).name is None


def test_parent_node_returns_none_for_root_and_builds_parent():
    assert Node({'path': '/'}).parent_node is None
    assert Node({'path': '/tmp/dir/file.txt'}).parent_node.path == '/tmp/dir/'
    assert Node({'path': 'relative/path.txt'}).parent_node.path == 'relative/'


def test_perms_setter_accepts_int_and_string_and_none():
    n = Node()
    n.perms = None
    assert n.perms is None

    n.perms = '420'
    assert n.perms == 420

    n.perms = 0o755
    assert n.perms == 0o755
    assert n.perms_as_string() == '0o755'
    assert n.perms_as_string(0o700) == '0o700'


def test_perms_setter_rejects_invalid_values():
    n = Node()
    with pytest.raises(ValueError):
        n.perms = 'not-an-int'
    with pytest.raises(ValueError):
        n.perms = 0o1000


def test_owner_setter_uses_current_username_and_validates(monkeypatch):
    calls = []

    def fake_getpwnam(name):
        calls.append(name)
        if name != 'alice':
            raise KeyError(name)
        return types.SimpleNamespace(pw_uid=123)

    monkeypatch.setattr('ext_pylib.files.node.get_current_username', lambda: 'current-user')
    monkeypatch.setattr('ext_pylib.files.node.pwd.getpwnam', fake_getpwnam)

    n = Node({'path': '/tmp/x'})
    n.owner = None
    assert n.owner == 'current-user'

    n.owner = 'alice'
    assert n.owner == 'alice'
    assert calls == ['alice']

    with pytest.raises(KeyError):
        n.owner = 'bob'


def test_group_setter_uses_current_group_and_validates(monkeypatch):
    calls = []

    def fake_getgrnam(name):
        calls.append(name)
        if name != 'staff':
            raise KeyError(name)
        return types.SimpleNamespace(gr_gid=456)

    monkeypatch.setattr('ext_pylib.files.node.get_current_groupname', lambda: 'current-group')
    monkeypatch.setattr('ext_pylib.files.node.grp.getgrnam', fake_getgrnam)

    n = Node({'path': '/tmp/x'})
    n.group = None
    assert n.group == 'current-group'

    n.group = 'staff'
    assert n.group == 'staff'
    assert calls == ['staff']

    with pytest.raises(KeyError):
        n.group = 'nogroupish'


def test_exists_returns_false_for_stub_and_uses_os_path_exists(monkeypatch):
    n = Node({})
    assert n.exists() is False

    monkeypatch.setattr(os.path, 'exists', lambda path: path == '/tmp/exists')
    assert Node({'path': '/tmp/exists'}).exists() is True
    assert Node({'path': '/tmp/missing'}).exists() is False


def test_chmod_no_path_returns_true_and_missing_path_raises(monkeypatch):
    assert Node({}).chmod() is True

    monkeypatch.setattr('ext_pylib.files.node.os.path.exists', lambda p: False)
    with pytest.raises(IOError):
        Node({'path': '/tmp/missing'}).chmod()


def test_chmod_calls_os_chmod_and_uses_perms_from_node(monkeypatch):
    calls = []

    monkeypatch.setattr('ext_pylib.files.node.os.path.exists', lambda p: True)
    monkeypatch.setattr('ext_pylib.files.node.os.chmod', lambda path, perms: calls.append((path, perms)))

    n = Node({'path': '/tmp/file', 'perms': 0o600})
    assert n.chmod() is True
    assert calls == [('/tmp/file', 0o600)]


def test_chown_uses_current_owner_and_group_and_calls_os_chown(monkeypatch):
    calls = []

    monkeypatch.setattr('ext_pylib.files.node.os.path.exists', lambda p: True)
    monkeypatch.setattr('ext_pylib.files.node.get_current_username', lambda: 'alice')
    monkeypatch.setattr('ext_pylib.files.node.get_current_groupname', lambda: 'staff')
    monkeypatch.setattr('ext_pylib.files.node.pwd.getpwnam', lambda name: types.SimpleNamespace(pw_uid=10))
    monkeypatch.setattr('ext_pylib.files.node.grp.getgrnam', lambda name: types.SimpleNamespace(gr_gid=20))
    monkeypatch.setattr('ext_pylib.files.node.os.chown', lambda path, uid, gid: calls.append((path, uid, gid)))

    n = Node({'path': '/tmp/file'})
    assert n.chown() is True
    assert calls == [('/tmp/file', 10, 20)]


def test_chown_uses_nogroup_for_nobody_owner(monkeypatch):
    calls = []

    monkeypatch.setattr('ext_pylib.files.node.os.path.exists', lambda p: True)
    monkeypatch.setattr('ext_pylib.files.node.pwd.getpwnam', lambda name: types.SimpleNamespace(pw_uid=99))
    monkeypatch.setattr('ext_pylib.files.node.grp.getgrnam', lambda name: types.SimpleNamespace(gr_gid=77))
    monkeypatch.setattr('ext_pylib.files.node.os.chown', lambda path, uid, gid: calls.append((path, uid, gid)))

    n = Node({'path': '/tmp/file', 'owner': 'nobody'})
    assert n.chown() is True
    assert calls == [('/tmp/file', 99, 77)]


def test_verify_returns_true_for_stub_and_false_for_missing_without_repair(monkeypatch):
    assert Node({}).verify() is True

    monkeypatch.setattr('ext_pylib.files.node.os.path.exists', lambda p: False)
    n = Node({'path': '/tmp/missing'})
    assert n.verify(repair=False) is False


def test_verify_repairs_missing_file_by_calling_create_and_rechecking(monkeypatch):
    calls = {'exists': 0, 'create': 0}

    def fake_exists(path):
        calls['exists'] += 1
        return calls['exists'] > 1

    monkeypatch.setattr('ext_pylib.files.node.os.path.exists', fake_exists)

    n = Node({'path': '/tmp/missing', 'perms': None, 'owner': None, 'group': None})

    def fake_create():
        calls['create'] += 1
        return True

    n.create = fake_create
    assert n.verify(repair=True) is True
    assert calls['create'] == 1


def test_verify_repairs_permissions_by_calling_chmod(monkeypatch):
    monkeypatch.setattr('ext_pylib.files.node.os.path.exists', lambda p: True)
    monkeypatch.setattr('ext_pylib.files.node.os.stat', lambda p: DummyStat(mode=0o644, uid=0, gid=0))
    monkeypatch.setattr('ext_pylib.files.node.pwd.getpwuid', lambda uid: types.SimpleNamespace(pw_name='alice'))
    monkeypatch.setattr('ext_pylib.files.node.grp.getgrgid', lambda gid: types.SimpleNamespace(gr_name='staff'))

    n = Node({'path': '/tmp/file', 'perms': 0o600, 'owner': 'alice', 'group': 'staff'})

    called = {'chmod': 0, 'verify': 0}

    def fake_chmod(perms=None):
        called['chmod'] += 1
        assert perms is None
        n._perms = 0o644
        return True

    def fake_verify(repair=False):
        called['verify'] += 1
        if called['verify'] == 1:
            return Node.verify(n, repair)
        return True

    n.chmod = fake_chmod
    n.verify = types.MethodType(fake_verify, n)

    assert Node.verify(n, repair=True) is True
    assert called['chmod'] == 1
