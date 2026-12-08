import os
import types

import pytest

from ext_pylib.files import node as node_mod
from ext_pylib.files.node import Node


def make_file(tmp_path, name='f.txt', mode=0o644):
    """Creates a real file under tmp_path with a known mode and returns its path string."""
    path = tmp_path / name
    with open(str(path), 'w') as handle:
        handle.write('data')
    os.chmod(str(path), mode)
    return str(path)


@pytest.fixture
def fake_users(monkeypatch):
    """Replaces user/group lookups so tests don't depend on the host system."""
    known_users = {'alice': 1001, 'nobody': 65534}
    known_groups = {'staff': 50, 'nogroup': 65534}

    def fake_getpwnam(name):
        if name not in known_users:
            raise KeyError(name)
        return types.SimpleNamespace(pw_name=name, pw_uid=known_users[name])

    def fake_getgrnam(name):
        if name not in known_groups:
            raise KeyError(name)
        return types.SimpleNamespace(gr_name=name, gr_gid=known_groups[name])

    monkeypatch.setattr(node_mod.pwd, 'getpwnam', fake_getpwnam)
    monkeypatch.setattr(node_mod.grp, 'getgrnam', fake_getgrnam)
    monkeypatch.setattr(node_mod, 'get_current_username', lambda: 'alice')
    monkeypatch.setattr(node_mod, 'get_current_groupname', lambda: 'staff')
    return known_users, known_groups


def test_init_without_path_is_stub_and_str_reports_it():
    stub = Node()
    assert stub.path is None
    assert str(stub) == '<files.Node:stub>'
    assert str(Node({'path': '/x'})) == '/x'


def test_init_cleans_repeated_slashes():
    assert Node({'path': '/a//b///c'}).path == '/a/b/c'


@pytest.mark.parametrize('bad_path', ['', '/tmp/bad*name'])
def test_path_setter_rejects_invalid_paths(bad_path):
    with pytest.raises(ValueError):
        Node({'path': bad_path})


def test_add_and_radd_concatenate_with_path():
    node = Node({'path': '/x/'})
    assert node + 'y' == '/x/y'
    assert 'pre' + node == 'pre/x/'


def test_perms_accepts_valid_range_and_rejects_out_of_range():
    assert Node({'perms': 0o755}).perms == 0o755
    assert Node({'perms': 511}).perms == 511
    # A falsy value such as 0 is treated as "unset" by the setter.
    assert Node({'perms': 0}).perms is None
    with pytest.raises(ValueError):
        Node({'perms': 512})


def test_perms_non_numeric_raises_value_error():
    with pytest.raises(ValueError):
        Node({'perms': 'abc'})


def test_perms_as_string_formats_octal():
    assert Node({'perms': 0o600}).perms_as_string() == '0o600'
    assert Node({'perms': 0o600}).perms_as_string(0o644) == '0o644'
    assert Node().perms_as_string() == 'None'


def test_name_returns_last_path_element():
    assert Node({'path': '/a/b/c/'}).name == 'c'
    assert Node({'path': '/a/b/c'}).name == 'c'
    assert Node().name is None


@pytest.mark.parametrize(
    'path, expected_parent',
    [
        ('/a/b/c', '/a/b/'),
        ('/a/b/c/', '/a/b/'),
        ('foo', 'foo/..'),
        ('/', None),
    ],
)
def test_parent_node_paths(path, expected_parent):
    parent = Node({'path': path}).parent_node
    if expected_parent is None:
        assert parent is None
    else:
        assert isinstance(parent, Node)
        assert parent.path == expected_parent


def test_parent_node_of_stub_is_none():
    assert Node().parent_node is None


def test_get_atts_returns_dict(fake_users):
    node = Node({'path': '/x', 'perms': 0o640, 'owner': 'alice', 'group': 'staff'})
    assert node.get_atts() == {
        'path': '/x',
        'perms': 0o640,
        'owner': 'alice',
        'group': 'staff',
    }


def test_get_atts_string_form_is_exact(fake_users):
    node = Node({'path': '/x', 'perms': 0o640, 'owner': 'alice', 'group': 'staff'})
    assert node.get_atts(string=True) == (
        "{'path' : '/x', 'perms' : 0o640, 'owner' : 'alice', 'group' : 'staff'}"
    )


def test_owner_none_defaults_to_current_user(fake_users):
    assert Node({'path': '/x', 'owner': None}).owner == 'alice'


@pytest.mark.parametrize('attr', ['owner', 'group'])
def test_invalid_owner_or_group_raises_keyerror(fake_users, attr):
    with pytest.raises(KeyError):
        Node({attr: 'ghost'})


def test_create_and_remove_are_abstract():
    with pytest.raises(NotImplementedError):
        Node.create()
    with pytest.raises(NotImplementedError):
        Node.remove()


def test_exists_reflects_disk_state(tmp_path):
    assert Node().exists() is False
    existing = make_file(tmp_path)
    assert Node({'path': existing}).exists() is True
    missing = str(tmp_path / 'missing.txt')
    assert Node({'path': missing}).exists() is False


def test_actual_perms_reads_permissions_from_disk(tmp_path):
    path = make_file(tmp_path, mode=0o640)
    assert Node({'path': path}).actual_perms == 0o640


def test_chmod_applies_permissions(tmp_path):
    path = make_file(tmp_path, mode=0o644)
    result = Node({'path': path}).chmod(0o600)
    assert result is True
    assert os.stat(path).st_mode & 0o777 == 0o600


def test_chmod_on_missing_path_raises_ioerror(tmp_path):
    node = Node({'path': str(tmp_path / 'nope.txt')})
    with pytest.raises(IOError):
        node.chmod(0o600)


def test_chown_calls_os_chown_with_resolved_ids(tmp_path, fake_users, monkeypatch):
    path = make_file(tmp_path)
    calls = []
    monkeypatch.setattr(node_mod.os, 'chown', lambda p, uid, gid: calls.append((p, uid, gid)))
    node = Node({'path': path, 'owner': 'alice', 'group': 'staff'})
    assert node.chown() is True
    assert calls == [(path, 1001, 50)]


def test_chown_failure_returns_false(tmp_path, fake_users, monkeypatch):
    path = make_file(tmp_path)

    def failing_chown(p, uid, gid):
        raise PermissionError('denied')

    monkeypatch.setattr(node_mod.os, 'chown', failing_chown)
    node = Node({'path': path, 'owner': 'alice', 'group': 'staff'})
    assert node.chown() is False


def test_verify_matching_perms_returns_true(tmp_path):
    path = make_file(tmp_path, mode=0o600)
    assert Node({'path': path, 'perms': 0o600}).verify() is True


def test_verify_mismatched_perms_without_repair_returns_false(tmp_path):
    path = make_file(tmp_path, mode=0o600)
    assert Node({'path': path, 'perms': 0o644}).verify() is False


class CreatingNode(Node):
    """Node subclass whose create() actually makes the file, for repair tests."""

    def create(self, *args, **kwargs):
        with open(self.path, 'w') as handle:
            handle.write('')


def test_repair_creates_missing_node_via_subclass(tmp_path):
    target = str(tmp_path / 'new.txt')
    node = CreatingNode({'path': target})
    assert node.repair() is True
    assert os.path.exists(target)


def test_stub_methods_are_noops_returning_true():
    stub = Node()
    assert stub.chmod() is True
    assert stub.chown() is True
    assert stub.verify() is True
