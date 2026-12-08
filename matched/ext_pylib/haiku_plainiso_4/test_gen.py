import os
import pwd
import grp
from types import SimpleNamespace

import pytest

import ext_pylib.files.node as node_module
from ext_pylib.files.node import Node


def test_init_without_attributes_creates_stub():
    node = Node()
    assert node.path is None
    assert node.perms is None
    assert node.owner is None
    assert node.group is None
    assert str(node) == '<files.Node:stub>'
    assert node.exists() is False


def test_path_none_is_allowed_and_stub_is_created():
    node = Node({'path': None})
    assert node.path is None
    assert str(node) == '<files.Node:stub>'


def test_path_empty_string_raises_value_error():
    with pytest.raises(ValueError):
        Node({'path': ''})


def test_path_with_invalid_character_raises_value_error():
    with pytest.raises(ValueError):
        Node({'path': '/tmp/bad*name'})


def test_path_collapses_repeated_slashes():
    node = Node({'path': '/a//b///c'})
    assert node.path == '/a/b/c'


def test_str_returns_path_when_set():
    node = Node({'path': '/the/path/'})
    assert str(node) == '/the/path/'


def test_add_and_radd_concatenate_with_path():
    node = Node({'path': '/a'})
    assert node + 'b' == '/ab'
    assert 'x' + node == 'x/a'


def test_name_returns_last_path_element():
    assert Node({'path': '/a/b/c'}).name == 'c'
    assert Node({'path': '/a/b/c/'}).name == 'c'
    assert Node().name is None


def test_parent_node_for_absolute_relative_and_root_paths():
    assert Node({'path': '/a/b'}).parent_node.path == '/a/'
    assert Node({'path': '/a/'}).parent_node.path == '/'
    assert Node({'path': 'a'}).parent_node.path == 'a/..'
    assert Node({'path': '/'}).parent_node is None
    assert Node().parent_node is None


def test_perms_setter_accepts_valid_values_and_treats_zero_as_none():
    node = Node({'path': '/a', 'perms': 0o600})
    assert node.perms == 0o600
    assert node.perms_as_string() == '0o600'
    assert node.perms_as_string(0o755) == '0o755'

    node.perms = 0
    assert node.perms is None
    assert node.perms_as_string() == 'None'


def test_perms_out_of_range_raises_value_error():
    with pytest.raises(ValueError):
        Node({'path': '/a', 'perms': 512})


def test_perms_non_numeric_raises_value_error():
    with pytest.raises(ValueError):
        Node({'path': '/a', 'perms': 'abc'})


def test_get_atts_returns_dict_representation():
    node = Node({'path': '/a', 'perms': 0o600})
    node._owner = 'bob'
    node._group = 'staff'
    assert node.get_atts() == {
        'path': '/a',
        'perms': 0o600,
        'owner': 'bob',
        'group': 'staff',
    }


def test_get_atts_string_and_repr_are_formatted_correctly():
    node = Node({'path': '/a', 'perms': 0o600})
    node._owner = 'bob'
    node._group = 'staff'
    expected = "{'path' : '/a', 'perms' : 0o600, 'owner' : 'bob', 'group' : 'staff'}"
    assert node.get_atts(string=True) == expected
    assert repr(node) == 'Node(' + expected + ')'

    empty = Node()
    assert empty.get_atts(string=True) == \
        "{'path' : None, 'perms' : None, 'owner' : None, 'group' : None}"


def test_owner_none_uses_current_username(monkeypatch):
    monkeypatch.setattr(node_module, 'get_current_username', lambda: 'carol')
    node = Node({'path': '/a', 'owner': None})
    assert node.owner == 'carol'


def test_owner_invalid_user_raises_key_error(monkeypatch):
    def fake_getpwnam(name):
        raise KeyError(name)

    monkeypatch.setattr(pwd, 'getpwnam', fake_getpwnam)
    with pytest.raises(KeyError):
        Node({'path': '/a', 'owner': 'ghost'})


def test_group_invalid_raises_key_error(monkeypatch):
    def fake_getgrnam(name):
        raise KeyError(name)

    monkeypatch.setattr(grp, 'getgrnam', fake_getgrnam)
    with pytest.raises(KeyError):
        Node({'path': '/a', 'group': 'ghosts'})


def test_exists_reports_presence_on_disk(tmp_path):
    existing = tmp_path / 'file.txt'
    existing.write_text('data')
    assert Node({'path': str(existing)}).exists() is True
    assert Node({'path': str(tmp_path / 'missing.txt')}).exists() is False


def test_chmod_sets_permissions_on_disk(tmp_path):
    target = tmp_path / 'file.txt'
    target.write_text('data')
    node = Node({'path': str(target)})
    assert node.chmod(0o640) is True
    assert os.stat(str(target)).st_mode & 0o777 == 0o640
    assert node.actual_perms == 0o640


def test_chmod_on_missing_path_raises_ioerror(tmp_path):
    node = Node({'path': str(tmp_path / 'missing.txt')})
    with pytest.raises(IOError):
        node.chmod(0o600)


def test_chown_uses_resolved_uid_and_gid(monkeypatch, tmp_path):
    target = tmp_path / 'file.txt'
    target.write_text('data')

    monkeypatch.setattr(pwd, 'getpwnam',
                        lambda name: SimpleNamespace(pw_uid=1000, pw_name=name))
    monkeypatch.setattr(grp, 'getgrnam',
                        lambda name: SimpleNamespace(gr_gid=2000, gr_name=name))
    calls = []
    monkeypatch.setattr(os, 'chown', lambda path, uid, gid: calls.append((path, uid, gid)))

    node = Node({'path': str(target), 'owner': 'alice', 'group': 'staff'})
    assert node.chown() is True
    assert calls == [(str(target), 1000, 2000)]


def test_verify_missing_path_without_repair_returns_false(tmp_path):
    node = Node({'path': str(tmp_path / 'missing.txt')})
    assert node.verify() is False


def test_verify_returns_true_when_perms_match(tmp_path):
    target = tmp_path / 'file.txt'
    target.write_text('data')
    os.chmod(str(target), 0o600)
    node = Node({'path': str(target), 'perms': 0o600})
    assert node.verify() is True


def test_verify_returns_false_when_perms_mismatch_without_repair(tmp_path):
    target = tmp_path / 'file.txt'
    target.write_text('data')
    os.chmod(str(target), 0o644)
    node = Node({'path': str(target), 'perms': 0o600})
    assert node.verify() is False


def test_repair_on_missing_path_attempts_create_and_raises(tmp_path):
    node = Node({'path': str(tmp_path / 'missing.txt')})
    with pytest.raises(NotImplementedError):
        node.repair()
