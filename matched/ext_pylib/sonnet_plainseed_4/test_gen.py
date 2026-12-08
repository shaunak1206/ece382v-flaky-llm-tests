import os

import pytest

from ext_pylib.files import node as node_module
from ext_pylib.files.node import Node


def test_stub_node_has_no_path_and_stub_string():
    node = Node()
    assert node.path is None
    assert str(node) == '<files.Node:stub>'
    assert node.name is None
    assert node.parent_node is None
    assert node.actual_perms is None
    assert node.actual_owner is None
    assert node.actual_group is None


def test_path_is_stored_and_str_returns_path():
    node = Node({'path': '/some/path/'})
    assert node.path == '/some/path/'
    assert str(node) == '/some/path/'


def test_path_collapses_duplicate_slashes():
    node = Node({'path': '/some//path///file'})
    assert node.path == '/some/path/file'


def test_path_rejects_invalid_characters_and_empty_string():
    with pytest.raises(ValueError):
        Node({'path': '/bad;path'})
    with pytest.raises(ValueError):
        Node({'path': ''})


def test_string_concatenation_uses_path():
    node = Node({'path': '/a/b'})
    assert node + '/c' == '/a/b/c'
    assert '/root' + node == '/root/a/b'


def test_name_property():
    assert Node({'path': '/a/b/c.txt'}).name == 'c.txt'
    assert Node({'path': '/a/b/dir/'}).name == 'dir'


def test_parent_node_cases():
    assert Node({'path': '/a/b/c'}).parent_node.path == '/a/b/'
    assert Node({'path': '/a/b/'}).parent_node.path == '/a/'
    assert Node({'path': '/a/'}).parent_node.path == '/'
    assert Node({'path': '/'}).parent_node is None
    assert Node({'path': 'rel'}).parent_node.path == 'rel/..'
    assert Node({'path': '/a/b/..'}).parent_node.path == '/a/b/../..'


def test_perms_setter_and_string():
    node = Node({'path': '/a', 'perms': 0o755})
    assert node.perms == 0o755
    assert node.perms_as_string() == '0o755'
    assert node.perms_as_string(0o600) == '0o600'
    node.perms = None
    assert node.perms is None
    assert node.perms_as_string() == 'None'


def test_perms_setter_rejects_out_of_range_and_non_int():
    node = Node({'path': '/a'})
    with pytest.raises(ValueError):
        node.perms = 0o1000
    with pytest.raises(ValueError):
        node.perms = 'abc'


def test_owner_and_group_valid_values():
    node = Node({'path': '/a', 'owner': 'root', 'group': 'root'})
    assert node.owner == 'root'
    assert node.group == 'root'


def test_owner_and_group_invalid_raise_keyerror():
    node = Node({'path': '/a'})
    with pytest.raises(KeyError):
        node.owner = 'no_such_user_xyz_12345'
    with pytest.raises(KeyError):
        node.group = 'no_such_group_xyz_12345'


def test_owner_and_group_none_use_current(monkeypatch):
    monkeypatch.setattr(node_module, 'get_current_username', lambda: 'someuser')
    monkeypatch.setattr(node_module, 'get_current_groupname', lambda: 'somegroup')
    node = Node({'path': '/a', 'owner': None, 'group': None})
    assert node.owner == 'someuser'
    assert node.group == 'somegroup'


def test_get_atts_dict_and_string_and_repr():
    atts = {'path': '/a/b', 'perms': 0o644, 'owner': 'root', 'group': 'root'}
    node = Node(atts)
    assert node.get_atts() == atts
    expected = "{'path' : '/a/b', 'perms' : 0o644, 'owner' : 'root', 'group' : 'root'}"
    assert node.get_atts(string=True) == expected
    assert repr(node) == 'Node(' + expected + ')'


def test_get_atts_string_for_stub():
    node = Node()
    assert node.get_atts(string=True) == \
        "{'path' : None, 'perms' : None, 'owner' : None, 'group' : None}"


def test_create_and_remove_not_implemented():
    node = Node({'path': '/a'})
    with pytest.raises(NotImplementedError):
        node.create()
    with pytest.raises(NotImplementedError):
        node.remove()


def test_exists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert Node().exists() is False
    assert Node({'path': 'missing.txt'}).exists() is False
    (tmp_path / 'present.txt').write_text('x')
    assert Node({'path': 'present.txt'}).exists() is True


def test_chmod_and_chown_stub_return_true():
    node = Node()
    assert node.chmod() is True
    assert node.chown() is True
    assert node.verify() is True


def test_chmod_and_chown_missing_file_raise_ioerror(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    node = Node({'path': 'missing.txt', 'perms': 0o600})
    with pytest.raises(IOError):
        node.chmod()
    with pytest.raises(IOError):
        node.chown()


def test_chmod_sets_permissions_on_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'f.txt').write_text('x')
    os.chmod('f.txt', 0o644)
    node = Node({'path': 'f.txt', 'perms': 0o600})
    assert node.chmod() is True
    assert node.actual_perms == 0o600
    assert node.chmod(0o640) is True
    assert node.actual_perms == 0o640


def test_chown_calls_os_chown_with_ids(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'f.txt').write_text('x')
    calls = []
    monkeypatch.setattr(os, 'chown', lambda path, uid, gid: calls.append((path, uid, gid)))
    node = Node({'path': 'f.txt', 'owner': 'root', 'group': 'root'})
    assert node.chown() is True
    assert calls == [('f.txt', 0, 0)]


def test_verify_without_repair(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert Node({'path': 'missing.txt'}).verify() is False
    (tmp_path / 'f.txt').write_text('x')
    os.chmod('f.txt', 0o644)
    assert Node({'path': 'f.txt', 'perms': 0o644}).verify() is True
    assert Node({'path': 'f.txt', 'perms': 0o600}).verify() is False


def test_repair_fixes_permissions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'f.txt').write_text('x')
    os.chmod('f.txt', 0o644)
    node = Node({'path': 'f.txt', 'perms': 0o600})
    assert node.repair() is True
    assert node.actual_perms == 0o600


def test_repair_missing_calls_abstract_create(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    node = Node({'path': 'missing.txt'})
    with pytest.raises(NotImplementedError):
        node.repair()
