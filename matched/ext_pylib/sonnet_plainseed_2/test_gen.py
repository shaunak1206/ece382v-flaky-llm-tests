import grp
import os
import pwd

import pytest

from ext_pylib.files import node as node_module
from ext_pylib.files.node import Node


def _current_user():
    return pwd.getpwuid(os.getuid()).pw_name


def _current_group():
    return grp.getgrgid(os.getgid()).gr_name


def test_stub_node_has_no_path_and_str():
    node = Node()
    assert node.path is None
    assert str(node) == '<files.Node:stub>'
    assert node.name is None
    assert node.parent_node is None
    assert node.exists() is False


def test_stub_methods_return_true():
    node = Node()
    assert node.chmod() is True
    assert node.chown() is True
    assert node.verify() is True
    assert node.repair() is True
    assert node.actual_perms is None
    assert node.actual_owner is None
    assert node.actual_group is None


def test_path_set_and_str_and_concatenation():
    node = Node({'path': '/the/path/'})
    assert node.path == '/the/path/'
    assert str(node) == '/the/path/'
    assert node + 'file' == '/the/path/file'
    assert 'prefix:' + node == 'prefix:/the/path/'


def test_path_collapses_duplicate_slashes():
    node = Node({'path': '/a///b//c'})
    assert node.path == '/a/b/c'


def test_path_empty_string_raises():
    with pytest.raises(ValueError):
        Node({'path': ''})


@pytest.mark.parametrize('bad', ['/a/b*c', '/tmp/hello;rm', '/a/b\n', '/a/~b'])
def test_path_invalid_characters_raise(bad):
    with pytest.raises(ValueError):
        Node({'path': bad})


def test_name_property():
    assert Node({'path': '/a/b/c.txt'}).name == 'c.txt'
    assert Node({'path': '/a/b/dir/'}).name == 'dir'
    assert Node({'path': 'single'}).name == 'single'


def test_parent_node_absolute():
    parent = Node({'path': '/a/b/c'}).parent_node
    assert isinstance(parent, Node)
    assert parent.path == '/a/b/'
    assert Node({'path': '/a/b/c/'}).parent_node.path == '/a/b/'
    assert Node({'path': '/a'}).parent_node.path == '/'


def test_parent_node_root_and_relative():
    assert Node({'path': '/'}).parent_node is None
    assert Node({'path': 'rel'}).parent_node.path == 'rel/..'
    assert Node({'path': 'a/../'}).parent_node.path == 'a/../..'


def test_perms_setter_and_string():
    node = Node({'path': '/a', 'perms': 0o755})
    assert node.perms == 0o755
    assert node.perms_as_string() == '0o755'
    assert node.perms_as_string(0o600) == '0o600'


def test_perms_none_or_zero_is_none():
    node = Node({'path': '/a', 'perms': None})
    assert node.perms is None
    assert node.perms_as_string() == 'None'
    node.perms = 0
    assert node.perms is None


def test_perms_out_of_range_raises():
    node = Node({'path': '/a'})
    with pytest.raises(ValueError):
        node.perms = 0o1000
    with pytest.raises(ValueError):
        node.perms = -1


def test_perms_non_integer_raises():
    node = Node({'path': '/a'})
    with pytest.raises(ValueError):
        node.perms = 'abc'


def test_owner_and_group_valid():
    node = Node({'path': '/a', 'owner': _current_user(), 'group': _current_group()})
    assert node.owner == _current_user()
    assert node.group == _current_group()


def test_owner_and_group_invalid_raise_keyerror():
    node = Node({'path': '/a'})
    with pytest.raises(KeyError):
        node.owner = 'no_such_user_xyz_12345'
    with pytest.raises(KeyError):
        node.group = 'no_such_group_xyz_12345'


def test_owner_and_group_none_use_current(monkeypatch):
    monkeypatch.setattr(node_module, 'get_current_username', lambda: 'fakeuser')
    monkeypatch.setattr(node_module, 'get_current_groupname', lambda: 'fakegroup')
    node = Node({'path': '/a', 'owner': None, 'group': None})
    assert node.owner == 'fakeuser'
    assert node.group == 'fakegroup'


def test_get_atts_dict_and_repr():
    node = Node({'path': '/a/b', 'perms': 0o644})
    assert node.get_atts() == {'path': '/a/b', 'perms': 0o644, 'owner': None, 'group': None}
    assert repr(node) == "Node({'path' : '/a/b', 'perms' : 0o644, 'owner' : None, 'group' : None})"


def test_get_atts_string_with_owner_group():
    user, group = _current_user(), _current_group()
    node = Node({'path': '/a', 'perms': 0o600, 'owner': user, 'group': group})
    expected = "{'path' : '/a', 'perms' : 0o600, 'owner' : '%s', 'group' : '%s'}" % (user, group)
    assert node.get_atts(string=True) == expected


def test_create_and_remove_not_implemented():
    with pytest.raises(NotImplementedError):
        Node.create()
    with pytest.raises(NotImplementedError):
        Node({'path': '/a'}).remove()


def test_exists(tmp_path):
    f = tmp_path / 'file.txt'
    node = Node({'path': str(f)})
    assert node.exists() is False
    f.write_text('x')
    assert node.exists() is True


def test_chmod_sets_permissions_and_actual_perms(tmp_path):
    f = tmp_path / 'file.txt'
    f.write_text('x')
    node = Node({'path': str(f), 'perms': 0o600})
    assert node.chmod() is True
    assert node.actual_perms == 0o600
    assert node.chmod(0o640) is True
    assert node.actual_perms == 0o640


def test_chmod_nonexistent_raises(tmp_path):
    node = Node({'path': str(tmp_path / 'missing'), 'perms': 0o600})
    with pytest.raises(IOError):
        node.chmod()


def test_verify_missing_without_repair_is_false(tmp_path):
    node = Node({'path': str(tmp_path / 'missing')})
    assert node.verify() is False


def test_verify_perms_match_and_mismatch(tmp_path):
    f = tmp_path / 'file.txt'
    f.write_text('x')
    os.chmod(str(f), 0o640)
    assert Node({'path': str(f), 'perms': 0o640}).verify() is True
    assert Node({'path': str(f), 'perms': 0o600}).verify() is False


def test_repair_fixes_permissions(tmp_path):
    f = tmp_path / 'file.txt'
    f.write_text('x')
    os.chmod(str(f), 0o644)
    node = Node({'path': str(f), 'perms': 0o600})
    assert node.repair() is True
    assert node.actual_perms == 0o600


def test_actual_owner_and_group(tmp_path):
    f = tmp_path / 'file.txt'
    f.write_text('x')
    node = Node({'path': str(f)})
    assert node.actual_owner == _current_user()
    assert node.actual_group == grp.getgrgid(os.stat(str(f)).st_gid).gr_name
