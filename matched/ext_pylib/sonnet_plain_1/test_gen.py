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


def test_init_without_atts_is_stub():
    node = Node()
    assert node.path is None
    assert node.perms is None
    assert node.owner is None
    assert node.group is None
    assert str(node) == '<files.Node:stub>'


def test_init_sets_attributes():
    node = Node({'path': '/tmp/some_path', 'perms': 0o644,
                 'owner': _current_user(), 'group': _current_group()})
    assert node.path == '/tmp/some_path'
    assert node.perms == 0o644
    assert node.owner == _current_user()
    assert node.group == _current_group()
    assert str(node) == '/tmp/some_path'


def test_path_cleans_duplicate_slashes():
    node = Node({'path': '/a///b//c/'})
    assert node.path == '/a/b/c/'


def test_path_invalid_values_raise():
    with pytest.raises(ValueError):
        Node({'path': ''})
    with pytest.raises(ValueError):
        Node({'path': '/bad/path!'})


def test_string_concatenation():
    node = Node({'path': '/a/b'})
    assert node + '/c' == '/a/b/c'
    assert '/root' + node == '/root/a/b'


def test_perms_setter_validation():
    node = Node({'path': '/a'})
    node.perms = 0o755
    assert node.perms == 0o755
    node.perms = None
    assert node.perms is None
    with pytest.raises(ValueError):
        node.perms = 0o1000
    with pytest.raises(ValueError):
        node.perms = 'abc'


def test_perms_as_string():
    node = Node({'path': '/a', 'perms': 0o644})
    assert node.perms_as_string() == '0o644'
    assert node.perms_as_string(0o700) == '0o700'
    assert Node({'path': '/a'}).perms_as_string() == 'None'


def test_owner_and_group_defaults_use_current(monkeypatch):
    monkeypatch.setattr(node_module, 'get_current_username', lambda: 'fakeuser')
    monkeypatch.setattr(node_module, 'get_current_groupname', lambda: 'fakegroup')
    node = Node({'path': '/a', 'owner': None, 'group': None})
    assert node.owner == 'fakeuser'
    assert node.group == 'fakegroup'


def test_invalid_owner_and_group_raise_keyerror():
    node = Node({'path': '/a'})
    with pytest.raises(KeyError):
        node.owner = 'no_such_user_zzz_12345'
    with pytest.raises(KeyError):
        node.group = 'no_such_group_zzz_12345'


def test_name_property():
    assert Node({'path': '/a/b/c'}).name == 'c'
    assert Node({'path': '/a/b/c/'}).name == 'c'
    assert Node({'path': 'file.txt'}).name == 'file.txt'
    assert Node().name is None


def test_parent_node_absolute():
    parent = Node({'path': '/a/b/c'}).parent_node
    assert isinstance(parent, Node)
    assert parent.path == '/a/b/'
    assert Node({'path': '/a'}).parent_node.path == '/'


def test_parent_node_relative_and_edge_cases():
    assert Node({'path': 'a'}).parent_node.path == 'a/..'
    assert Node({'path': '/a/b/../'}).parent_node.path == '/a/b/../..'
    assert Node({'path': '/'}).parent_node is None
    assert Node().parent_node is None


def test_exists(tmp_path):
    f = tmp_path / 'afile.txt'
    f.write_text('x')
    assert Node({'path': str(f)}).exists() is True
    assert Node({'path': str(tmp_path / 'missing.txt')}).exists() is False
    assert Node().exists() is False


def test_get_atts_dict():
    node = Node({'path': '/a/b', 'perms': 0o600})
    atts = node.get_atts()
    assert atts['path'] == '/a/b'
    assert atts['perms'] == 0o600
    assert atts['owner'] is None
    assert atts['group'] is None


def test_get_atts_string_and_repr():
    node = Node({'path': '/a/b', 'perms': 0o644})
    expected = "{'path' : '/a/b', 'perms' : 0o644, 'owner' : None, 'group' : None}"
    assert node.get_atts(string=True) == expected
    assert repr(node) == 'Node(' + expected + ')'
    stub = Node()
    assert stub.get_atts(string=True) == \
        "{'path' : None, 'perms' : None, 'owner' : None, 'group' : None}"


def test_abstract_methods_raise():
    with pytest.raises(NotImplementedError):
        Node.create()
    with pytest.raises(NotImplementedError):
        Node({'path': '/a'}).remove()


def test_stub_methods_return_true():
    node = Node()
    assert node.chmod() is True
    assert node.chown() is True
    assert node.verify() is True
    assert node.repair() is True
    assert node.actual_perms is None
    assert node.actual_owner is None
    assert node.actual_group is None


def test_chmod_and_actual_perms(tmp_path):
    f = tmp_path / 'perm_file.txt'
    f.write_text('x')
    node = Node({'path': str(f), 'perms': 0o640})
    assert node.chmod() is True
    assert node.actual_perms == 0o640
    assert node.chmod(0o600) is True
    assert node.actual_perms == 0o600


def test_chmod_and_chown_missing_path_raise(tmp_path):
    node = Node({'path': str(tmp_path / 'nope.txt'), 'perms': 0o600})
    with pytest.raises(IOError):
        node.chmod()
    with pytest.raises(IOError):
        node.chown()


def test_chown_to_current_user_and_actual_owner(tmp_path):
    f = tmp_path / 'own_file.txt'
    f.write_text('x')
    node = Node({'path': str(f), 'owner': _current_user(), 'group': _current_group()})
    assert node.chown() is True
    assert node.actual_owner == _current_user()
    assert node.actual_group == _current_group()


def test_verify_success_and_failure(tmp_path):
    f = tmp_path / 'verify_file.txt'
    f.write_text('x')
    os.chmod(str(f), 0o640)
    assert Node({'path': str(f), 'perms': 0o640}).verify() is True
    assert Node({'path': str(f), 'perms': 0o600}).verify() is False
    missing = Node({'path': str(tmp_path / 'missing.txt')})
    assert missing.verify() is False


def test_repair_fixes_permissions(tmp_path):
    f = tmp_path / 'repair_file.txt'
    f.write_text('x')
    os.chmod(str(f), 0o666)
    node = Node({'path': str(f), 'perms': 0o600})
    assert node.verify() is False
    assert node.repair() is True
    assert node.actual_perms == 0o600
