import grp
import os
import pwd

import pytest

from ext_pylib.files import node as node_module
from ext_pylib.files.node import Node


def test_stub_node_behaviour():
    node = Node()
    assert node.path is None
    assert str(node) == '<files.Node:stub>'
    assert node.name is None
    assert node.parent_node is None
    assert node.exists() is False
    assert node.verify() is True
    assert node.chmod() is True
    assert node.chown() is True
    assert node.actual_perms is None
    assert node.actual_owner is None
    assert node.actual_group is None


def test_path_is_set_and_extra_slashes_cleaned():
    node = Node({'path': '/some//path///here/'})
    assert node.path == '/some/path/here/'
    assert str(node) == '/some/path/here/'


def test_empty_path_raises_value_error():
    with pytest.raises(ValueError):
        Node({'path': ''})


@pytest.mark.parametrize('bad_path', ['/bad*path', '/bad path\n', '/tilde~', '/dollar$'])
def test_invalid_characters_in_path_raise(bad_path):
    with pytest.raises(ValueError):
        Node({'path': bad_path})


def test_name_property():
    assert Node({'path': '/a/b/c'}).name == 'c'
    assert Node({'path': '/a/b/c/'}).name == 'c'
    assert Node({'path': 'file.txt'}).name == 'file.txt'


def test_parent_node_of_absolute_path():
    parent = Node({'path': '/a/b/c'}).parent_node
    assert isinstance(parent, Node)
    assert parent.path == '/a/b/'
    assert Node({'path': '/a/b/c/'}).parent_node.path == '/a/b/'
    assert Node({'path': '/a'}).parent_node.path == '/'


def test_parent_node_edge_cases():
    assert Node({'path': '/'}).parent_node is None
    assert Node({'path': 'foo'}).parent_node.path == 'foo/..'


def test_string_concatenation():
    node = Node({'path': '/a/b'})
    assert node + '/c' == '/a/b/c'
    assert '/root' + node == '/root/a/b'


def test_perms_setter_and_string():
    node = Node({'path': '/a/b', 'perms': 0o755})
    assert node.perms == 0o755
    assert node.perms_as_string() == '0o755'
    assert node.perms_as_string(0o600) == '0o600'


def test_perms_empty_is_none():
    node = Node({'path': '/a/b'})
    assert node.perms is None
    assert node.perms_as_string() == 'None'
    node.perms = 0
    assert node.perms is None


def test_perms_out_of_range_raises():
    node = Node({'path': '/a/b'})
    with pytest.raises(ValueError):
        node.perms = 0o1000
    with pytest.raises(ValueError):
        node.perms = -1


def test_perms_non_numeric_raises():
    node = Node({'path': '/a/b'})
    with pytest.raises(ValueError):
        node.perms = 'abc'


def test_get_atts_dict_and_string_and_repr():
    node = Node({'path': '/a/b', 'perms': 0o644})
    assert node.get_atts() == {'path': '/a/b', 'perms': 0o644, 'owner': None, 'group': None}
    expected = "{'path' : '/a/b', 'perms' : 0o644, 'owner' : None, 'group' : None}"
    assert node.get_atts(string=True) == expected
    assert repr(node) == 'Node(' + expected + ')'


def test_get_atts_string_for_stub():
    assert Node().get_atts(string=True) == \
        "{'path' : None, 'perms' : None, 'owner' : None, 'group' : None}"


def test_create_and_remove_not_implemented():
    node = Node({'path': '/a/b'})
    with pytest.raises(NotImplementedError):
        node.create()
    with pytest.raises(NotImplementedError):
        node.remove()


def test_owner_valid_and_invalid():
    node = Node({'path': '/a/b', 'owner': 'root'})
    assert node.owner == 'root'
    with pytest.raises(KeyError):
        Node({'path': '/a/b', 'owner': 'no_such_user_xyz_123'})


def test_group_valid_and_invalid():
    group_name = grp.getgrgid(0).gr_name
    node = Node({'path': '/a/b', 'group': group_name})
    assert node.group == group_name
    with pytest.raises(KeyError):
        Node({'path': '/a/b', 'group': 'no_such_group_xyz_123'})


def test_owner_and_group_none_use_current(monkeypatch):
    monkeypatch.setattr(node_module, 'get_current_username', lambda: 'someuser')
    monkeypatch.setattr(node_module, 'get_current_groupname', lambda: 'somegroup')
    node = Node({'path': '/a/b'})
    node.owner = None
    node.group = None
    assert node.owner == 'someuser'
    assert node.group == 'somegroup'


def test_exists(tmp_path):
    f = tmp_path / 'file.txt'
    assert Node({'path': str(f)}).exists() is False
    f.write_text('hi')
    assert Node({'path': str(f)}).exists() is True


def test_chmod_changes_permissions(tmp_path):
    f = tmp_path / 'file.txt'
    f.write_text('hi')
    os.chmod(str(f), 0o644)
    node = Node({'path': str(f), 'perms': 0o600})
    assert node.chmod() is True
    assert node.actual_perms == 0o600
    assert node.chmod(0o640) is True
    assert node.actual_perms == 0o640


def test_chmod_and_chown_missing_path_raise(tmp_path):
    node = Node({'path': str(tmp_path / 'missing.txt'), 'perms': 0o600})
    with pytest.raises(IOError):
        node.chmod()
    with pytest.raises(IOError):
        node.chown()


def test_actual_owner_and_group(tmp_path):
    f = tmp_path / 'file.txt'
    f.write_text('hi')
    st = os.stat(str(f))
    node = Node({'path': str(f)})
    assert node.actual_owner == pwd.getpwuid(st.st_uid).pw_name
    assert node.actual_group == grp.getgrgid(st.st_gid).gr_name


def test_verify_missing_returns_false(tmp_path):
    node = Node({'path': str(tmp_path / 'missing.txt')})
    assert node.verify() is False


def test_repair_missing_calls_abstract_create(tmp_path):
    node = Node({'path': str(tmp_path / 'missing.txt')})
    with pytest.raises(NotImplementedError):
        node.repair()


def test_verify_perms_match_and_mismatch(tmp_path):
    f = tmp_path / 'file.txt'
    f.write_text('hi')
    os.chmod(str(f), 0o644)
    assert Node({'path': str(f), 'perms': 0o644}).verify() is True
    node = Node({'path': str(f), 'perms': 0o600})
    assert node.verify() is False


def test_repair_fixes_permissions(tmp_path):
    f = tmp_path / 'file.txt'
    f.write_text('hi')
    os.chmod(str(f), 0o644)
    node = Node({'path': str(f), 'perms': 0o600})
    assert node.repair() is True
    assert node.actual_perms == 0o600
    assert node.verify() is True
