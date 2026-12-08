import grp
import os
import pwd

import pytest

import ext_pylib.files.node as node_module
from ext_pylib.files.node import Node

CURRENT_USER = pwd.getpwuid(os.getuid()).pw_name
CURRENT_GROUP = grp.getgrgid(os.getgid()).gr_name


def test_stub_node_without_path():
    node = Node()
    assert node.path is None
    assert str(node) == '<files.Node:stub>'
    assert Node(None).path is None
    assert node.exists() is False
    assert node.chmod() is True
    assert node.chown() is True
    assert node.verify() is True


def test_init_sets_all_attributes():
    node = Node({
        'path': '/tmp/some/dir/',
        'perms': 0o750,
        'owner': CURRENT_USER,
        'group': CURRENT_GROUP,
    })
    assert node.path == '/tmp/some/dir/'
    assert str(node) == '/tmp/some/dir/'
    assert node.perms == 0o750
    assert node.owner == CURRENT_USER
    assert node.group == CURRENT_GROUP


def test_path_collapses_double_slashes():
    assert Node({'path': '/a//b///c'}).path == '/a/b/c'


def test_path_rejects_empty_and_invalid_characters():
    with pytest.raises(ValueError):
        Node({'path': ''})
    for bad_char in ['*', '?', '<', '>', '|', ':', '"', ';', '#', '$', '%', '&', '!']:
        with pytest.raises(ValueError):
            Node({'path': '/tmp/bad' + bad_char + 'name'})


def test_path_accepts_allowed_characters():
    allowed = '/tmp/my-file_1.(copy) A9z'
    assert Node({'path': allowed}).path == allowed


def test_add_and_radd_concatenate_with_path():
    node = Node({'path': '/tmp/x'})
    assert node + 'y' == '/tmp/xy'
    assert 'pre' + node == 'pre/tmp/x'


def test_perms_converted_to_int_and_zero_clears():
    node = Node({'path': '/tmp/x'})
    node.perms = '384'
    assert node.perms == 384
    assert isinstance(node.perms, int)
    node.perms = 0
    assert node.perms is None


def test_perms_out_of_range_raises():
    node = Node({'path': '/tmp/x'})
    with pytest.raises(ValueError):
        node.perms = 512
    with pytest.raises(ValueError):
        node.perms = -1


def test_perms_non_numeric_raises(capsys):
    node = Node({'path': '/tmp/x'})
    with pytest.raises(ValueError):
        node.perms = 'rw-r--r--'
    assert '[ERROR]' in capsys.readouterr().out


def test_perms_as_string_formats_values():
    assert Node().perms_as_string() == 'None'
    node = Node({'path': '/tmp/x', 'perms': 0o644})
    assert node.perms_as_string() == '0o644'
    assert node.perms_as_string(0o755) == '0o755'


def test_owner_none_uses_current_username(monkeypatch):
    monkeypatch.setattr(node_module, 'get_current_username', lambda: 'fakeuser')
    node = Node({'path': '/tmp/x'})
    node.owner = None
    assert node.owner == 'fakeuser'


def test_owner_invalid_user_raises(capsys):
    node = Node({'path': '/tmp/x'})
    with pytest.raises(KeyError):
        node.owner = 'no_such_user_for_tests_9f2'
    assert '[ERROR]' in capsys.readouterr().out


def test_group_none_uses_current_groupname(monkeypatch):
    monkeypatch.setattr(node_module, 'get_current_groupname', lambda: 'fakegroup')
    node = Node({'path': '/tmp/x'})
    node.group = None
    assert node.group == 'fakegroup'


def test_group_invalid_raises(capsys):
    node = Node({'path': '/tmp/x'})
    with pytest.raises(KeyError):
        node.group = 'no_such_group_for_tests_9f2'
    assert '[ERROR]' in capsys.readouterr().out


def test_get_atts_dict_returns_attributes():
    node = Node({'path': '/tmp/x', 'perms': 0o600,
                 'owner': CURRENT_USER, 'group': CURRENT_GROUP})
    assert node.get_atts() == {
        'path': '/tmp/x',
        'perms': 0o600,
        'owner': CURRENT_USER,
        'group': CURRENT_GROUP,
    }


def test_get_atts_string_format():
    node = Node({'path': '/tmp/x', 'perms': 0o600,
                 'owner': CURRENT_USER, 'group': CURRENT_GROUP})
    expected = "{'path' : '/tmp/x', 'perms' : 0o600, 'owner' : '%s', 'group' : '%s'}" % (
        CURRENT_USER, CURRENT_GROUP)
    assert node.get_atts(string=True) == expected
    assert repr(node) == 'Node(' + expected + ')'


def test_name_returns_last_path_element():
    assert Node({'path': '/a/b/c/'}).name == 'c'
    assert Node({'path': '/a/b/c'}).name == 'c'
    assert Node().name is None


def test_parent_node_of_absolute_path_and_root():
    parent = Node({'path': '/a/b/c'}).parent_node
    assert isinstance(parent, Node)
    assert parent.path == '/a/b/'
    assert Node({'path': '/'}).parent_node is None
    assert Node().parent_node is None


def test_parent_node_of_relative_path():
    assert Node({'path': 'dir'}).parent_node.path == 'dir/..'


def test_exists_for_file_and_missing_path(tmp_path):
    existing = tmp_path / 'present.txt'
    existing.write_text('data')
    assert Node({'path': str(existing)}).exists() is True
    assert Node({'path': str(tmp_path / 'missing.txt')}).exists() is False


def test_actual_attributes_match_disk(tmp_path):
    target = tmp_path / 'file.txt'
    target.write_text('data')
    os.chmod(str(target), 0o640)
    stat_info = os.stat(str(target))
    node = Node({'path': str(target)})
    assert node.actual_perms == 0o640
    assert node.actual_owner == pwd.getpwuid(stat_info.st_uid).pw_name
    assert node.actual_group == grp.getgrgid(stat_info.st_gid).gr_name


def test_chmod_applies_permissions_to_disk(tmp_path):
    target = tmp_path / 'file.txt'
    target.write_text('data')
    node = Node({'path': str(target), 'perms': 0o600})
    assert node.chmod() is True
    assert node.actual_perms == 0o600


def test_chmod_missing_path_raises_ioerror(tmp_path):
    node = Node({'path': str(tmp_path / 'missing.txt'), 'perms': 0o600})
    with pytest.raises(IOError):
        node.chmod()


def test_chown_to_current_user_succeeds(tmp_path):
    target = tmp_path / 'file.txt'
    target.write_text('data')
    node = Node({'path': str(target)})
    assert node.chown(CURRENT_USER, CURRENT_GROUP) is True


def test_verify_reports_mismatch_and_repairs(tmp_path):
    target = tmp_path / 'file.txt'
    target.write_text('data')
    os.chmod(str(target), 0o644)
    node = Node({'path': str(target), 'perms': 0o600})
    assert node.verify() is False
    assert node.verify(repair=True) is True
    assert node.actual_perms == 0o600


def test_verify_missing_path_without_repair_returns_false(tmp_path):
    node = Node({'path': str(tmp_path / 'missing.txt'), 'perms': 0o600})
    assert node.verify() is False


def test_create_and_remove_are_abstract():
    with pytest.raises(NotImplementedError):
        Node.create()
    with pytest.raises(NotImplementedError):
        Node.remove()
