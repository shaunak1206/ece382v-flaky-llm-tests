"""Unit tests for ext_pylib.files.node.Node."""

import grp
import os
import pwd

import pytest

import ext_pylib.files.node as node_module
from ext_pylib.files.node import Node


CURRENT_USER = pwd.getpwuid(os.getuid()).pw_name
CURRENT_GROUP = grp.getgrgid(os.getgid()).gr_name


def make_node(path, perms=None):
    """Build a Node for an existing path, owned by the current user/group."""
    return Node({
        'path': str(path),
        'perms': perms,
        'owner': CURRENT_USER,
        'group': CURRENT_GROUP,
    })


@pytest.fixture
def target_file(tmp_path):
    """A real file with known permissions (0o644)."""
    target = tmp_path / "target.txt"
    target.write_text("data")
    os.chmod(str(target), 0o644)
    return target


# ---------------------------------------------------------------------------
# Construction and stub behaviour
# ---------------------------------------------------------------------------

def test_init_without_path_sets_path_none():
    node = Node({'perms': 0o600})
    assert node.path is None
    assert node.perms == 0o600


def test_init_sets_extra_attributes():
    node = Node({'path': '/a/b', 'custom': 42})
    assert node.custom == 42
    assert node.path == '/a/b'


def test_init_with_no_args_creates_stub():
    node = Node()
    assert node.path is None
    assert str(node) == '<files.Node:stub>'


def test_str_stub_returns_placeholder():
    assert str(Node({'path': None})) == '<files.Node:stub>'


def test_str_returns_path():
    assert str(Node({'path': '/a/b/'})) == '/a/b/'


def test_stub_methods_return_true_or_false_without_error():
    node = Node({'path': None})
    assert node.chmod(0o600) is True
    assert node.chown() is True
    assert node.verify() is True
    assert node.exists() is False
    assert node.actual_perms is None
    assert node.actual_owner is None
    assert node.actual_group is None
    assert node.name is None
    assert node.parent_node is None


def test_create_and_remove_raise_not_implemented():
    with pytest.raises(NotImplementedError):
        Node.create()
    with pytest.raises(NotImplementedError):
        Node.remove()


# ---------------------------------------------------------------------------
# Path validation and normalisation
# ---------------------------------------------------------------------------

def test_path_empty_string_raises_value_error():
    with pytest.raises(ValueError):
        Node({'path': ''})


def test_path_invalid_character_raises_value_error():
    with pytest.raises(ValueError):
        Node({'path': '/a/b*c'})


def test_path_collapses_double_slashes():
    assert Node({'path': '/a//b///c'}).path == '/a/b/c'


# ---------------------------------------------------------------------------
# Permissions
# ---------------------------------------------------------------------------

def test_perms_stores_int_value():
    assert Node({'path': '/a', 'perms': 0o600}).perms == 384


def test_perms_out_of_range_raises_value_error():
    with pytest.raises(ValueError):
        Node({'path': '/a', 'perms': 512})


def test_perms_non_numeric_string_raises_value_error():
    with pytest.raises(ValueError):
        Node({'path': '/a', 'perms': 'abc'})


def test_perms_as_string_formats_octal():
    node = Node({'path': '/a', 'perms': 0o755})
    assert node.perms_as_string() == '0o755'
    assert node.perms_as_string(0o600) == '0o600'
    assert Node({'path': '/a'}).perms_as_string() == 'None'


# ---------------------------------------------------------------------------
# Owner and group
# ---------------------------------------------------------------------------

def test_owner_none_defaults_to_current_username(monkeypatch):
    monkeypatch.setattr(node_module, 'get_current_username', lambda: 'fakeowner')
    node = Node({'path': '/a', 'owner': None})
    assert node.owner == 'fakeowner'


def test_group_none_defaults_to_current_groupname(monkeypatch):
    monkeypatch.setattr(node_module, 'get_current_groupname', lambda: 'fakegroup')
    node = Node({'path': '/a', 'group': None})
    assert node.group == 'fakegroup'


def test_owner_invalid_user_raises_key_error():
    with pytest.raises(KeyError):
        Node({'path': '/a', 'owner': 'no_such_user_for_tests_9f3'})


def test_group_invalid_group_raises_key_error():
    with pytest.raises(KeyError):
        Node({'path': '/a', 'group': 'no_such_group_for_tests_9f3'})


# ---------------------------------------------------------------------------
# Derived path properties
# ---------------------------------------------------------------------------

def test_name_returns_last_component():
    assert Node({'path': '/a/b/c/'}).name == 'c'
    assert Node({'path': '/a/b/c'}).name == 'c'


def test_parent_node_of_absolute_path():
    parent = Node({'path': '/a/b'}).parent_node
    assert isinstance(parent, Node)
    assert parent.path == '/a/'


def test_parent_node_of_relative_single_component():
    assert Node({'path': 'dir'}).parent_node.path == 'dir/..'


def test_parent_node_of_root_is_none():
    assert Node({'path': '/'}).parent_node is None


# ---------------------------------------------------------------------------
# String helpers and operators
# ---------------------------------------------------------------------------

def test_add_and_radd_concatenate_with_path():
    node = Node({'path': '/a/'})
    assert node + 'b' == '/a/b'
    assert 'x' + node == 'x/a/'


def test_get_atts_returns_dict():
    node = Node({'path': '/a/b/', 'perms': 0o600,
                 'owner': CURRENT_USER, 'group': CURRENT_GROUP})
    assert node.get_atts() == {
        'path': '/a/b/',
        'perms': 0o600,
        'owner': CURRENT_USER,
        'group': CURRENT_GROUP,
    }


def test_get_atts_string_and_repr_format():
    node = Node({'path': '/a/b/', 'perms': 0o600,
                 'owner': CURRENT_USER, 'group': CURRENT_GROUP})
    expected_atts = ("{'path' : '/a/b/', 'perms' : 0o600, "
                     "'owner' : '%s', 'group' : '%s'}") % (CURRENT_USER, CURRENT_GROUP)
    assert node.get_atts(string=True) == expected_atts
    assert repr(node) == 'Node(' + expected_atts + ')'


# ---------------------------------------------------------------------------
# Filesystem-backed behaviour
# ---------------------------------------------------------------------------

def test_exists_true_for_existing_and_false_for_missing(tmp_path, target_file):
    assert make_node(target_file).exists() is True
    assert make_node(tmp_path / "missing.txt").exists() is False


def test_actual_perms_owner_and_group_read_from_disk(target_file):
    node = make_node(target_file)
    assert node.actual_perms == 0o644
    assert node.actual_owner == CURRENT_USER
    assert node.actual_group == CURRENT_GROUP


def test_chmod_applies_configured_perms(target_file):
    node = make_node(target_file, perms=0o640)
    assert node.chmod() is True
    assert os.stat(str(target_file)).st_mode & 0o777 == 0o640


def test_chmod_missing_path_raises_ioerror(tmp_path):
    node = make_node(tmp_path / "missing.txt")
    with pytest.raises(IOError):
        node.chmod(0o600)


def test_chmod_os_failure_returns_false(target_file, monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise OSError("simulated failure")

    monkeypatch.setattr(node_module.os, 'chmod', boom)
    assert make_node(target_file).chmod(0o600) is False
    assert '[FAILED]' in capsys.readouterr().out


def test_chown_to_current_user_succeeds(target_file):
    node = make_node(target_file)
    assert node.chown() is True
    assert node.chown(owner=CURRENT_USER, group=CURRENT_GROUP) is True


def test_chown_invalid_owner_returns_false(target_file):
    node = make_node(target_file)
    assert node.chown(owner='no_such_user_for_tests_9f3', group=CURRENT_GROUP) is False


def test_verify_matching_state_returns_true(target_file):
    node = make_node(target_file, perms=0o644)
    assert node.verify() is True


def test_verify_mismatched_perms_without_repair_returns_false(target_file):
    node = make_node(target_file, perms=0o600)
    assert node.verify() is False
    assert os.stat(str(target_file)).st_mode & 0o777 == 0o644


def test_repair_fixes_mismatched_perms(target_file):
    node = make_node(target_file, perms=0o600)
    assert node.repair() is True
    assert os.stat(str(target_file)).st_mode & 0o777 == 0o600


def test_verify_missing_path_with_repair_raises_not_implemented(tmp_path):
    node = make_node(tmp_path / "missing.txt", perms=0o600)
    with pytest.raises(NotImplementedError):
        node.verify(repair=True)
