import os
import stat
import pwd
import grp
import builtins
import pytest
from ext_pylib.files.node import Node
from ext_pylib.user import get_current_username, get_current_groupname

@pytest.fixture
def simple_node(tmp_path):
    path = tmp_path / "file.txt"
    path.write_text("hello")
    return Node({'path': str(path), 'perms': 0o644, 'owner': get_current_username(), 'group': get_current_groupname()})


def test_init_with_none():
    node = Node(None)
    assert node.path is None
    assert node.perms is None
    assert node.owner is None
    assert node.group is None

def test_init_with_attributes():
    node = Node({'path': '/tmp/testfile', 'perms': 0o600, 'owner': 'root', 'group': 'root'})
    assert node.path == '/tmp/testfile'
    assert node.perms == 0o600
    assert node.owner == 'root'
    assert node.group == 'root'

def test_str_for_stub_and_path():
    node1 = Node()
    assert str(node1) == "<files.Node:stub>"
    node2 = Node({'path': '/foo/bar'})
    assert str(node2) == '/foo/bar'

def test_repr_contains_class_and_atts():
    node = Node({'path': '/foo/bar', 'perms': 0o744, 'owner': 'root', 'group': 'staff'})
    r = repr(node)
    assert r.startswith("Node({")
    assert "'path' : '/foo/bar'" in r
    assert "'owner' : 'root'" in r
    assert "'group' : 'staff'" in r
    assert "'perms' : 0o744" in r

def test_add_and_radd_string_concat():
    node = Node({'path': '/foo/bar'})
    result = node + "_suffix"
    assert result == "/foo/bar_suffix"
    result = "prefix_" + node
    assert result == "prefix_/foo/bar"

def test_get_atts_dict_and_string():
    node = Node({'path': '/path', 'perms': 0o755, 'owner': 'me', 'group': 'staff'})
    d = node.get_atts()
    assert isinstance(d, dict)
    assert d['path'] == '/path'
    assert d['perms'] == 0o755
    assert d['owner'] == 'me'
    assert d['group'] == 'staff'

    s = node.get_atts(string=True)
    assert "'path' : '/path'" in s
    assert "'perms' : 0o755" in s
    assert "'owner' : 'me'" in s
    assert "'group' : 'staff'" in s

def test_create_and_remove_raise_not_implemented():
    with pytest.raises(NotImplementedError):
        Node.create()
    with pytest.raises(NotImplementedError):
        Node.remove()

def test_chmod_returns_true_for_no_path(monkeypatch):
    node = Node()
    assert node.chmod() is True  # no path returns True

def test_chmod_raises_if_not_exists(monkeypatch, tmp_path):
    node = Node({'path': str(tmp_path / "nofile")})
    assert not node.exists()
    with pytest.raises(IOError):
        node.chmod(0o600)

def test_chmod_calls_os_chmod(monkeypatch, tmp_path):
    target = tmp_path / "file"
    target.write_text("x")
    node = Node({'path': str(target), 'perms': 0o600})

    record = {}
    def fake_chmod(path, mode):
        record['path'] = path
        record['mode'] = mode
    monkeypatch.setattr(os, "chmod", fake_chmod)

    # Should print messages - disable prints by redirecting stdout?
    result = node.chmod()
    assert result is True
    assert record['path'] == str(target)
    assert record['mode'] == 0o600

def test_chown_no_path_returns_true(monkeypatch):
    node = Node()
    assert node.chown() is True

def test_chown_raises_if_not_exists(monkeypatch, tmp_path):
    node = Node({'path': str(tmp_path / "nofile")})
    assert not node.exists()
    with pytest.raises(IOError):
        node.chown()

def test_chown_calls_os_chown(monkeypatch, tmp_path):
    # prepare a file
    target = tmp_path / "file"
    target.write_text("x")
    curr_user = get_current_username()
    curr_group = get_current_groupname()
    node = Node({'path': str(target), 'owner': curr_user, 'group': curr_group})

    called = {}
    monkeypatch.setattr(os, "chown", lambda p, uid, gid: called.update({'p': p, 'uid': uid, 'gid': gid}))

    monkeypatch.setattr(pwd, "getpwnam", lambda name: type("pwnam_result", (), {"pw_uid": 1000})())
    monkeypatch.setattr(grp, "getgrnam", lambda name: type("grnam_result", (), {"gr_gid": 1000})())

    result = node.chown()
    assert result is True
    assert called['p'] == str(target)
    assert called['uid'] == 1000
    assert called['gid'] == 1000

def test_exists_with_and_without_path(tmp_path):
    node = Node()
    assert node.exists() is False
    f = tmp_path / "file"
    f.write_text("data")
    node = Node({'path': str(f)})
    assert node.exists() is True

def test_verify_without_path_returns_true():
    node = Node()
    assert node.verify() is True

def test_verify_with_nonexistent_path_returns_false(tmp_path):
    node = Node({'path': str(tmp_path / "nope")})
    assert not node.exists()
    assert node.verify() is False

def test_verify_calls_create_when_repair(monkeypatch, tmp_path):
    node = Node({'path': str(tmp_path / "nope")})
    monkeypatch.setattr(node, "create", lambda *a, **k: True)
    monkeypatch.setattr(node, "exists", lambda: True)
    monkeypatch.setattr(node, "perms", 0o644)
    monkeypatch.setattr(node, "actual_perms", 0o644)
    monkeypatch.setattr(node, "owner", get_current_username())
    monkeypatch.setattr(node, "actual_owner", get_current_username())
    monkeypatch.setattr(node, "group", get_current_groupname())
    monkeypatch.setattr(node, "actual_group", get_current_groupname())
    # Simulate success for chmod and chown inside verify
    monkeypatch.setattr(node, "chmod", lambda *a, **k: True)
    monkeypatch.setattr(node, "chown", lambda *a, **k: True)

    assert node.verify(repair=True) is True

def test_repair_calls_verify(monkeypatch):
    node = Node({'path': '/foo'})
    called = {}

    def fake_verify(repair):
        called['repair'] = repair
        return 'verify_called'
    monkeypatch.setattr(node, "verify", fake_verify)
    result = node.repair()
    assert called['repair'] is True
    assert result == 'verify_called'

def test_path_setter_invalid_empty_string():
    node = Node()
    with pytest.raises(ValueError):
        node.path = ''

def test_path_setter_invalid_chars():
    node = Node()
    with pytest.raises(ValueError):
        node.path = 'no\x00good'

def test_path_setter_cleans_extra_slashes():
    node = Node()
    node.path = '/foo//bar///baz'
    assert '//' not in node.path
    assert node.path == '/foo/bar/baz'

def test_name_property_variants():
    node = Node()
    assert node.name is None

    node.path = '/foo/bar/baz/'
    assert node.name == 'baz'

    node.path = '/foo/bar/baz'
    assert node.name == 'baz'

def test_parent_node_none_and_basic():
    node = Node()
    assert node.parent_node is None

    node.path = '/'
    assert node.parent_node is None

    node.path = '/foo/'
    parent = node.parent_node
    assert isinstance(parent, Node)
    assert parent.path == '/foo/..'

    node.path = '/foo/bar/baz'
    parent = node.parent_node
    assert parent.path.endswith('/foo/')

def test_perms_setter_and_getter():
    node = Node()
    node.perms = 0o644
    assert node.perms == 0o644
    node.perms = None
    assert node.perms is None

    with pytest.raises(ValueError):
        node.perms = 0o1000  # > 511

    with pytest.raises(ValueError):
        node.perms = -1

    with pytest.raises(Exception):
        node.perms = "notanint"

def test_perms_as_string_formats_correct():
    node = Node()
    assert node.perms_as_string() == 'None'
    node.perms = 0o644
    assert node.perms_as_string() == '0o644'
    assert node.perms_as_string(0o755) == '0o755'

def test_owner_setter_getter(monkeypatch):
    node = Node()
    user = get_current_username()

    monkeypatch.setattr(pwd, "getpwnam", lambda x: type("pwnam", (), {"pw_uid": 1000})())
    node.owner = None
    assert node.owner == user

    node.owner = user
    assert node.owner == user

    with pytest.raises(KeyError):
        monkeypatch.setattr(pwd, "getpwnam", lambda x: (_ for _ in ()).throw(KeyError))
        node.owner = "invaliduser"

def test_group_setter_getter(monkeypatch):
    node = Node()
    group = get_current_groupname()

    monkeypatch.setattr(grp, "getgrnam", lambda x: type("grnam", (), {"gr_gid": 1000})())
    node.group = None
    assert node.group == group

    node.group = group
    assert node.group == group

    with pytest.raises(KeyError):
        monkeypatch.setattr(grp, "getgrnam", lambda x: (_ for _ in ()).throw(KeyError))
        node.group = "invalidgroup"
