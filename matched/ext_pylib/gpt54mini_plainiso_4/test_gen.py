import os
import pwd
import grp
import pytest

from ext_pylib.files.node import Node


class DummyNode(Node):
    def __init__(self, atts=None):
        self.create_calls = 0
        super().__init__(atts)

    def create(self):
        self.create_calls += 1
        return True


def test_init_without_path_sets_stub_and_str_repr():
    node = Node()
    assert node.path is None
    assert str(node) == "<files.Node:stub>"
    assert "Node({'path' : None" in repr(node)


def test_init_with_attributes_sets_values():
    node = Node({"path": "/tmp/example", "perms": 0o600, "owner": "root", "group": "root"})
    assert node.path == "/tmp/example"
    assert node.perms == 0o600
    assert node.owner == "root"
    assert node.group == "root"


def test_path_normalizes_double_slashes():
    node = Node({"path": "/tmp//foo///bar"})
    assert node.path == "/tmp/foo/bar"


def test_path_empty_string_raises_value_error():
    with pytest.raises(ValueError):
        Node({"path": ""})


def test_path_with_invalid_characters_raises_value_error():
    with pytest.raises(ValueError):
        Node({"path": "/tmp/bad$name"})


def test_name_and_parent_node_for_absolute_path():
    node = Node({"path": "/tmp/example/file.txt"})
    assert node.name == "file.txt"
    parent = node.parent_node
    assert isinstance(parent, Node)
    assert parent.path == "/tmp/example/"


def test_name_and_parent_node_for_root_and_none():
    assert Node({"path": "/"}).parent_node is None
    assert Node().name is None
    assert Node().parent_node is None


def test_parent_node_for_relative_path_and_trailing_slash():
    assert Node({"path": "foo/"}).parent_node.path == "foo/.."
    assert Node({"path": "foo/bar"}).parent_node.path == "foo/"


def test_perms_setter_accepts_int_and_string_and_stringify():
    node = Node({"path": "/tmp/a"})
    node.perms = "420"
    assert node.perms == 420
    assert node.perms_as_string() == "0o644"
    assert node.perms_as_string(511) == "0o777"


def test_perms_setter_none_and_invalid_value_raises():
    node = Node({"path": "/tmp/a"})
    node.perms = None
    assert node.perms is None
    with pytest.raises(ValueError):
        node.perms = 512


def test_owner_and_group_default_to_current_identity(monkeypatch):
    monkeypatch.setattr("ext_pylib.files.node.get_current_username", lambda: "curuser")
    monkeypatch.setattr("ext_pylib.files.node.get_current_groupname", lambda: "curgroup")
    node = Node({"path": "/tmp/a"})
    node.owner = None
    node.group = None
    assert node.owner == "curuser"
    assert node.group == "curgroup"


def test_owner_and_group_invalid_raise_keyerror(monkeypatch):
    def fake_getpwnam(name):
        raise KeyError(name)

    def fake_getgrnam(name):
        raise KeyError(name)

    monkeypatch.setattr(pwd, "getpwnam", fake_getpwnam)
    monkeypatch.setattr(grp, "getgrnam", fake_getgrnam)

    node = Node({"path": "/tmp/a"})
    with pytest.raises(KeyError):
        node.owner = "missinguser"
    with pytest.raises(KeyError):
        node.group = "missinggroup"


def test_get_atts_string_and_dict(monkeypatch):
    monkeypatch.setattr("ext_pylib.files.node.get_current_username", lambda: "u")
    monkeypatch.setattr("ext_pylib.files.node.get_current_groupname", lambda: "g")
    node = Node({"path": "/tmp/a"})
    node.perms = 0o644
    node.owner = "u"
    node.group = "g"

    d = node.get_atts()
    assert d == {"path": "/tmp/a", "perms": 420, "owner": "u", "group": "g"}

    s = node.get_atts(string=True)
    assert "'path' : '/tmp/a'" in s
    assert "'perms' : 0o644" in s
    assert "'owner' : 'u'" in s
    assert "'group' : 'g'" in s


def test_exists_returns_false_for_stub_and_true_for_existing(monkeypatch):
    assert Node().exists() is False
    node = Node({"path": "/tmp/a"})
    monkeypatch.setattr(os.path, "exists", lambda path: path == "/tmp/a")
    assert node.exists() is True
    monkeypatch.setattr(os.path, "exists", lambda path: False)
    assert node.exists() is False


def test_chmod_returns_true_for_stub_and_calls_os_chmod(monkeypatch):
    assert Node().chmod() is True

    called = {}

    def fake_exists(path):
        return True

    def fake_chmod(path, perms):
        called["args"] = (path, perms)

    node = Node({"path": "/tmp/a", "perms": 0o600})
    monkeypatch.setattr(node, "exists", lambda: True)
    monkeypatch.setattr(os, "chmod", fake_chmod)
    assert node.chmod() is True
    assert called["args"] == ("/tmp/a", 0o600)


def test_chmod_raises_when_missing_path_on_disk(monkeypatch):
    node = Node({"path": "/tmp/a", "perms": 0o600})
    monkeypatch.setattr(node, "exists", lambda: False)
    with pytest.raises(IOError):
        node.chmod()


def test_chown_returns_true_for_stub_and_calls_os_chown(monkeypatch):
    assert Node().chown() is True

    node = Node({"path": "/tmp/a", "owner": "alice", "group": "staff"})
    monkeypatch.setattr(node, "exists", lambda: True)
    monkeypatch.setattr(pwd, "getpwnam", lambda name: type("P", (), {"pw_uid": 123})())
    monkeypatch.setattr(grp, "getgrnam", lambda name: type("G", (), {"gr_gid": 456})())

    called = {}

    def fake_chown(path, uid, gid):
        called["args"] = (path, uid, gid)

    monkeypatch.setattr(os, "chown", fake_chown)
    assert node.chown() is True
    assert called["args"] == ("/tmp/a", 123, 456)


def test_verify_returns_true_for_stub_and_repairs_missing_node(monkeypatch):
    assert Node().verify() is True

    node = DummyNode({"path": "/tmp/a"})
    monkeypatch.setattr(node, "exists", lambda: False)

    calls = {"exists": 0}

    def fake_exists():
        calls["exists"] += 1
        return calls["exists"] > 1

    monkeypatch.setattr(node, "exists", fake_exists)
    assert node.verify(repair=True) is True
    assert node.create_calls == 1


def test_verify_detects_mismatched_permissions_and_repairs(monkeypatch):
    node = DummyNode({"path": "/tmp/a", "perms": 0o600})
    monkeypatch.setattr(node, "exists", lambda: True)
    monkeypatch.setattr(node, "actual_perms", 0o644, raising=False)

    chmod_calls = {"count": 0}

    def fake_chmod(perms=None):
        chmod_calls["count"] += 1
        assert perms is None
        monkeypatch.setattr(node, "actual_perms", 0o600, raising=False)
        return True

    monkeypatch.setattr(node, "chmod", fake_chmod)
    monkeypatch.setattr(node, "actual_owner", "root", raising=False)
    monkeypatch.setattr(node, "actual_group", "root", raising=False)

    assert node.verify(repair=True) is True
    assert chmod_calls["count"] == 1
