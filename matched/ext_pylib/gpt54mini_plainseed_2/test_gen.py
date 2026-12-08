import os
from types import SimpleNamespace

import pytest

from ext_pylib.files.node import Node


class DummyNode(Node):
    def __init__(self, atts=None):
        self.create_calls = 0
        super().__init__(atts)

    def create(self):
        self.create_calls += 1
        return True


def test_init_without_path_sets_stub_path_and_str():
    node = Node({})
    assert node.path is None
    assert str(node) == "<files.Node:stub>"


def test_init_with_path_normalizes_double_slashes():
    node = Node({"path": "//tmp//foo///bar"})
    assert node.path == "/tmp/foo/bar"


def test_path_setter_rejects_empty_string():
    node = Node({})
    with pytest.raises(ValueError):
        node.path = ""


def test_path_setter_rejects_invalid_characters():
    node = Node({})
    with pytest.raises(ValueError):
        node.path = "bad*path"


def test_name_returns_last_component_and_handles_trailing_slash():
    assert Node({"path": "/tmp/example.txt"}).name == "example.txt"
    assert Node({"path": "/tmp/example.txt/"}).name == "example.txt"


def test_parent_node_for_root_and_none_path():
    assert Node({"path": "/"}).parent_node is None
    assert Node({}).parent_node is None


def test_parent_node_for_absolute_and_relative_paths():
    abs_parent = Node({"path": "/tmp/foo/bar"}).parent_node
    rel_parent = Node({"path": "foo/bar"}).parent_node
    rel_dir_parent = Node({"path": "foo/"}).parent_node

    assert isinstance(abs_parent, Node)
    assert abs_parent.path == "/tmp/"
    assert rel_parent.path == "foo/"
    assert rel_dir_parent.path == "foo/.."


def test_string_add_and_radd_use_path_string():
    node = Node({"path": "/tmp/foo"})
    assert node + ".bak" == "/tmp/foo.bak"
    assert "prefix:" + node == "prefix:/tmp/foo"


def test_repr_includes_class_name_and_attributes():
    node = Node({"path": "/tmp/foo", "perms": 0o644, "owner": "alice", "group": "staff"})
    rep = repr(node)
    assert rep.startswith("Node(")
    assert "'path' : '/tmp/foo'" in rep
    assert "'perms' : 0o644" in rep
    assert "'owner' : 'alice'" in rep
    assert "'group' : 'staff'" in rep


def test_get_atts_returns_expected_dict_and_string_form():
    node = Node({"path": "/tmp/foo", "perms": 0o600, "owner": "alice", "group": "staff"})
    atts = node.get_atts()
    assert atts == {
        "path": "/tmp/foo",
        "perms": 0o600,
        "owner": "alice",
        "group": "staff",
    }
    s = node.get_atts(string=True)
    assert s == "{'path' : '/tmp/foo', 'perms' : 0o600, 'owner' : 'alice', 'group' : 'staff'}"


def test_perms_setter_accepts_int_and_string_and_formatting():
    node = Node({"path": "/tmp/foo"})
    node.perms = 0o644
    assert node.perms == 420
    assert node.perms_as_string() == "0o644"

    node.perms = "420"
    assert node.perms == 420
    assert node.perms_as_string(420) == "0o644"


def test_perms_setter_rejects_out_of_range_and_invalid_string():
    node = Node({"path": "/tmp/foo"})
    with pytest.raises(ValueError):
        node.perms = 512

    with pytest.raises(ValueError):
        node.perms = "not-an-int"


def test_owner_setter_defaults_to_current_username_and_validates(monkeypatch):
    monkeypatch.setattr("ext_pylib.files.node.get_current_username", lambda: "currentuser")

    def fake_getpwnam(name):
        if name == "alice":
            return SimpleNamespace(pw_uid=123)
        raise KeyError(name)

    monkeypatch.setattr("ext_pylib.files.node.pwd.getpwnam", fake_getpwnam)

    node = Node({"path": "/tmp/foo"})
    node.owner = None
    assert node.owner == "currentuser"

    node.owner = "alice"
    assert node.owner == "alice"

    with pytest.raises(KeyError):
        node.owner = "missing"


def test_group_setter_defaults_to_current_group_and_validates(monkeypatch):
    monkeypatch.setattr("ext_pylib.files.node.get_current_groupname", lambda: "currentgroup")

    def fake_getgrnam(name):
        if name == "staff":
            return SimpleNamespace(gr_gid=456)
        raise KeyError(name)

    monkeypatch.setattr("ext_pylib.files.node.grp.getgrnam", fake_getgrnam)

    node = Node({"path": "/tmp/foo"})
    node.group = None
    assert node.group == "currentgroup"

    node.group = "staff"
    assert node.group == "staff"

    with pytest.raises(KeyError):
        node.group = "missing"


def test_exists_uses_os_path_exists(monkeypatch):
    node = Node({"path": "/tmp/foo"})
    monkeypatch.setattr("ext_pylib.files.node.os.path.exists", lambda p: p == "/tmp/foo")
    assert node.exists() is True

    node2 = Node({"path": "/tmp/missing"})
    assert node2.exists() is False


def test_chmod_no_path_returns_true_and_missing_path_raises(monkeypatch):
    assert Node({}).chmod() is True

    node = Node({"path": "/tmp/missing"})
    monkeypatch.setattr(node, "exists", lambda: False)
    with pytest.raises(IOError):
        node.chmod()


def test_chmod_calls_os_chmod_and_handles_failure(monkeypatch):
    node = Node({"path": "/tmp/foo", "perms": 0o600})

    monkeypatch.setattr(node, "exists", lambda: True)
    called = {}

    def fake_chmod(path, perms):
        called["path"] = path
        called["perms"] = perms

    monkeypatch.setattr("ext_pylib.files.node.os.chmod", fake_chmod)
    assert node.chmod() is True
    assert called == {"path": "/tmp/foo", "perms": 0o600}

    def failing_chmod(path, perms):
        raise OSError("boom")

    monkeypatch.setattr("ext_pylib.files.node.os.chmod", failing_chmod)
    assert node.chmod(0o644) is False


def test_chown_defaults_to_current_owner_and_group_and_calls_os_chown(monkeypatch):
    monkeypatch.setattr("ext_pylib.files.node.get_current_username", lambda: "currentuser")
    monkeypatch.setattr("ext_pylib.files.node.get_current_groupname", lambda: "currentgroup")

    monkeypatch.setattr("ext_pylib.files.node.pwd.getpwnam", lambda name: SimpleNamespace(pw_uid=111))
    monkeypatch.setattr("ext_pylib.files.node.grp.getgrnam", lambda name: SimpleNamespace(gr_gid=222))

    called = {}
    monkeypatch.setattr(
        "ext_pylib.files.node.os.chown",
        lambda path, uid, gid: called.update({"path": path, "uid": uid, "gid": gid}),
    )

    node = Node({"path": "/tmp/foo"})
    monkeypatch.setattr(node, "exists", lambda: True)
    assert node.chown() is True
    assert called == {"path": "/tmp/foo", "uid": 111, "gid": 222}


def test_verify_returns_true_for_stub_node():
    assert Node({}).verify() is True


def test_verify_when_missing_and_repair_false_returns_false(monkeypatch):
    node = DummyNode({"path": "/tmp/missing"})
    monkeypatch.setattr(node, "exists", lambda: False)
    assert node.verify(repair=False) is False
    assert node.create_calls == 0


def test_verify_repairs_missing_node_by_creating_and_rechecking(monkeypatch):
    node = DummyNode({"path": "/tmp/missing"})
    state = {"exists": False}

    monkeypatch.setattr(node, "exists", lambda: state["exists"])

    def fake_create():
        node.create_calls += 1
        state["exists"] = True
        return True

    monkeypatch.setattr(node, "create", fake_create)

    assert node.verify(repair=True) is True
    assert node.create_calls == 1


def test_repair_delegates_to_verify_true(monkeypatch):
    node = Node({"path": "/tmp/foo"})
    called = {}

    def fake_verify(repair=False):
        called["repair"] = repair
        return True

    monkeypatch.setattr(node, "verify", fake_verify)
    assert node.repair() is True
    assert called == {"repair": True}
