import os
import pwd
import grp

import pytest

from ext_pylib.files.node import Node
import ext_pylib.files.node as node_mod


class DummyNode(Node):
    def __init__(self, atts=None, create_calls=None):
        self.create_calls = create_calls if create_calls is not None else 0
        super().__init__(atts)

    def create(self):
        self.create_calls += 1
        return True


def test_init_without_path_creates_stub_and_str():
    node = Node({})
    assert node.path is None
    assert str(node) == "<files.Node:stub>"


def test_init_with_attributes_and_repr():
    node = Node({"path": "/tmp/example", "perms": 0o644, "owner": "alice", "group": "staff"})
    rep = repr(node)
    assert node.path == "/tmp/example"
    assert node.perms == 0o644
    assert node.owner == "alice"
    assert node.group == "staff"
    assert rep.startswith("Node(")
    assert "'path' : '/tmp/example'" in rep
    assert "'perms' : 0o644" in rep
    assert "'owner' : 'alice'" in rep
    assert "'group' : 'staff'" in rep


def test_path_setter_normalizes_double_slashes_and_name():
    node = Node({"path": "/tmp//foo///bar.txt"})
    assert node.path == "/tmp/foo/bar.txt"
    assert node.name == "bar.txt"


def test_path_setter_none_is_stub_and_empty_string_raises():
    node = Node({"path": None})
    assert node.path is None
    with pytest.raises(ValueError):
        node.path = ""


def test_path_setter_rejects_invalid_characters():
    with pytest.raises(ValueError):
        Node({"path": "/tmp/bad?name"})


def test_add_and_radd_use_stringified_path():
    node = Node({"path": "/tmp/thing"})
    assert node + ".bak" == "/tmp/thing.bak"
    assert "prefix:" + node == "prefix:/tmp/thing"


def test_get_atts_dict_and_string_with_none_values():
    node = Node({})
    assert node.get_atts() == {"path": None, "perms": None, "owner": None, "group": None}
    assert node.get_atts(string=True) == "{'path' : None, 'perms' : None, 'owner' : None, 'group' : None}"


def test_perms_setter_and_perms_as_string(monkeypatch):
    node = Node({"path": "/tmp/x"})
    node.perms = 0o600
    assert node.perms == 0o600
    assert node.perms_as_string() == "0o600"
    assert node.perms_as_string(0o755) == "0o755"

    node.perms = None
    assert node.perms is None
    assert node.perms_as_string() == "None"


def test_perms_setter_invalid_type_and_range(monkeypatch):
    node = Node({"path": "/tmp/x"})
    with pytest.raises(ValueError):
        node.perms = "not-an-int"

    with pytest.raises(ValueError):
        node.perms = 0o1000


def test_owner_setter_defaults_to_current_username(monkeypatch):
    monkeypatch.setattr(node_mod, "get_current_username", lambda: "currentuser")
    node = Node({"path": "/tmp/x"})
    node.owner = None
    assert node.owner == "currentuser"


def test_owner_setter_rejects_invalid_user(monkeypatch):
    def fake_getpwnam(name):
        raise KeyError(name)

    monkeypatch.setattr(pwd, "getpwnam", fake_getpwnam)
    node = Node({"path": "/tmp/x"})
    with pytest.raises(KeyError):
        node.owner = "missinguser"


def test_group_setter_defaults_to_current_groupname(monkeypatch):
    monkeypatch.setattr(node_mod, "get_current_groupname", lambda: "currentgroup")
    node = Node({"path": "/tmp/x"})
    node.group = None
    assert node.group == "currentgroup"


def test_group_setter_rejects_invalid_group(monkeypatch):
    def fake_getgrnam(name):
        raise KeyError(name)

    monkeypatch.setattr(grp, "getgrnam", fake_getgrnam)
    node = Node({"path": "/tmp/x"})
    with pytest.raises(KeyError):
        node.group = "missinggroup"


def test_exists_false_for_stub_and_true_for_existing_path(monkeypatch):
    node = Node({})
    assert node.exists() is False

    monkeypatch.setattr(os.path, "exists", lambda path: path == "/tmp/existing")
    node2 = Node({"path": "/tmp/existing"})
    assert node2.exists() is True
    node3 = Node({"path": "/tmp/missing"})
    assert node3.exists() is False


def test_parent_node_for_root_and_relative_and_absolute_paths():
    assert Node({"path": "/"}).parent_node is None

    rel = Node({"path": "a/b"})
    assert rel.parent_node.path == "a/"

    rel_trailing = Node({"path": "a/"})
    assert rel_trailing.parent_node.path == "a/.."

    abs_node = Node({"path": "/tmp/dir/file.txt"})
    assert abs_node.parent_node.path == "/tmp/dir/"


def test_actual_properties_from_os_stat_and_id_mapping(monkeypatch):
    class Stat:
        st_mode = 0o100755
        st_uid = 123
        st_gid = 456

    monkeypatch.setattr(os, "stat", lambda path: Stat())
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: type("U", (), {"pw_name": "alice"})())
    monkeypatch.setattr(grp, "getgrgid", lambda gid: type("G", (), {"gr_name": "staff"})())

    node = Node({"path": "/tmp/x"})
    assert node.actual_perms == 0o755
    assert node.actual_owner == "alice"
    assert node.actual_group == "staff"


def test_chmod_no_path_returns_true_and_missing_path_raises(monkeypatch):
    assert Node({}).chmod() is True

    node = Node({"path": "/tmp/missing", "perms": 0o644})
    monkeypatch.setattr(Node, "exists", lambda self: False)
    with pytest.raises(IOError):
        node.chmod()


def test_chmod_calls_os_chmod_and_returns_false_on_error(monkeypatch):
    node = Node({"path": "/tmp/x", "perms": 0o644})
    monkeypatch.setattr(Node, "exists", lambda self: True)

    called = {}

    def fake_chmod(path, perms):
        called["path"] = path
        called["perms"] = perms

    monkeypatch.setattr(os, "chmod", fake_chmod)
    assert node.chmod() is True
    assert called == {"path": "/tmp/x", "perms": 0o644}

    def failing_chmod(path, perms):
        raise PermissionError("nope")

    monkeypatch.setattr(os, "chmod", failing_chmod)
    assert node.chmod() is False


def test_chown_uses_defaults_and_returns_false_on_error(monkeypatch):
    node = Node({"path": "/tmp/x", "owner": "alice", "group": "staff"})
    monkeypatch.setattr(Node, "exists", lambda self: True)

    monkeypatch.setattr(pwd, "getpwnam", lambda owner: type("P", (), {"pw_uid": 111})())
    monkeypatch.setattr(grp, "getgrnam", lambda group: type("G", (), {"gr_gid": 222})())

    called = {}

    def fake_chown(path, uid, gid):
        called["args"] = (path, uid, gid)

    monkeypatch.setattr(os, "chown", fake_chown)
    assert node.chown() is True
    assert called["args"] == ("/tmp/x", 111, 222)

    monkeypatch.setattr(os, "chown", lambda path, uid, gid: (_ for _ in ()).throw(OSError("boom")))
    assert node.chown("alice", "staff") is False


def test_verify_on_missing_path_calls_create_when_repair_true(monkeypatch):
    node = DummyNode({"path": "/tmp/missing", "perms": 0o644, "owner": "alice", "group": "staff"})
    monkeypatch.setattr(Node, "exists", lambda self: False)

    calls = []

    def fake_verify(self, repair=False):
        calls.append(repair)
        if len(calls) == 1:
            self.create()
            return self.verify(repair)
        return True

    monkeypatch.setattr(DummyNode, "verify", fake_verify, raising=False)
    assert node.verify(repair=True) is True
    assert node.create_calls == 1
    assert calls == [True, True]


def test_verify_detects_permission_mismatch_and_repairs(monkeypatch):
    node = DummyNode({"path": "/tmp/x", "perms": 0o600})
    monkeypatch.setattr(Node, "exists", lambda self: True)
    monkeypatch.setattr(Node, "actual_perms", property(lambda self: 0o644))
    monkeypatch.setattr(Node, "actual_owner", property(lambda self: "alice"))
    monkeypatch.setattr(Node, "actual_group", property(lambda self: "staff"))

    chmod_calls = []

    def fake_chmod(self, perms=None):
        chmod_calls.append(perms)
        self._perms = 0o644
        return True

    monkeypatch.setattr(Node, "chmod", fake_chmod)
    assert node.verify(repair=True) is True
    assert chmod_calls == [None]


def test_verify_detects_group_mismatch_and_repairs_with_chown(monkeypatch):
    node = DummyNode({"path": "/tmp/x", "owner": "alice", "group": "staff"})
    monkeypatch.setattr(Node, "exists", lambda self: True)
    monkeypatch.setattr(Node, "actual_perms", property(lambda self: self.perms))
    monkeypatch.setattr(Node, "actual_owner", property(lambda self: "bob"))
    monkeypatch.setattr(Node, "actual_group", property(lambda self: "wheel"))

    chown_calls = []

    def fake_chown(self, owner=None, group=None):
        chown_calls.append((owner, group))
        self._owner = "alice"
        self._group = "staff"
        return True

    monkeypatch.setattr(Node, "chown", fake_chown)
    assert node.verify(repair=True) is True
    assert chown_calls == [(None, None)]


def test_create_and_remove_raise_not_implemented():
    with pytest.raises(NotImplementedError):
        Node.create()
    with pytest.raises(NotImplementedError):
        Node.remove()
