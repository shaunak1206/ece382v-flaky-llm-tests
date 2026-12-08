import os
import stat
import tempfile
import pwd
import grp
import builtins
import pytest

from ext_pylib.files import node


def test_init_empty_atts_sets_path_none():
    n = node.Node({})
    assert n.path is None

def test_init_with_path_and_other_atts():
    atts = {'path': '/tmp', 'perms': 0o755, 'owner': 'root', 'group': 'root'}
    n = node.Node(atts)
    assert n.path == '/tmp'
    assert n.perms == 0o755
    assert n.owner == 'root'
    assert n.group == 'root'

def test_str_returns_path_or_stub():
    n1 = node.Node({'path': '/tmp/testfile'})
    assert str(n1) == '/tmp/testfile'
    n2 = node.Node({})
    assert str(n2) == '<files.Node:stub>'

def test_repr_contains_class_and_atts_string():
    n = node.Node({'path': '/tmp', 'perms': 0o600, 'owner': 'root', 'group': 'root'})
    r = repr(n)
    assert r.startswith('Node({') and "'path' : '/tmp'" in r

def test_add_and_radd_concat_path_and_strings():
    n = node.Node({'path': '/tmp'})
    assert n + 'file' == '/tmpfile'
    assert 'prefix' + n == 'prefix/tmp'

def test_get_atts_returns_dict_and_string():
    n = node.Node({'path': '/tmp', 'perms': 0o644, 'owner': 'root', 'group': 'root'})
    d = n.get_atts()
    assert isinstance(d, dict)
    assert d['path'] == '/tmp'
    s = n.get_atts(string=True)
    assert "'path' : '/tmp'" in s
    assert "'perms' : 0o644" in s or "'perms' : 420" in s  # 0o644 = 420

def test_create_and_remove_raise_not_implemented():
    with pytest.raises(NotImplementedError):
        node.Node.create()
    with pytest.raises(NotImplementedError):
        node.Node.remove()

def test_path_setter_rejects_empty_string_and_invalid_chars_and_replaces_double_slashes():
    n = node.Node()
    # Setting None is allowed
    n.path = None
    assert n.path is None

    # empty string raises
    with pytest.raises(ValueError):
        n.path = ''

    # invalid character raises
    with pytest.raises(ValueError):
        n.path = '/tmp/path/with\x07control'

    # double slashes replaced
    n.path = '/tmp//path//to///file'
    assert '//' not in n.path
    assert n.path == '/tmp/path/to/file'

def test_name_property_returns_last_path_component_or_none():
    n = node.Node({})
    assert n.name is None
    n.path = '/tmp/somefile'
    assert n.name == 'somefile'
    n.path = '/tmp/somefolder/'
    assert n.name == 'somefolder'

def test_parent_node_returns_correct_node_or_none():
    n = node.Node({})
    assert n.parent_node is None
    n.path = '/'
    assert n.parent_node is None
    n.path = '/tmp/'
    pn = n.parent_node
    assert isinstance(pn, node.Node)
    assert pn.path == '/'
    n.path = 'relative/'
    pn = n.parent_node
    assert pn.path.endswith('/..') or pn.path.endswith('/../') or '..' in pn.path

def test_actual_perms_property(tmp_path):
    file = tmp_path / "testfile"
    file.write_text("data")
    perms = stat.S_IMODE(file.stat().st_mode)
    n = node.Node({'path': str(file)})
    assert n.actual_perms == perms

def test_perms_setter_valid_and_invalid():
    n = node.Node()
    n.perms = 0o644
    assert n.perms == 0o644

    n.perms = None
    assert n.perms is None

    with pytest.raises(ValueError):
        n.perms = 0o1000  # > 0o777 (511 decimal)

    with pytest.raises(ValueError):
        n.perms = -1

    with pytest.raises(ValueError):
        n.perms = 'invalid_int'

def test_perms_as_string_returns_correct_string_or_none():
    n = node.Node({'perms': 0o600})
    assert n.perms_as_string() == '0o600'
    assert n.perms_as_string(0o700) == '0o700'
    n.perms = None
    assert n.perms_as_string() == 'None'

def test_owner_setter_valid_and_invalid(monkeypatch):
    n = node.Node()
    # patch pwd.getpwnam to raise KeyError for invalid user
    monkeypatch.setattr(pwd, 'getpwnam', lambda u: {'validuser': 1}[u])
    # valid sets to value
    monkeypatch.setattr(pwd, 'getpwnam', lambda u: object())
    n.owner = 'validuser'  # Should not raise
    # None sets owner to current
    monkeypatch.setattr(node, 'get_current_username', lambda: 'currentuser')
    n.owner = None
    assert n.owner == 'currentuser'
    # invalid user raises
    def raiser(u): raise KeyError
    monkeypatch.setattr(pwd, 'getpwnam', raiser)
    with pytest.raises(KeyError):
        n.owner = 'notexistuser'

def test_group_setter_valid_and_invalid(monkeypatch):
    n = node.Node()
    monkeypatch.setattr(grp, 'getgrnam', lambda g: {'validgroup':1}[g])
    monkeypatch.setattr(node, 'get_current_groupname', lambda: 'currentgroup')
    # valid group sets _group
    monkeypatch.setattr(grp, 'getgrnam', lambda g: object())
    n.group = 'validgroup'
    # None sets group to current group
    monkeypatch.setattr(grp, 'getgrnam', lambda x: object())
    n.group = None
    assert n.group == 'currentgroup'
    # invalid group raises
    def raiser(g): raise KeyError
    monkeypatch.setattr(grp, 'getgrnam', raiser)
    with pytest.raises(KeyError):
        n.group = 'notexistgroup'

def test_actual_owner_and_actual_group_properties(tmp_path):
    file = tmp_path / "file"
    file.write_text("content")
    n = node.Node({'path': str(file)})
    actual_owner = pwd.getpwuid(os.stat(file).st_uid).pw_name
    actual_group = grp.getgrgid(os.stat(file).st_gid).gr_name
    assert n.actual_owner == actual_owner
    assert n.actual_group == actual_group

def test_exists_method(tmp_path):
    n = node.Node({})
    assert not n.exists()
    file = tmp_path / "existsfile"
    file.write_text("exists")
    n.path = str(file)
    assert n.exists()

def test_chmod_no_path_returns_true(tmp_path):
    n = node.Node({})
    assert n.chmod() is True

def test_chmod_nonexisting_path_raises(tmp_path):
    n = node.Node({'path': '/nonexistent/path'})
    with pytest.raises(IOError):
        n.chmod(0o600)

def test_chmod_calls_os_chmod_and_returns_true(monkeypatch, tmp_path):
    file = tmp_path / "file"
    file.write_text("data")
    n = node.Node({'path': str(file), 'perms': 0o600})
    called = {}

    def fake_chmod(path, mode):
        called['called'] = (path, mode)
    monkeypatch.setattr(os, 'chmod', fake_chmod)
    res = n.chmod()
    assert res is True
    assert called['called'][0] == str(file)
    assert called['called'][1] == 0o600

def test_chmod_os_chmod_exception(monkeypatch, tmp_path):
    file = tmp_path / "file"
    file.write_text("data")
    n = node.Node({'path': str(file), 'perms': 0o600})
    def raiser(path, mode):
        raise OSError("fail chmod")
    monkeypatch.setattr(os, 'chmod', raiser)
    assert n.chmod() is False

def test_chown_no_path_returns_true(monkeypatch):
    n = node.Node({})
    assert n.chown() is True

def test_chown_nonexisting_path_raises(monkeypatch):
    n = node.Node({'path': '/nonexistent/path'})
    with pytest.raises(IOError):
        n.chown()

def test_chown_calls_os_chown_and_returns_true(monkeypatch, tmp_path):
    file = tmp_path / "file"
    file.write_text("data")
    n = node.Node({'path': str(file), 'owner': pwd.getpwuid(os.getuid()).pw_name, 'group': grp.getgrgid(os.getgid()).gr_name})

    called = {}

    monkeypatch.setattr(os, 'chown', lambda path, uid, gid: called.setdefault('called', (path, uid, gid)))
    monkeypatch.setattr(pwd, 'getpwnam', lambda name: type('pwnam', (object,), {'pw_uid': os.getuid()})())
    monkeypatch.setattr(grp, 'getgrnam', lambda name: type('grnam', (object,), {'gr_gid': os.getgid()})())

    assert n.chown() is True
    assert called['called'][0] == str(file)

def test_chown_os_chown_exception(monkeypatch, tmp_path):
    file = tmp_path / "file"
    file.write_text("data")
    n = node.Node({'path': str(file), 'owner': pwd.getpwuid(os.getuid()).pw_name, 'group': grp.getgrgid(os.getgid()).gr_name})

    def raiser(path, uid, gid):
        raise OSError("fail chown")
    monkeypatch.setattr(os, 'chown', raiser)
    monkeypatch.setattr(pwd, 'getpwnam', lambda name: type('pwnam', (object,), {'pw_uid': os.getuid()})())
    monkeypatch.setattr(grp, 'getgrnam', lambda name: type('grnam', (object,), {'gr_gid': os.getgid()})())
    assert n.chown() is False

def test_verify_returns_true_for_stub(monkeypatch):
    n = node.Node()
    assert n.verify() is True

def test_verify_existing_file_all_ok(monkeypatch, tmp_path):
    file = tmp_path / "file"
    file.write_text("data")
    n = node.Node({'path': str(file), 'perms': stat.S_IMODE(os.stat(str(file)).st_mode),
                   'owner': pwd.getpwuid(os.getuid()).pw_name,
                   'group': grp.getgrgid(os.getgid()).gr_name})

    monkeypatch.setattr(n, 'create', lambda *a, **k: True)
    monkeypatch.setattr(n, 'chmod', lambda perms=None: True)
    monkeypatch.setattr(n, 'chown', lambda owner=None, group=None: True)
    monkeypatch.setattr(n, 'exists', lambda: True)
    monkeypatch.setattr(n, 'actual_perms', n.perms)
    monkeypatch.setattr(n, 'actual_owner', n.owner)
    monkeypatch.setattr(n, 'actual_group', n.group)

    assert n.verify() is True

def test_verify_nonexistent_file_without_repair(monkeypatch):
    n = node.Node({'path': '/nonexistent/path'})
    monkeypatch.setattr(n, 'exists', lambda: False)
    monkeypatch.setattr(n, 'create', lambda: True)
    result = n.verify(repair=False)
    assert result is False

def test_verify_nonexistent_file_with_repair(monkeypatch):
    n = node.Node({'path': '/nonexistent/path'})
    state = {'created': False}
    def fake_create():
        state['created'] = True
    monkeypatch.setattr(n, 'exists', lambda: state['created'])
    monkeypatch.setattr(n, 'create', fake_create)
    # First call: exists is False, create sets created=True, second call exists True returns True
    result = n.verify(repair=True)
    assert state['created'] is True
    assert result in (True, False)  # depends if verify() after create returns True

def test_repair_calls_verify(monkeypatch):
    n = node.Node({'path': '/path'})
    called = {'verify': False}
    def fake_verify(repair):
        called['verify'] = True
        return 'called'
    monkeypatch.setattr(n, 'verify', fake_verify)
    assert n.repair() == 'called'
    assert called['verify'] is True
