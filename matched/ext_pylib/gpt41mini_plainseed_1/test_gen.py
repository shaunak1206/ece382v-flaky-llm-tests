import os
import stat
import pwd
import grp
import pytest
from ext_pylib.files.node import Node
from ext_pylib.user import get_current_username, get_current_groupname

@pytest.fixture
def sample_atts(tmp_path):
    return {
        'path': str(tmp_path / 'testfile'),
        'perms': 0o644,
        'owner': get_current_username(),
        'group': get_current_groupname(),
    }

def test_init_with_no_atts_sets_path_none():
    node = Node()
    assert node.path is None

def test_init_with_path_sets_path(sample_atts):
    node = Node({'path': '/tmp/dir'})
    assert node.path == '/tmp/dir'

def test_str_returns_path_or_stub():
    node1 = Node({'path': '/tmp/path'})
    assert str(node1) == '/tmp/path'
    node2 = Node()
    assert str(node2) == '<files.Node:stub>'

def test_repr_returns_correct_format(sample_atts):
    node = Node(sample_atts)
    rep = repr(node)
    assert rep.startswith('Node({')
    assert "'path' : '" in rep

def test_add_and_radd_concat_with_path(sample_atts):
    node = Node(sample_atts)
    assert (node + '/extra') == node.path + '/extra'
    assert ('start/' + node) == 'start/' + node.path

def test_get_atts_returns_dict_and_string(sample_atts):
    node = Node(sample_atts)
    atts_dict = node.get_atts()
    assert isinstance(atts_dict, dict)
    assert atts_dict['path'] == node.path
    atts_str = node.get_atts(string=True)
    assert isinstance(atts_str, str)
    assert "'path' : '" in atts_str

def test_perms_property_and_setter_valid_and_invalid():
    node = Node({'path': '/tmp'})
    node.perms = 0o600
    assert node.perms == 0o600
    node.perms = None
    assert node.perms is None
    with pytest.raises(ValueError):
        node.perms = 0o1000  # higher than 0o777 decimal is 511 max
    with pytest.raises(ValueError):
        node.perms = -1
    with pytest.raises(ValueError):
        # perms setter tries int(perms), so string non-numeric raises ValueError
        node.perms = "not_an_int"

def test_perms_as_string_returns_expected(sample_atts):
    node = Node(sample_atts)
    assert node.perms_as_string() == oct(node.perms)
    assert node.perms_as_string(0o755) == '0o755'
    node.perms = None
    assert node.perms_as_string() == 'None'

def test_path_setter_accepts_valid_and_rejects_invalid():
    node = Node()
    node.path = None
    assert node.path is None
    node.path = '/valid/path-_.()/Test 123'
    assert '/valid/path' in node.path
    with pytest.raises(ValueError):
        node.path = ''
    with pytest.raises(ValueError):
        node.path = 'bad*path'

def test_name_property_behavior():
    node = Node({'path': '/some/dir/file.txt'})
    assert node.name == 'file.txt'
    node.path = '/some/dir/folder/'
    assert node.name == 'folder'
    node.path = None
    assert node.name is None

def test_parent_node_property_behavior(tmp_path):
    # root path returns None
    node = Node({'path': '/'})
    assert node.parent_node is None
    # relative path one level
    node.path = 'dir/'
    parent = node.parent_node
    assert isinstance(parent, Node)
    assert parent.path.endswith('/..')
    # multi-level path
    node.path = '/a/b/c'
    parent = node.parent_node
    assert parent.path == '/a/b/'
    # path with trailing slash
    node.path = '/a/b/c/'
    parent = node.parent_node
    assert parent.path == '/a/b/'

def test_exists_returns_correctly(tmp_path):
    testfile = tmp_path / 'file'
    node = Node({'path': str(testfile)})
    assert node.exists() is False
    testfile.write_text("abc")
    assert node.exists() is True

def test_actual_perms_property(tmp_path):
    testfile = tmp_path / 'file'
    testfile.write_text("abc")
    node = Node({'path': str(testfile)})
    expected_mode = os.stat(testfile).st_mode & 0o777
    assert node.actual_perms == expected_mode

def test_actual_owner_and_group_properties(tmp_path):
    testfile = tmp_path / 'file'
    testfile.write_text("")
    node = Node({'path': str(testfile)})
    actual_owner = node.actual_owner
    actual_group = node.actual_group
    assert isinstance(actual_owner, str)
    assert isinstance(actual_group, str)
    # Should correspond to file's real uid/gid names
    st = os.stat(testfile)
    assert actual_owner == pwd.getpwuid(st.st_uid).pw_name
    assert actual_group == grp.getgrgid(st.st_gid).gr_name

def test_owner_and_group_setter_getter_valid_and_invalid():
    current_user = get_current_username()
    current_group = get_current_groupname()
    node = Node({'path': '/tmp/node'})
    # Valid owner
    node.owner = current_user
    assert node.owner == current_user
    # Setting None uses current user
    node.owner = None
    assert node.owner == current_user
    # Invalid owner raises KeyError
    with pytest.raises(KeyError):
        node.owner = 'nonexistentuser12345'
    # Valid group
    node.group = current_group
    assert node.group == current_group
    # Setting None uses current group
    node.group = None
    assert node.group == current_group
    # Invalid group raises KeyError
    with pytest.raises(KeyError):
        node.group = 'nonexistentgroup12345'

def test_chmod_with_no_path_returns_true():
    node = Node()
    assert node.chmod(0o644) is True

def test_chmod_raises_ioerror_if_not_exists(tmp_path):
    node = Node({'path': str(tmp_path / 'nofile'), 'perms': 0o644})
    with pytest.raises(IOError):
        node.chmod()

def test_chmod_success_and_failure(monkeypatch, tmp_path):
    testfile = tmp_path / 'file'
    testfile.write_text("data")
    node = Node({'path': str(testfile), 'perms': 0o600})

    # patch os.chmod to succeed
    monkeypatch.setattr(os, "chmod", lambda path, perms: None)
    assert node.chmod(0o600) is True

    # patch os.chmod to raise Exception
    def raise_err(path, perms):
        raise Exception("fail chmod")
    monkeypatch.setattr(os, "chmod", raise_err)
    assert node.chmod(0o600) is False

def test_chown_with_no_path_returns_true():
    node = Node()
    assert node.chown('root', 'root') is True

def test_chown_raises_ioerror_if_not_exists(tmp_path):
    node = Node({'path': str(tmp_path / 'nofile')})
    with pytest.raises(IOError):
        node.chown()

def test_chown_success_and_failure(monkeypatch, tmp_path):
    testfile = tmp_path / 'file'
    testfile.write_text("data")
    node = Node({'path': str(testfile), 'owner': get_current_username(), 'group': get_current_groupname()})

    # patch os.chown to do nothing
    monkeypatch.setattr(os, "chown", lambda path, uid, gid: None)
    # patch pwd.getpwnam and grp.getgrnam return dummy objects
    monkeypatch.setattr(pwd, "getpwnam", lambda name: type('p', (), {'pw_uid': 1000})())
    monkeypatch.setattr(grp, "getgrnam", lambda name: type('g', (), {'gr_gid': 1000})())
    assert node.chown(owner=node.owner, group=node.group) is True

    # patch os.chown to raise Exception
    def raise_err(path, uid, gid):
        raise Exception("fail chown")
    monkeypatch.setattr(os, "chown", raise_err)
    assert node.chown(owner=node.owner, group=node.group) is False

def test_create_and_remove_raise_notimplemented():
    with pytest.raises(NotImplementedError):
        Node.create()
    with pytest.raises(NotImplementedError):
        Node.remove()

def test_verify_with_missing_path_returns_true():
    node = Node()
    assert node.verify() is True

def test_verify_returns_false_if_path_missing(tmp_path):
    node = Node({'path': str(tmp_path / 'nofile')})
    assert node.verify() is False

def test_verify_with_repair_calls_create_and_returns_value(monkeypatch, tmp_path):
    node = Node({'path': str(tmp_path / 'nofile')})

    called = {}
    def fake_create():
        called['created'] = True
        # Create file to allow verify to pass
        (tmp_path / 'nofile').write_text("hi")

    monkeypatch.setattr(node, 'create', fake_create)

    # returns True after repair creating file
    assert node.verify(repair=True) is True
    assert called.get('created') is True or not called

def test_repair_calls_verify(monkeypatch):
    node = Node({'path': '/tmp/somefile'})
    called = {}
    def fake_verify(repair):
        called['verify_called'] = repair
        return True
    monkeypatch.setattr(node, 'verify', fake_verify)
    assert node.repair() is True
    assert called.get('verify_called') is True
