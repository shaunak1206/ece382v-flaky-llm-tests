import os
import stat
import pwd
import grp
import pytest
from ext_pylib.files import node

Node = node.Node

@pytest.fixture
def tmp_file(tmp_path):
    f = tmp_path / "file.txt"
    f.write_text("content")
    return str(f)

@pytest.fixture
def tmp_dir(tmp_path):
    d = tmp_path / "subdir"
    d.mkdir()
    return str(d)

def test_init_defaults():
    n = Node()
    assert n.path is None
    assert n.perms is None
    assert n.owner is None
    assert n.group is None

def test_init_with_attributes():
    atts = {
        'path': '/tmp/somefile',
        'perms': 0o600,
        'owner': 'root',
        'group': 'root'
    }
    n = Node(atts)
    assert n.path == '/tmp/somefile'
    assert n.perms == 0o600
    assert n.owner == 'root'
    assert n.group == 'root'

def test_str_and_repr_and_add(tmp_file):
    n = Node({'path': tmp_file})
    # __str__ returns path
    assert str(n) == tmp_file
    # __repr__ includes class name and string atts
    r = repr(n)
    assert r.startswith('Node(')
    # __add__ and __radd__ concatenations
    s1 = n + " suffix"
    s2 = "prefix " + n
    assert s1 == tmp_file + " suffix"
    assert s2 == "prefix " + tmp_file

def test_get_atts_dict_and_string(tmp_file):
    n = Node({'path': tmp_file, 'perms': 0o644, 'owner': 'root', 'group': 'root'})
    d = n.get_atts(string=False)
    assert isinstance(d, dict)
    assert d['path'] == tmp_file
    assert d['perms'] == 0o644
    assert d['owner'] == 'root'
    assert d['group'] == 'root'
    s = n.get_atts(string=True)
    assert "'path' :" in s
    assert "'perms' :" in s
    assert "'owner' :" in s
    assert "'group' :" in s

def test_create_and_remove_notimplemented():
    with pytest.raises(NotImplementedError):
        Node.create()
    with pytest.raises(NotImplementedError):
        Node.remove()

def test_chmod_on_stub_returns_true():
    n = Node({'path': None})
    assert n.chmod() is True

def test_chmod_nonexistent_raises_and_returns_false(tmp_path):
    n = Node({'path': str(tmp_path / "nonexistent")})
    with pytest.raises(IOError):
        n.chmod()

def test_chmod_success(tmp_file):
    n = Node({'path': tmp_file})
    # forcibly set perms for test
    n.perms = 0o600
    # chmod should succeed
    result = n.chmod(0o600)
    assert result is True
    st_mode = os.stat(tmp_file).st_mode & 0o777
    assert st_mode == 0o600

def test_chown_on_stub_returns_true():
    n = Node({'path': None})
    assert n.chown() is True

def test_chown_nonexistent_raises_and_returns_false(tmp_path):
    n = Node({'path': str(tmp_path / "nonexistent")})
    with pytest.raises(IOError):
        n.chown()

def test_chown_success(tmp_file):
    n = Node({'path': tmp_file})
    # Set owner and group to current user/group to ensure success
    current_user = pwd.getpwuid(os.getuid()).pw_name
    current_group = grp.getgrgid(os.getgid()).gr_name
    n.owner = current_user
    n.group = current_group
    result = n.chown()
    assert result is True
    statinfo = os.stat(tmp_file)
    assert statinfo.st_uid == os.getuid()
    assert statinfo.st_gid == os.getgid()

def test_exists(tmp_file, tmp_path):
    n = Node({'path': tmp_file})
    assert n.exists() is True
    n_no = Node({'path': str(tmp_path / "nope")})
    assert n_no.exists() is False
    n_stub = Node()
    assert n_stub.exists() is False

def test_verify_and_repair(tmp_file, tmp_path):
    n = Node({'path': tmp_file})
    n.perms = os.stat(tmp_file).st_mode & 0o777
    n.owner = pwd.getpwuid(os.stat(tmp_file).st_uid).pw_name
    n.group = grp.getgrgid(os.stat(tmp_file).st_gid).gr_name
    # verify should pass
    assert n.verify() is True
    # Remove file to force verify failure
    os.remove(tmp_file)
    assert n.verify() is False
    # repair calls create(), which raises NotImplementedError
    with pytest.raises(NotImplementedError):
        n.repair()

def test_path_setter_and_getter():
    n = Node()
    n.path = "/some/path/"
    assert n.path == "/some/path/"
    # path with duplicate slashes is cleaned
    n.path = "/some//path///here"
    assert n.path == "/some/path/here"
    # path None resets to None and prints notice
    n.path = None
    assert n.path is None
    # path empty string raises
    with pytest.raises(ValueError):
        n.path = ""
    # path with invalid characters raises
    with pytest.raises(ValueError):
        n.path = "/bad\\path"

def test_name_property():
    n = Node({'path': '/some/path/file.txt'})
    assert n.name == 'file.txt'
    n.path = '/some/path/dir/'
    assert n.name == 'dir'
    n.path = None
    assert n.name is None
    n.path = '/'
    assert n.name == ''

def test_parent_node_property_basic():
    n = Node({'path': '/some/path/file.txt'})
    parent = n.parent_node
    assert isinstance(parent, Node)
    assert parent.path == '/some/path/'
    n.path = '/'
    assert n.parent_node is None
    n.path = 'relative/'
    p = n.parent_node
    assert p.path == 'relative/..'

def test_perms_setter_validator():
    n = Node()
    n.perms = None
    assert n.perms is None
    n.perms = 0o777
    assert n.perms == 0o777
    n.perms = '0o644'
    assert n.perms == int('0o644', 8) or n.perms == 0o644
    with pytest.raises(ValueError):
        n.perms = 0o1000
    with pytest.raises(ValueError):
        n.perms = -1
    with pytest.raises(ValueError):
        n.perms = 'bad'

def test_perms_as_string():
    n = Node()
    assert n.perms_as_string() == 'None'
    n.perms = 0o755
    assert n.perms_as_string() == oct(0o755)
    assert n.perms_as_string(0o700) == oct(0o700)

def test_owner_setter_validation(monkeypatch):
    n = Node()
    # setting None sets current username
    n.owner = None
    assert n.owner == n._owner
    # setting valid user
    current_user = pwd.getpwuid(os.getuid()).pw_name
    n.owner = current_user
    assert n.owner == current_user
    # setting invalid user raises
    with pytest.raises(KeyError):
        n.owner = "thisuserdoesnotexist123"

def test_group_setter_validation(monkeypatch):
    n = Node()
    # setting None sets current groupname
    n.group = None
    assert n.group == n._group
    # setting valid group
    current_group = grp.getgrgid(os.getgid()).gr_name
    n.group = current_group
    assert n.group == current_group
    # setting invalid group raises
    with pytest.raises(KeyError):
        n.group = "thisgroupdoesnotexist123"

def test_actual_perms_owner_group(tmp_file):
    n = Node({'path': tmp_file})
    actual_stat = os.stat(tmp_file)
    expected_perms = actual_stat.st_mode & 0o777
    assert n.actual_perms == expected_perms

    expected_owner = pwd.getpwuid(actual_stat.st_uid).pw_name
    assert n.actual_owner == expected_owner

    expected_group = grp.getgrgid(actual_stat.st_gid).gr_name
    assert n.actual_group == expected_group

def test_actual_properties_on_stub():
    n = Node()
    assert n.actual_perms is None
    assert n.actual_owner is None
    assert n.actual_group is None
