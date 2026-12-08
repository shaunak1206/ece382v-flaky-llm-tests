import os
import json
import builtins
import tempfile
import shutil
import pytest
from cfgsaver import cfgsaver


@pytest.fixture
def temp_config_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d)


def test_get_returns_none_and_creates_dir_when_dir_missing(temp_config_dir):
    path = os.path.join(temp_config_dir, "nonexistent")
    assert not os.path.exists(path)
    result = cfgsaver.get("pkg", cfgpath=path)
    assert result is None
    assert os.path.isdir(path)


def test_get_returns_none_when_cfg_json_missing(temp_config_dir):
    # Create dir, but no cfg.json inside
    path = os.path.join(temp_config_dir, "cfgdir")
    os.makedirs(path)
    result = cfgsaver.get("pkg", cfgpath=path)
    assert result is None


def test_get_loads_valid_json(temp_config_dir):
    path = os.path.join(temp_config_dir, "cfgdir")
    os.makedirs(path)
    config_path = os.path.join(path, "cfg.json")
    data = {"a": 1, "b": "test"}
    with open(config_path, "w") as f:
        f.write(json.dumps(data))
    result = cfgsaver.get("pkg", cfgpath=path)
    assert result == data


def test_save_creates_dir_and_writes_json(temp_config_dir):
    path = os.path.join(temp_config_dir, "cfgdir")
    data = {"key": "value"}
    ret = cfgsaver.save("pkg", data, cfgpath=path)
    assert ret is True
    assert os.path.isdir(path)
    config_path = os.path.join(path, "cfg.json")
    assert os.path.isfile(config_path)
    with open(config_path) as f:
        loaded = json.load(f)
    assert loaded == data


def test_save_overwrites_existing_cfg_json(temp_config_dir):
    path = os.path.join(temp_config_dir, "cfgdir")
    os.makedirs(path)
    config_path = os.path.join(path, "cfg.json")
    with open(config_path, "w") as f:
        f.write(json.dumps({"old": True}))
    new_data = {"new": "data"}
    ret = cfgsaver.save("pkg", new_data, cfgpath=path)
    assert ret is True
    with open(config_path) as f:
        loaded = json.load(f)
    assert loaded == new_data


def test_get_and_save_integration(temp_config_dir):
    # Use save to write and get to read back
    data = {"foo": 123, "bar": [1, 2, 3]}
    ret = cfgsaver.save("pkgname", data, cfgpath=temp_config_dir)
    assert ret is True
    read_back = cfgsaver.get("pkgname", cfgpath=temp_config_dir)
    assert read_back == data


def test_get_default_path_creates_config_dir_and_returns_none(tmp_path):
    # Patch expanduser to return a temp directory + subdir
    home = tmp_path
    pkg_name = "mypkg"
    default_path = os.path.join(home, ".config", pkg_name)

    orig_expanduser = os.path.expanduser
    os.path.expanduser = lambda p: p.replace("~", str(home))

    try:
        # Dir does not exist initially
        if os.path.exists(default_path):
            shutil.rmtree(default_path)
        assert not os.path.exists(default_path)
        result = cfgsaver.get(pkg_name)
        assert result is None
        # Directory should be created
        assert os.path.isdir(default_path)
    finally:
        os.path.expanduser = orig_expanduser


def test_save_default_path_creates_dir_and_writes(tmp_path):
    home = tmp_path
    pkg_name = "mypkg"
    default_path = os.path.join(home, ".config", pkg_name)

    orig_expanduser = os.path.expanduser
    os.path.expanduser = lambda p: p.replace("~", str(home))

    data = {"x": 42}
    try:
        ret = cfgsaver.save(pkg_name, data)
        assert ret is True
        # Directory should be created
        assert os.path.isdir(default_path)
        cfgfile = os.path.join(default_path, "cfg.json")
        assert os.path.isfile(cfgfile)
        with open(cfgfile) as f:
            loaded = json.load(f)
        assert loaded == data
    finally:
        os.path.expanduser = orig_expanduser


def test_get_from_cmd_returns_obj_and_saves(monkeypatch, temp_config_dir):
    inputs = iter(["val1", "val2"])
    monkeypatch.setattr(builtins, "input", lambda prompt: next(inputs))
    pkg_name = "mypkg"
    keys = ["key1", "key2"]

    # Patch save to capture called args and still do normal save
    saved_objs = {}
    def fake_save(pkg, obj, cfgpath=None):
        saved_objs["pkg"] = pkg
        saved_objs["obj"] = obj
        saved_objs["cfgpath"] = cfgpath
        # do actual save to temp dir to confirm file written
        actual_path = cfgpath or os.path.expanduser(f"~/.config/{pkg}")
        if not os.path.isdir(actual_path):
            os.makedirs(actual_path)
        with open(os.path.join(actual_path, "cfg.json"), "w") as f:
            json.dump(obj, f, indent=4)
        return True

    monkeypatch.setattr(cfgsaver, "save", fake_save)

    # Run get_from_cmd pointing to temp_config_dir for save location via monkeypatch
    # Since get_from_cmd calls save internally without cfgpath param, we just confirm call args
    obj = cfgsaver.get_from_cmd(pkg_name, keys)
    assert obj == {"key1": "val1", "key2": "val2"}
    assert saved_objs["pkg"] == pkg_name
    assert saved_objs["obj"] == obj


def test_get_from_cmd_handles_optional_keys(monkeypatch):
    inputs = iter(["reqval", "optval"])
    monkeypatch.setattr(builtins, "input", lambda prompt: next(inputs))
    pkg_name = "pkg"
    keys = ["requiredkey", "optionalkey"]
    optional_keys = ["optionalkey"]

    obj = cfgsaver.get_from_cmd(pkg_name, keys, optional_keys)
    assert obj == {"requiredkey": "reqval", "optionalkey": "optval"}


def test_get_from_cmd_keyboard_interrupt(monkeypatch):
    def raise_kb_interrupt(prompt):
        raise KeyboardInterrupt()
    monkeypatch.setattr(builtins, "input", raise_kb_interrupt)
    result = cfgsaver.get_from_cmd("pkg", ["key1"])
    assert result is None


def test_save_with_empty_dict(tmp_path):
    path = os.path.join(tmp_path, "cfgdir")
    ret = cfgsaver.save("pkg", {}, cfgpath=path)
    assert ret is True
    cfgfile = os.path.join(path, "cfg.json")
    assert os.path.isfile(cfgfile)
    with open(cfgfile) as f:
        data = json.load(f)
    assert data == {}


def test_get_returns_valid_dict_with_complex_data(temp_config_dir):
    path = os.path.join(temp_config_dir, "cfgdir")
    os.makedirs(path)
    obj = {
        "int": 1,
        "list": [1, 2, 3],
        "dict": {"a": "b"},
        "bool": True,
        "none": None,
    }
    with open(os.path.join(path, "cfg.json"), "w") as f:
        json.dump(obj, f)
    result = cfgsaver.get("pkg", cfgpath=path)
    assert result == obj


def test_get_non_json_contents_raises_exception(temp_config_dir):
    path = os.path.join(temp_config_dir, "cfgdir")
    os.makedirs(path)
    with open(os.path.join(path, "cfg.json"), "w") as f:
        f.write("notjson")
    with pytest.raises(json.JSONDecodeError):
        cfgsaver.get("pkg", cfgpath=path)


def test_save_and_get_json_formatting(temp_config_dir):
    data = {"a": 1, "b": 2}
    cfgsaver.save("pkg", data, cfgpath=temp_config_dir)
    cfgfile = os.path.join(temp_config_dir, "cfg.json")
    with open(cfgfile) as f:
        content = f.read()
    # Should be pretty formatted (indent=4)
    assert content.startswith("{\n    ")
    reloaded = cfgsaver.get("pkg", cfgpath=temp_config_dir)
    assert reloaded == data
