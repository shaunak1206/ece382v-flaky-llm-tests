import os
import json
import builtins
import shutil
import tempfile
import pytest
import cfgsaver.cfgsaver as cs


@pytest.fixture
def temp_config_dir():
    tmpdir = tempfile.mkdtemp()
    yield tmpdir
    shutil.rmtree(tmpdir, ignore_errors=True)


def test_get_returns_none_and_creates_dir_if_not_exist(tmp_path):
    test_dir = tmp_path / "nonexistent"
    assert not test_dir.exists()
    result = cs.get("mypkg", str(test_dir))
    assert result is None
    assert test_dir.exists() and test_dir.is_dir()


def test_get_returns_none_if_cfgjson_missing(temp_config_dir):
    # Directory exists but cfg.json does not
    os.makedirs(temp_config_dir, exist_ok=True)
    result = cs.get("mypkg", temp_config_dir)
    assert result is None


def test_get_returns_dict_from_valid_json(temp_config_dir):
    data = {"foo": 123, "bar": "baz"}
    cfgfile = os.path.join(temp_config_dir, "cfg.json")
    os.makedirs(temp_config_dir, exist_ok=True)
    with open(cfgfile, "w") as f:
        json.dump(data, f)

    result = cs.get("mypkg", temp_config_dir)
    assert result == data


def test_save_creates_directory_and_saves_file(tmp_path):
    cfgpath = tmp_path / "confdir"
    data = {"alpha": "beta"}
    assert not cfgpath.exists()

    res = cs.save("mypkg", data, str(cfgpath))
    assert res is True
    assert cfgpath.exists()
    cfgfile = cfgpath / "cfg.json"
    assert cfgfile.exists()

    with open(cfgfile, "r") as f:
        content = json.load(f)
    assert content == data


def test_save_overwrites_existing_file(temp_config_dir):
    data1 = {"k1": 1}
    data2 = {"k2": 2}
    cs.save("pkg", data1, temp_config_dir)
    result1 = cs.get("pkg", temp_config_dir)
    assert result1 == data1

    cs.save("pkg", data2, temp_config_dir)
    result2 = cs.get("pkg", temp_config_dir)
    assert result2 == data2


def test_get_default_cfgpath_uses_home(monkeypatch, tmp_path):
    fake_home = tmp_path
    monkeypatch.setenv("HOME", str(fake_home))  # on linux/unix

    pkg_name = "mytestpkg"
    expected_dir = fake_home / ".config" / pkg_name
    # ensure dir does not exist
    if expected_dir.exists():
        shutil.rmtree(expected_dir)

    # save should create dir and file in that path
    data = {"one": 1}
    res = cs.save(pkg_name, data)
    assert res is True
    assert expected_dir.exists()
    cfgfile = expected_dir / "cfg.json"
    assert cfgfile.exists()

    # get should read from same path
    got = cs.get(pkg_name)
    assert got == data

    # cleanup
    shutil.rmtree(expected_dir)


def test_get_default_cfgpath_creates_dir(monkeypatch, tmp_path):
    fake_home = tmp_path
    monkeypatch.setenv("HOME", str(fake_home))

    pkg_name = "pkgnew"
    expected_dir = fake_home / ".config" / pkg_name
    assert not expected_dir.exists()

    # get should create dir and return None (file missing)
    out = cs.get(pkg_name)
    assert out is None
    assert expected_dir.exists()


def test_save_with_default_cfgpath_creates_file(monkeypatch, tmp_path):
    fake_home = tmp_path
    monkeypatch.setenv("HOME", str(fake_home))

    pkg_name = "mypkgdefault"
    data = {"hello": "world"}
    res = cs.save(pkg_name, data)
    assert res is True
    cfgdir = fake_home / ".config" / pkg_name
    cfgfile = cfgdir / "cfg.json"
    assert cfgfile.exists()
    with open(cfgfile) as f:
        v = json.load(f)
    assert v == data


def test_get_from_cmd_basic(monkeypatch, temp_config_dir):
    input_values = ["val1", "val2"]

    def fake_input(prompt):
        return input_values.pop(0)

    monkeypatch.setattr(builtins, "input", fake_input)

    keys = ["key1", "key2"]
    result = cs.get_from_cmd("mypkg", keys)
    assert isinstance(result, dict)
    assert "key1" in result and "key2" in result
    assert result["key1"] == "val1"
    assert result["key2"] == "val2"

    # confirm saved correctly to default location
    cfgdir = os.path.expanduser("~/.config/mypkg")
    cfgfile = os.path.join(cfgdir, "cfg.json")
    with open(cfgfile) as f:
        data = json.load(f)
    assert data == result


def test_get_from_cmd_with_optional_key(monkeypatch):
    inputs = ["val", ""]

    def fake_in(prompt):
        return inputs.pop(0)

    monkeypatch.setattr(builtins, "input", fake_in)

    keys = ["required", "optionalkey"]
    optional = ["optionalkey"]
    out = cs.get_from_cmd("optpkg", keys, optional)
    assert out["required"] == "val"
    assert out["optionalkey"] == ""


def test_get_from_cmd_keyboard_interrupt(monkeypatch):
    def raise_keyboard_interrupt(prompt):
        raise KeyboardInterrupt()

    monkeypatch.setattr(builtins, "input", raise_keyboard_interrupt)

    out = cs.get_from_cmd("mypkg", ["a", "b"])
    assert out is None


def test_save_fails_with_non_serializable_object(temp_config_dir):
    # Since json.dumps raises TypeError for unserializable objects,
    # but the code does not handle exceptions, this will raise.
    class Unserializable:
        pass

    with pytest.raises(TypeError):
        cs.save("pkg", {"key": Unserializable()}, temp_config_dir)


def test_get_handles_invalid_json(temp_config_dir):
    cfgfile = os.path.join(temp_config_dir, "cfg.json")
    os.makedirs(temp_config_dir, exist_ok=True)
    with open(cfgfile, "w") as f:
        f.write("not a json")

    with pytest.raises(json.JSONDecodeError):
        cs.get("pkg", temp_config_dir)


def test_get_creates_directory_with_default_path(tmp_path, monkeypatch):
    fake_home = tmp_path
    monkeypatch.setenv("HOME", str(fake_home))
    pkg_name = "newpkg"
    cfgdir = fake_home / ".config" / pkg_name
    # get should create the directory if it doesn't exist
    res = cs.get(pkg_name)
    assert res is None
    assert cfgdir.exists()


def test_save_creates_nested_path(tmp_path):
    nested_dir = tmp_path / "a" / "b" / "c"
    data = {"k": "v"}
    res = cs.save("nestedpkg", data, str(nested_dir))
    assert res is True
    assert nested_dir.exists()
    cfgfile = nested_dir / "cfg.json"
    assert cfgfile.exists()
    with open(cfgfile) as f:
        loaded = json.load(f)
    assert loaded == data


def test_get_reads_from_nested_path(tmp_path):
    nested_dir = tmp_path / "a" / "b" / "c"
    os.makedirs(nested_dir)
    data = {"x": 42}
    cfgfile = nested_dir / "cfg.json"
    with open(cfgfile, "w") as f:
        json.dump(data, f)

    result = cs.get("pkgname", str(nested_dir))
    assert result == data

