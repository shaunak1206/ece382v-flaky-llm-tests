import os
import json
import tempfile
import shutil
import builtins
import pytest

import cfgsaver.cfgsaver as cs

@pytest.fixture
def temp_config_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d)

def test_save_creates_cfg_json_in_custom_dir(temp_config_dir):
    pkg = "mypkg"
    data = {"a": 1, "b": 2}
    result = cs.save(pkg, data, cfgpath=temp_config_dir)
    assert result is True

    expected_file = os.path.join(temp_config_dir, "cfg.json")
    assert os.path.isfile(expected_file)
    with open(expected_file) as f:
        loaded = json.load(f)
    assert loaded == data

def test_get_returns_none_if_dir_not_exists(tmp_path):
    # pick a dir path that does not exist
    non_exist_dir = tmp_path / "nonexistdir"
    ret = cs.get("mypkg", str(non_exist_dir))
    # Folder is created, but file does not exist, so should return None
    assert ret is None
    # The directory should now exist
    assert os.path.isdir(str(non_exist_dir))

def test_get_returns_none_if_cfgjson_missing(temp_config_dir):
    # Create directory but no cfg.json inside
    os.makedirs(temp_config_dir, exist_ok=True)
    ret = cs.get("mypkg", temp_config_dir)
    assert ret is None

def test_get_returns_parsed_json(temp_config_dir):
    data = {"foo": "bar", "num": 123}
    cfg_file = os.path.join(temp_config_dir, "cfg.json")
    with open(cfg_file, "w") as f:
        json.dump(data, f)
    fetched = cs.get("mypkg", temp_config_dir)
    assert fetched == data

def test_save_creates_dir_if_missing(tmp_path):
    new_dir = tmp_path / "new_dir"
    assert not new_dir.exists()
    res = cs.save("pkgname", {"k": "v"}, str(new_dir))
    assert res is True
    assert os.path.isdir(str(new_dir))
    assert os.path.isfile(str(new_dir / "cfg.json"))

def test_save_indent_output(tmp_path):
    d = {"hello": "world"}
    cs.save("pkgname", d, str(tmp_path))
    cfgfile = tmp_path / "cfg.json"
    with open(cfgfile) as f:
        content = f.read()
    # Should have pretty indent (new lines), not one-liner
    assert "\n" in content
    # And that json.loads returns original dict
    assert json.loads(content) == d

def test_get_uses_default_path(tmp_path, monkeypatch):
    pkg_name = "testpkgdef"
    # Patch os.path.expanduser to controlled path
    def fake_expanduser(path):
        assert path == "~/.config/%s" % pkg_name
        return str(tmp_path)
    monkeypatch.setattr(os.path, "expanduser", fake_expanduser)

    # Create cfg.json manually in tmp_path
    data = {"k": "v"}
    cfg_file = tmp_path / "cfg.json"
    with open(cfg_file, "w") as f:
        json.dump(data, f)

    got = cs.get(pkg_name)
    assert got == data

def test_save_uses_default_path(tmp_path, monkeypatch):
    pkg_name = "testpkgsave"
    def fake_expanduser(path):
        assert path == "~/.config/%s" % pkg_name
        return str(tmp_path)
    monkeypatch.setattr(os.path, "expanduser", fake_expanduser)

    data = {"x": 42}
    res = cs.save(pkg_name, data)
    assert res is True

    cfg_file = tmp_path / "cfg.json"
    assert cfg_file.exists()
    with open(cfg_file) as f:
        loaded = json.load(f)
    assert loaded == data

def test_get_from_cmd_returns_obj(monkeypatch):
    inputs = iter(["val1", "val2"])
    monkeypatch.setattr("builtins.input", lambda msg: next(inputs))
    # Save called within get_from_cmd, patch to track call and args
    saved = {}
    def fake_save(pkg, obj, path=None):
        saved.update(obj)
        return True
    monkeypatch.setattr(cs, "save", fake_save)

    keys = ["key1", "key2"]
    result = cs.get_from_cmd("pkgname", keys)
    assert result == {"key1": "val1", "key2": "val2"}
    assert saved == result

def test_get_from_cmd_with_optional_keys(monkeypatch):
    inputs = iter(["optvalue", "mandvalue"])
    monkeypatch.setattr("builtins.input", lambda msg: next(inputs))
    saved = {}
    monkeypatch.setattr(cs, "save", lambda pkg, obj, path=None: saved.update(obj) or True)
    keys = ["optional_key", "mandatory_key"]
    optional = ["optional_key"]

    result = cs.get_from_cmd("pkgname", keys, optional)
    assert "optional_key" in result and "mandatory_key" in result
    assert result["optional_key"] == "optvalue"
    assert result["mandatory_key"] == "mandvalue"
    assert saved == result

def test_get_from_cmd_handles_keyboard_interrupt(monkeypatch):
    # input raises KeyboardInterrupt on second key
    def input_side_effect(_):
        if getattr(input_side_effect, "called", False):
            raise KeyboardInterrupt()
        input_side_effect.called = True
        return "val1"
    input_side_effect.called = False
    monkeypatch.setattr("builtins.input", input_side_effect)
    keys = ["k1", "k2"]
    result = cs.get_from_cmd("pkgname", keys)
    assert result is None

def test_get_from_cmd_saves_with_default_path(monkeypatch, tmp_path):
    inputs = iter(["val"])
    monkeypatch.setattr("builtins.input", lambda msg: next(inputs))
    # Patch expanduser to tmp_path for default path usage
    monkeypatch.setattr(os.path, "expanduser", lambda path: str(tmp_path))

    saved_obj = {}
    original_save = cs.save

    def fake_save(pkg, obj, path=None):
        saved_obj.update(obj)
        return True

    monkeypatch.setattr(cs, "save", fake_save)
    keys = ["key1"]
    result = cs.get_from_cmd("pkgname", keys)
    assert result == {"key1": "val"}
    assert saved_obj == result

def test_get_handles_invalid_json(tmp_path):
    directory = tmp_path
    cfg_path = directory / "cfg.json"
    # Write invalid JSON content
    with open(cfg_path, "w") as f:
        f.write("{ invalid json ")
    # get should raise json.JSONDecodeError
    with pytest.raises(json.JSONDecodeError):
        cs.get("mypkg", str(directory))

def test_save_overwrites_existing_file(temp_config_dir):
    cfg_file = os.path.join(temp_config_dir, "cfg.json")
    with open(cfg_file, "w") as f:
        f.write('{"old": "data"}')
    new_data = {"new": "data"}
    cs.save("mypkg", new_data, temp_config_dir)
    with open(cfg_file) as f:
        loaded = json.load(f)
    assert loaded == new_data

def test_get_creates_dir_even_if_existing_as_file(tmp_path):
    # Create a file where the directory should be
    fake_dir_path = tmp_path / "dir_as_file"
    with open(fake_dir_path, "w") as f:
        f.write("some content")
    # get expects directory for cfgpath, but given path is a file
    # get calls os.path.isdir and if False calls os.makedirs, which will fail
    # So test should trap the exception or see what happens
    # Since os.makedirs on a file path raises FileExistsError
    with pytest.raises(FileExistsError):
        cs.get("mypkg", str(fake_dir_path))


def test_save_creates_dir_even_if_existing_as_file(tmp_path):
    fake_dir_path = tmp_path / "dir_as_file"
    with open(fake_dir_path, "w") as f:
        f.write("some content")
    # save tries to create directory where a file exists, should raise FileExistsError
    with pytest.raises(FileExistsError):
        cs.save("mypkg", {"k": "v"}, str(fake_dir_path))

def test_get_from_cmd_prints_prompt_and_returns(monkeypatch, capsys):
    inputs = iter(["value"])
    monkeypatch.setattr("builtins.input", lambda msg: next(inputs))
    monkeypatch.setattr(cs, "save", lambda pkg, obj, path=None: True)
    keys = ["key"]
    result = cs.get_from_cmd("pkgname", keys)
    captured = capsys.readouterr()
    # It should print the intro and the prompt
    assert "**ENTER CONFIGURATION**" in captured.out
    assert "Enter key: " in captured.out
    assert result == {"key": "value"}
