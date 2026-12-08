import json
import os

import pytest

import cfgsaver.cfgsaver as cfgmod


def test_save_creates_config_dir_and_writes_json(tmp_path):
    cfgdir = tmp_path / "mycfg"
    data = {"a": 1, "b": "x"}

    result = cfgmod.save("mypkg", data, cfgpath=str(cfgdir))

    assert result is True
    assert cfgdir.is_dir()
    cfgfile = cfgdir / "cfg.json"
    assert cfgfile.is_file()
    assert json.loads(cfgfile.read_text()) == data


def test_save_overwrites_existing_cfg_json(tmp_path):
    cfgdir = tmp_path / "cfg"
    cfgdir.mkdir()
    cfgfile = cfgdir / "cfg.json"
    cfgfile.write_text('{"old": true}')

    new_data = {"new": 123}
    result = cfgmod.save("mypkg", new_data, cfgpath=str(cfgdir))

    assert result is True
    assert json.loads(cfgfile.read_text()) == new_data


def test_save_uses_default_path_when_cfgpath_is_none(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    default_cfgdir = home / ".config" / "mypkg"
    monkeypatch.setattr(cfgmod.os.path, "expanduser", lambda p: str(default_cfgdir))

    data = {"k": "v"}
    result = cfgmod.save("mypkg", data)

    assert result is True
    assert (default_cfgdir / "cfg.json").is_file()
    assert json.loads((default_cfgdir / "cfg.json").read_text()) == data


def test_save_handles_existing_directory_without_error(tmp_path):
    cfgdir = tmp_path / "cfg"
    cfgdir.mkdir()

    result = cfgmod.save("mypkg", {"x": 1}, cfgpath=str(cfgdir))

    assert result is True
    assert json.loads((cfgdir / "cfg.json").read_text()) == {"x": 1}


def test_get_creates_missing_config_dir_and_returns_none(tmp_path):
    cfgdir = tmp_path / "missing_cfg"

    result = cfgmod.get("mypkg", cfgpath=str(cfgdir))

    assert result is None
    assert cfgdir.is_dir()
    assert not (cfgdir / "cfg.json").exists()


def test_get_returns_none_when_cfg_file_missing_in_existing_dir(tmp_path):
    cfgdir = tmp_path / "cfg"
    cfgdir.mkdir()

    result = cfgmod.get("mypkg", cfgpath=str(cfgdir))

    assert result is None
    assert cfgdir.is_dir()
    assert not (cfgdir / "cfg.json").exists()


def test_get_reads_and_parses_json_from_cfg_file(tmp_path):
    cfgdir = tmp_path / "cfg"
    cfgdir.mkdir()
    expected = {"a": 1, "nested": {"b": True}}
    (cfgdir / "cfg.json").write_text(json.dumps(expected))

    result = cfgmod.get("mypkg", cfgpath=str(cfgdir))

    assert result == expected


def test_get_uses_default_path_when_cfgpath_is_none(tmp_path, monkeypatch):
    default_cfgdir = tmp_path / ".config" / "mypkg"
    default_cfgdir.mkdir(parents=True)
    expected = {"theme": "dark"}
    (default_cfgdir / "cfg.json").write_text(json.dumps(expected))
    monkeypatch.setattr(cfgmod.os.path, "expanduser", lambda p: str(default_cfgdir))

    result = cfgmod.get("mypkg")

    assert result == expected


def test_get_creates_default_path_and_returns_none_when_missing(tmp_path, monkeypatch):
    default_cfgdir = tmp_path / ".config" / "mypkg"
    monkeypatch.setattr(cfgmod.os.path, "expanduser", lambda p: str(default_cfgdir))

    result = cfgmod.get("mypkg")

    assert result is None
    assert default_cfgdir.is_dir()
    assert not (default_cfgdir / "cfg.json").exists()


def test_get_raises_jsondecodeerror_for_invalid_json(tmp_path):
    cfgdir = tmp_path / "cfg"
    cfgdir.mkdir()
    (cfgdir / "cfg.json").write_text("{not valid json")

    with pytest.raises(json.JSONDecodeError):
        cfgmod.get("mypkg", cfgpath=str(cfgdir))


def test_save_and_get_roundtrip_with_multiple_types(tmp_path):
    cfgdir = tmp_path / "cfg"
    data = {
        "int": 7,
        "float": 2.5,
        "bool": False,
        "none": None,
        "list": [1, "two"],
        "dict": {"x": "y"},
    }

    assert cfgmod.save("mypkg", data, cfgpath=str(cfgdir)) is True
    assert cfgmod.get("mypkg", cfgpath=str(cfgdir)) == data


def test_get_does_not_modify_existing_directory_contents(tmp_path):
    cfgdir = tmp_path / "cfg"
    cfgdir.mkdir()
    extra = cfgdir / "other.txt"
    extra.write_text("keep me")

    result = cfgmod.get("mypkg", cfgpath=str(cfgdir))

    assert result is None
    assert extra.read_text() == "keep me"


def test_save_with_special_characters_in_values(tmp_path):
    cfgdir = tmp_path / "cfg"
    data = {"path": r"C:\temp\file.txt", "unicode": "héllo", "quote": '"'}
    cfgmod.save("mypkg", data, cfgpath=str(cfgdir))

    assert cfgmod.get("mypkg", cfgpath=str(cfgdir)) == data
