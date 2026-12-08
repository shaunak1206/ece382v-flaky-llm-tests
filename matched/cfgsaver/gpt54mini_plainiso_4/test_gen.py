import builtins
import json
import os

import pytest

import cfgsaver.cfgsaver as cs


def test_get_creates_default_directory_and_returns_none_when_missing(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))

    result = cs.get("mypkg")

    assert result is None
    assert (home / ".config" / "mypkg").is_dir()


def test_get_returns_none_when_cfg_dir_does_not_exist_and_custom_path(tmp_path):
    cfgpath = tmp_path / "missing_cfg"

    result = cs.get("mypkg", cfgpath=str(cfgpath))

    assert result is None
    assert cfgpath.is_dir()


def test_get_returns_none_when_cfg_file_missing(tmp_path):
    cfgpath = tmp_path / "cfgdir"
    cfgpath.mkdir()

    result = cs.get("mypkg", cfgpath=str(cfgpath))

    assert result is None


def test_get_loads_json_from_existing_file(tmp_path):
    cfgpath = tmp_path / "cfgdir"
    cfgpath.mkdir()
    data = {"a": 1, "b": "two", "nested": {"x": True}}
    (cfgpath / "cfg.json").write_text(json.dumps(data), encoding="utf-8")

    result = cs.get("mypkg", cfgpath=str(cfgpath))

    assert result == data


def test_get_uses_default_config_path_when_cfgpath_is_none(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    cfgdir = home / ".config" / "mypkg"
    cfgdir.mkdir(parents=True)
    expected = {"hello": "world"}
    (cfgdir / "cfg.json").write_text(json.dumps(expected), encoding="utf-8")

    result = cs.get("mypkg")

    assert result == expected


def test_get_raises_json_decode_error_for_invalid_json(tmp_path):
    cfgpath = tmp_path / "cfgdir"
    cfgpath.mkdir()
    (cfgpath / "cfg.json").write_text("{not valid json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        cs.get("mypkg", cfgpath=str(cfgpath))


def test_save_creates_directory_and_writes_json(tmp_path):
    cfgpath = tmp_path / "newdir"
    data = {"alpha": 1, "beta": "x"}

    result = cs.save("mypkg", data, cfgpath=str(cfgpath))

    assert result is True
    assert cfgpath.is_dir()
    saved = json.loads((cfgpath / "cfg.json").read_text(encoding="utf-8"))
    assert saved == data


def test_save_writes_pretty_formatted_json(tmp_path):
    cfgpath = tmp_path / "cfgdir"
    data = {"a": 1, "b": {"c": 2}}

    cs.save("mypkg", data, cfgpath=str(cfgpath))

    text = (cfgpath / "cfg.json").read_text(encoding="utf-8")
    assert text.startswith("{\n")
    assert '    "a": 1' in text
    assert '    "b": {' in text
    assert text.endswith("}\n") or text.endswith("}")


def test_save_overwrites_existing_file(tmp_path):
    cfgpath = tmp_path / "cfgdir"
    cfgpath.mkdir()
    (cfgpath / "cfg.json").write_text(json.dumps({"old": True}), encoding="utf-8")

    new_data = {"new": False}
    cs.save("mypkg", new_data, cfgpath=str(cfgpath))

    saved = json.loads((cfgpath / "cfg.json").read_text(encoding="utf-8"))
    assert saved == new_data


def test_save_uses_default_config_path_when_cfgpath_is_none(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    data = {"k": "v"}

    result = cs.save("mypkg", data)

    assert result is True
    expected_file = home / ".config" / "mypkg" / "cfg.json"
    assert expected_file.is_file()
    assert json.loads(expected_file.read_text(encoding="utf-8")) == data


def test_save_and_get_round_trip_with_nested_structure(tmp_path):
    cfgpath = tmp_path / "cfgdir"
    data = {
        "name": "app",
        "enabled": True,
        "count": 3,
        "items": [1, 2, 3],
        "nested": {"x": None, "y": [10, 20]},
    }

    assert cs.save("mypkg", data, cfgpath=str(cfgpath)) is True
    loaded = cs.get("mypkg", cfgpath=str(cfgpath))

    assert loaded == data


def test_save_allows_empty_dict(tmp_path):
    cfgpath = tmp_path / "cfgdir"

    assert cs.save("mypkg", {}, cfgpath=str(cfgpath)) is True
    assert cs.get("mypkg", cfgpath=str(cfgpath)) == {}


def test_get_and_save_with_nonexistent_parent_default_path_is_created(tmp_path, monkeypatch):
    home = tmp_path / "customhome"
    monkeypatch.setenv("HOME", str(home))

    assert cs.save("pkgname", {"x": 1}) is True
    assert cs.get("pkgname") == {"x": 1}
    assert (home / ".config" / "pkgname" / "cfg.json").is_file()
