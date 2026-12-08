import json
import os
from pathlib import Path

import pytest

from cfgsaver.cfgsaver import get, save


def test_save_creates_default_config_directory_and_file(tmp_path, monkeypatch):
    monkeypatch.setattr(
        os.path, "expanduser", lambda p: str(tmp_path / "home" / ".config" / "mypkg")
    )

    data = {"a": 1, "b": "x"}
    assert save("mypkg", data) is True

    cfg_dir = tmp_path / "home" / ".config" / "mypkg"
    cfg_file = cfg_dir / "cfg.json"
    assert cfg_dir.is_dir()
    assert cfg_file.is_file()
    assert json.loads(cfg_file.read_text()) == data


def test_save_writes_pretty_indented_json(tmp_path):
    cfg_dir = tmp_path / "cfg"
    data = {"a": 1, "nested": {"b": 2}}

    assert save("pkg", data, cfgpath=str(cfg_dir)) is True

    text = (cfg_dir / "cfg.json").read_text()
    assert text.startswith("{\n")
    assert '    "a": 1' in text
    assert '    "nested": {' in text
    assert '        "b": 2' in text


def test_save_overwrites_existing_file(tmp_path):
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    cfg_file = cfg_dir / "cfg.json"
    cfg_file.write_text(json.dumps({"old": True}))

    assert save("pkg", {"new": 123}, cfgpath=str(cfg_dir)) is True
    assert json.loads(cfg_file.read_text()) == {"new": 123}


def test_save_uses_custom_cfgpath_and_does_not_touch_default(tmp_path, monkeypatch):
    default_path = tmp_path / "default"
    custom_path = tmp_path / "custom"
    monkeypatch.setattr(os.path, "expanduser", lambda p: str(default_path))

    assert save("pkg", {"x": 1}, cfgpath=str(custom_path)) is True
    assert (custom_path / "cfg.json").is_file()
    assert not default_path.exists()


def test_get_creates_default_directory_when_missing_and_returns_none(tmp_path, monkeypatch):
    default_path = tmp_path / "home" / ".config" / "mypkg"
    monkeypatch.setattr(os.path, "expanduser", lambda p: str(default_path))

    assert get("mypkg") is None
    assert default_path.is_dir()
    assert not (default_path / "cfg.json").exists()


def test_get_returns_none_when_cfg_directory_exists_but_file_missing(tmp_path):
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()

    assert get("pkg", cfgpath=str(cfg_dir)) is None


def test_get_reads_saved_configuration_from_custom_path(tmp_path):
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    expected = {"alpha": 1, "beta": ["x", "y"]}
    (cfg_dir / "cfg.json").write_text(json.dumps(expected))

    assert get("pkg", cfgpath=str(cfg_dir)) == expected


def test_get_reads_saved_configuration_from_default_path(tmp_path, monkeypatch):
    default_path = tmp_path / "home" / ".config" / "mypkg"
    default_path.mkdir(parents=True)
    expected = {"enabled": True}
    (default_path / "cfg.json").write_text(json.dumps(expected))

    monkeypatch.setattr(os.path, "expanduser", lambda p: str(default_path))

    assert get("mypkg") == expected


def test_get_returns_none_when_cfg_file_is_missing_even_if_directory_exists(tmp_path):
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "not_cfg.json").write_text("{}")

    assert get("pkg", cfgpath=str(cfg_dir)) is None


def test_get_parses_nested_json_correctly(tmp_path):
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    expected = {"outer": {"inner": 42}, "items": [1, 2, 3]}
    (cfg_dir / "cfg.json").write_text(json.dumps(expected))

    assert get("pkg", cfgpath=str(cfg_dir)) == expected


def test_get_raises_jsondecodeerror_for_invalid_json(tmp_path):
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "cfg.json").write_text("{invalid json}")

    with pytest.raises(json.JSONDecodeError):
        get("pkg", cfgpath=str(cfg_dir))


def test_save_and_get_round_trip_with_non_string_values(tmp_path):
    cfg_dir = tmp_path / "cfg"
    original = {"int": 7, "bool": False, "none": None, "list": [1, "two"]}

    assert save("pkg", original, cfgpath=str(cfg_dir)) is True
    assert get("pkg", cfgpath=str(cfg_dir)) == original
