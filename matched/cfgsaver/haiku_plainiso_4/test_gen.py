import json
import os
import pathlib

import pytest

from cfgsaver import cfgsaver as cs


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Redirect the user home directory into a temporary location."""
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setenv("USERPROFILE", str(home_dir))
    return home_dir


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


# ---------------------------------------------------------------- save

def test_save_returns_true(tmp_path):
    assert cs.save("pkg", {"a": 1}, cfgpath=str(tmp_path)) is True


def test_save_writes_cfg_json_in_given_dir(tmp_path):
    cs.save("pkg", {"a": 1}, cfgpath=str(tmp_path))
    cfg_file = tmp_path / "cfg.json"
    assert cfg_file.is_file()
    assert json.loads(read_text(cfg_file)) == {"a": 1}


def test_save_uses_indent_of_four(tmp_path):
    cs.save("pkg", {"a": 1}, cfgpath=str(tmp_path))
    expected = json.dumps({"a": 1}, indent=4)
    assert read_text(tmp_path / "cfg.json") == expected


def test_save_creates_missing_directory(tmp_path):
    target = tmp_path / "nested" / "deeper"
    assert not target.exists()
    cs.save("pkg", {"x": "y"}, cfgpath=str(target))
    assert (target / "cfg.json").is_file()


def test_save_overwrites_existing_file(tmp_path):
    cs.save("pkg", {"old": True}, cfgpath=str(tmp_path))
    cs.save("pkg", {"new": True}, cfgpath=str(tmp_path))
    assert json.loads(read_text(tmp_path / "cfg.json")) == {"new": True}


def test_save_empty_dict(tmp_path):
    cs.save("pkg", {}, cfgpath=str(tmp_path))
    assert json.loads(read_text(tmp_path / "cfg.json")) == {}


def test_save_nested_structure(tmp_path):
    data = {"db": {"host": "localhost", "ports": [5432, 5433]}, "debug": False}
    cs.save("pkg", data, cfgpath=str(tmp_path))
    assert json.loads(read_text(tmp_path / "cfg.json")) == data


def test_save_non_serializable_raises_and_writes_nothing(tmp_path):
    with pytest.raises(TypeError):
        cs.save("pkg", {"bad": object()}, cfgpath=str(tmp_path))
    assert not (tmp_path / "cfg.json").exists()


def test_save_default_path_uses_home_config_dir(home):
    assert cs.save("myapp", {"k": "v"}) is True
    cfg_file = home / ".config" / "myapp" / "cfg.json"
    assert cfg_file.is_file()
    assert json.loads(read_text(cfg_file)) == {"k": "v"}


def test_save_accepts_pathlib_path(tmp_path):
    cs.save("pkg", {"p": 2}, cfgpath=pathlib.Path(tmp_path))
    assert json.loads(read_text(tmp_path / "cfg.json")) == {"p": 2}


# ---------------------------------------------------------------- get

def test_get_reads_saved_data(tmp_path):
    (tmp_path / "cfg.json").write_text('{"name": "alpha"}', encoding="utf-8")
    assert cs.get("pkg", cfgpath=str(tmp_path)) == {"name": "alpha"}


def test_get_returns_none_when_cfg_file_missing(tmp_path):
    assert cs.get("pkg", cfgpath=str(tmp_path)) is None


def test_get_returns_none_and_creates_missing_directory(tmp_path):
    target = tmp_path / "does" / "not" / "exist"
    assert cs.get("pkg", cfgpath=str(target)) is None
    assert target.is_dir()


def test_get_returns_none_when_cfg_json_is_a_directory(tmp_path):
    (tmp_path / "cfg.json").mkdir()
    assert cs.get("pkg", cfgpath=str(tmp_path)) is None


def test_get_invalid_json_raises(tmp_path):
    (tmp_path / "cfg.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        cs.get("pkg", cfgpath=str(tmp_path))


def test_get_default_path_reads_from_home(home):
    cfg_dir = home / ".config" / "myapp"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "cfg.json").write_text('{"from": "home"}', encoding="utf-8")
    assert cs.get("myapp") == {"from": "home"}


def test_get_default_path_missing_creates_home_config_dir(home):
    result = cs.get("freshapp")
    assert result is None
    assert (home / ".config" / "freshapp").is_dir()


def test_get_accepts_pathlib_path(tmp_path):
    (tmp_path / "cfg.json").write_text('{"x": 1}', encoding="utf-8")
    assert cs.get("pkg", cfgpath=pathlib.Path(tmp_path)) == {"x": 1}


# ---------------------------------------------------------- round trip

def test_save_then_get_round_trip(tmp_path):
    data = {"user": "bob", "items": [1, 2, 3], "meta": {"ok": True, "n": None}}
    cs.save("pkg", data, cfgpath=str(tmp_path))
    assert cs.get("pkg", cfgpath=str(tmp_path)) == data


def test_round_trip_preserves_unicode(tmp_path):
    data = {"greeting": "héllo wörld ✓"}
    cs.save("pkg", data, cfgpath=str(tmp_path))
    assert cs.get("pkg", cfgpath=str(tmp_path)) == data


def test_round_trip_default_path(home):
    cs.save("roundapp", {"level": 3})
    assert cs.get("roundapp") == {"level": 3}
