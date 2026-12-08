import json
import os
from pathlib import Path

import pytest

from cfgsaver.cfgsaver import get, save


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    """Point the user's home directory at a temporary directory."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home


def read_text(path):
    with open(path) as f:
        return f.read()


# ---------- save ----------

def test_save_returns_true(tmp_path):
    assert save("pkg", {"a": 1}, cfgpath=str(tmp_path)) is True


def test_save_writes_cfg_json_file(tmp_path):
    save("pkg", {"a": 1}, cfgpath=str(tmp_path))
    cfg_file = tmp_path / "cfg.json"
    assert cfg_file.is_file()
    assert json.loads(read_text(cfg_file)) == {"a": 1}


def test_save_output_is_indented_with_four_spaces(tmp_path):
    save("pkg", {"a": 1}, cfgpath=str(tmp_path))
    content = read_text(tmp_path / "cfg.json")
    assert content == json.dumps({"a": 1}, indent=4)
    assert '\n    "a": 1' in content


def test_save_creates_missing_directory(tmp_path):
    target = tmp_path / "newdir"
    assert not target.exists()
    save("pkg", {"x": "y"}, cfgpath=str(target))
    assert (target / "cfg.json").is_file()


def test_save_creates_nested_directories(tmp_path):
    target = tmp_path / "one" / "two" / "three"
    save("pkg", {"x": 1}, cfgpath=str(target))
    assert json.loads(read_text(target / "cfg.json")) == {"x": 1}


def test_save_overwrites_existing_file(tmp_path):
    save("pkg", {"v": 1}, cfgpath=str(tmp_path))
    save("pkg", {"v": 2}, cfgpath=str(tmp_path))
    assert json.loads(read_text(tmp_path / "cfg.json")) == {"v": 2}


def test_save_overwrite_drops_old_keys(tmp_path):
    save("pkg", {"old": 1, "keep": 1}, cfgpath=str(tmp_path))
    save("pkg", {"keep": 2}, cfgpath=str(tmp_path))
    assert json.loads(read_text(tmp_path / "cfg.json")) == {"keep": 2}


def test_save_empty_dict(tmp_path):
    assert save("pkg", {}, cfgpath=str(tmp_path)) is True
    assert json.loads(read_text(tmp_path / "cfg.json")) == {}


def test_save_default_path_uses_home_config(fake_home):
    save("mypkg", {"k": "v"})
    expected = fake_home / ".config" / "mypkg" / "cfg.json"
    assert expected.is_file()
    assert json.loads(read_text(expected)) == {"k": "v"}


def test_save_non_serializable_raises_and_writes_nothing(tmp_path):
    with pytest.raises(TypeError):
        save("pkg", {"bad": object()}, cfgpath=str(tmp_path))
    assert not (tmp_path / "cfg.json").exists()


def test_save_accepts_pathlib_path(tmp_path):
    save("pkg", {"p": True}, cfgpath=tmp_path)
    assert json.loads(read_text(tmp_path / "cfg.json")) == {"p": True}


# ---------- get ----------

def test_get_returns_none_when_directory_missing(tmp_path):
    target = tmp_path / "missing"
    assert get("pkg", cfgpath=str(target)) is None


def test_get_creates_directory_when_missing(tmp_path):
    target = tmp_path / "missing"
    get("pkg", cfgpath=str(target))
    assert target.is_dir()


def test_get_returns_none_when_config_file_missing(tmp_path):
    assert get("pkg", cfgpath=str(tmp_path)) is None


def test_get_returns_saved_data(tmp_path):
    data = {"name": "alice", "count": 3, "flags": [True, False]}
    save("pkg", data, cfgpath=str(tmp_path))
    assert get("pkg", cfgpath=str(tmp_path)) == data


def test_get_default_path_reads_home_config(fake_home):
    cfg_dir = fake_home / ".config" / "mypkg"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "cfg.json").write_text(json.dumps({"from": "home"}))
    assert get("mypkg") == {"from": "home"}


def test_get_default_path_returns_none_when_absent(fake_home):
    assert get("nopkg") is None
    assert (fake_home / ".config" / "nopkg").is_dir()


def test_get_invalid_json_raises(tmp_path):
    (tmp_path / "cfg.json").write_text("{not valid json")
    with pytest.raises(json.JSONDecodeError):
        get("pkg", cfgpath=str(tmp_path))


def test_get_accepts_pathlib_path(tmp_path):
    save("pkg", {"p": 1}, cfgpath=str(tmp_path))
    assert get("pkg", cfgpath=Path(tmp_path)) == {"p": 1}


def test_get_does_not_modify_existing_file(tmp_path):
    save("pkg", {"a": [1, 2]}, cfgpath=str(tmp_path))
    before = read_text(tmp_path / "cfg.json")
    get("pkg", cfgpath=str(tmp_path))
    assert read_text(tmp_path / "cfg.json") == before


# ---------- round trip and isolation ----------

def test_roundtrip_nested_data(tmp_path):
    data = {"db": {"host": "localhost", "ports": [5432, 5433]}, "debug": False, "ratio": 0.5}
    save("pkg", data, cfgpath=str(tmp_path))
    assert get("pkg", cfgpath=str(tmp_path)) == data


def test_roundtrip_unicode_values(tmp_path):
    data = {"greeting": "héllo wörld", "emoji": "\u2603"}
    save("pkg", data, cfgpath=str(tmp_path))
    assert get("pkg", cfgpath=str(tmp_path)) == data


def test_packages_use_separate_default_directories(fake_home):
    save("alpha", {"who": "alpha"})
    save("beta", {"who": "beta"})
    assert get("alpha") == {"who": "alpha"}
    assert get("beta") == {"who": "beta"}
