import json
import os

import pytest

from cfgsaver.cfgsaver import get, save


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home


def test_save_returns_true(tmp_path):
    assert save("pkg", {"a": 1}, cfgpath=str(tmp_path)) is True


def test_save_creates_cfg_json_file(tmp_path):
    save("pkg", {"a": 1}, cfgpath=str(tmp_path))
    assert (tmp_path / "cfg.json").is_file()


def test_save_creates_missing_nested_directory(tmp_path):
    target = tmp_path / "x" / "y" / "z"
    assert not target.exists()
    save("pkg", {"a": 1}, cfgpath=str(target))
    assert target.is_dir()
    assert (target / "cfg.json").is_file()


def test_save_writes_indented_json(tmp_path):
    data = {"name": "value", "n": 5}
    save("pkg", data, cfgpath=str(tmp_path))
    text = (tmp_path / "cfg.json").read_text()
    assert text == json.dumps(data, indent=4)
    assert "\n    " in text


def test_save_overwrites_existing_config(tmp_path):
    save("pkg", {"a": 1, "b": 2}, cfgpath=str(tmp_path))
    save("pkg", {"c": 3}, cfgpath=str(tmp_path))
    assert json.loads((tmp_path / "cfg.json").read_text()) == {"c": 3}


def test_save_non_serializable_raises_type_error(tmp_path):
    with pytest.raises(TypeError):
        save("pkg", {"a": object()}, cfgpath=str(tmp_path))
    assert not (tmp_path / "cfg.json").exists()


def test_get_missing_directory_returns_none_and_creates_it(tmp_path):
    target = tmp_path / "newdir"
    assert get("pkg", cfgpath=str(target)) is None
    assert target.is_dir()


def test_get_directory_without_file_returns_none(tmp_path):
    assert get("pkg", cfgpath=str(tmp_path)) is None
    assert not (tmp_path / "cfg.json").exists()


def test_get_reads_existing_file(tmp_path):
    (tmp_path / "cfg.json").write_text('{"host": "localhost", "port": 8080}')
    assert get("pkg", cfgpath=str(tmp_path)) == {"host": "localhost", "port": 8080}


def test_save_then_get_roundtrip(tmp_path):
    data = {"a": 1, "b": "two", "c": [1, 2, 3], "d": {"e": None, "f": True}, "g": 1.5}
    save("pkg", data, cfgpath=str(tmp_path))
    assert get("pkg", cfgpath=str(tmp_path)) == data


def test_roundtrip_list_object(tmp_path):
    data = [1, "a", {"k": "v"}]
    save("pkg", data, cfgpath=str(tmp_path))
    assert get("pkg", cfgpath=str(tmp_path)) == data


def test_roundtrip_unicode_values(tmp_path):
    data = {"greeting": "héllo wörld ✓"}
    save("pkg", data, cfgpath=str(tmp_path))
    assert get("pkg", cfgpath=str(tmp_path)) == data


def test_get_invalid_json_raises_value_error(tmp_path):
    (tmp_path / "cfg.json").write_text("not valid json {")
    with pytest.raises(ValueError):
        get("pkg", cfgpath=str(tmp_path))


def test_save_default_path_uses_home_config(fake_home):
    save("mypkg", {"k": "v"})
    expected = fake_home / ".config" / "mypkg" / "cfg.json"
    assert expected.is_file()
    assert json.loads(expected.read_text()) == {"k": "v"}


def test_get_default_path_missing_creates_directory(fake_home):
    assert get("mypkg") is None
    assert (fake_home / ".config" / "mypkg").is_dir()


def test_default_path_roundtrip_and_package_isolation(fake_home):
    save("pkg_one", {"id": 1})
    save("pkg_two", {"id": 2})
    assert get("pkg_one") == {"id": 1}
    assert get("pkg_two") == {"id": 2}


def test_get_when_cfgpath_is_a_file_raises(tmp_path):
    f = tmp_path / "afile"
    f.write_text("x")
    with pytest.raises(OSError):
        get("pkg", cfgpath=str(f))
