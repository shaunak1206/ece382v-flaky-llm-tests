import json
import os

import pytest

from cfgsaver.cfgsaver import save, get


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home


def test_save_returns_true(tmp_path):
    assert save("pkg", {"a": 1}, str(tmp_path)) is True


def test_save_creates_cfg_json_file(tmp_path):
    save("pkg", {"a": 1}, str(tmp_path))
    assert (tmp_path / "cfg.json").is_file()


def test_save_creates_missing_nested_directory(tmp_path):
    target = tmp_path / "x" / "y" / "z"
    assert not target.exists()
    save("pkg", {"a": 1}, str(target))
    assert target.is_dir()
    assert (target / "cfg.json").is_file()


def test_save_writes_valid_json_with_indent(tmp_path):
    data = {"name": "value", "n": 5}
    save("pkg", data, str(tmp_path))
    text = (tmp_path / "cfg.json").read_text()
    assert json.loads(text) == data
    assert '\n    "name": "value"' in text


def test_save_overwrites_existing_config(tmp_path):
    save("pkg", {"a": 1, "b": 2}, str(tmp_path))
    save("pkg", {"c": 3}, str(tmp_path))
    assert json.loads((tmp_path / "cfg.json").read_text()) == {"c": 3}


def test_get_returns_saved_data(tmp_path):
    data = {"user": "alice", "port": 8080, "flags": [True, False, None]}
    save("pkg", data, str(tmp_path))
    assert get("pkg", str(tmp_path)) == data


def test_get_nested_data_roundtrip(tmp_path):
    data = {"a": {"b": {"c": [1, 2, {"d": "e"}]}}, "f": 1.5}
    save("pkg", data, str(tmp_path))
    assert get("pkg", str(tmp_path)) == data


def test_roundtrip_empty_dict(tmp_path):
    save("pkg", {}, str(tmp_path))
    assert get("pkg", str(tmp_path)) == {}


def test_roundtrip_list_object(tmp_path):
    save("pkg", [1, 2, 3], str(tmp_path))
    assert get("pkg", str(tmp_path)) == [1, 2, 3]


def test_roundtrip_unicode_values(tmp_path):
    data = {"greeting": "héllo wörld", "cjk": "你好"}
    save("pkg", data, str(tmp_path))
    assert get("pkg", str(tmp_path)) == data


def test_get_missing_directory_returns_none_and_creates_it(tmp_path):
    target = tmp_path / "does_not_exist"
    assert get("pkg", str(target)) is None
    assert target.is_dir()


def test_get_existing_directory_without_file_returns_none(tmp_path):
    assert get("pkg", str(tmp_path)) is None
    assert not (tmp_path / "cfg.json").exists()


def test_get_invalid_json_raises_value_error(tmp_path):
    (tmp_path / "cfg.json").write_text("{not valid json")
    with pytest.raises(ValueError):
        get("pkg", str(tmp_path))


def test_save_non_serializable_raises_and_writes_nothing(tmp_path):
    with pytest.raises(TypeError):
        save("pkg", {"bad": object()}, str(tmp_path))
    assert not (tmp_path / "cfg.json").exists()


def test_save_default_path_uses_home_config_dir(fake_home):
    save("mypkg", {"k": "v"})
    expected = fake_home / ".config" / "mypkg" / "cfg.json"
    assert expected.is_file()
    assert json.loads(expected.read_text()) == {"k": "v"}


def test_get_default_path_roundtrip(fake_home):
    save("mypkg", {"k": "v"})
    assert get("mypkg") == {"k": "v"}


def test_get_default_path_missing_returns_none_and_creates_dir(fake_home):
    assert get("newpkg") is None
    assert (fake_home / ".config" / "newpkg").is_dir()


def test_different_packages_have_separate_configs(fake_home):
    save("pkg_a", {"id": "a"})
    save("pkg_b", {"id": "b"})
    assert get("pkg_a") == {"id": "a"}
    assert get("pkg_b") == {"id": "b"}


def test_custom_cfgpath_does_not_touch_default_location(fake_home, tmp_path):
    custom = tmp_path / "custom"
    save("mypkg", {"x": 1}, str(custom))
    assert (custom / "cfg.json").is_file()
    assert not (fake_home / ".config" / "mypkg").exists()
