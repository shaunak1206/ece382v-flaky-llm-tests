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
    assert save("mypkg", {"a": 1}, str(tmp_path)) is True


def test_save_creates_cfg_json_file(tmp_path):
    save("mypkg", {"a": 1}, str(tmp_path))
    assert (tmp_path / "cfg.json").is_file()


def test_save_creates_missing_directory(tmp_path):
    target = tmp_path / "nested" / "dir"
    assert not target.exists()
    save("mypkg", {"a": 1}, str(target))
    assert target.is_dir()
    assert (target / "cfg.json").is_file()


def test_save_writes_valid_json_content(tmp_path):
    data = {"name": "x", "count": 3, "flag": True, "none": None}
    save("mypkg", data, str(tmp_path))
    with open(str(tmp_path / "cfg.json"), encoding="utf-8") as f:
        assert json.load(f) == data


def test_save_uses_indent_of_four(tmp_path):
    save("mypkg", {"a": 1}, str(tmp_path))
    with open(str(tmp_path / "cfg.json"), encoding="utf-8") as f:
        content = f.read()
    assert content == json.dumps({"a": 1}, indent=4)
    assert '\n    "a": 1' in content


def test_save_overwrites_existing_config(tmp_path):
    save("mypkg", {"a": 1, "b": 2}, str(tmp_path))
    save("mypkg", {"c": 3}, str(tmp_path))
    assert get("mypkg", str(tmp_path)) == {"c": 3}


def test_get_roundtrip(tmp_path):
    data = {"user": "bob", "nums": [1, 2, 3], "nested": {"k": "v"}}
    save("mypkg", data, str(tmp_path))
    assert get("mypkg", str(tmp_path)) == data


def test_get_returns_none_when_directory_missing(tmp_path):
    target = tmp_path / "missing"
    assert get("mypkg", str(target)) is None


def test_get_creates_directory_when_missing(tmp_path):
    target = tmp_path / "missing" / "sub"
    get("mypkg", str(target))
    assert target.is_dir()
    assert not (target / "cfg.json").exists()


def test_get_returns_none_when_file_missing(tmp_path):
    assert get("mypkg", str(tmp_path)) is None


def test_get_invalid_json_raises_value_error(tmp_path):
    (tmp_path / "cfg.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError):
        get("mypkg", str(tmp_path))


def test_save_non_serializable_raises_type_error(tmp_path):
    with pytest.raises(TypeError):
        save("mypkg", {"a": object()}, str(tmp_path))
    assert not (tmp_path / "cfg.json").exists()


def test_save_default_path_uses_home_config(fake_home):
    assert save("somepkg", {"k": "v"}) is True
    expected = os.path.join(str(fake_home), ".config", "somepkg", "cfg.json")
    assert os.path.isfile(expected)
    with open(expected, encoding="utf-8") as f:
        assert json.load(f) == {"k": "v"}


def test_get_default_path_roundtrip(fake_home):
    save("somepkg", {"k": [1, 2]})
    assert get("somepkg") == {"k": [1, 2]}


def test_get_default_path_missing_creates_dir_and_returns_none(fake_home):
    assert get("freshpkg") is None
    assert os.path.isdir(os.path.join(str(fake_home), ".config", "freshpkg"))


def test_different_packages_have_isolated_default_configs(fake_home):
    save("pkg_one", {"v": 1})
    save("pkg_two", {"v": 2})
    assert get("pkg_one") == {"v": 1}
    assert get("pkg_two") == {"v": 2}


def test_unicode_values_roundtrip(tmp_path):
    data = {"greeting": "héllo wörld ✓", "jp": "日本語"}
    save("mypkg", data, str(tmp_path))
    assert get("mypkg", str(tmp_path)) == data


def test_save_and_get_list_object(tmp_path):
    data = [1, "two", {"three": 3}]
    save("mypkg", data, str(tmp_path))
    assert get("mypkg", str(tmp_path)) == data
