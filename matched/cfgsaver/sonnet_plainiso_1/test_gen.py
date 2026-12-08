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


def test_save_writes_valid_json_content(tmp_path):
    data = {"name": "value", "n": 3, "flag": True, "none": None}
    save("pkg", data, str(tmp_path))
    with open(str(tmp_path / "cfg.json")) as f:
        assert json.load(f) == data


def test_save_uses_indent_of_four(tmp_path):
    save("pkg", {"a": 1}, str(tmp_path))
    content = (tmp_path / "cfg.json").read_text()
    assert content == json.dumps({"a": 1}, indent=4)
    assert '\n    "a": 1' in content


def test_save_overwrites_existing_config(tmp_path):
    save("pkg", {"a": 1, "b": 2}, str(tmp_path))
    save("pkg", {"c": 3}, str(tmp_path))
    assert get("pkg", str(tmp_path)) == {"c": 3}


def test_save_empty_dict_roundtrip(tmp_path):
    save("pkg", {}, str(tmp_path))
    assert get("pkg", str(tmp_path)) == {}


def test_save_non_serializable_raises_and_writes_no_file(tmp_path):
    with pytest.raises(TypeError):
        save("pkg", {"bad": object()}, str(tmp_path))
    assert not (tmp_path / "cfg.json").exists()


def test_get_roundtrip_nested_data(tmp_path):
    data = {"a": [1, 2, {"b": "c"}], "d": {"e": {"f": 1.5}}, "u": "caf\u00e9"}
    save("pkg", data, str(tmp_path))
    assert get("pkg", str(tmp_path)) == data


def test_get_roundtrip_list_object(tmp_path):
    save("pkg", [1, 2, 3], str(tmp_path))
    assert get("pkg", str(tmp_path)) == [1, 2, 3]


def test_get_missing_directory_returns_none_and_creates_it(tmp_path):
    target = tmp_path / "missing" / "dir"
    assert get("pkg", str(target)) is None
    assert target.is_dir()


def test_get_directory_without_file_returns_none(tmp_path):
    assert get("pkg", str(tmp_path)) is None
    assert not (tmp_path / "cfg.json").exists()


def test_get_reads_manually_written_file(tmp_path):
    (tmp_path / "cfg.json").write_text('{"key": "val"}')
    assert get("pkg", str(tmp_path)) == {"key": "val"}


def test_get_invalid_json_raises_value_error(tmp_path):
    (tmp_path / "cfg.json").write_text("{not valid json")
    with pytest.raises(ValueError):
        get("pkg", str(tmp_path))


def test_save_default_path_uses_home_config(fake_home):
    save("mypkg", {"a": 1})
    expected = fake_home / ".config" / "mypkg" / "cfg.json"
    assert expected.is_file()
    assert json.loads(expected.read_text()) == {"a": 1}


def test_get_default_path_roundtrip(fake_home):
    save("mypkg", {"x": "y"})
    assert get("mypkg") == {"x": "y"}


def test_get_default_path_missing_returns_none_and_creates_dir(fake_home):
    assert get("newpkg") is None
    assert os.path.isdir(str(fake_home / ".config" / "newpkg"))


def test_different_packages_have_separate_configs(fake_home):
    save("pkg_one", {"v": 1})
    save("pkg_two", {"v": 2})
    assert get("pkg_one") == {"v": 1}
    assert get("pkg_two") == {"v": 2}
