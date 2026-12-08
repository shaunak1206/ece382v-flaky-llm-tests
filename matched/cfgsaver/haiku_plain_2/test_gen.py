import json
import os

import pytest

from cfgsaver.cfgsaver import get, save


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Redirect the user home directory to a temporary directory."""
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setenv("USERPROFILE", str(home_dir))
    return home_dir


def test_save_returns_true_with_explicit_path(tmp_path):
    result = save("pkg", {"a": 1}, cfgpath=str(tmp_path))
    assert result is True


def test_save_writes_cfg_json_in_given_directory(tmp_path):
    save("pkg", {"a": 1}, cfgpath=str(tmp_path))
    assert (tmp_path / "cfg.json").is_file()


def test_save_writes_valid_json_content(tmp_path):
    data = {"name": "value", "count": 3, "nested": {"flag": True}}
    save("pkg", data, cfgpath=str(tmp_path))
    with open(tmp_path / "cfg.json") as f:
        assert json.load(f) == data


def test_save_uses_four_space_indentation(tmp_path):
    save("pkg", {"key": "value"}, cfgpath=str(tmp_path))
    content = (tmp_path / "cfg.json").read_text()
    assert '    "key": "value"' in content


def test_save_creates_missing_nested_directory(tmp_path):
    target = tmp_path / "a" / "b" / "c"
    save("pkg", {"x": 1}, cfgpath=str(target))
    assert (target / "cfg.json").is_file()


def test_save_overwrites_existing_file(tmp_path):
    save("pkg", {"old": 1}, cfgpath=str(tmp_path))
    save("pkg", {"new": 2}, cfgpath=str(tmp_path))
    with open(tmp_path / "cfg.json") as f:
        assert json.load(f) == {"new": 2}


def test_save_default_path_uses_home_config_dir(home):
    save("mypkg", {"k": "v"})
    expected = home / ".config" / "mypkg" / "cfg.json"
    assert expected.is_file()


def test_save_with_explicit_none_path_uses_home(home):
    assert save("mypkg2", {"k": "v"}, cfgpath=None) is True
    assert (home / ".config" / "mypkg2" / "cfg.json").is_file()


def test_save_non_serializable_object_raises_type_error(tmp_path):
    with pytest.raises(TypeError):
        save("pkg", {"bad": object()}, cfgpath=str(tmp_path))


def test_save_empty_dict_writes_empty_object(tmp_path):
    save("pkg", {}, cfgpath=str(tmp_path))
    with open(tmp_path / "cfg.json") as f:
        assert json.load(f) == {}


def test_get_returns_previously_saved_dict(tmp_path):
    data = {"host": "localhost", "port": 8080}
    save("pkg", data, cfgpath=str(tmp_path))
    assert get("pkg", cfgpath=str(tmp_path)) == data


def test_get_round_trip_nested_structures(tmp_path):
    data = {"items": [1, 2, {"deep": [True, None]}], "empty": {}}
    save("pkg", data, cfgpath=str(tmp_path))
    assert get("pkg", cfgpath=str(tmp_path)) == data


def test_get_round_trip_unicode_values(tmp_path):
    data = {"greeting": "héllo wörld", "emoji": "\u2713"}
    save("pkg", data, cfgpath=str(tmp_path))
    assert get("pkg", cfgpath=str(tmp_path)) == data


def test_get_returns_none_and_creates_directory_when_missing(tmp_path):
    target = tmp_path / "newdir"
    assert not target.exists()
    result = get("pkg", cfgpath=str(target))
    assert result is None
    assert target.is_dir()


def test_get_returns_none_when_config_file_missing(tmp_path):
    assert get("pkg", cfgpath=str(tmp_path)) is None


def test_get_default_path_reads_from_home(home):
    save("homepkg", {"loaded": True})
    assert get("homepkg") == {"loaded": True}


def test_get_default_path_missing_creates_home_config_dir(home):
    result = get("freshpkg")
    assert result is None
    assert (home / ".config" / "freshpkg").is_dir()


def test_get_invalid_json_raises_value_error(tmp_path):
    (tmp_path / "cfg.json").write_text("{not valid json")
    with pytest.raises(ValueError):
        get("pkg", cfgpath=str(tmp_path))


def test_get_reflects_latest_save(tmp_path):
    save("pkg", {"version": 1}, cfgpath=str(tmp_path))
    save("pkg", {"version": 2}, cfgpath=str(tmp_path))
    assert get("pkg", cfgpath=str(tmp_path)) == {"version": 2}


def test_save_and_get_accept_trailing_separator(tmp_path):
    path_with_sep = str(tmp_path) + os.sep
    save("pkg", {"sep": "ok"}, cfgpath=path_with_sep)
    assert get("pkg", cfgpath=path_with_sep) == {"sep": "ok"}


def test_save_and_get_support_list_top_level(tmp_path):
    data = [1, "two", 3.0]
    save("pkg", data, cfgpath=str(tmp_path))
    assert get("pkg", cfgpath=str(tmp_path)) == data
