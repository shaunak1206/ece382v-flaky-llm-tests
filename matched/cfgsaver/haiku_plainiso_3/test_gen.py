import json
import os

import pytest

from cfgsaver.cfgsaver import get, save


CFG_FILE = "cfg.json"


def read_raw(path):
    with open(path) as f:
        return f.read()


def test_save_returns_true(tmp_path):
    assert save("pkg", {"a": 1}, cfgpath=str(tmp_path)) is True


def test_save_writes_cfg_json_in_given_directory(tmp_path):
    save("pkg", {"a": 1}, cfgpath=str(tmp_path))
    assert (tmp_path / CFG_FILE).is_file()


def test_save_content_is_valid_json_matching_input(tmp_path):
    data = {"name": "demo", "count": 3, "enabled": True}
    save("pkg", data, cfgpath=str(tmp_path))
    assert json.loads(read_raw(str(tmp_path / CFG_FILE))) == data


def test_save_uses_four_space_indent(tmp_path):
    save("pkg", {"a": 1}, cfgpath=str(tmp_path))
    assert read_raw(str(tmp_path / CFG_FILE)) == json.dumps({"a": 1}, indent=4)


def test_save_creates_missing_nested_directory(tmp_path):
    target = tmp_path / "level1" / "level2"
    assert save("pkg", {"x": 1}, cfgpath=str(target)) is True
    assert (target / CFG_FILE).is_file()


def test_save_into_existing_directory_works(tmp_path):
    tmp_path.mkdir(exist_ok=True)
    save("pkg", {"x": 1}, cfgpath=str(tmp_path))
    assert json.loads(read_raw(str(tmp_path / CFG_FILE))) == {"x": 1}


def test_save_overwrites_existing_file(tmp_path):
    save("pkg", {"old": True}, cfgpath=str(tmp_path))
    save("pkg", {"new": True}, cfgpath=str(tmp_path))
    assert json.loads(read_raw(str(tmp_path / CFG_FILE))) == {"new": True}


def test_save_empty_dict(tmp_path):
    save("pkg", {}, cfgpath=str(tmp_path))
    assert json.loads(read_raw(str(tmp_path / CFG_FILE))) == {}


def test_save_does_not_mutate_input(tmp_path):
    data = {"a": [1, 2], "b": {"c": "d"}}
    snapshot = json.loads(json.dumps(data))
    save("pkg", data, cfgpath=str(tmp_path))
    assert data == snapshot


def test_save_non_serializable_raises_type_error(tmp_path):
    with pytest.raises(TypeError):
        save("pkg", {"bad": object()}, cfgpath=str(tmp_path))


def test_save_default_path_uses_home_config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    save("mypkg", {"k": "v"})
    expected = tmp_path / ".config" / "mypkg" / CFG_FILE
    assert expected.is_file()
    assert json.loads(read_raw(str(expected))) == {"k": "v"}


def test_get_returns_saved_data(tmp_path):
    data = {"host": "localhost", "port": 8080}
    save("pkg", data, cfgpath=str(tmp_path))
    assert get("pkg", cfgpath=str(tmp_path)) == data


def test_get_returns_none_and_creates_dir_when_directory_missing(tmp_path):
    target = tmp_path / "missing"
    assert get("pkg", cfgpath=str(target)) is None
    assert target.is_dir()


def test_get_returns_none_when_cfg_file_absent(tmp_path):
    assert get("pkg", cfgpath=str(tmp_path)) is None


def test_get_returns_none_when_cfg_path_is_a_directory(tmp_path):
    (tmp_path / CFG_FILE).mkdir()
    assert get("pkg", cfgpath=str(tmp_path)) is None


def test_get_parses_manually_written_file(tmp_path):
    (tmp_path / CFG_FILE).write_text('{"manual": [1, 2, 3]}')
    assert get("pkg", cfgpath=str(tmp_path)) == {"manual": [1, 2, 3]}


def test_get_invalid_json_raises_decode_error(tmp_path):
    (tmp_path / CFG_FILE).write_text("{not valid json")
    with pytest.raises(json.JSONDecodeError):
        get("pkg", cfgpath=str(tmp_path))


def test_get_default_path_reads_from_home_config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    cfg_dir = tmp_path / ".config" / "mypkg"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / CFG_FILE).write_text('{"from": "home"}')
    assert get("mypkg") == {"from": "home"}


def test_get_default_path_creates_dir_when_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    assert get("newpkg") is None
    assert os.path.isdir(os.path.join(str(tmp_path), ".config", "newpkg"))


def test_roundtrip_preserves_types_and_nesting(tmp_path):
    data = {
        "str": "text",
        "int": 42,
        "float": 1.5,
        "bool": False,
        "none": None,
        "list": [1, "two", {"three": 3}],
        "nested": {"deep": {"deeper": [True, None]}},
    }
    save("pkg", data, cfgpath=str(tmp_path))
    assert get("pkg", cfgpath=str(tmp_path)) == data


def test_roundtrip_preserves_unicode(tmp_path):
    data = {"greeting": "héllo wörld 你好"}
    save("pkg", data, cfgpath=str(tmp_path))
    assert get("pkg", cfgpath=str(tmp_path)) == data
