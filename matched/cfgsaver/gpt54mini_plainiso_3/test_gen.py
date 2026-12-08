import json
import os
from pathlib import Path

import pytest

from cfgsaver.cfgsaver import get, save


def test_save_creates_directory_and_writes_json(tmp_path):
    cfgdir = tmp_path / "mycfg"
    result = save("mypkg", {"a": 1, "b": "x"}, cfgpath=str(cfgdir))

    assert result is True
    assert cfgdir.is_dir()
    data = json.loads((cfgdir / "cfg.json").read_text())
    assert data == {"a": 1, "b": "x"}


def test_get_returns_none_and_creates_directory_when_missing(tmp_path):
    cfgdir = tmp_path / "missingcfg"

    result = get("mypkg", cfgpath=str(cfgdir))

    assert result is None
    assert cfgdir.is_dir()
    assert not (cfgdir / "cfg.json").exists()


def test_get_returns_none_when_directory_exists_but_file_missing(tmp_path):
    cfgdir = tmp_path / "cfg"
    cfgdir.mkdir()

    result = get("mypkg", cfgpath=str(cfgdir))

    assert result is None
    assert cfgdir.is_dir()
    assert not (cfgdir / "cfg.json").exists()


def test_get_reads_saved_configuration(tmp_path):
    cfgdir = tmp_path / "cfg"
    cfgdir.mkdir()
    expected = {"alpha": 1, "nested": {"x": True}}
    (cfgdir / "cfg.json").write_text(json.dumps(expected))

    result = get("mypkg", cfgpath=str(cfgdir))

    assert result == expected


def test_save_overwrites_existing_configuration_file(tmp_path):
    cfgdir = tmp_path / "cfg"
    cfgdir.mkdir()
    (cfgdir / "cfg.json").write_text(json.dumps({"old": "value"}))

    save("mypkg", {"new": "value"}, cfgpath=str(cfgdir))

    assert json.loads((cfgdir / "cfg.json").read_text()) == {"new": "value"}


def test_save_uses_default_nested_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    default_dir = tmp_path / ".config" / "mypkg"

    result = save("mypkg", {"k": "v"})

    assert result is True
    assert default_dir.is_dir()
    assert json.loads((default_dir / "cfg.json").read_text()) == {"k": "v"}


def test_get_uses_default_nested_directory_and_returns_none_when_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    default_dir = tmp_path / ".config" / "mypkg"

    result = get("mypkg")

    assert result is None
    assert default_dir.is_dir()
    assert not (default_dir / "cfg.json").exists()


def test_get_uses_default_nested_directory_and_reads_existing_file(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    default_dir = tmp_path / ".config" / "mypkg"
    default_dir.mkdir(parents=True)
    expected = {"a": 10}
    (default_dir / "cfg.json").write_text(json.dumps(expected))

    result = get("mypkg")

    assert result == expected


def test_save_accepts_empty_dict(tmp_path):
    cfgdir = tmp_path / "cfg"

    result = save("mypkg", {}, cfgpath=str(cfgdir))

    assert result is True
    assert json.loads((cfgdir / "cfg.json").read_text()) == {}


def test_get_returns_empty_dict_for_empty_json_object(tmp_path):
    cfgdir = tmp_path / "cfg"
    cfgdir.mkdir()
    (cfgdir / "cfg.json").write_text("{}")

    result = get("mypkg", cfgpath=str(cfgdir))

    assert result == {}


def test_get_raises_json_decode_error_for_invalid_json(tmp_path):
    cfgdir = tmp_path / "cfg"
    cfgdir.mkdir()
    (cfgdir / "cfg.json").write_text("{invalid json")

    with pytest.raises(json.JSONDecodeError):
        get("mypkg", cfgpath=str(cfgdir))


def test_save_writes_pretty_formatted_json(tmp_path):
    cfgdir = tmp_path / "cfg"

    save("mypkg", {"a": 1, "b": 2}, cfgpath=str(cfgdir))

    content = (cfgdir / "cfg.json").read_text()
    assert content.startswith("{\n")
    assert '    "a": 1' in content
    assert '    "b": 2' in content
    assert content.endswith("}\n") or content.endswith("}")


def test_get_does_not_modify_existing_loaded_data(tmp_path):
    cfgdir = tmp_path / "cfg"
    cfgdir.mkdir()
    original = {"items": [1, 2, 3]}
    (cfgdir / "cfg.json").write_text(json.dumps(original))

    result = get("mypkg", cfgpath=str(cfgdir))
    result["items"].append(4)

    reread = get("mypkg", cfgpath=str(cfgdir))
    assert reread == original


def test_save_returns_true_even_when_called_with_path_object(tmp_path):
    cfgdir = tmp_path / "cfg"

    result = save("mypkg", {"x": 1}, cfgpath=cfgdir)

    assert result is True
    assert (cfgdir / "cfg.json").exists()


def test_get_accepts_path_object_for_cfgpath(tmp_path):
    cfgdir = tmp_path / "cfg"
    cfgdir.mkdir()
    (cfgdir / "cfg.json").write_text(json.dumps({"ok": True}))

    result = get("mypkg", cfgpath=cfgdir)

    assert result == {"ok": True}
