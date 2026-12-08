import io
import os
import importlib
from pathlib import Path

import pytest
from ruamel.yaml import YAML

import scsm.config as config_mod
import scsm.core as core_mod


def _write_yaml(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    yaml = YAML()
    with open(path, "w") as f:
        yaml.dump(data, f)


def _read_yaml(path: Path):
    yaml = YAML(typ="safe")
    with open(path, "r") as f:
        return yaml.load(f)


def test_config_defaults_use_default_values(monkeypatch):
    monkeypatch.setattr(config_mod.Config, "config_f", Path("/nonexistent/config.yaml"), raising=False)
    monkeypatch.setattr(config_mod.Config, "config_dir", Path("/nonexistent"), raising=False)

    importlib.reload(config_mod)

    assert config_mod.Config.compression == "gz"
    assert config_mod.Config.steam_guard is True
    assert config_mod.Config.verbose is False
    assert config_mod.Config.max_backups == 5
    assert config_mod.Config.wait_time == 30
    assert config_mod.Config.username == "anonymous"
    assert config_mod.Config.password is None
    assert config_mod.Config.app_dir == Path(config_mod.BASE_DIR, "apps")
    assert config_mod.Config.backup_dir == Path(config_mod.BASE_DIR, "backups")


def test_config_create_creates_files_and_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(config_mod.platform, "system", lambda: "Linux")
    monkeypatch.setenv("HOME", str(tmp_path))

    importlib.reload(config_mod)

    config_root = tmp_path / ".config" / "scsm"
    monkeypatch.setattr(config_mod.Path, "expanduser", lambda self: Path(str(self).replace("~", str(tmp_path / ".config"))))

    config_mod.Config.create(system_wide=False)

    assert config_mod.Config.config_dir == Path(tmp_path, ".config", "scsm")
    assert config_mod.Config.config_f == Path(tmp_path, ".config", "scsm", "config.yaml")
    assert (tmp_path / ".config" / "scsm" / "apps").is_dir()
    assert (tmp_path / ".config" / "scsm" / "config.yaml").is_file()

    data = _read_yaml(tmp_path / ".config" / "scsm" / "config.yaml")
    assert data["general"]["compression"] == "gz"
    assert data["directories"]["app_dir"] == str(Path(config_mod.BASE_DIR, "apps"))


def test_config_create_system_wide_uses_etc_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(config_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(config_mod, "Path", Path)
    monkeypatch.setattr(config_mod, "BASE_DIR", tmp_path / "base", raising=False)

    real_path = Path
    etc_dir = tmp_path / "etc" / "scsm"

    def fake_path(*parts):
        p = real_path(*parts)
        if str(p) == "/etc/scsm":
            return etc_dir
        return p

    monkeypatch.setattr(config_mod, "Path", fake_path)

    config_mod.Config.create(system_wide=True)

    assert config_mod.Config.config_dir == etc_dir
    assert config_mod.Config.config_f == etc_dir / "config.yaml"
    assert (etc_dir / "apps").is_dir()
    assert (etc_dir / "config.yaml").is_file()


def test_config_remove_unlinks_config_file(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("x: 1")
    monkeypatch.setattr(config_mod.Config, "config_f", cfg_file, raising=False)

    config_mod.Config.remove()

    assert not cfg_file.exists()


def test_index_search_returns_app_id_when_exact_id_matches(tmp_path, monkeypatch):
    index_file = tmp_path / "app_index.yaml"
    _write_yaml(index_file, {1234: {"coolapp": ["server1", "server2"]}})
    monkeypatch.setattr(core_mod.Index, "f", index_file, raising=False)

    assert core_mod.Index.search(1234) == (1234, None, None)


def test_index_search_returns_app_and_server_when_server_matches(tmp_path, monkeypatch):
    index_file = tmp_path / "app_index.yaml"
    _write_yaml(index_file, {1234: {"coolapp": ["server1", "server2"]}})
    monkeypatch.setattr(core_mod.Index, "f", index_file, raising=False)

    assert core_mod.Index.search("server2") == (1234, "coolapp", "server2")


def test_index_search_returns_app_without_server_when_app_matches(tmp_path, monkeypatch):
    index_file = tmp_path / "app_index.yaml"
    _write_yaml(index_file, {1234: {"coolapp": ["server1", "server2"]}})
    monkeypatch.setattr(core_mod.Index, "f", index_file, raising=False)

    assert core_mod.Index.search("coolapp") == (1234, "coolapp", None)


def test_index_search_returns_none_when_no_match(tmp_path, monkeypatch):
    index_file = tmp_path / "app_index.yaml"
    _write_yaml(index_file, {1234: {"coolapp": ["server1", "server2"]}})
    monkeypatch.setattr(core_mod.Index, "f", index_file, raising=False)

    assert core_mod.Index.search("missing") == (None, None, None)


def test_index_list_all_expands_multi_app_entries(tmp_path, monkeypatch):
    index_file = tmp_path / "app_index.yaml"
    _write_yaml(index_file, {111: {"appone": ["s1"], "apptwo": ["s2"]}, 222: {"solo": ["s3"]}})
    monkeypatch.setattr(core_mod.Index, "f", index_file, raising=False)

    result = list(core_mod.Index.list_all())
    assert set(result) == {"appone", "apptwo", 222}


def test_index_list_returns_app_names_for_multi_app_id_and_id_for_single(tmp_path, monkeypatch):
    index_file = tmp_path / "app_index.yaml"
    _write_yaml(index_file, {111: {"appone": ["s1"], "apptwo": ["s2"]}, 222: {"solo": ["s3"]}})
    monkeypatch.setattr(core_mod.Index, "f", index_file, raising=False)

    app_dir = tmp_path / "apps"
    (app_dir / "111" / "appone").mkdir(parents=True)
    (app_dir / "111" / "apptwo").mkdir(parents=True)
    (app_dir / "222").mkdir(parents=True)

    result = list(core_mod.Index.list(app_dir))
    assert set(result) == {"appone", "apptwo", "222"}


def test_index_config_dirs_yields_existing_app_dirs(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    config_dir = tmp_path / "config"
    (data_dir / "apps").mkdir(parents=True)
    (config_dir / "apps").mkdir(parents=True)

    monkeypatch.setattr(config_mod.Config, "data_dir", data_dir, raising=False)
    monkeypatch.setattr(config_mod.Config, "config_dir", config_dir, raising=False)
    monkeypatch.setattr(core_mod.Config, "data_dir", data_dir, raising=False)
    monkeypatch.setattr(core_mod.Config, "config_dir", config_dir, raising=False)

    result = list(core_mod.Index.config_dirs())
    assert result == [data_dir / "apps", config_dir / "apps"]


def test_index_update_merges_yaml_files_into_index(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    config_dir = tmp_path / "config"
    (data_dir / "apps").mkdir(parents=True)
    (config_dir / "apps").mkdir(parents=True)

    config_file = data_dir / "apps" / "1234.yaml"
    _write_yaml(
        config_file,
        {
            "app_id": 1234,
            "apps": {
                "coolapp": {"servers": {"alpha": {}, "beta": {}}}
            },
        },
    )

    monkeypatch.setattr(config_mod.Config, "data_dir", data_dir, raising=False)
    monkeypatch.setattr(config_mod.Config, "config_dir", config_dir, raising=False)
    monkeypatch.setattr(core_mod.Config, "data_dir", data_dir, raising=False)
    monkeypatch.setattr(core_mod.Config, "config_dir", config_dir, raising=False)

    index_file = config_dir / "app_index.yaml"
    monkeypatch.setattr(core_mod.Index, "f", index_file, raising=False)

    core_mod.Index.update()

    assert _read_yaml(index_file) == {1234: {"coolapp": ["alpha", "beta"]}}


def test_index_update_overwrites_duplicate_app_id_from_later_dir(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    config_dir = tmp_path / "config"
    (data_dir / "apps").mkdir(parents=True)
    (config_dir / "apps").mkdir(parents=True)

    _write_yaml(
        data_dir / "apps" / "1234.yaml",
        {"app_id": 1234, "apps": {"first": {"servers": {"s1": {}}}}},
    )
    _write_yaml(
        config_dir / "apps" / "1234.yaml",
        {"app_id": 1234, "apps": {"second": {"servers": {"s2": {}}}}},
    )

    monkeypatch.setattr(config_mod.Config, "data_dir", data_dir, raising=False)
    monkeypatch.setattr(config_mod.Config, "config_dir", config_dir, raising=False)
    monkeypatch.setattr(core_mod.Config, "data_dir", data_dir, raising=False)
    monkeypatch.setattr(core_mod.Config, "config_dir", config_dir, raising=False)

    index_file = config_dir / "app_index.yaml"
    monkeypatch.setattr(core_mod.Index, "f", index_file, raising=False)

    core_mod.Index.update()

    # Later directory wins due to assignment overwrite behavior
    assert _read_yaml(index_file) == {1234: {"second": ["s2"]}}
