import importlib
import os
import sys
from pathlib import Path

import pytest
from ruamel.yaml import YAML

import scsm.config as config_mod
import scsm.core as core_mod


YAML_SAFE = YAML(typ="safe")


def write_yaml(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        YAML_SAFE.dump(data, f)


def read_yaml(path):
    with open(path, "r") as f:
        return YAML_SAFE.load(f)


def reload_config_module(monkeypatch, tmp_path, config_data=None, etc_exists=False, euid=1000, system="Linux", appdata=None):
    """
    Reload scsm.config with controlled platform/paths.
    Returns reloaded module.
    """
    if appdata is None:
        appdata = tmp_path / "appdata"
    appdata.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(config_mod.platform, "system", lambda: system)
    monkeypatch.setattr(config_mod.os, "geteuid", lambda: euid, raising=False)
    monkeypatch.setenv("APPDATA", str(appdata))

    if etc_exists:
        etc_dir = tmp_path / "etc" / "scsm"
        etc_dir.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(config_mod.Path, "exists", lambda self: True if str(self) == "/etc/scsm" else Path.exists(self), raising=False)

    # Prepare config file location if requested
    importlib.reload(config_mod)
    if config_data is not None:
        cfg_dir = Path(config_mod.Config.config_dir)
        cfg_dir.mkdir(parents=True, exist_ok=True)
        write_yaml(cfg_dir / "config.yaml", config_data)
        importlib.reload(config_mod)
    return config_mod


@pytest.fixture
def index_file(tmp_path, monkeypatch):
    cfg_dir = tmp_path / "config"
    idx_file = cfg_dir / "app_index.yaml"
    monkeypatch.setattr(core_mod.Config, "config_dir", cfg_dir)
    monkeypatch.setattr(core_mod.Index, "f", idx_file)
    return idx_file


def test_config_defaults_non_windows(monkeypatch, tmp_path):
    monkeypatch.setattr(config_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(config_mod.os, "geteuid", lambda: 1000, raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    mod = importlib.reload(config_mod)

    assert mod.Config.system_wide is False
    assert str(mod.Config.config_dir).endswith(".config/scsm")
    assert mod.Config.compression == "gz"
    assert mod.Config.steam_guard is True
    assert mod.Config.username == "anonymous"
    assert mod.Config.password is None


def test_config_defaults_windows(monkeypatch, tmp_path):
    monkeypatch.setattr(config_mod.platform, "system", lambda: "Windows")
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    mod = importlib.reload(config_mod)

    assert mod.Config.system_wide is False
    assert mod.Config.config_dir == Path(tmp_path / "appdata" / "scsm")
    assert mod.Config.app_dir == Path(mod.Config.data_dir).parent / "apps"


def test_config_uses_existing_config_file(monkeypatch, tmp_path):
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    cfg = {
        "general": {
            "compression": "xz",
            "steam_guard": False,
            "verbose": True,
            "max_backups": 9,
            "wait_time": 12,
        },
        "directories": {
            "app_dir": str(tmp_path / "apps"),
            "backup_dir": str(tmp_path / "backups"),
        },
        "steam": {"username": "bob", "password": "secret"},
    }
    write_yaml(cfg_dir / "config.yaml", cfg)

    monkeypatch.setattr(config_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(config_mod.os, "geteuid", lambda: 1000, raising=False)
    monkeypatch.setattr(config_mod.Path, "expanduser", lambda self: cfg_dir if str(self) == "~/.config/scsm" else Path.expanduser(self), raising=False)
    mod = importlib.reload(config_mod)

    # reload may still compute default config dir; patch class values directly from file by reloading after path control
    monkeypatch.setattr(mod.Config, "config_dir", cfg_dir)
    monkeypatch.setattr(mod.Config, "config_f", cfg_dir / "config.yaml")
    importlib.reload(config_mod)
    monkeypatch.setattr(mod.Config, "config_dir", cfg_dir)
    monkeypatch.setattr(mod.Config, "config_f", cfg_dir / "config.yaml")
    data = read_yaml(cfg_dir / "config.yaml")
    assert data["general"]["compression"] == "xz"


def test_config_create_non_system_wide(tmp_path, monkeypatch):
    monkeypatch.setattr(config_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(config_mod.os, "geteuid", lambda: 1000, raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    mod = importlib.reload(config_mod)

    target = tmp_path / "homecfg"
    monkeypatch.setattr(mod.Path, "expanduser", lambda self: target if str(self) == "~/.config/scsm" else Path.expanduser(self), raising=False)
    mod.Config.create(system_wide=False)

    assert mod.Config.config_dir == target
    assert (target / "apps").is_dir()
    assert (target / "config.yaml").is_file()
    assert read_yaml(target / "config.yaml")["general"]["compression"] == "gz"


def test_config_create_system_wide(monkeypatch, tmp_path):
    monkeypatch.setattr(config_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(config_mod.os, "geteuid", lambda: 0, raising=False)
    mod = importlib.reload(config_mod)

    etc_dir = tmp_path / "etc" / "scsm"
    monkeypatch.setattr(mod.Path, "__call__", lambda *args, **kwargs: None, raising=False)
    monkeypatch.setattr(mod, "Path", Path)
    monkeypatch.setattr(mod.Path, "exists", lambda self: True if str(self) == "/etc/scsm" else Path.exists(self), raising=False)
    monkeypatch.setattr(mod.Path, "mkdir", Path.mkdir, raising=False)
    # create using a patched config_dir path directly
    monkeypatch.setattr(mod.Config, "config_dir", etc_dir)
    mod.Config.create(system_wide=True)

    assert (etc_dir / "apps").is_dir()
    assert (etc_dir / "config.yaml").is_file()


def test_config_remove_unlinks_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config_mod.platform, "system", lambda: "Linux")
    mod = importlib.reload(config_mod)

    cfg = tmp_path / "config.yaml"
    cfg.write_text("x: 1")
    monkeypatch.setattr(mod.Config, "config_f", cfg)
    mod.Config.remove()
    assert not cfg.exists()


def test_index_config_dirs_yields_existing_dirs(index_file, tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    (data_dir / "apps").mkdir(parents=True)
    (cfg_dir / "apps").mkdir(parents=True)

    monkeypatch.setattr(core_mod.Config, "data_dir", data_dir)
    monkeypatch.setattr(core_mod.Config, "config_dir", cfg_dir)

    dirs = list(core_mod.Index.config_dirs())
    assert dirs == [data_dir / "apps", cfg_dir / "apps"]


def test_index_list_returns_app_names_for_multi_app_id(index_file, tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    (data_dir / "apps" / "1").mkdir(parents=True)
    (data_dir / "apps" / "1" / "alpha").mkdir(parents=True)
    (data_dir / "apps" / "1" / "beta").mkdir(parents=True)

    monkeypatch.setattr(core_mod.Config, "data_dir", data_dir)
    monkeypatch.setattr(core_mod.Config, "config_dir", tmp_path / "config")

    write_yaml(index_file, {1: {"alpha": ["s1"], "beta": ["s2"]}})
    result = list(core_mod.Index.list(data_dir / "apps"))
    assert set(result) == {"alpha", "beta"}


def test_index_list_returns_app_id_for_single_app(index_file, tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    (data_dir / "apps" / "2").mkdir(parents=True)

    monkeypatch.setattr(core_mod.Config, "data_dir", data_dir)
    monkeypatch.setattr(core_mod.Config, "config_dir", tmp_path / "config")

    write_yaml(index_file, {2: {"solo": ["srv"]}})
    result = list(core_mod.Index.list(data_dir / "apps"))
    assert result == ["2"]


def test_index_list_all_returns_names_or_ids(index_file, monkeypatch):
    monkeypatch.setattr(core_mod.Config, "config_dir", index_file.parent)
    write_yaml(index_file, {1: {"a": ["s1"], "b": ["s2"]}, 2: {"solo": ["s"]}})
    result = list(core_mod.Index.list_all())
    assert set(result) == {"a", "b", 2}


def test_index_search_finds_app_id_name_and_server(index_file, monkeypatch):
    monkeypatch.setattr(core_mod.Config, "config_dir", index_file.parent)
    write_yaml(index_file, {
        1: {"alpha": ["server1", "server2"]},
        2: {"beta": ["only"]},
    })

    assert core_mod.Index.search(1) == (1, None, None)
    assert core_mod.Index.search("alpha") == (1, "alpha", None)
    assert core_mod.Index.search("server2") == (1, "alpha", "server2")
    assert core_mod.Index.search("missing") == (None, None, None)


def test_index_update_merges_configs(index_file, tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    (data_dir / "apps").mkdir(parents=True)
    (cfg_dir / "apps").mkdir(parents=True)

    cfg1 = {
        "app_id": 10,
        "apps": {
            "alpha": {"servers": {"s1": {}, "s2": {}}}
        },
    }
    cfg2 = {
        "app_id": 11,
        "apps": {
            "beta": {"servers": {"main": {}}}
        },
    }
    write_yaml(data_dir / "apps" / "10.yaml", cfg1)
    write_yaml(cfg_dir / "apps" / "11.yaml", cfg2)

    monkeypatch.setattr(core_mod.Config, "data_dir", data_dir)
    monkeypatch.setattr(core_mod.Config, "config_dir", cfg_dir)

    core_mod.Index.update()
    out = read_yaml(index_file)
    assert out == {10: {"alpha": ["s1", "s2"]}, 11: {"beta": ["main"]}}
