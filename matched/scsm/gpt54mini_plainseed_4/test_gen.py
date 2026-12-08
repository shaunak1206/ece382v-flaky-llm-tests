import os
from pathlib import Path

import pytest
from ruamel.yaml import YAML

import scsm.config as cfg_mod
from scsm.config import Config
from scsm.core import Index


YAML_SAFE = YAML(typ="safe")


def write_yaml(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        YAML_SAFE.dump(data, f)


def make_index_env(tmp_path, monkeypatch, index_data, data_configs=None, user_configs=None):
    """Set up Index.f, Config.data_dir, and Config.config_dir for tests."""
    data_dir = tmp_path / "data"
    config_dir = tmp_path / "config"
    data_apps = data_dir / "apps"
    config_apps = config_dir / "apps"
    data_apps.mkdir(parents=True, exist_ok=True)
    config_apps.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(Config, "data_dir", data_dir, raising=False)
    monkeypatch.setattr(Config, "config_dir", config_dir, raising=False)
    monkeypatch.setattr(Index, "f", config_dir / "app_index.yaml", raising=False)

    write_yaml(Index.f, index_data)

    for filename, data in (data_configs or {}).items():
        write_yaml(data_apps / filename, data)

    for filename, data in (user_configs or {}).items():
        write_yaml(config_apps / filename, data)

    return data_apps, config_apps


def test_config_defaults_have_expected_types():
    assert Config.compression in {"gz", "bz2", "xz", ""}
    assert isinstance(Config.steam_guard, bool)
    assert isinstance(Config.verbose, bool)
    assert isinstance(Config.max_backups, int)
    assert isinstance(Config.wait_time, int)
    assert isinstance(Config.app_dir, Path)
    assert isinstance(Config.backup_dir, Path)
    assert isinstance(Config.username, str)


def test_config_create_creates_files_and_updates_class_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setattr(cfg_mod.platform, "system", lambda: "Windows")
    monkeypatch.setattr(Config, "config_dir", tmp_path / "old", raising=False)
    monkeypatch.setattr(Config, "config_f", tmp_path / "old" / "config.yaml", raising=False)

    Config.create(system_wide=False)

    expected_dir = Path(os.getenv("APPDATA"), "scsm")
    assert Config.config_dir == expected_dir
    assert Config.config_f == expected_dir / "config.yaml"
    assert (expected_dir / "apps").is_dir()
    assert Config.config_f.is_file()


def test_config_create_system_wide_uses_etc_on_unix(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(Config, "config_dir", tmp_path / "old", raising=False)
    monkeypatch.setattr(Config, "config_f", tmp_path / "old" / "config.yaml", raising=False)

    # Make /etc/scsm appear available without touching the real system.
    real_exists = Path.exists

    def fake_exists(self):
        if str(self) == "/etc/scsm":
            return True
        return real_exists(self)

    monkeypatch.setattr(Path, "exists", fake_exists, raising=False)

    Config.create(system_wide=True)

    assert Config.config_dir == Path("/etc/scsm")
    assert Config.config_f == Path("/etc/scsm/config.yaml")
    assert (Path("/etc/scsm") / "apps").exists()


def test_config_remove_unlinks_config_file(tmp_path, monkeypatch):
    f = tmp_path / "config.yaml"
    f.write_text("x: 1")
    monkeypatch.setattr(Config, "config_f", f, raising=False)

    Config.remove()

    assert not f.exists()


def test_index_config_dirs_yields_existing_app_dirs(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    config_dir = tmp_path / "config"
    (data_dir / "apps").mkdir(parents=True)
    (config_dir / "apps").mkdir(parents=True)

    monkeypatch.setattr(Config, "data_dir", data_dir, raising=False)
    monkeypatch.setattr(Config, "config_dir", config_dir, raising=False)

    dirs = list(Index.config_dirs())
    assert dirs == [data_dir / "apps", config_dir / "apps"]


def test_index_list_returns_app_ids_for_single_app_entries(tmp_path, monkeypatch):
    index_data = {
        1000: {"solo": ["server1"]},
        2000: {"multi_a": ["s1"], "multi_b": ["s2"]},
    }
    data_apps, _ = make_index_env(tmp_path, monkeypatch, index_data)

    (data_apps / "1000").mkdir()
    (data_apps / "2000").mkdir()
    (data_apps / "2000" / "multi_a").mkdir()
    (data_apps / "2000" / "multi_b").mkdir()

    assert list(Index.list(data_apps)) == ["1000", "multi_a", "multi_b"]


def test_index_list_returns_none_when_directory_missing(tmp_path, monkeypatch):
    index_data = {1000: {"solo": ["server1"]}}
    make_index_env(tmp_path, monkeypatch, index_data)

    assert Index.list(tmp_path / "does-not-exist") is None


def test_index_list_all_returns_app_names_for_multi_entry_ids(tmp_path, monkeypatch):
    index_data = {
        1000: {"solo": ["server1"]},
        2000: {"multi_a": ["s1"], "multi_b": ["s2"]},
    }
    make_index_env(tmp_path, monkeypatch, index_data)

    assert list(Index.list_all()) == ["1000", "multi_a", "multi_b"]


def test_index_search_exact_app_id(tmp_path, monkeypatch):
    index_data = {1000: {"solo": ["server1"]}}
    make_index_env(tmp_path, monkeypatch, index_data)

    assert Index.search(1000) == (1000, None, None)


def test_index_search_finds_app_name_and_server_name(tmp_path, monkeypatch):
    index_data = {
        1000: {
            "solo": ["server1", "server2"],
            "other": ["alpha"],
        }
    }
    make_index_env(tmp_path, monkeypatch, index_data)

    assert Index.search("solo") == (1000, "solo", None)
    assert Index.search("server2") == (1000, "solo", "server2")


def test_index_search_returns_none_tuple_when_not_found(tmp_path, monkeypatch):
    index_data = {1000: {"solo": ["server1"]}}
    make_index_env(tmp_path, monkeypatch, index_data)

    assert Index.search("missing") == (None, None, None)


def test_index_update_builds_index_from_data_and_config_dirs(tmp_path, monkeypatch):
    index_data = {}
    data_apps, config_apps = make_index_env(tmp_path, monkeypatch, index_data)

    write_yaml(
        data_apps / "app1.yaml",
        {
            "app_id": 111,
            "apps": {
                "game": {"servers": {"srv1": {}, "srv2": {}}},
            },
        },
    )
    write_yaml(
        config_apps / "app2.yaml",
        {
            "app_id": 222,
            "apps": {
                "tool": {"servers": {"main": {}}},
                "tool2": {"servers": {"a": {}, "b": {}}},
            },
        },
    )

    Index.update()

    with open(Index.f, "r") as f:
        updated = YAML_SAFE.load(f)

    assert updated == {
        111: {"game": ["srv1", "srv2"]},
        222: {"tool2": ["a", "b"]},
    }


def test_index_update_ignores_non_yaml_files(tmp_path, monkeypatch):
    index_data = {}
    data_apps, _ = make_index_env(tmp_path, monkeypatch, index_data)

    (data_apps / "ignore.txt").write_text("not yaml")
    write_yaml(
        data_apps / "real.yaml",
        {
            "app_id": 333,
            "apps": {"realapp": {"servers": {"only": {}}}},
        },
    )

    Index.update()

    with open(Index.f, "r") as f:
        updated = YAML_SAFE.load(f)

    assert updated == {333: {"realapp": ["only"]}}
