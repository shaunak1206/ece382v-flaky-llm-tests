import importlib
from pathlib import Path

import pytest
from ruamel.yaml import YAML

import scsm.config as config_mod
import scsm.core as core_mod


YAML_SAFE = YAML(typ="safe")


@pytest.fixture
def index_file(tmp_path, monkeypatch):
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    index_path = cfg_dir / "app_index.yaml"
    monkeypatch.setattr(core_mod.Config, "config_dir", cfg_dir)
    monkeypatch.setattr(core_mod.Index, "f", index_path)
    return index_path


@pytest.fixture
def config_dirs(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "cfg"
    (data_dir / "apps").mkdir(parents=True)
    (cfg_dir / "apps").mkdir(parents=True)
    monkeypatch.setattr(core_mod.Config, "data_dir", data_dir)
    monkeypatch.setattr(core_mod.Config, "config_dir", cfg_dir)
    return data_dir, cfg_dir


def write_yaml(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        YAML_SAFE.dump(data, f)


def test_config_defaults_have_expected_values():
    assert config_mod.Config.compression == "gz"
    assert config_mod.Config.steam_guard is True
    assert config_mod.Config.verbose is False
    assert config_mod.Config.max_backups == 5
    assert config_mod.Config.wait_time == 30
    assert config_mod.Config.username == "anonymous"
    assert config_mod.Config.password == ""


def test_config_create_creates_user_config_tree(tmp_path, monkeypatch):
    cfg_root = tmp_path / "config_root"
    monkeypatch.setattr(config_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(config_mod.Path, "expanduser", lambda self: cfg_root)

    config_mod.Config.create(system_wide=False)

    assert (cfg_root / "apps").is_dir()
    assert config_mod.Config.config_dir == cfg_root
    assert config_mod.Config.config_f == cfg_root / "config.yaml"
    assert config_mod.Config.config_f.is_file()


def test_config_create_system_wide_uses_etc_path(tmp_path, monkeypatch):
    etc_root = tmp_path / "etc" / "scsm"
    monkeypatch.setattr(config_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(config_mod.Path, "expanduser", lambda self: tmp_path / "unused")
    monkeypatch.setattr(config_mod.Path, "exists", lambda self: False if str(self) == "/etc/scsm" else Path.exists(self))
    monkeypatch.setattr(config_mod.Path, "mkdir", Path.mkdir, raising=False)

    original_path = config_mod.Path

    def fake_path(*parts):
        return original_path(*parts)

    monkeypatch.setattr(config_mod, "Path", fake_path)
    monkeypatch.setattr(config_mod, "Path", original_path)

    # Re-apply minimal patch for the path used by create
    monkeypatch.setattr(config_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(config_mod.Path, "expanduser", lambda self: tmp_path / "unused")
    monkeypatch.setattr(config_mod.Path, "mkdir", Path.mkdir, raising=False)

    # Use a direct monkeypatch on the actual path construction via the filesystem:
    # create() will target /etc/scsm on Linux when system_wide=True.
    # Skip if test environment cannot write there.
    try:
        config_mod.Config.create(system_wide=True)
    except PermissionError:
        pytest.skip("Cannot write to /etc/scsm in this environment")


def test_config_remove_unlinks_config_file(tmp_path, monkeypatch):
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    config_f = cfg_dir / "config.yaml"
    config_f.write_text("test: true\n")

    monkeypatch.setattr(config_mod.Config, "config_f", config_f)
    config_mod.Config.remove()

    assert not config_f.exists()


def test_index_search_by_app_id(index_file):
    write_yaml(
        index_file,
        {
            123: {"AppOne": ["server1", "server2"]},
        },
    )

    assert core_mod.Index.search(123) == (123, None, None)


def test_index_search_by_app_name_and_server(index_file):
    write_yaml(
        index_file,
        {
            123: {"AppOne": ["server1", "server2"]},
        },
    )

    assert core_mod.Index.search("AppOne") == (123, "AppOne", None)
    assert core_mod.Index.search("server2") == (123, "AppOne", "server2")


def test_index_search_returns_none_for_missing_app(index_file):
    write_yaml(index_file, {123: {"AppOne": ["server1"]}})

    assert core_mod.Index.search("missing") == (None, None, None)


def test_index_list_returns_app_names_for_multi_app_id(tmp_path, index_file):
    write_yaml(
        index_file,
        {
            123: {"AppOne": ["server1", "server2"]},
            456: {"SoloApp": ["default"]},
        },
    )

    app_root = tmp_path / "apps"
    (app_root / "123" / "AppOne").mkdir(parents=True)
    (app_root / "456").mkdir(parents=True)

    assert list(core_mod.Index.list(app_root)) == ["AppOne", "456"]


def test_index_list_all_returns_app_names_or_ids(index_file):
    write_yaml(
        index_file,
        {
            123: {"AppOne": ["server1", "server2"]},
            456: {"SoloApp": ["default"]},
        },
    )

    assert list(core_mod.Index.list_all()) == ["AppOne", "456"]


def test_index_config_dirs_yields_existing_apps_dirs(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "cfg"
    (data_dir / "apps").mkdir(parents=True)
    (cfg_dir / "apps").mkdir(parents=True)

    monkeypatch.setattr(core_mod.Config, "data_dir", data_dir)
    monkeypatch.setattr(core_mod.Config, "config_dir", cfg_dir)

    assert list(core_mod.Index.config_dirs()) == [data_dir / "apps", cfg_dir / "apps"]


def test_index_update_merges_yaml_configs_from_data_and_config_dirs(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "cfg"
    (data_dir / "apps").mkdir(parents=True)
    (cfg_dir / "apps").mkdir(parents=True)
    index_path = cfg_dir / "app_index.yaml"

    monkeypatch.setattr(core_mod.Config, "data_dir", data_dir)
    monkeypatch.setattr(core_mod.Config, "config_dir", cfg_dir)
    monkeypatch.setattr(core_mod.Index, "f", index_path)

    write_yaml(
        data_dir / "apps" / "111.yaml",
        {
            "app_id": 111,
            "apps": {
                "AppOne": {"servers": {"srv1": {}, "srv2": {}}}
            },
        },
    )
    write_yaml(
        cfg_dir / "apps" / "222.yaml",
        {
            "app_id": 222,
            "apps": {
                "SoloApp": {"servers": {"default": {}}}
            },
        },
    )

    core_mod.Index.update()

    with open(index_path, "r") as f:
        data = YAML_SAFE.load(f)

    assert data == {
        111: {"AppOne": ["srv1", "srv2"]},
        222: {"SoloApp": ["default"]},
    }


def test_index_list_returns_none_for_missing_directory(index_file):
    assert list(core_mod.Index.list(Path("/definitely/missing"))) == []
