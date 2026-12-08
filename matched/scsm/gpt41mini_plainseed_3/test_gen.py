import os
import platform
import subprocess
import tarfile
import tempfile
from pathlib import Path
from unittest.mock import patch, mock_open, MagicMock

import pytest
import vdf
from ruamel.yaml import YAML

from scsm.core import Index, App
from scsm.config import Config


@pytest.fixture
def sample_app_index_yaml(tmp_path):
    path = tmp_path / "app_index.yaml"
    data = {
        1000: {
            "AppOne": {
                "servers": {"server1": {}, "server2": {}}
            }
        },
        2000: {
            "AppTwo": {
                "servers": {"serverA": {}}
            }
        }
    }
    yaml = YAML()
    with path.open("w") as f:
        yaml.dump(data, f)
    return path, data


@pytest.fixture
def sample_app_config_yaml(tmp_path):
    d = tmp_path / "apps"
    d.mkdir()
    app_id = 1000
    yaml_data = {
        "app_id": app_id,
        "apps": {
            "AppOne": {
                "fname": "App One Fullname",
                "servers": {
                    "server1": {"start": ["start_cmd"], "stop": ["stop_cmd"]},
                    "server2": {"start": ["start_cmd2"], "stop": ["stop_cmd2"]},
                },
                "platforms": {
                    platform.system(): {"exec": "app_exec.exe", "directory": "bin"}
                },
                "beta": "beta1",
                "password": "secret",
                "app_config": "someconfig"
            }
        }
    }
    f = d / f"{app_id}.yaml"
    yaml = YAML()
    with f.open("w") as fh:
        yaml.dump(yaml_data, fh)
    return f, yaml_data


def test_index_f_points_to_Config_config_dir(tmp_path, monkeypatch):
    # Patch Config.config_dir to tmp_path
    monkeypatch.setattr(Config, "config_dir", tmp_path)
    index_path = tmp_path / "app_index.yaml"
    # Simulate the index file existence
    index_path.write_text("app_index: test")
    assert Index.f.parent == tmp_path


def test_index_config_dirs_yields_existing_dirs(tmp_path, monkeypatch):
    # make data_dir/apps and config_dir/apps both exist
    data_apps = tmp_path / "data/apps"
    config_apps = tmp_path / "config/apps"
    data_apps.mkdir(parents=True)
    config_apps.mkdir(parents=True)

    monkeypatch.setattr(Config, "data_dir", tmp_path / "data")
    monkeypatch.setattr(Config, "config_dir", tmp_path / "config")

    dirs = list(Index.config_dirs())
    assert (tmp_path / "data/apps") in dirs
    assert (tmp_path / "config/apps") in dirs


def test_index_list_yields_properly(monkeypatch, tmp_path):
    # Setup Index.f to a test file with known yaml
    fake_yaml = {
        1000: {"AppOne": {"servers": {}}},
        2000: {"AppTwo": {"servers": {}}}
    }
    yaml = YAML()
    monkeypatch.setattr(Index, "f", tmp_path / "app_index.yaml")
    with open(Index.f, "w") as f:
        yaml.dump(fake_yaml, f)

    # Create directory structure for list
    app_dir = tmp_path / "apps"
    app_dir.mkdir()
    (app_dir / "1000").mkdir()
    (app_dir / "2000").mkdir()

    result = list(Index.list(app_dir))
    # Since both app_ids only have one app, yields app_id names as string
    assert "1000" in result and "2000" in result


def test_index_list_all_yields_all(tmp_path):
    data = {
        1: {"appA": {}, "appB": {}},
        2: {"appC": {}},
    }
    yaml = YAML()
    f = tmp_path / "app_index.yaml"
    with open(f, "w") as ff:
        yaml.dump(data, ff)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(Index, "f", f)

    result = list(Index.list_all())
    # appA and appB (multiple keys) so yield keys, appC only one key yields id
    assert "appA" in result and "appB" in result
    assert 2 in result or "2" in result

    monkeypatch.undo()


def test_index_search_returns_correct(monkeypatch, tmp_path):
    data = {
        123: {
            "game1": {
                "servers": {"server1": {}}
            },
            "game2": {}
        },
        456: {"othergame": {}}
    }
    yaml = YAML()
    f = tmp_path / "app_index.yaml"
    with open(f, "w") as ff:
        yaml.dump(data, ff)
    monkeypatch.setattr(Index, "f", f)

    # Search by int app_id
    ret = Index.search(123)
    assert ret == (123, None, None)

    # Search by app_name with multiple servers
    ret = Index.search("game1")
    assert ret[0] == 123
    assert ret[1] == "game1"
    assert ret[2] is None or ret[2] == "game1"

    # Search by server name in nested dict
    data[123]["game1"]["game1"] = None  # Add for test case presence
    with open(f, "w") as ff:
        yaml.dump(data, ff)

    ret = Index.search("game1")
    assert ret[1] == "game1"

    ret = Index.search("nonexistent")
    assert ret == (None, None, None)


def test_index_update_writes_file(tmp_path, sample_app_config_yaml, monkeypatch):
    # monkeypatch config dirs to tmp dirs with .yaml config files to be read
    d, yaml_data = sample_app_config_yaml
    monkeypatch.setattr(Index, "config_dirs", staticmethod(lambda: [d.parent]))
    monkeypatch.setattr(Index, "f", tmp_path / "app_index.yaml")

    # Call update writes a file
    Index.update()
    # The written file should exist
    assert Index.f.exists()
    # Its contents should be yaml as well
    yaml = YAML()
    with Index.f.open() as f:
        data = yaml.load(f)
    assert isinstance(data, dict)


def test_app_init_and_properties(tmp_path, sample_app_config_yaml, monkeypatch):
    d, yaml_data = sample_app_config_yaml
    app_id = 1000
    monkeypatch.setattr(Index, "search", staticmethod(lambda app: (app_id, "AppOne", None)))

    # Patch Config to point to temp directories
    monkeypatch.setattr(Config, "data_dir", d.parent)
    monkeypatch.setattr(Config, "config_dir", d.parent)

    appdir = tmp_path / "apps"
    (appdir / str(app_id) / "AppOne").mkdir(parents=True)

    # Create a fake appmanifest file for build_id_local
    steamapps = (appdir / str(app_id) / "AppOne" / "steamapps")
    steamapps.mkdir(parents=True)
    acf_file = steamapps / f"appmanifest_{app_id}.acf"
    with acf_file.open("w") as f:
        f.write('"AppState"\n{\n\t"buildid" "12345"\n}\n')

    # Patch vdf.load to return dict
    def fake_vdf_load(fh):
        return {'AppState': {'buildid': '12345'}}

    monkeypatch.setattr(vdf, "load", fake_vdf_load)

    # Patch platform to have system and architecture
    monkeypatch.setattr("platform.system", lambda: platform.system())
    monkeypatch.setattr("platform.architecture", lambda: ("64bit", ""))

    app = App(app_id, appdir)

    assert app.app_id == app_id
    assert "AppOne" in app.app_names
    assert app.full_name == "App One Fullname"
    assert app.exe == "app_exec.exe"
    assert app.exec_dir.name == "bin"
    assert app.build_id_local == 12345
    # build_id_steam needs patching, so call triggers no error
    with patch("scsm.core.SteamCMD") as mock_steam:
        instance = mock_steam.return_value
        instance.info.return_value = {"depots": {"branches": {"public": {"buildid": "54321"}}}}
        assert app.build_id_steam == 54321


def test_app_installed_property(tmp_path, sample_app_config_yaml, monkeypatch):
    d, yaml_data = sample_app_config_yaml
    app_id = 1000
    monkeypatch.setattr(Index, "search", staticmethod(lambda app: (app_id, "AppOne", None)))
    monkeypatch.setattr(Config, "data_dir", d.parent)
    monkeypatch.setattr(Config, "config_dir", d.parent)

    appdir = tmp_path / "apps" / str(app_id) / "AppOne"
    appdir.mkdir(parents=True)

    app = App(str(app_id), tmp_path / "apps")

    # app_dir exists and contains steamapps folder only
    (app.app_dir / "steamapps").mkdir()
    assert not app.installed

    # add a file that is not steamapps
    (app.app_dir / "file.txt").write_text("content")
    assert app.installed


def test_app_running_property(monkeypatch):
    # Patch Index.search to yield app_id and names
    monkeypatch.setattr(Index, "search", staticmethod(lambda a: (1, "app", None)))
    monkeypatch.setattr(Config, "data_dir", Path("."))

    # Patch platform.system to Linux to test non-Windows flow
    monkeypatch.setattr("platform.system", lambda: "Linux")

    with patch("scsm.core.Server.running_check", return_value=True):
        app = App(1, Path("."), platform="Linux")
        assert app.running is True

    # On Windows running should be False
    monkeypatch.setattr("platform.system", lambda: "Windows")
    app = App(1, Path("."), platform="Windows")
    assert app.running is False


def test_app_backup_creates_tar(monkeypatch, tmp_path):
    # Setup dummy app with backup_dir and app_dir structure
    monkeypatch.setattr(Index, "search", staticmethod(lambda a: (1, "app", None)))
    monkeypatch.setattr(Config, "data_dir", Path("."))
    monkeypatch.setattr(Config, "config_dir", Path("."))

    appdir = tmp_path / "apps" / "1" / "app"
    appdir.mkdir(parents=True)
    backupdir = tmp_path / "backups" / "1" / "app"
    backupdir.mkdir(parents=True)

    app = App(1, tmp_path / "apps", backup_dir=tmp_path / "backups")
    app.app_dir = appdir
    app.backup_dir = backupdir

    # Patch tarfile.open and tar.add to verify called with correct params
    mock_tar = MagicMock()
    monkeypatch.setattr(tarfile, "open", lambda filename, mode: mock_tar)
    monkeypatch.setattr(appdir.parent, "cwd", lambda: None)  # dummy no-op

    app.backup()

    # tar.add should be called with app_name
    mock_tar.add.assert_called_with(app.app_name)


def test_app_copy_config_copies_file(monkeypatch, tmp_path):
    monkeypatch.setattr(Index, "search", staticmethod(lambda a: (1, "app", None)))

    data_dir = tmp_path / "data"
    config_dir = tmp_path / "config"
    (data_dir / "apps").mkdir(parents=True)
    (config_dir / "apps").mkdir(parents=True)
    src = data_dir / "apps" / "1.yaml"
    src.write_text("config: data")

    monkeypatch.setattr(Config, "data_dir", data_dir)
    monkeypatch.setattr(Config, "config_dir", config_dir)

    app = App(1, tmp_path)
    app.config_is_default = True

    monkeypatch.setattr(shutil, "copyfile", MagicMock())
    app.copy_config()

    shutil.copyfile.assert_called_once_with(src, config_dir / "apps" / "1.yaml")
    assert not app.config_is_default


def test_app_remove_deletes_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(Index, "search", staticmethod(lambda a: (1, "app", None)))
    monkeypatch.setattr(Config, "data_dir", Path("."))
    monkeypatch.setattr(Config, "config_dir", Path("."))

    appdir = tmp_path / "apps" / "1" / "app"
    appdir.mkdir(parents=True)
    (tmp_path / "apps" / "1").mkdir()

    app = App(1, tmp_path / "apps")
    app.app_dir = appdir

    with patch("shutil.rmtree") as mock_rmtree, patch("os.listdir") as mock_listdir, patch.object(Path, "rmdir") as mock_rmdir:
        mock_listdir.return_value = []
        app.remove()

        mock_rmtree.assert_called_once_with(appdir)
        mock_rmdir.assert_called_once()


def test_app_restore_calls_copy_config(monkeypatch, tmp_path):
    monkeypatch.setattr(Index, "search", staticmethod(lambda a: (1, "app", None)))
    monkeypatch.setattr(Config, "data_dir", Path("."))
    monkeypatch.setattr(Config, "config_dir", Path("."))

    app = App(1, tmp_path)
    app.backup_dir = tmp_path
    app.config_is_default = True

    mock_tar = MagicMock()
    monkeypatch.setattr(tarfile, "open", lambda p: mock_tar)
    monkeypatch.setattr(app, "copy_config", MagicMock())

    app.restore("backup.tar.gz")

    app.copy_config.assert_called_once()


def test_app_update_handles_no_subscription_and_removes(monkeypatch, tmp_path):
    monkeypatch.setattr(Index, "search", staticmethod(lambda a: (1, "app", None)))
    monkeypatch.setattr(Config, "data_dir", Path("."))
    monkeypatch.setattr(Config, "config_dir", Path("."))

    app = App(1, tmp_path)
    app.app_dir = tmp_path / "apps" / "1" / "app"
    app.config_is_default = True

    # The app_dir does not exist initially (new install)
    monkeypatch.setattr(app.app_dir, "exists", lambda: False)
    monkeypatch.setattr(app.app_dir.parent, "exists", lambda: True)

    app.copy_config = MagicMock()
    app.remove = MagicMock()

    class FakeSteamCMD:
        def app_update(self, *args, **kwargs):
            return 0, "(No subscription) some error"

    monkeypatch.setattr("scsm.core.SteamCMD", lambda: FakeSteamCMD())

    exit_code, text = app.update()

    app.copy_config.assert_called_once()
    app.remove.assert_called_once()
    assert exit_code == 0
    assert "(No subscription)" in text


def test_config_class_defaults_and_create_remove(tmp_path, monkeypatch):
    # Monkeypatch platform.system and os.getenv for test
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(os, "geteuid", lambda: 1000)

    # Patch Paths
    monkeypatch.setattr(Config, "config_dir", tmp_path)
    Config.config_f = tmp_path / "config.yaml"

    # Write a config file with DEFAULTS content
    with open(Config.config_f, "w") as f:
        f.write(Config.DEFAULTS if hasattr(Config, "DEFAULTS") else "")

    # Test create writes config file
    Config.create(system_wide=False)
    created_file = Config.config_dir / "config.yaml"
    assert created_file.exists()

    # Test remove deletes file
    Config.remove()
    assert not Config.config_f.exists()


def test_config_attributes_match_defaults(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(os, "geteuid", lambda: 1000)

    monkeypatch.setattr(Config, "config_dir", Path("."))
    monkeypatch.setattr(Config, "data_dir", Path("."))

    # Patch config file to load our custom data
    data = {
        "general": {
            "compression": "bz2",
            "steam_guard": True,
            "verbose": True,
            "max_backups": 10,
            "wait_time": 15,
        },
        "directories": {
            "app_dir": "/apps",
            "backup_dir": "/backups",
        },
        "steam": {
            "username": "user",
            "password": "pass",
        }
    }
    yaml = YAML()
    m_open = mock_open(read_data=yaml.dump(data))
    with patch("builtins.open", m_open):
        cfg = Config()

        # The properties should match those in the data dict
        assert cfg.compression == "bz2"
        assert cfg.steam_guard is True
        assert cfg.verbose is True
        assert cfg.max_backups == 10
        assert cfg.wait_time == 15
        assert str(cfg.app_dir) == "/apps"
        assert str(cfg.backup_dir) == "/backups"
        assert cfg.username == "user"
        assert cfg.password == "pass"
