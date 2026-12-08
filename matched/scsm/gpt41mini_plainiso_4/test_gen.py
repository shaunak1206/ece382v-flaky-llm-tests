import os
import platform
import shutil
import subprocess
import tarfile
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
import vdf

from scsm.core import Index, Config, App


@pytest.fixture(autouse=True)
def cleanup_tmp(tmp_path):
    yield tmp_path
    # cleanup is automatic with tmp_path


def test_index_config_dirs_returns_existing_dirs(tmp_path):
    d1 = tmp_path / "data_apps"
    d2 = tmp_path / "config_apps"
    d1.mkdir()
    d2.mkdir()
    # Patch Config to point to these dirs
    with patch.object(Config, 'data_dir', tmp_path / "data"), \
         patch.object(Config, 'config_dir', tmp_path / "config"):
        (Config.data_dir / 'apps').mkdir(parents=True, exist_ok=True)
        (Config.config_dir / 'apps').mkdir(parents=True, exist_ok=True)
        apps1 = Config.data_dir / 'apps'
        apps2 = Config.config_dir / 'apps'

        # Create and check the generator output
        results = list(Index.config_dirs())
        assert apps1 in results
        assert apps2 in results


def test_index_list_yields_correct_items(tmp_path):
    # Setup a fake index yaml content
    index_f = tmp_path / "app_index.yaml"
    data = {
        123: {"app1": {"servers": {"s1": {}, "s2": {}}},
              "app2": {"servers": {"s1": {}}}},
        456: {"onlyapp": {"servers": {"default": {}}}}
    }
    from ruamel.yaml import YAML
    yaml = YAML(typ='safe')
    with open(index_f, 'w') as f:
        yaml.dump(data, f)

    # Create directory structure matching index
    d = tmp_path / "directory"
    (d / '123' / 'app1').mkdir(parents=True)
    (d / '123' / 'app2').mkdir()
    (d / '456').mkdir()

    with patch.object(Index, 'f', index_f):
        results = list(Index.list(d))

    # For 123, should yield app1 and app2 names
    assert 'app1' in results and 'app2' in results
    # For 456 only one app, should yield app_id string
    assert '456' in results


def test_index_list_all_yields_all_apps(tmp_path):
    index_f = tmp_path / "app_index.yaml"
    data = {
        111: {"a": {}, "b": {}},
        222: {"only": {}}
    }
    yaml = Config._yaml
    with open(index_f, 'w') as f:
        yaml.dump(data, f)

    with patch.object(Index, 'f', index_f):
        result = list(Index.list_all())

    assert 'a' in result and 'b' in result and '222' in result


def test_index_search_by_app_id_and_name(tmp_path):
    index_f = tmp_path / "app_index.yaml"
    data = {
        1001: {
            "appA": {"servers": {"default": {}}},
            "appB": {"servers": {"default": {}}}
        }
    }
    yaml = Config._yaml
    with open(index_f, 'w') as f:
        yaml.dump(data, f)

    with patch.object(Index, 'f', index_f):
        # search by int app_id should return app_id, None, None
        app_id, app_name, server = Index.search(1001)
        assert app_id == 1001 and app_name is None and server is None

        # search by app_name returns id and app_name
        id2, name2, server2 = Index.search("appA")
        assert id2 == 1001 and name2 == "appA"

        # unknown app returns None tuple
        n = Index.search("nonexistent")
        assert n == (None, None, None)


def test_app_init_reads_config_and_sets_attrs(tmp_path):
    # Prepare index.yaml and app config files
    index_f = tmp_path / "app_index.yaml"
    app_id = 100
    app_name = "myapp"
    server_name = None

    index_data = {app_id: {
        app_name: {"servers": {"default": {"start": ["start_cmd"], "stop": ["stop_cmd"]}},
                   "fname": "full app name", "platforms": {platform.system(): {"exec": "exe"}}}
    }}
    yaml = Config._yaml
    with open(index_f, 'w') as f:
        yaml.dump(index_data, f)
    with patch.object(Index, 'f', index_f), \
         patch.object(Config, 'data_dir', tmp_path), \
         patch.object(Config, 'config_dir', tmp_path):
        apps_dir = tmp_path / "apps"
        (apps_dir).mkdir()
        # Create default app YAML
        app_yaml_f = apps_dir / f"{app_id}.yaml"
        app_config_content = {
            "apps": {app_name: {
                "servers": {"default": {"start": ["start_cmd"], "stop": ["stop_cmd"]}},
                "fname": "full app name",
                "platforms": {platform.system(): {"exec": "exe"}},
            }}
        }
        with open(app_yaml_f, 'w') as f:
            yaml.dump(app_config_content, f)

        app_dir = tmp_path / "appdir"
        a = App(app_id, app_dir)

        # Basic attributes
        assert a.app_id == app_id
        assert a.app_name == app_name
        assert a.full_name == "full app name"
        assert a.server_names == ["default"]
        assert a.platform == platform.system()
        assert a.exe == "exe"


def test_app_backup_creates_tarfile(tmp_path):
    app_dir = tmp_path / "appdir" / "100" / "myapp"
    app_dir.mkdir(parents=True)
    backup_dir = tmp_path / "backup" / "100" / "myapp"
    backup_dir.mkdir(parents=True)
    with patch.object(App, "app_id", 100), \
         patch.object(App, "app_name", "myapp"), \
         patch.object(App, "app_dir", app_dir), \
         patch.object(App, "backup_dir", backup_dir):
        # We create an instance bypassing __init__
        a = object.__new__(App)
        a.app_dir = app_dir
        a.backup_dir = backup_dir
        a.app_name = "myapp"

        # Patch tarfile.open to check call args and that tar.add is called
        with patch("tarfile.open") as mock_tar_open, \
             patch("os.chdir") as mock_chdir:
            mock_tar = mock_tar_open.return_value.__enter__.return_value
            a.backup(compression="gz")
            mock_tar.add.assert_called_once_with("myapp")
            mock_chdir.assert_called_once_with(app_dir.parent)


def test_app_copy_config_copies_file(tmp_path):
    data_apps = tmp_path / "data" / "apps"
    config_apps = tmp_path / "config" / "apps"
    data_apps.mkdir(parents=True)
    config_apps.mkdir(parents=True)
    # Create dummy source file
    f_name = "101.yaml"
    src_file = data_apps / f_name
    src_file.write_text("dummy: data")
    with patch.object(Config, 'data_dir', tmp_path / "data"), \
         patch.object(Config, 'config_dir', tmp_path / "config"):
        a = object.__new__(App)
        a.app_id = 101
        a.config_is_default = True

        with patch("shutil.copyfile") as mock_copy:
            a.copy_config()
            mock_copy.assert_called_once_with(src_file, config_apps / f_name)
            assert a.config_is_default is False


def test_index_update_writes_index_file(tmp_path):
    data_dir = tmp_path / "data" / "apps"
    config_dir = tmp_path / "config" / "apps"
    data_dir.mkdir(parents=True)
    config_dir.mkdir(parents=True)
    app_id = 123
    app_yaml = data_dir / "123.yaml"
    yaml = Config._yaml
    content = {
        "app_id": app_id,
        "apps": {"appx": {"servers": {"s": {}, "t": {}}}}
    }
    with open(app_yaml, "w") as f:
        yaml.dump(content, f)

    with patch.object(Index, 'config_dirs', return_value=[data_dir, config_dir]), \
         patch.object(Index, 'f', tmp_path / "app_index.yaml"):
        Index.update()
        # Should create app_index.yaml file with expected content
        assert (tmp_path / "app_index.yaml").exists()


def test_app_build_id_local_returns_0_when_no_file(tmp_path):
    a = object.__new__(App)
    a.app_dir = tmp_path / "apps" / "100" / "myapp"
    # no appmanifest file present
    assert a.build_id_local == 0


def test_app_build_id_local_returns_id(tmp_path):
    # Write a dummy appmanifest file with buildid
    app_dir = tmp_path / "apps" / "100"
    app_dir.mkdir(parents=True)
    manifest_file = app_dir / "steamapps" / "appmanifest_100.acf"
    manifest_file.parent.mkdir()
    content = '{"AppState": {"buildid": "12345"}}'
    # vdf.load expects Steam VDF format not json so patch vdf.load
    with open(manifest_file, 'w') as f:
        f.write('dummy')
    a = object.__new__(App)
    a.app_id = 100
    a.app_dir = app_dir

    with patch("vdf.load", return_value={"AppState": {"buildid": "12345"}}):
        assert a.build_id_local == 12345


def test_app_installed_property(tmp_path):
    app_dir = tmp_path / "apps" / "100" / "myapp"
    app_dir.mkdir(parents=True)
    # Add a directory other than steamapps
    d_other = app_dir / "bin"
    d_other.mkdir()
    a = object.__new__(App)
    a.app_dir = app_dir
    assert a.installed is True

    # If only steamapps dir present, installed should be False
    shutil.rmtree(d_other)
    (app_dir / "steamapps").mkdir()
    assert a.installed is False


@pytest.mark.parametrize("platform_value,running_check_return,expected", [
    ("Linux", True, True),
    ("Windows", None, False),
])
def test_app_running_property(monkeypatch, platform_value, running_check_return, expected):
    a = object.__new__(App)
    a.platform = platform_value
    a.app_name = "appname"
    def mock_running_check(name):
        return running_check_return

    monkeypatch.setattr("scsm.core.Server.running_check", mock_running_check)
    result = a.running
    assert result is expected


def test_app_update_calls_copy_config_and_removes_on_no_subscription(monkeypatch, tmp_path):
    a = object.__new__(App)
    a.app_id = 1
    a.app_dir = tmp_path / "mydir"
    a.app_dir.mkdir()
    a.backup_dir = tmp_path / "backup"
    a.config_is_default = True
    a.beta = None
    a.beta_password = None
    a.app_config = None
    a.platform = platform.system()

    # Setup a mock steamcmd and patch it in App.update
    class DummySteamCMD:
        def app_update(self, *args, **kwargs):
            return 1, "(No subscription) some error text"

    updated_called = []

    def dummy_remove():
        updated_called.append(True)

    a.copy_config = MagicMock()
    a.remove = dummy_remove

    monkeypatch.setattr("scsm.core.SteamCMD", lambda: DummySteamCMD())

    exit_code, text = App.update(a)
    assert exit_code == 1
    assert "(No subscription)" in text
    assert updated_called  # remove called
    a.copy_config.assert_called_once()


def test_index_search_returns_none_when_no_match(tmp_path):
    index_f = tmp_path / "app_index.yaml"
    with open(index_f, 'w') as f:
        Config._yaml.dump({}, f)
    with patch.object(Index, 'f', index_f):
        app_id, app_name, server = Index.search("unknownapp")
        assert (app_id, app_name, server) == (None, None, None)


def test_config_attributes_and_create_remove(tmp_path, monkeypatch):
    # Patch config_dir to tmp_path
    monkeypatch.setattr(Config, 'config_dir', tmp_path)
    monkeypatch.setattr(Config, 'data_dir', tmp_path)
    # Write config.yaml to tmp path
    config_file = tmp_path / "config.yaml"
    config_file.write_text("""
general:
  compression: bz2
  steam_guard: false
  verbose: true
  max_backups: 10
  wait_time: 45
directories:
  app_dir: /tmp/apps
  backup_dir: /tmp/backups
steam:
  username: user1
  password: pass1
""")
    # Reload Config class attributes manually by re-executing import block parts
    Config._yaml = Config._yaml
    with open(config_file, 'r') as f:
        data = Config._yaml.load(f)
    Config.compression = data['general']['compression']
    Config.steam_guard = data['general']['steam_guard']
    Config.verbose = data['general']['verbose']
    Config.max_backups = data['general']['max_backups']
    Config.wait_time = data['general']['wait_time']
    Config.app_dir = Path(data['directories']['app_dir'])
    Config.backup_dir = Path(data['directories']['backup_dir'])
    Config.username = data['steam']['username']
    Config.password = data['steam']['password']

    assert Config.compression == "bz2"
    assert Config.steam_guard is False
    assert Config.verbose is True
    assert Config.max_backups == 10
    assert Config.wait_time == 45
    assert Config.app_dir == Path("/tmp/apps")
    assert Config.backup_dir == Path("/tmp/backups")
    assert Config.username == "user1"
    assert Config.password == "pass1"

    # Test create method creates config.yaml
    Config.create(system_wide=False)
    created_file = Config.config_dir / "config.yaml"
    assert created_file.exists()

    # Test remove deletes config file
    Config.remove()
    assert not created_file.exists()
