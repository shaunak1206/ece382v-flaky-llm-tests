import os
import platform
import shutil
import subprocess
import tarfile
from pathlib import Path
import tempfile

import pytest
import vdf
from ruamel.yaml import YAML

from scsm.core import Index, Config, App


@pytest.fixture
def temp_config(tmp_path):
    """Fixture to create temporary config directory and files for tests."""
    # Setup temporary config directories and files mimicking real environment
    data_dir = tmp_path / "data"
    config_dir = tmp_path / "config"
    apps_data_dir = data_dir / "apps"
    apps_config_dir = config_dir / "apps"

    apps_data_dir.mkdir(parents=True)
    apps_config_dir.mkdir(parents=True)

    # Minimal app yaml data with two apps and servers
    app_yaml_content = """
app_id: 1234
apps:
  myapp:
    fname: My Application
    platforms:
      Linux:
        exec: ./myapp_exec
    servers:
      server1:
        start: ["start_cmd"]
        stop: ["stop_cmd"]
    beta: "beta"
    password: "betapass"
    app_config: "config.cfg"
  myapp2:
    fname: My Application 2
    platforms:
      Linux:
        exec: ./myapp_exec2
    servers:
      server2:
        start: ["start_cmd2"]
        stop: ["stop_cmd2"]
"""
    # Write default (data_dir) and user override (config_dir) yaml files
    default_yaml = apps_data_dir / "1234.yaml"
    default_yaml.write_text(app_yaml_content)

    # Write an index file compatible with Index class pointing to above apps
    index_content = """
1234:
  myapp:
    - server1
  myapp2:
    - server2
"""
    # Write index as YAML to Index.f path
    index_path = config_dir / "app_index.yaml"
    index_path.write_text(index_content)

    # Patch Config class attributes to point to temp dirs for testing
    Config.data_dir = str(data_dir)
    Config.config_dir = str(config_dir)
    Index.f = index_path

    yield {
        "data_dir": data_dir,
        "config_dir": config_dir,
        "apps_data_dir": apps_data_dir,
        "apps_config_dir": apps_config_dir,
        "index_path": index_path,
        "app_yaml_path": default_yaml,
    }

    # Cleanup happens by tmp_path fixture


def test_index_search_by_app_id(temp_config):
    app_id, app_name, server_name = Index.search(1234)
    assert app_id == 1234
    assert app_name is None
    assert server_name is None


def test_index_search_by_app_name(temp_config):
    app_id, app_name, server_name = Index.search("myapp")
    assert app_id == 1234
    assert app_name == "myapp"
    assert server_name is None


def test_index_search_by_server_name(temp_config):
    app_id, app_name, server_name = Index.search("server1")
    assert app_id == 1234
    assert app_name == "myapp"
    assert server_name == "server1"


def test_index_search_returns_none_for_unknown(temp_config):
    app_id, app_name, server_name = Index.search("nonexistent")
    assert app_id is None
    assert app_name is None
    assert server_name is None


def test_index_list_all_yields_app_names(temp_config):
    apps = set(Index.list_all())
    assert "myapp" in apps
    assert "myapp2" in apps
    assert 1234 not in apps  # Because it has multiple apps


def test_index_list_yields_correct_names(temp_config):
    # Create directory structure under temp apps_data_dir
    appid_dir = temp_config["apps_data_dir"] / "1234"
    appid_dir.mkdir()

    # Add subdirectories to mimic apps for index.list
    (appid_dir / "myapp").mkdir()
    (appid_dir / "myapp2").mkdir()

    names = list(Index.list(temp_config["apps_data_dir"]))
    # Should contain both app names due to multiple apps for appid 1234
    assert "myapp" in names
    assert "myapp2" in names


def test_app_init_loads_data_and_sets_attributes(temp_config):
    app_dir = tempfile.mkdtemp()
    backup_dir = tempfile.mkdtemp()

    # Create an App instance for existing app
    app = App("myapp", app_dir, backup_dir=backup_dir, platform="Linux")

    assert app.app_id == 1234
    assert app.app_name == "myapp"
    assert app.server_names
    assert app.full_name == "My Application"
    assert app.exe == "./myapp_exec"
    assert app.app_dir == Path(app_dir, "1234", "myapp")
    assert app.backup_dir == Path(backup_dir, "1234", "myapp")
    assert app.beta == "beta"
    assert app.beta_password == "betapass"
    assert app.app_config == "config.cfg"
    assert app.platform == "Linux"
    assert "Linux" in app.platforms


def test_app_init_uses_first_app_name_if_none(temp_config):
    # Change Index.search to return None for app_name
    original_search = Index.search
    def dummy_search(app):
        return 1234, None, None
    Index.search = dummy_search

    app_dir = tempfile.mkdtemp()
    app = App("1234", app_dir, platform="Linux")
    assert app.app_name in ["myapp", "myapp2"]
    Index.search = original_search


def test_build_id_local_returns_zero_if_no_manifest(temp_config):
    app = App("myapp", tempfile.mkdtemp(), platform="Linux")
    assert app.build_id_local == 0


def test_backup_creates_tarfile(temp_config):
    app_dir = tempfile.mkdtemp()
    backup_dir = tempfile.mkdtemp()
    app = App("myapp", app_dir, backup_dir=backup_dir, platform="Linux")

    # Create fake app_dir with app_name directory
    app_name_dir = Path(app.app_dir.parent, app.app_name)
    os.makedirs(app_name_dir, exist_ok=True)
    (app_name_dir / "file.txt").write_text("content")

    app.backup_dir.mkdir(parents=True, exist_ok=True)

    app.backup(compression=None)
    # Backup file should be created in backup_dir with .tar extension
    backups = list(app.backup_dir.glob("*.tar"))
    assert backups


def test_copy_config_copies_config_file(temp_config):
    app = App("myapp", tempfile.mkdtemp(), platform="Linux")
    temp_config_file = temp_config["apps_data_dir"] / "1234.yaml"
    target_file = Path(Config.config_dir, "apps", "1234.yaml")
    # Remove user config if exists
    if target_file.exists():
        target_file.unlink()
    app.copy_config()
    assert target_file.exists()
    # Should no longer be default config after copy
    assert app.config_is_default is False


def test_remove_deletes_app_dir_and_parent_if_empty(temp_config):
    app_dir = tempfile.mkdtemp()
    app = App("myapp", app_dir, platform="Linux")

    # Create app directory and a dummy file
    os.makedirs(app.app_dir, exist_ok=True)
    (app.app_dir / "file.txt").write_text("content")

    # Remove should delete app_dir
    app.remove()
    assert not app.app_dir.exists()

    # Create empty parent directory to test rmdir call when empty
    app.app_dir.parent.mkdir(exist_ok=True)
    app.remove()  # Should handle if already removed without error


def test_update_calls_copy_config_and_returns_exit_code_text(monkeypatch, temp_config):
    app_dir = tempfile.mkdtemp()

    class DummySteamCMD:
        def app_update(self, *args, **kwargs):
            return 0, "Update complete"

    app = App("myapp", app_dir, platform="Linux")

    # Patch copy_config to track call
    called = {}
    def fake_copy_config():
        called['copy_config'] = True
    app.copy_config = fake_copy_config

    # Patch SteamCMD to return dummy with app_update method
    monkeypatch.setattr("scsm.core.SteamCMD", lambda : DummySteamCMD())

    # Force config_is_default True to test copy_config call
    app.config_is_default = True

    exit_code, text = app.update()
    assert exit_code == 0
    assert "Update complete" in text
    assert called.get('copy_config') is True


def test_update_removes_app_on_no_sub_and_new_install(monkeypatch, temp_config):
    app_dir = tempfile.mkdtemp()

    class DummySteamCMD:
        def app_update(self, *args, **kwargs):
            return 1, "(No subscription) some error text"

    app = App("myapp", app_dir, platform="Linux")
    app.config_is_default = True

    # Create app_dir to simulate new install
    os.makedirs(app.app_dir, exist_ok=True)

    monkeypatch.setattr("scsm.core.SteamCMD", lambda : DummySteamCMD())

    # Patch remove method to mark call
    called = {}
    def fake_remove():
        called['removed'] = True
    app.remove = fake_remove

    exit_code, text = app.update()
    assert exit_code == 1
    assert "(No subscription)" in text
    assert called.get('removed') is True


def test_index_config_dirs_yields_existing_dirs(tmp_path):
    data_apps = tmp_path / "data" / "apps"
    config_apps = tmp_path / "config" / "apps"
    data_apps.mkdir(parents=True)
    config_apps.mkdir(parents=True)

    Config.data_dir = str(tmp_path / "data")
    Config.config_dir = str(tmp_path / "config")

    dirs = list(Index.config_dirs())
    str_data_apps = str(data_apps)
    str_config_apps = str(config_apps)
    assert any(str_data_apps == str(d) for d in dirs)
    assert any(str_config_apps == str(d) for d in dirs)


def test_config_class_attributes_match_defaults(monkeypatch, tmp_path):
    # Patch platform.system() to simulate non-Windows
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    # Patch os.getenv to None to prevent Windows path setup
    monkeypatch.setattr(os, "getenv", lambda key: None)

    # Ensure tmp config.yaml does not exist so Defaults are loaded
    tmp_config_dir = tmp_path / ".config" / "scsm"
    tmp_config_dir.mkdir(parents=True)
    conf_file = tmp_config_dir / "config.yaml"
    if conf_file.exists():
        conf_file.unlink()

    monkeypatch.setattr(Config, "config_dir", tmp_config_dir)
    monkeypatch.setattr(Config, "config_f", conf_file)

    # Reload Config module attributes forcibly
    # Normally not easy, but simplify by reading defaults manually here:
    yaml = YAML(typ='safe')
    data = yaml.load(Config.DEFAULTS) if hasattr(Config, "DEFAULTS") else yaml.load(tmp_config_dir / "config.yaml")
    # This test just verifies default attributes exist, that are in Config

    assert hasattr(Config, "compression")
    assert hasattr(Config, "steam_guard")
    assert hasattr(Config, "verbose")
    assert isinstance(Config.compression, str)
    assert isinstance(Config.steam_guard, bool)


def test_config_create_and_remove(tmp_path, monkeypatch):
    # Create should write a config.yaml
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(os, "geteuid", lambda: 1000)

    tmp_config_dir = tmp_path / ".config" / "scsm"
    if tmp_config_dir.exists():
        shutil.rmtree(tmp_config_dir)

    Config.create(system_wide=False)
    config_file = Config.config_dir / "config.yaml"
    assert config_file.exists()

    # Remove should unlink config.yaml
    Config.remove()
    assert not config_file.exists()


def test_app_installed_property(tmp_path):
    app_dir = tmp_path / "apps" / "1234" / "myapp"
    app_dir.mkdir(parents=True)
    # Create some files but only steamapps directory for negative test
    (app_dir / "steamapps").mkdir(exist_ok=True)
    app = App("myapp", str(tmp_path / "apps"))
    assert app.installed is False

    # Create some file other than steamapps to test installed=True
    (app_dir / "file.txt").write_text("content")
    assert app.installed is True


def test_app_running_property_non_windows(monkeypatch, temp_config):
    app = App("myapp", tempfile.mkdtemp(), platform="Linux")

    # Patch Server.running_check to True
    monkeypatch.setattr("scsm.core.Server.running_check", lambda app_name: True)
    assert app.running is True

    # Patch Server.running_check to False
    monkeypatch.setattr("scsm.core.Server.running_check", lambda app_name: False)
    assert app.running is False


def test_app_running_property_windows(monkeypatch, temp_config):
    app = App("myapp", tempfile.mkdtemp(), platform="Windows")

    # On Windows running should always be False as per implementation
    assert app.running is False
