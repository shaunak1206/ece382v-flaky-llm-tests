import os
import platform
import shutil
import subprocess
import tarfile
from pathlib import Path
import builtins

import pytest
import vdf
from ruamel.yaml import YAML

from scsm.core import Index, Config, App


@pytest.fixture(autouse=True)
def cleanup_files(tmp_path):
    yield
    # Cleanup created files/directories
    if Path(Config.config_dir).exists():
        shutil.rmtree(Config.config_dir, ignore_errors=True)
    cfg_file = Path(Config.data_dir, 'apps')
    if cfg_file.exists():
        shutil.rmtree(cfg_file, ignore_errors=True)


def test_index_config_dirs_yields_existing_dirs(tmp_path, monkeypatch):
    d1 = tmp_path / "dir1" / "apps"
    d1.mkdir(parents=True)
    d2 = tmp_path / "dir2" / "apps"
    d2.mkdir(parents=True)

    monkeypatch.setattr(Config, "data_dir", tmp_path / "dir1")
    monkeypatch.setattr(Config, "config_dir", tmp_path / "dir2")
    dirs = list(Index.config_dirs())
    assert set(dirs) == {d1, d2}


def test_index_list_yields_app_ids_and_names(monkeypatch, tmp_path):
    # Prepare app_index.yaml content
    index_file = tmp_path / "app_index.yaml"
    yaml = YAML(typ='safe')
    data = {
        123: {"app1": ["server1", "server2"]},
        456: {"onlyapp": []}
    }
    yaml.dump(data, index_file)

    monkeypatch.setattr(Index, "f", index_file)

    # Create directory structure mimicking apps directory
    apps_dir = tmp_path / "apps"
    (apps_dir / "123" / "app1").mkdir(parents=True)
    (apps_dir / "456").mkdir()

    result = list(Index.list(apps_dir))
    assert "app1" in result
    assert "456" in result


def test_index_list_returns_none_for_nonexistent_dir():
    result = list(Index.list("/non/existent/path"))
    assert result == []


def test_index_list_all_yields_apps_and_ids(monkeypatch, tmp_path):
    index_file = tmp_path / "app_index.yaml"
    yaml = YAML(typ='safe')
    data = {
        "100": {"appA": {}, "appB": {}},
        "200": {"appC": {}}
    }
    yaml.dump(data, index_file)
    monkeypatch.setattr(Index, "f", index_file)

    apps = list(Index.list_all())
    assert "appA" in apps
    assert "appB" in apps
    assert "200" in apps


def test_index_search_returns_ids_for_int_and_str(monkeypatch, tmp_path):
    index_file = tmp_path / "app_index.yaml"
    yaml = YAML(typ='safe')
    data = {
        123: {"app1": ["server1"]},
        "appid": {"app2": ["server2"]}
    }
    yaml.dump(data, index_file)
    monkeypatch.setattr(Index, "f", index_file)

    result = Index.search("123")
    assert result[0] == 123

    result2 = Index.search(123)
    assert result == result2

    result3 = Index.search("app1")
    assert result3[0] == 123
    assert result3[1] == "app1"

    result4 = Index.search("server1")
    assert result4[2] == "server1"

    result_none = Index.search("notfound")
    assert result_none == (None, None, None)


def test_index_update_creates_index_file(tmp_path, monkeypatch):
    apps_dir1 = tmp_path / "data_dir" / "apps"
    apps_dir1.mkdir(parents=True)
    apps_dir2 = tmp_path / "config_dir" / "apps"
    apps_dir2.mkdir(parents=True)

    monkeypatch.setattr(Config, "data_dir", tmp_path / "data_dir")
    monkeypatch.setattr(Config, "config_dir", tmp_path / "config_dir")
    monkeypatch.setattr(Index, "f", tmp_path / "app_index.yaml")

    app_yaml1 = apps_dir1 / "app1.yaml"
    app1_data = {
        'app_id': 101,
        'apps': {
            'appA': {'servers': {'srv1': {}, 'srv2': {}}},
            'appB': {'servers': {'srv3': {}}}
        }
    }
    YAML().dump(app1_data, app_yaml1)
    app_yaml2 = apps_dir2 / "app2.yaml"
    app2_data = {
        'app_id': 202,
        'apps': {
            'appC': {'servers': {'srv4': {}}}
        }
    }
    YAML().dump(app2_data, app_yaml2)

    Index.update()

    with open(Index.f, 'r') as f:
        loaded = YAML(typ='safe').load(f)

    # Should include app_id keys pointing to app and server lists
    assert 101 in loaded
    assert 'appA' in loaded[101]
    assert 'appB' in loaded[101]
    assert 202 in loaded
    assert 'appC' in loaded[202]


def test_config_constants_and_defaults(monkeypatch):
    # forcibly patch config_f to a non-existent file to force using DEFAULTS
    monkeypatch.setattr(Config, "config_f", Path("/non/existent/config.yaml"))
    monkeypatch.setattr(Config, "system_wide", False)

    # We can't reload Config easily since it reads on import, but we can check attributes:
    # Compression default should be 'gz'
    assert Config.compression == 'gz'
    assert Config.steam_guard is True
    assert Config.verbose is False
    assert Config.max_backups == 5
    assert Config.wait_time == 30
    assert isinstance(Config.app_dir, Path)
    assert isinstance(Config.backup_dir, Path)
    assert Config.username == "anonymous"
    assert Config.password is None


def test_config_create_and_remove(tmp_path, monkeypatch):
    # Setup paths to tmp and patch environment accordingly
    config_dir = tmp_path / "config_dir"
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setenv('APPDATA', str(tmp_path / "appdata"))

    # Set config_dir to a tmp_path for testing
    monkeypatch.setattr(Config, "config_dir", config_dir)
    monkeypatch.setattr(Config, "config_f", config_dir / "config.yaml")

    Config.create(system_wide=False)

    assert (config_dir / "apps").is_dir()
    assert (config_dir / "config.yaml").is_file()

    Config.remove()

    assert not (config_dir / "config.yaml").exists()


def test_app_init_loads_correct_properties(monkeypatch, tmp_path):
    # Create minimal app_index.yaml
    index_file = tmp_path / "app_index.yaml"
    Index.f = index_file
    app_id = 1234

    index_yaml = {
        app_id: {
            "myapp": ["server1", "server2"],
            "otherapp": {}
        }
    }
    YAML(typ='safe').dump(index_yaml, index_file)
    # Create app yaml data dir file
    apps_dir = tmp_path / "data_dir" / "apps"
    apps_dir.mkdir(parents=True)
    app_yaml_file = apps_dir / f"{app_id}.yaml"
    app_yaml_data = {
        "app_id": app_id,
        "apps": {
            "myapp": {
                "fname": "My Application",
                "servers": {
                    "server1": {"start": ["startarg"], "stop": ["stoparg"]},
                    "server2": {"start": [], "stop": []}
                },
                "platforms": {
                    platform.system(): {
                        "exec": "myexe",
                        "directory": "bin"
                    }
                },
                "beta": "betaversion",
                "password": "secretpass",
                "app_config": "appcfg"
            }
        }
    }
    YAML(typ='safe').dump(app_yaml_data, app_yaml_file)

    # Patch Config to point to the correct data_dir and config_dir
    monkeypatch.setattr(Config, "data_dir", tmp_path / "data_dir")
    monkeypatch.setattr(Config, "config_dir", tmp_path / "config_dir")
    # Make config_dir/apps contain the same yaml to test config_is_default False path
    (tmp_path / "config_dir" / "apps").mkdir(parents=True)
    shutil.copy(app_yaml_file, tmp_path / "config_dir" / "apps" / f"{app_id}.yaml")

    app_dir = tmp_path / "app_dir"
    backup_dir = tmp_path / "backup_dir"

    app = App("myapp", app_dir, backup_dir=backup_dir)

    assert app.app_id == app_id
    assert app.app_name == "myapp"
    assert "server1" in app.server_names
    assert app.full_name == "My Application"
    assert app.exe == "myexe"
    assert app.exec_dir.name == "bin"
    assert app.beta == "betaversion"
    assert app.beta_password == "secretpass"
    assert app.app_config == "appcfg"
    assert app.platform == platform.system()
    assert app.config_is_default is False

    # app_dir and backup_dir are Paths combining components
    assert str(app.app_dir).endswith(f"{app_id}/myapp")
    assert str(app.backup_dir).endswith(f"{app_id}/myapp")


def test_app_build_id_local_reads_and_returns(monkeypatch, tmp_path):
    app_id = 123
    app_name = "myapp"
    apps_dir = tmp_path / "apps" / str(app_id) / app_name
    apps_dir.mkdir(parents=True)
    steamapps_dir = apps_dir / "steamapps"
    steamapps_dir.mkdir()

    file_path = apps_dir / "steamapps" / f"appmanifest_{app_id}.acf"

    # vdf.load returns dict with buildid string
    content = b'"AppState"\n{\n\t"buildid"\t"987654"\n}\n'

    # Write fake content for vdf.load()
    file_path.write_text(content.decode())

    # patch vdf.load to return a dict with buildid
    monkeypatch.setattr(vdf, "load", lambda f: {"AppState": {"buildid": "987654"}})

    # Prepare minimal app yaml to satisfy constructor
    index_file = tmp_path / "app_index.yaml"
    Index.f = index_file
    index_yaml = {app_id: {app_name: []}}
    YAML(typ='safe').dump(index_yaml, index_file)

    app_yaml_file = tmp_path / "data_dir" / "apps" / f"{app_id}.yaml"
    app_yaml_file.parent.mkdir(parents=True)
    app_yaml_data = {
        "app_id": app_id,
        "apps": {
            app_name: {
                "fname": "My App",
                "servers": {},
                "platforms": {platform.system(): {"exec": "exe"}}
            }
        }
    }
    YAML(typ='safe').dump(app_yaml_data, app_yaml_file)

    monkeypatch.setattr(Config, "data_dir", tmp_path / "data_dir")
    monkeypatch.setattr(Config, "config_dir", tmp_path / "config_dir")

    app = App(app_id, tmp_path / "apps")

    buildid = app.build_id_local
    assert buildid == 987654

    # Remove file to test returning 0 if no file
    file_path.unlink()
    assert app.build_id_local == 0


def test_app_installed_property(tmp_path, monkeypatch):
    app_id = 111
    app_name = "appname"
    app_dir = tmp_path / str(app_id) / app_name
    app_dir.mkdir(parents=True)
    (app_dir / "subdir").mkdir()
    # Create steamapps dir to test ignored directory
    (app_dir / "steamapps").mkdir()

    # Create minimal index and yaml as required
    Index.f = tmp_path / "app_index.yaml"
    YAML().dump({app_id: {app_name: []}}, Index.f)
    apps_yaml = tmp_path / "data_dir" / "apps" / f"{app_id}.yaml"
    apps_yaml.parent.mkdir(parents=True)
    YAML().dump({
        "app_id": app_id,
        "apps": {
            app_name: {
                "fname": "Full Name",
                "servers": {},
                "platforms": {platform.system(): {"exec": "exe"}}
            }
        }
    }, apps_yaml)
    monkeypatch.setattr(Config, "data_dir", tmp_path / "data_dir")
    monkeypatch.setattr(Config, "config_dir", tmp_path / "config_dir")

    app = App(str(app_id), tmp_path)

    # Should be True since subdir exists apart from steamapps
    assert app.installed

    # Remove non-steamapps dirs to test False case
    shutil.rmtree(app_dir / "subdir")
    assert not app.installed


def test_app_running_property_non_windows(monkeypatch, tmp_path):
    # Patch platform.system to Linux for test
    monkeypatch.setattr(platform, "system", lambda: "Linux")

    app_id = 1
    app_name = "app1"
    Index.f = tmp_path / "app_index.yaml"
    YAML().dump({app_id: {app_name: []}}, Index.f)

    apps_yaml = tmp_path / "data_dir" / "apps" / f"{app_id}.yaml"
    apps_yaml.parent.mkdir(parents=True)
    YAML().dump({
        "app_id": app_id,
        "apps": {
            app_name: {
                "fname": "Full Name",
                "servers": {},
                "platforms": {"Linux": {"exec": "exe"}}
            }
        }
    }, apps_yaml)

    monkeypatch.setattr(Config, "data_dir", tmp_path / "data_dir")
    monkeypatch.setattr(Config, "config_dir", tmp_path / "config_dir")

    # Patch Server.running_check to True
    monkeypatch.setattr("scsm.core.Server.running_check", lambda *_: True)

    app = App(str(app_id), tmp_path)
    assert app.running is True


def test_app_running_property_windows(monkeypatch, tmp_path):
    monkeypatch.setattr(platform, "system", lambda: "Windows")

    app_id = 1
    app_name = "app1"
    Index.f = tmp_path / "app_index.yaml"
    YAML().dump({app_id: {app_name: []}}, Index.f)

    apps_yaml = tmp_path / "data_dir" / "apps" / f"{app_id}.yaml"
    apps_yaml.parent.mkdir(parents=True)
    YAML().dump({
        "app_id": app_id,
        "apps": {
            app_name: {
                "fname": "Full Name",
                "servers": {},
                "platforms": {"Windows": {"exec": "exe"}}
            }
        }
    }, apps_yaml)

    monkeypatch.setattr(Config, "data_dir", tmp_path / "data_dir")
    monkeypatch.setattr(Config, "config_dir", tmp_path / "config_dir")

    app = App(str(app_id), tmp_path)
    # On Windows, running always False for App.running
    assert app.running is False


def test_app_backup_creates_tar(monkeypatch, tmp_path):
    app_id = 42
    app_name = "myapp"
    Index.f = tmp_path / "app_index.yaml"
    YAML().dump({app_id: {app_name: []}}, Index.f)

    app_yaml_file = tmp_path / "data_dir" / "apps" / f"{app_id}.yaml"
    app_yaml_file.parent.mkdir(parents=True)
    YAML().dump({
        "app_id": app_id,
        "apps": {
            app_name: {
                "fname": "My App",
                "servers": {},
                "platforms": {platform.system(): {"exec": "exe"}}
            }
        }
    }, app_yaml_file)

    monkeypatch.setattr(Config, "data_dir", tmp_path / "data_dir")
    monkeypatch.setattr(Config, "config_dir", tmp_path / "config_dir")

    app_dir = tmp_path / "app_dir" / str(app_id) / app_name
    app_dir.mkdir(parents=True)
    app_backup_dir = tmp_path / "backup_dir" / str(app_id) / app_name
    app_backup_dir.mkdir(parents=True)

    app = App(str(app_id), tmp_path / "app_dir", backup_dir=tmp_path / "backup_dir")

    # Patch tarfile.open to a mock context manager
    opened_files = {}

    class DummyTar:
        def __init__(self, path, mode):
            opened_files['file'] = path
            opened_files['mode'] = mode

        def add(self, name):
            opened_files['added'] = name

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            pass

    monkeypatch.setattr(tarfile, "open", DummyTar)
    monkeypatch.setattr(os, "chdir", lambda p: None)

    app.backup()
    assert opened_files['mode'] == 'w:gz' or opened_files['mode'] == 'w:'
    assert opened_files['added'] == app.app_name


def test_app_copy_config(tmp_path, monkeypatch):
    app_id = 99
    apps_data_dir = tmp_path / "data_dir" / "apps"
    apps_data_dir.mkdir(parents=True)

    src = apps_data_dir / f"{app_id}.yaml"
    src.write_text("content")

    config_dir = tmp_path / "config_dir" / "apps"
    config_dir.mkdir(parents=True)

    monkeypatch.setattr(Config, "data_dir", tmp_path / "data_dir")
    monkeypatch.setattr(Config, "config_dir", tmp_path / "config_dir")

    # minimal index file for loading app
    Index.f = tmp_path / "app_index.yaml"
    YAML().dump({app_id: {f"app{app_id}": []}}, Index.f)

    # minimal yaml
    app_yaml = tmp_path / "data_dir" / "apps" / f"{app_id}.yaml"
    YAML().dump({
        "app_id": app_id,
        "apps": {
            f"app{app_id}": {
                "fname": "name",
                "servers": {},
                "platforms": {platform.system(): {"exec": "exe"}}
            }
        }
    }, app_yaml)

    app = App(app_id, tmp_path / "app_dir")
    monkeypatch.setattr(shutil, "copyfile", lambda src_path, dst_path: opened_files.update({"src": src_path, "dst": dst_path}) or None)

    opened_files = {}
    app.copy_config()

    expected_src = apps_data_dir / f"{app_id}.yaml"
    expected_dst = config_dir / "apps" / f"{app_id}.yaml"
    assert opened_files.get("src") == expected_src
    assert opened_files.get("dst") == expected_dst
    assert app.config_is_default is False


def test_app_remove_deletes_dirs(tmp_path, monkeypatch):
    app_id = 10
    app_name = "app_to_remove"
    app_dir_parent = tmp_path / str(app_id)
    app_dir = app_dir_parent / app_name
    app_dir.mkdir(parents=True)
    (app_dir / "somefile").write_text("data")

    # minimal index and yaml for App init
    Index.f = tmp_path / "app_index.yaml"
    YAML().dump({app_id: {app_name: []}}, Index.f)

    app_yaml = tmp_path / "data_dir" / "apps" / f"{app_id}.yaml"
    app_yaml.parent.mkdir(parents=True)
    YAML().dump({
        "app_id": app_id,
        "apps": {
            app_name: {
                "fname": "remove test",
                "servers": {},
                "platforms": {platform.system(): {"exec": "exe"}}
            }
        }
    }, app_yaml)

    monkeypatch.setattr(Config, "data_dir", tmp_path / "data_dir")
    monkeypatch.setattr(Config, "config_dir", tmp_path / "config_dir")

    app = App(app_id, tmp_path)

    assert app_dir.exists()
    assert app_dir_parent.exists()

    app.remove()

    # app_dir should be removed
    assert not app_dir.exists()
    # app_dir_parent should be removed because empty
    assert not app_dir_parent.exists()


def test_app_update_calls_steamcmd_and_removes_on_nosub(monkeypatch, tmp_path):
    app_id = 77
    app_name = "updateapp"
    Index.f = tmp_path / "app_index.yaml"
    YAML().dump({app_id: {app_name: []}}, Index.f)

    app_yaml = tmp_path / "data_dir" / "apps" / f"{app_id}.yaml"
    app_yaml.parent.mkdir(parents=True)
    YAML().dump({
        "app_id": app_id,
        "apps": {
            app_name: {
                "fname": "update test",
                "servers": {},
                "platforms": {platform.system(): {"exec": "exe"}}
            }
        }
    }, app_yaml)

    monkeypatch.setattr(Config, "data_dir", tmp_path / "data_dir")
    monkeypatch.setattr(Config, "config_dir", tmp_path / "config_dir")

    app_dir = tmp_path / "app_dir"
    app = App(app_id, app_dir)

    called = {}

    class DummySteamCMD:
        def app_update(self, *args, **kwargs):
            called['args'] = args
            called['kwargs'] = kwargs
            return 0, "(No subscription) Error detected"

    monkeypatch.setattr("scsm.core.SteamCMD", lambda: DummySteamCMD())
    monkeypatch.setattr(app, "remove", lambda: called.setdefault("removed", True))

    # app_dir does not exist => new_install True
    exit_code, text = app.update()

    assert exit_code == 0
    assert "(No subscription)" in text
    assert called.get("removed", False)

    # Test that if text does not contain No subscription, remove not called
    called = {}
    class DummySteamCMD2:
        def app_update(self, *args, **kwargs):
            return 0, "All good"
    monkeypatch.setattr("scsm.core.SteamCMD", lambda: DummySteamCMD2())
    monkeypatch.setattr(app, "remove", lambda: called.setdefault("removed", True))
    app = App(app_id, app_dir)
    app_dir.mkdir()

    exit_code, text = app.update()

    assert not called.get("removed", False)
    assert exit_code == 0
    assert text == "All good"
