import importlib.util
import os
import sys
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from scsm.config import Config, DEFAULTS, BASE_DIR
from scsm.core import Index
import scsm.config as config_module


CONFIG_PATH = Path(config_module.__file__)

INDEX_TEXT = """\
1234:
  myapp:
    - myserver
    - other
5678:
  game:
    - game
  alt: []
"""

INDEX_DATA = {
    1234: {'myapp': ['myserver', 'other']},
    5678: {'game': ['game'], 'alt': []},
}


@pytest.fixture
def index_file(tmp_path, monkeypatch):
    path = tmp_path / 'app_index.yaml'
    path.write_text(INDEX_TEXT)
    monkeypatch.setattr(Index, 'f', path)
    return path


def load_isolated_config(monkeypatch, home):
    """Execute a fresh copy of scsm/config.py with HOME pointing at `home`.

    The module is registered under a private name so the real
    scsm.config.Config used by the rest of the test session is untouched.
    """
    monkeypatch.setenv('HOME', str(home))
    name = 'scsm._config_isolated_for_tests'
    spec = importlib.util.spec_from_file_location(name, str(CONFIG_PATH))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module.Config


# ---------------------------------------------------------------------------
# Index.search
# ---------------------------------------------------------------------------

def test_search_by_int_app_id(index_file):
    assert Index.search(1234) == (1234, None, None)


def test_search_by_numeric_string_converts_to_int(index_file):
    assert Index.search('1234') == (1234, None, None)


def test_search_by_app_name(index_file):
    assert Index.search('myapp') == (1234, 'myapp', None)


def test_search_by_server_name(index_file):
    assert Index.search('other') == (1234, 'myapp', 'other')


def test_search_app_name_equal_to_server_name(index_file):
    assert Index.search('game') == (5678, 'game', 'game')


def test_search_app_without_servers(index_file):
    assert Index.search('alt') == (5678, 'alt', None)


def test_search_unknown_returns_none_triple(index_file):
    assert Index.search('does-not-exist') == (None, None, None)
    assert Index.search(999999) == (None, None, None)


# ---------------------------------------------------------------------------
# Index.list_all / Index.list
# ---------------------------------------------------------------------------

def test_list_all_expands_multi_app_ids(index_file):
    # 1234 has one app -> yields the id; 5678 has two apps -> yields names
    assert list(Index.list_all()) == [1234, 'game', 'alt']


def test_list_maps_directories_to_ids_and_names(index_file, tmp_path):
    installed = tmp_path / 'installed'
    (installed / '1234').mkdir(parents=True)
    (installed / '5678' / 'game').mkdir(parents=True)
    (installed / '5678' / 'alt').mkdir(parents=True)

    result = sorted(Index.list(installed))
    assert result == ['1234', 'alt', 'game']


def test_list_missing_directory_yields_nothing(tmp_path):
    assert list(Index.list(tmp_path / 'missing')) == []


# ---------------------------------------------------------------------------
# Index.config_dirs
# ---------------------------------------------------------------------------

def test_config_dirs_yields_only_existing(tmp_path, monkeypatch):
    data = tmp_path / 'data'
    cfg = tmp_path / 'cfg'
    (data / 'apps').mkdir(parents=True)
    cfg.mkdir()
    monkeypatch.setattr(Config, 'data_dir', str(data))
    monkeypatch.setattr(Config, 'config_dir', cfg)

    assert list(Index.config_dirs()) == [data / 'apps']


def test_config_dirs_yields_data_then_config(tmp_path, monkeypatch):
    data = tmp_path / 'data'
    cfg = tmp_path / 'cfg'
    (data / 'apps').mkdir(parents=True)
    (cfg / 'apps').mkdir(parents=True)
    monkeypatch.setattr(Config, 'data_dir', str(data))
    monkeypatch.setattr(Config, 'config_dir', cfg)

    assert list(Index.config_dirs()) == [data / 'apps', cfg / 'apps']


# ---------------------------------------------------------------------------
# Index.update
# ---------------------------------------------------------------------------

def test_update_builds_index_from_yaml_files(tmp_path, monkeypatch):
    data = tmp_path / 'data'
    cfg = tmp_path / 'cfg'
    (data / 'apps').mkdir(parents=True)
    (cfg / 'apps').mkdir(parents=True)
    (data / 'apps' / 'readme.txt').write_text('ignored')
    (data / 'apps' / '1234.yaml').write_text(
        "app_id: 1234\n"
        "apps:\n"
        "  myapp:\n"
        "    fname: My App\n"
        "    servers:\n"
        "      myserver:\n"
        "        start: []\n"
        "        stop: []\n"
    )
    index_path = tmp_path / 'app_index.yaml'
    monkeypatch.setattr(Config, 'data_dir', str(data))
    monkeypatch.setattr(Config, 'config_dir', cfg)
    monkeypatch.setattr(Index, 'f', index_path)

    Index.update()

    with open(index_path, 'r') as f:
        result = YAML(typ='safe').load(f)
    assert result == {1234: {'myapp': ['myserver']}}


# ---------------------------------------------------------------------------
# Config: defaults and module-level state
# ---------------------------------------------------------------------------

def test_defaults_yaml_parses_to_expected_values():
    data = YAML(typ='safe').load(DEFAULTS)

    assert data['general']['compression'] == 'gz'
    assert data['general']['steam_guard'] is True
    assert data['general']['verbose'] is False
    assert data['general']['max_backups'] == 5
    assert data['general']['wait_time'] == 30
    assert data['steam']['username'] == 'anonymous'
    assert data['steam']['password'] is None


def test_defaults_directories_are_under_base_dir():
    data = YAML(typ='safe').load(DEFAULTS)

    assert data['directories']['app_dir'] == str(Path(BASE_DIR, 'apps'))
    assert data['directories']['backup_dir'] == str(Path(BASE_DIR, 'backups'))


def test_config_attribute_types():
    assert isinstance(Config.app_dir, Path)
    assert isinstance(Config.backup_dir, Path)
    assert isinstance(Config.data_dir, str)
    assert os.path.basename(Config.data_dir) == 'data'
    assert isinstance(Config.config_dir, Path)


@pytest.mark.skipif(Path('/etc/scsm').exists(),
                    reason='system-wide scsm config present on this machine')
def test_defaults_used_when_no_user_config(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    isolated = load_isolated_config(monkeypatch, home)

    assert isolated.system_wide is False
    assert isolated.compression == 'gz'
    assert isolated.max_backups == 5
    assert isolated.wait_time == 30
    assert isolated.app_dir == Path(isolated.BASE_DIR, 'apps') \
        if hasattr(isolated, 'BASE_DIR') else True
    assert isolated.app_dir == Path(BASE_DIR, 'apps')


def test_user_config_overrides_defaults(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    cfg_dir = home / '.config' / 'scsm'
    cfg_dir.mkdir(parents=True)
    (cfg_dir / 'config.yaml').write_text(
        "general:\n"
        "  compression: bz2\n"
        "  steam_guard: false\n"
        "  verbose: true\n"
        "  max_backups: 9\n"
        "  wait_time: 12\n"
        "directories:\n"
        "  app_dir: /games/apps\n"
        "  backup_dir: /games/backups\n"
        "steam:\n"
        "  username: someone\n"
        "  password: secret\n"
    )
    isolated = load_isolated_config(monkeypatch, home)

    assert isolated.config_dir == cfg_dir
    assert isolated.config_f == cfg_dir / 'config.yaml'
    assert isolated.system_wide is False
    assert isolated.compression == 'bz2'
    assert isolated.steam_guard is False
    assert isolated.verbose is True
    assert isolated.max_backups == 9
    assert isolated.wait_time == 12
    assert isolated.app_dir == Path('/games/apps')
    assert isolated.backup_dir == Path('/games/backups')
    assert isolated.username == 'someone'
    assert isolated.password == 'secret'


# ---------------------------------------------------------------------------
# Config.create / Config.remove
# ---------------------------------------------------------------------------

def test_create_writes_config_and_apps_dir(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    # monkeypatch restores these class attributes after the test
    monkeypatch.setattr(Config, 'config_dir', Config.config_dir)
    monkeypatch.setattr(Config, 'config_f', Config.config_f)

    Config.create(system_wide=False)

    cdir = home / '.config' / 'scsm'
    assert Config.config_dir == cdir
    assert Config.config_f == cdir / 'config.yaml'
    assert (cdir / 'apps').is_dir()
    assert (cdir / 'config.yaml').is_file()


def test_create_output_matches_defaults(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setattr(Config, 'config_dir', Config.config_dir)
    monkeypatch.setattr(Config, 'config_f', Config.config_f)

    Config.create()

    written = home / '.config' / 'scsm' / 'config.yaml'
    with open(written, 'r') as f:
        loaded = YAML(typ='safe').load(f)
    assert loaded == YAML(typ='safe').load(DEFAULTS)


def test_create_overwrites_existing_config(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    cdir = home / '.config' / 'scsm'
    (cdir / 'apps').mkdir(parents=True)
    (cdir / 'config.yaml').write_text('general:\n  compression: xz\n')
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setattr(Config, 'config_dir', Config.config_dir)
    monkeypatch.setattr(Config, 'config_f', Config.config_f)

    Config.create()

    with open(cdir / 'config.yaml', 'r') as f:
        loaded = YAML(typ='safe').load(f)
    assert loaded['general']['compression'] == 'gz'


def test_remove_deletes_config_file(tmp_path, monkeypatch):
    cfg_file = tmp_path / 'config.yaml'
    cfg_file.write_text('general:\n  compression: gz\n')
    monkeypatch.setattr(Config, 'config_f', cfg_file)

    Config.remove()

    assert not cfg_file.exists()


def test_remove_missing_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, 'config_f', tmp_path / 'missing.yaml')

    with pytest.raises(FileNotFoundError):
        Config.remove()
