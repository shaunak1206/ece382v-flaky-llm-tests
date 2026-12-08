import platform
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from scsm.config import BASE_DIR, DEFAULTS, Config
from scsm.core import Index


INDEX_TEXT = """\
440:
  TF2:
    - main
    - test
380:
  Gmod:
    - main
  GmodDev:
    - dev
"""


def make_app_yaml(app_id, name, servers):
    server_block = ''.join(
        f'      {s}:\n        start: []\n        stop: []\n' for s in servers
    )
    return (
        f"app_id: {app_id}\n"
        f"apps:\n"
        f"  {name}:\n"
        f"    fname: {name}\n"
        f"    servers:\n"
        f"{server_block}"
    )


def load_yaml_file(path):
    with open(path, 'r') as f:
        return YAML(typ='safe').load(f)


@pytest.fixture
def index_file(tmp_path, monkeypatch):
    path = tmp_path / 'app_index.yaml'
    path.write_text(INDEX_TEXT)
    monkeypatch.setattr(Index, 'f', path)
    return path


@pytest.fixture
def config_dirs(tmp_path, monkeypatch):
    data = tmp_path / 'data'
    conf = tmp_path / 'conf'
    (data / 'apps').mkdir(parents=True)
    (conf / 'apps').mkdir(parents=True)
    monkeypatch.setattr(Config, 'data_dir', str(data))
    monkeypatch.setattr(Config, 'config_dir', conf)
    monkeypatch.setattr(Index, 'f', tmp_path / 'app_index.yaml')
    return data, conf


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    # Record current values so monkeypatch restores them after the test
    monkeypatch.setattr(Config, 'config_dir', Config.config_dir)
    monkeypatch.setattr(Config, 'config_f', Config.config_f)
    monkeypatch.setattr(Config, 'system_wide', Config.system_wide)
    return home


posix_only = pytest.mark.skipif(
    platform.system() == 'Windows',
    reason='uses HOME-based paths for the POSIX config directory',
)


# ---------------------------------------------------------------- Config

def test_defaults_yaml_values():
    data = YAML(typ='safe').load(DEFAULTS)
    assert data['general']['compression'] == 'gz'
    assert data['general']['steam_guard'] is True
    assert data['general']['verbose'] is False
    assert data['general']['max_backups'] == 5
    assert data['general']['wait_time'] == 30
    assert data['steam']['username'] == 'anonymous'


def test_defaults_password_is_null():
    data = YAML(typ='safe').load(DEFAULTS)
    assert data['steam']['password'] is None


def test_base_dir_is_named_scsm():
    assert BASE_DIR.name == 'scsm'


def test_defaults_paths_are_under_base_dir():
    data = YAML(typ='safe').load(DEFAULTS)
    assert Path(data['directories']['app_dir']) == BASE_DIR / 'apps'
    assert Path(data['directories']['backup_dir']) == BASE_DIR / 'backups'


def test_config_attribute_types():
    assert isinstance(Config.compression, str)
    assert isinstance(Config.steam_guard, bool)
    assert isinstance(Config.verbose, bool)
    assert isinstance(Config.max_backups, int)
    assert isinstance(Config.wait_time, int)
    assert isinstance(Config.app_dir, Path)
    assert isinstance(Config.backup_dir, Path)
    assert isinstance(Config.username, str)
    assert isinstance(Config.config_dir, Path)


def test_data_dir_points_to_data_folder():
    assert isinstance(Config.data_dir, str)
    assert Path(Config.data_dir).name == 'data'


@posix_only
def test_create_writes_config_yaml(fake_home):
    Config.create()
    cfg = fake_home / '.config' / 'scsm' / 'config.yaml'
    assert cfg.is_file()
    assert load_yaml_file(cfg) == YAML(typ='safe').load(DEFAULTS)


@posix_only
def test_create_makes_apps_directory(fake_home):
    Config.create()
    assert (fake_home / '.config' / 'scsm' / 'apps').is_dir()


@posix_only
def test_create_updates_class_paths(fake_home):
    Config.create()
    expected_dir = fake_home / '.config' / 'scsm'
    assert Config.config_dir == expected_dir
    assert Config.config_f == expected_dir / 'config.yaml'


@posix_only
def test_create_overwrites_existing_config(fake_home):
    cfg_dir = fake_home / '.config' / 'scsm'
    cfg_dir.mkdir(parents=True)
    (cfg_dir / 'config.yaml').write_text('garbage: 1\n')

    Config.create()

    data = load_yaml_file(cfg_dir / 'config.yaml')
    assert 'garbage' not in data
    assert data['general']['compression'] == 'gz'


def test_remove_deletes_config_file(tmp_path, monkeypatch):
    cfg = tmp_path / 'config.yaml'
    cfg.write_text('general: {}\n')
    monkeypatch.setattr(Config, 'config_f', cfg)

    Config.remove()

    assert not cfg.exists()


def test_remove_missing_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, 'config_f', tmp_path / 'missing.yaml')
    with pytest.raises(FileNotFoundError):
        Config.remove()


# ---------------------------------------------------------------- Index.search

def test_search_by_int_app_id(index_file):
    assert Index.search(440) == (440, None, None)


def test_search_by_string_app_id(index_file):
    assert Index.search('440') == (440, None, None)


def test_search_by_app_name(index_file):
    assert Index.search('TF2') == (440, 'TF2', None)


def test_search_by_server_name(index_file):
    assert Index.search('test') == (440, 'TF2', 'test')


def test_search_app_name_in_multi_app_id(index_file):
    assert Index.search('GmodDev') == (380, 'GmodDev', None)


def test_search_server_in_multi_app_id(index_file):
    assert Index.search('dev') == (380, 'GmodDev', 'dev')


def test_search_unknown_returns_nones(index_file):
    assert Index.search('does-not-exist') == (None, None, None)
    assert Index.search('999999') == (None, None, None)


# ---------------------------------------------------------------- Index.list / list_all

def test_list_yields_app_ids_and_names(index_file, tmp_path):
    install = tmp_path / 'install'
    (install / '440').mkdir(parents=True)
    (install / '380' / 'Gmod').mkdir(parents=True)
    (install / '380' / 'GmodDev').mkdir(parents=True)

    result = sorted(Index.list(install))

    assert result == ['440', 'Gmod', 'GmodDev']


def test_list_missing_directory_yields_nothing(index_file, tmp_path):
    assert list(Index.list(tmp_path / 'nope')) == []


def test_list_all_yields_ids_and_names_for_multi_apps(index_file):
    result = sorted(str(x) for x in Index.list_all())
    assert result == ['440', 'Gmod', 'GmodDev']


# ---------------------------------------------------------------- Index.config_dirs / update

def test_config_dirs_yields_only_existing(tmp_path, monkeypatch):
    data = tmp_path / 'data'
    (data / 'apps').mkdir(parents=True)
    monkeypatch.setattr(Config, 'data_dir', str(data))
    monkeypatch.setattr(Config, 'config_dir', tmp_path / 'missing')

    assert list(Index.config_dirs()) == [data / 'apps']


def test_update_builds_index_from_default_configs(config_dirs):
    data, _conf = config_dirs
    (data / 'apps' / '440.yaml').write_text(make_app_yaml(440, 'TF2', ['main']))

    Index.update()

    assert load_yaml_file(Index.f) == {440: {'TF2': ['main']}}


def test_update_user_config_overrides_default(config_dirs):
    data, conf = config_dirs
    (data / 'apps' / '440.yaml').write_text(make_app_yaml(440, 'TF2', ['main']))
    (conf / 'apps' / '440.yaml').write_text(
        make_app_yaml(440, 'TF2', ['main', 'alt'])
    )

    Index.update()

    index = load_yaml_file(Index.f)
    assert index[440]['TF2'] == ['main', 'alt']
