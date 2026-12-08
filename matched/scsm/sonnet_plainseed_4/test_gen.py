import os
import platform
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from scsm.config import Config, DEFAULTS
from scsm.core import Index


def _dump(data, path):
    yaml = YAML(typ='safe')
    with open(path, 'w') as f:
        yaml.dump(data, f)


def _load(path):
    yaml = YAML(typ='safe')
    with open(path, 'r') as f:
        return yaml.load(f)


@pytest.fixture
def index_file(tmp_path, monkeypatch):
    f = Path(tmp_path, 'app_index.yaml')
    monkeypatch.setattr(Index, 'f', f)
    return f


@pytest.fixture
def sample_index(index_file):
    _dump({440: {'tf2': ['tf2']},
           730: {'csgo': ['casual', 'comp'], 'other': ['srv']},
           900: {'game': ['alpha', 'beta']}}, index_file)
    return index_file


def _app_config(app_id, apps):
    return {'app_id': app_id,
            'apps': {name: {'servers': {s: {} for s in servers}}
                     for name, servers in apps.items()}}


# ---------------------------- Index.config_dirs ----------------------------

def test_config_dirs_yields_existing_dirs(tmp_path, monkeypatch):
    data_dir = Path(tmp_path, 'data')
    config_dir = Path(tmp_path, 'config')
    Path(data_dir, 'apps').mkdir(parents=True)
    Path(config_dir, 'apps').mkdir(parents=True)
    monkeypatch.setattr(Config, 'data_dir', str(data_dir))
    monkeypatch.setattr(Config, 'config_dir', config_dir)

    assert list(Index.config_dirs()) == [Path(data_dir, 'apps'),
                                         Path(config_dir, 'apps')]


def test_config_dirs_skips_missing_dirs(tmp_path, monkeypatch):
    data_dir = Path(tmp_path, 'data')
    config_dir = Path(tmp_path, 'config')
    Path(data_dir, 'apps').mkdir(parents=True)
    monkeypatch.setattr(Config, 'data_dir', str(data_dir))
    monkeypatch.setattr(Config, 'config_dir', config_dir)

    assert list(Index.config_dirs()) == [Path(data_dir, 'apps')]


def test_config_dirs_none_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, 'data_dir', str(Path(tmp_path, 'nodata')))
    monkeypatch.setattr(Config, 'config_dir', Path(tmp_path, 'noconfig'))

    assert list(Index.config_dirs()) == []


# ------------------------------ Index.list_all -----------------------------

def test_list_all_single_and_multiple_apps(sample_index):
    result = list(Index.list_all())

    assert 440 in result
    assert 'tf2' not in result
    assert 'csgo' not in result or 730 not in result
    assert 'csgo' in result and 'other' in result
    assert 730 not in result
    assert 'game' not in result or 900 in result


def test_list_all_empty_index(index_file):
    _dump({}, index_file)
    # ruamel may dump {} as "{}\n" which loads back as an empty dict
    assert list(Index.list_all()) == []


# -------------------------------- Index.list -------------------------------

def test_list_nonexistent_directory_yields_nothing(sample_index, tmp_path):
    assert list(Index.list(Path(tmp_path, 'does_not_exist'))) == []


def test_list_single_and_multi_app_ids(sample_index, tmp_path):
    d = Path(tmp_path, 'installed')
    Path(d, '440', 'tf2').mkdir(parents=True)
    Path(d, '730', 'csgo').mkdir(parents=True)
    Path(d, '730', 'other').mkdir(parents=True)

    result = list(Index.list(d))

    assert '440' in result
    assert '730' not in result
    assert sorted(x for x in result if x != '440') == ['csgo', 'other']


# ------------------------------- Index.search ------------------------------

def test_search_by_app_id_int(sample_index):
    assert Index.search(440) == (440, None, None)


def test_search_by_app_id_string(sample_index):
    assert Index.search('730') == (730, None, None)


def test_search_by_app_name_with_same_named_server(sample_index):
    assert Index.search('tf2') == (440, 'tf2', 'tf2')


def test_search_by_app_name_without_matching_server(sample_index):
    assert Index.search('csgo') == (730, 'csgo', None)


def test_search_by_server_name(sample_index):
    assert Index.search('comp') == (730, 'csgo', 'comp')
    assert Index.search('beta') == (900, 'game', 'beta')


def test_search_not_found(sample_index):
    assert Index.search('nonexistent') == (None, None, None)
    assert Index.search(99999) == (None, None, None)


# ------------------------------- Index.update ------------------------------

def test_update_builds_index_from_config_dirs(tmp_path, monkeypatch, index_file):
    data_dir = Path(tmp_path, 'data')
    config_dir = Path(tmp_path, 'config')
    Path(data_dir, 'apps').mkdir(parents=True)
    Path(config_dir, 'apps').mkdir(parents=True)
    monkeypatch.setattr(Config, 'data_dir', str(data_dir))
    monkeypatch.setattr(Config, 'config_dir', config_dir)

    _dump(_app_config(111, {'alpha': ['s1', 's2']}),
          Path(data_dir, 'apps', '111.yaml'))
    _dump(_app_config(222, {'beta': ['b1']}),
          Path(config_dir, 'apps', '222.yaml'))
    Path(data_dir, 'apps', 'notes.txt').write_text('ignore me')

    Index.update()

    data = _load(index_file)
    assert data == {111: {'alpha': ['s1', 's2']}, 222: {'beta': ['b1']}}


def test_update_user_config_overrides_default(tmp_path, monkeypatch, index_file):
    data_dir = Path(tmp_path, 'data')
    config_dir = Path(tmp_path, 'config')
    Path(data_dir, 'apps').mkdir(parents=True)
    Path(config_dir, 'apps').mkdir(parents=True)
    monkeypatch.setattr(Config, 'data_dir', str(data_dir))
    monkeypatch.setattr(Config, 'config_dir', config_dir)

    _dump(_app_config(111, {'alpha': ['old']}),
          Path(data_dir, 'apps', '111.yaml'))
    _dump(_app_config(111, {'alpha': ['new']}),
          Path(config_dir, 'apps', '111.yaml'))

    Index.update()

    assert _load(index_file) == {111: {'alpha': ['new']}}


# --------------------------------- Config ----------------------------------

def test_defaults_contents():
    data = YAML(typ='safe').load(DEFAULTS)

    assert data['general']['compression'] == 'gz'
    assert data['general']['steam_guard'] is True
    assert data['general']['verbose'] is False
    assert data['general']['max_backups'] == 5
    assert data['general']['wait_time'] == 30
    assert data['steam']['username'] == 'anonymous'
    assert data['steam']['password'] is None
    assert 'apps' in data['directories']['app_dir']
    assert 'backups' in data['directories']['backup_dir']


def test_config_class_attribute_types():
    assert isinstance(Config.app_dir, Path)
    assert isinstance(Config.backup_dir, Path)
    assert isinstance(Config.max_backups, int)
    assert isinstance(Config.wait_time, int)
    assert isinstance(Config.verbose, bool)
    assert isinstance(Config.steam_guard, bool)
    assert isinstance(Config.system_wide, bool)


@pytest.mark.skipif(platform.system() == 'Windows', reason='uses HOME')
def test_create_user_config(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setattr(Config, 'config_dir', Config.config_dir)
    monkeypatch.setattr(Config, 'config_f', Config.config_f)

    Config.create()

    expected_dir = Path(tmp_path, '.config', 'scsm')
    assert Config.config_dir == expected_dir
    assert Config.config_f == Path(expected_dir, 'config.yaml')
    assert Path(expected_dir, 'apps').is_dir()
    assert Config.config_f.is_file()

    data = _load(Config.config_f)
    assert data['general']['compression'] == 'gz'
    assert data['general']['max_backups'] == 5
    assert data['steam']['username'] == 'anonymous'
    assert data['steam']['password'] is None


@pytest.mark.skipif(platform.system() == 'Windows', reason='uses HOME')
def test_create_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setattr(Config, 'config_dir', Config.config_dir)
    monkeypatch.setattr(Config, 'config_f', Config.config_f)

    Config.create()
    Config.create()

    assert Config.config_f.is_file()


def test_remove_deletes_config_file(tmp_path, monkeypatch):
    f = Path(tmp_path, 'config.yaml')
    f.write_text('general: {}')
    monkeypatch.setattr(Config, 'config_f', f)

    Config.remove()

    assert not f.exists()


def test_remove_missing_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, 'config_f', Path(tmp_path, 'missing.yaml'))

    with pytest.raises(FileNotFoundError):
        Config.remove()
