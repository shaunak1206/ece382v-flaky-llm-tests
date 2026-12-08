import platform

import pytest
from pathlib import Path
from ruamel.yaml import YAML

from scsm.config import Config, DEFAULTS
from scsm.core import Index


INDEX_TEXT = """
10:
  alpha: [alpha]
20:
  beta: [srv1, srv2]
30:
  gamma: []
"""


def _load_yaml(path):
    with open(path, 'r') as f:
        return YAML(typ='safe').load(f)


@pytest.fixture
def index_file(tmp_path, monkeypatch):
    f = tmp_path / 'app_index.yaml'
    f.write_text(INDEX_TEXT)
    monkeypatch.setattr(Index, 'f', f)
    return f


# ---------------------------- Index.search ----------------------------

def test_search_by_int_app_id(index_file):
    assert Index.search(10) == (10, None, None)


def test_search_by_string_app_id_converted_to_int(index_file):
    assert Index.search('20') == (20, None, None)


def test_search_by_app_name_which_is_also_server_name(index_file):
    assert Index.search('alpha') == (10, 'alpha', 'alpha')


def test_search_by_app_name_without_matching_server(index_file):
    assert Index.search('beta') == (20, 'beta', None)


def test_search_by_app_name_with_no_servers(index_file):
    assert Index.search('gamma') == (30, 'gamma', None)


def test_search_by_server_name(index_file):
    assert Index.search('srv2') == (20, 'beta', 'srv2')


def test_search_not_found(index_file):
    assert Index.search('doesnotexist') == (None, None, None)
    assert Index.search(999) == (None, None, None)


# --------------------------- Index.list_all ---------------------------

def test_list_all_yields_ids_and_names(index_file):
    result = list(Index.list_all())
    # every app has a single name here, so app ids are yielded
    assert result == [10, 20, 30]


def test_list_all_yields_names_when_multiple_names(tmp_path, monkeypatch):
    f = tmp_path / 'app_index.yaml'
    f.write_text("10:\n  one: [a]\n  two: [b]\n40:\n  solo: []\n")
    monkeypatch.setattr(Index, 'f', f)
    assert list(Index.list_all()) == ['one', 'two', 40]


# ---------------------------- Index.list ----------------------------

def test_list_nonexistent_directory_yields_nothing(index_file, tmp_path):
    assert list(Index.list(tmp_path / 'missing')) == []


def test_list_directory_with_single_and_multiple_names(tmp_path, monkeypatch):
    f = tmp_path / 'app_index.yaml'
    f.write_text("10:\n  alpha: [alpha]\n20:\n  b: [x]\n  c: [y]\n")
    monkeypatch.setattr(Index, 'f', f)

    apps = tmp_path / 'apps'
    (apps / '10' / 'alpha').mkdir(parents=True)
    (apps / '20' / 'b').mkdir(parents=True)
    (apps / '20' / 'c').mkdir(parents=True)

    assert sorted(Index.list(apps)) == ['10', 'b', 'c']


# ------------------------- Index.config_dirs -------------------------

def test_config_dirs_only_yields_existing(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    config_dir = tmp_path / 'config'
    (data_dir / 'apps').mkdir(parents=True)
    config_dir.mkdir()
    monkeypatch.setattr(Config, 'data_dir', str(data_dir))
    monkeypatch.setattr(Config, 'config_dir', config_dir)

    assert list(Index.config_dirs()) == [data_dir / 'apps']

    (config_dir / 'apps').mkdir()
    assert list(Index.config_dirs()) == [data_dir / 'apps', config_dir / 'apps']


# --------------------------- Index.update ---------------------------

def test_update_builds_index_from_config_dirs(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    config_dir = tmp_path / 'config'
    (data_dir / 'apps').mkdir(parents=True)
    (config_dir / 'apps').mkdir(parents=True)
    monkeypatch.setattr(Config, 'data_dir', str(data_dir))
    monkeypatch.setattr(Config, 'config_dir', config_dir)
    index_f = tmp_path / 'out_index.yaml'
    monkeypatch.setattr(Index, 'f', index_f)

    (data_dir / 'apps' / '10.yaml').write_text(
        "app_id: 10\napps:\n  alpha:\n    servers:\n      s1: {}\n      s2: {}\n")
    (config_dir / 'apps' / '20.yaml').write_text(
        "app_id: 20\napps:\n  beta:\n    servers:\n      only: {}\n")
    (data_dir / 'apps' / 'notes.txt').write_text('ignore me')

    Index.update()

    assert _load_yaml(index_f) == {10: {'alpha': ['s1', 's2']},
                                   20: {'beta': ['only']}}


def test_update_then_search_roundtrip(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    (data_dir / 'apps').mkdir(parents=True)
    monkeypatch.setattr(Config, 'data_dir', str(data_dir))
    monkeypatch.setattr(Config, 'config_dir', tmp_path / 'noconfig')
    monkeypatch.setattr(Index, 'f', tmp_path / 'idx.yaml')

    (data_dir / 'apps' / '55.yaml').write_text(
        "app_id: 55\napps:\n  game:\n    servers:\n      main: {}\n")
    Index.update()

    assert Index.search('main') == (55, 'game', 'main')
    assert Index.search(55) == (55, None, None)


# ----------------------------- Config -----------------------------

def test_defaults_parse_to_expected_values():
    data = YAML(typ='safe').load(DEFAULTS)
    assert data['general']['compression'] == 'gz'
    assert data['general']['steam_guard'] is True
    assert data['general']['verbose'] is False
    assert data['general']['max_backups'] == 5
    assert data['general']['wait_time'] == 30
    assert data['steam']['username'] == 'anonymous'
    assert data['steam']['password'] is None
    assert str(data['directories']['app_dir']).endswith('apps')
    assert str(data['directories']['backup_dir']).endswith('backups')


def test_config_class_attributes_have_expected_types():
    assert isinstance(Config.app_dir, Path)
    assert isinstance(Config.backup_dir, Path)
    assert isinstance(Config.max_backups, int)
    assert isinstance(Config.wait_time, int)
    assert isinstance(Config.config_f, Path)


@pytest.mark.skipif(platform.system() == 'Windows', reason='POSIX paths only')
def test_create_writes_default_config(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    # make sure the original values get restored after create() changes them
    monkeypatch.setattr(Config, 'config_dir', Config.config_dir)
    monkeypatch.setattr(Config, 'config_f', Config.config_f)

    Config.create()

    expected_dir = tmp_path / '.config' / 'scsm'
    assert Config.config_dir == expected_dir
    assert Config.config_f == expected_dir / 'config.yaml'
    assert (expected_dir / 'apps').is_dir()
    assert _load_yaml(expected_dir / 'config.yaml') == YAML(typ='safe').load(DEFAULTS)


@pytest.mark.skipif(platform.system() == 'Windows', reason='POSIX paths only')
def test_create_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setattr(Config, 'config_dir', Config.config_dir)
    monkeypatch.setattr(Config, 'config_f', Config.config_f)

    Config.create()
    Config.create()

    assert Config.config_f.is_file()


def test_remove_deletes_config_file(tmp_path, monkeypatch):
    f = tmp_path / 'config.yaml'
    f.write_text('general: {}')
    monkeypatch.setattr(Config, 'config_f', f)

    Config.remove()

    assert not f.exists()


def test_remove_missing_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, 'config_f', tmp_path / 'nope.yaml')
    with pytest.raises(FileNotFoundError):
        Config.remove()
