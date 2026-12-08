import platform
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from scsm.config import Config, DEFAULTS, BASE_DIR
from scsm.core import Index


def _load(path):
    with open(path, 'r') as f:
        return YAML(typ='safe').load(f)


@pytest.fixture
def index_file(tmp_path, monkeypatch):
    f = tmp_path / 'app_index.yaml'
    monkeypatch.setattr(Index, 'f', f)
    return f


def _write_index(index_file, text):
    index_file.write_text(text)


INDEX_TEXT = """
111:
  single_app:
    - single_server
222:
  multi_a:
    - srv_a1
    - srv_a2
  multi_b:
    - srv_b1
333:
  same:
    - same
"""


# ---------------------------- Index.config_dirs ----------------------------

def test_config_dirs_both_exist(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    config_dir = tmp_path / 'config'
    (data_dir / 'apps').mkdir(parents=True)
    (config_dir / 'apps').mkdir(parents=True)
    monkeypatch.setattr(Config, 'data_dir', str(data_dir))
    monkeypatch.setattr(Config, 'config_dir', config_dir)

    assert list(Index.config_dirs()) == [data_dir / 'apps', config_dir / 'apps']


def test_config_dirs_only_data_exists(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    (data_dir / 'apps').mkdir(parents=True)
    monkeypatch.setattr(Config, 'data_dir', str(data_dir))
    monkeypatch.setattr(Config, 'config_dir', tmp_path / 'missing')

    assert list(Index.config_dirs()) == [data_dir / 'apps']


def test_config_dirs_none_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, 'data_dir', str(tmp_path / 'nodata'))
    monkeypatch.setattr(Config, 'config_dir', tmp_path / 'noconfig')

    assert list(Index.config_dirs()) == []


# ------------------------------- Index.list --------------------------------

def test_list_nonexistent_directory_yields_nothing(tmp_path, index_file):
    _write_index(index_file, INDEX_TEXT)
    assert list(Index.list(tmp_path / 'does_not_exist')) == []


def test_list_single_app_yields_app_id(tmp_path, index_file):
    _write_index(index_file, INDEX_TEXT)
    d = tmp_path / 'apps_dir'
    (d / '111').mkdir(parents=True)

    assert list(Index.list(d)) == ['111']


def test_list_multiple_apps_yields_app_names(tmp_path, index_file):
    _write_index(index_file, INDEX_TEXT)
    d = tmp_path / 'apps_dir'
    (d / '222' / 'multi_a').mkdir(parents=True)
    (d / '222' / 'multi_b').mkdir(parents=True)

    assert sorted(Index.list(d)) == ['multi_a', 'multi_b']


# ----------------------------- Index.list_all ------------------------------

def test_list_all_mixed(index_file):
    _write_index(index_file, INDEX_TEXT)
    result = list(Index.list_all())

    assert 111 in result
    assert 333 in result
    assert 'multi_a' in result
    assert 'multi_b' in result
    assert 222 not in result
    assert len(result) == 4


# ------------------------------ Index.search -------------------------------

def test_search_by_app_id_int(index_file):
    _write_index(index_file, INDEX_TEXT)
    assert Index.search(111) == (111, None, None)


def test_search_by_app_id_string(index_file):
    _write_index(index_file, INDEX_TEXT)
    assert Index.search('222') == (222, None, None)


def test_search_by_app_name(index_file):
    _write_index(index_file, INDEX_TEXT)
    assert Index.search('multi_b') == (222, 'multi_b', None)


def test_search_by_app_name_equal_to_server_name(index_file):
    _write_index(index_file, INDEX_TEXT)
    assert Index.search('same') == (333, 'same', 'same')


def test_search_by_server_name(index_file):
    _write_index(index_file, INDEX_TEXT)
    assert Index.search('srv_a2') == (222, 'multi_a', 'srv_a2')


def test_search_not_found(index_file):
    _write_index(index_file, INDEX_TEXT)
    assert Index.search('nonexistent') == (None, None, None)
    assert Index.search(999999) == (None, None, None)


# ------------------------------ Index.update -------------------------------

def _app_yaml(app_id, app, servers):
    lines = [f'app_id: {app_id}', 'apps:', f'  {app}:', '    servers:']
    for s in servers:
        lines.append(f'      {s}: {{}}')
    return '\n'.join(lines) + '\n'


def test_update_builds_index_from_config_files(tmp_path, monkeypatch, index_file):
    data_dir = tmp_path / 'data'
    config_dir = tmp_path / 'config'
    (data_dir / 'apps').mkdir(parents=True)
    (config_dir / 'apps').mkdir(parents=True)
    monkeypatch.setattr(Config, 'data_dir', str(data_dir))
    monkeypatch.setattr(Config, 'config_dir', config_dir)

    (data_dir / 'apps' / '100.yaml').write_text(_app_yaml(100, 'game', ['srv1', 'srv2']))
    (config_dir / 'apps' / '200.yaml').write_text(_app_yaml(200, 'other', ['main']))
    (data_dir / 'apps' / 'notes.txt').write_text('not yaml')

    Index.update()

    data = _load(index_file)
    assert set(data.keys()) == {100, 200}
    assert data[100] == {'game': ['srv1', 'srv2']}
    assert data[200] == {'other': ['main']}


def test_update_user_config_overrides_default(tmp_path, monkeypatch, index_file):
    data_dir = tmp_path / 'data'
    config_dir = tmp_path / 'config'
    (data_dir / 'apps').mkdir(parents=True)
    (config_dir / 'apps').mkdir(parents=True)
    monkeypatch.setattr(Config, 'data_dir', str(data_dir))
    monkeypatch.setattr(Config, 'config_dir', config_dir)

    (data_dir / 'apps' / '100.yaml').write_text(_app_yaml(100, 'game', ['old']))
    (config_dir / 'apps' / '100.yaml').write_text(_app_yaml(100, 'game', ['new']))

    Index.update()

    assert _load(index_file) == {100: {'game': ['new']}}


# --------------------------------- Config ----------------------------------

def test_defaults_parse_expected_values():
    data = YAML(typ='safe').load(DEFAULTS)

    assert data['general']['compression'] == 'gz'
    assert data['general']['steam_guard'] is True
    assert data['general']['verbose'] is False
    assert data['general']['max_backups'] == 5
    assert data['general']['wait_time'] == 30
    assert data['steam']['username'] == 'anonymous'
    assert data['steam']['password'] is None
    assert Path(data['directories']['app_dir']) == Path(BASE_DIR, 'apps')
    assert Path(data['directories']['backup_dir']) == Path(BASE_DIR, 'backups')


def test_config_class_attributes_have_expected_types():
    assert isinstance(Config.app_dir, Path)
    assert isinstance(Config.backup_dir, Path)
    assert isinstance(Config.max_backups, int)
    assert isinstance(Config.wait_time, int)
    assert isinstance(Config.verbose, bool)
    assert isinstance(Config.steam_guard, bool)


@pytest.mark.skipif(platform.system() == 'Windows', reason='POSIX paths')
def test_create_user_config(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setattr(Config, 'config_dir', Config.config_dir)
    monkeypatch.setattr(Config, 'config_f', Config.config_f)

    Config.create(system_wide=False)

    expected_dir = tmp_path / '.config' / 'scsm'
    assert (expected_dir / 'apps').is_dir()
    assert (expected_dir / 'config.yaml').is_file()
    assert Config.config_dir == expected_dir
    assert Config.config_f == expected_dir / 'config.yaml'
    assert _load(expected_dir / 'config.yaml') == YAML(typ='safe').load(DEFAULTS)


def test_remove_deletes_config_file(tmp_path, monkeypatch):
    f = tmp_path / 'config.yaml'
    f.write_text('general: {}\n')
    monkeypatch.setattr(Config, 'config_f', f)

    Config.remove()

    assert not f.exists()


def test_remove_missing_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, 'config_f', tmp_path / 'missing.yaml')

    with pytest.raises(FileNotFoundError):
        Config.remove()
