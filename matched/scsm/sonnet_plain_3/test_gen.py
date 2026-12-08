import os
import platform

import pytest
from ruamel.yaml import YAML

from scsm.config import Config, DEFAULTS, BASE_DIR
from scsm.core import Index


INDEX_YAML = """
440:
  tf2:
    - tf2
730:
  csgo:
    - a
    - b
  other:
    - c
"""


def _load_yaml_text(text):
    return YAML(typ='safe').load(text)


def _load_yaml_file(path):
    with open(str(path), 'r') as f:
        return YAML(typ='safe').load(f)


@pytest.fixture
def index_file(tmp_path, monkeypatch):
    f = tmp_path / 'app_index.yaml'
    f.write_text(INDEX_YAML)
    monkeypatch.setattr(Index, 'f', f)
    return f


def _write_app_config(directory, app_id, app_name, servers):
    directory.mkdir(parents=True, exist_ok=True)
    lines = [f'app_id: {app_id}', 'apps:', f'  {app_name}:', '    servers:']
    for s in servers:
        lines.append(f'      {s}: {{}}')
    (directory / f'{app_id}.yaml').write_text('\n'.join(lines) + '\n')


# ---------------------------- Index.config_dirs ----------------------------

def test_config_dirs_yields_only_existing(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    config_dir = tmp_path / 'config'
    (data_dir / 'apps').mkdir(parents=True)
    config_dir.mkdir()
    monkeypatch.setattr(Config, 'data_dir', str(data_dir))
    monkeypatch.setattr(Config, 'config_dir', config_dir)

    dirs = list(Index.config_dirs())
    assert dirs == [data_dir / 'apps']


def test_config_dirs_yields_both_in_order(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    config_dir = tmp_path / 'config'
    (data_dir / 'apps').mkdir(parents=True)
    (config_dir / 'apps').mkdir(parents=True)
    monkeypatch.setattr(Config, 'data_dir', str(data_dir))
    monkeypatch.setattr(Config, 'config_dir', config_dir)

    dirs = list(Index.config_dirs())
    assert dirs == [data_dir / 'apps', config_dir / 'apps']


def test_config_dirs_none_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, 'data_dir', str(tmp_path / 'nodata'))
    monkeypatch.setattr(Config, 'config_dir', tmp_path / 'noconfig')
    assert list(Index.config_dirs()) == []


# ------------------------------- Index.search ------------------------------

def test_search_by_int_app_id(index_file):
    assert Index.search(440) == (440, None, None)


def test_search_by_numeric_string_app_id(index_file):
    assert Index.search('730') == (730, None, None)


def test_search_by_app_name_that_is_also_server(index_file):
    assert Index.search('tf2') == (440, 'tf2', 'tf2')


def test_search_by_app_name_without_matching_server(index_file):
    assert Index.search('csgo') == (730, 'csgo', None)


def test_search_by_server_name(index_file):
    assert Index.search('c') == (730, 'other', 'c')
    assert Index.search('b') == (730, 'csgo', 'b')


def test_search_not_found(index_file):
    assert Index.search('doesnotexist') == (None, None, None)
    assert Index.search('999') == (None, None, None)


# ----------------------------- Index.list_all ------------------------------

def test_list_all(index_file):
    result = list(Index.list_all())
    # 440 has a single app -> app id; 730 has two apps -> app names
    assert len(result) == 3
    assert set(result) == {440, 'csgo', 'other'}


# ------------------------------- Index.list --------------------------------

def test_list_nonexistent_directory_yields_nothing(index_file, tmp_path):
    assert list(Index.list(tmp_path / 'missing')) == []


def test_list_installed_directory(index_file, tmp_path):
    apps = tmp_path / 'installed'
    (apps / '440' / 'tf2').mkdir(parents=True)
    (apps / '730' / 'csgo').mkdir(parents=True)
    (apps / '730' / 'other').mkdir(parents=True)

    result = list(Index.list(str(apps)))
    assert set(result) == {'440', 'csgo', 'other'}
    assert len(result) == 3


# ------------------------------ Index.update -------------------------------

def test_update_builds_index_from_config_files(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    config_dir = tmp_path / 'config'
    _write_app_config(data_dir / 'apps', 100, 'game', ['main', 'other'])
    _write_app_config(data_dir / 'apps', 200, 'solo', ['solo'])
    config_dir.mkdir()
    index_f = tmp_path / 'app_index.yaml'

    monkeypatch.setattr(Config, 'data_dir', str(data_dir))
    monkeypatch.setattr(Config, 'config_dir', config_dir)
    monkeypatch.setattr(Index, 'f', index_f)

    Index.update()

    data = _load_yaml_file(index_f)
    assert data == {100: {'game': ['main', 'other']},
                    200: {'solo': ['solo']}}


def test_update_user_config_overrides_default(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    config_dir = tmp_path / 'config'
    _write_app_config(data_dir / 'apps', 100, 'game', ['main'])
    _write_app_config(config_dir / 'apps', 100, 'game', ['custom'])
    index_f = tmp_path / 'app_index.yaml'

    monkeypatch.setattr(Config, 'data_dir', str(data_dir))
    monkeypatch.setattr(Config, 'config_dir', config_dir)
    monkeypatch.setattr(Index, 'f', index_f)

    Index.update()

    assert _load_yaml_file(index_f) == {100: {'game': ['custom']}}


def test_update_ignores_non_yaml_files(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    config_dir = tmp_path / 'config'
    _write_app_config(data_dir / 'apps', 100, 'game', ['main'])
    (data_dir / 'apps' / 'notes.txt').write_text('not yaml: [')
    config_dir.mkdir()
    index_f = tmp_path / 'app_index.yaml'

    monkeypatch.setattr(Config, 'data_dir', str(data_dir))
    monkeypatch.setattr(Config, 'config_dir', config_dir)
    monkeypatch.setattr(Index, 'f', index_f)

    Index.update()

    assert _load_yaml_file(index_f) == {100: {'game': ['main']}}


# --------------------------------- Config ----------------------------------

def test_defaults_content():
    data = _load_yaml_text(DEFAULTS)
    assert data['general']['compression'] == 'gz'
    assert data['general']['steam_guard'] is True
    assert data['general']['verbose'] is False
    assert data['general']['max_backups'] == 5
    assert data['general']['wait_time'] == 30
    assert data['steam']['username'] == 'anonymous'
    assert data['steam']['password'] is None
    assert data['directories']['app_dir'] == str(BASE_DIR / 'apps')
    assert data['directories']['backup_dir'] == str(BASE_DIR / 'backups')


def test_config_class_attributes_types():
    assert isinstance(Config.max_backups, int)
    assert isinstance(Config.wait_time, int)
    assert isinstance(Config.steam_guard, bool)
    assert isinstance(Config.verbose, bool)
    assert os.path.basename(str(Config.app_dir)) != ''
    assert os.path.basename(str(Config.backup_dir)) != ''
    assert Config.config_f.name == 'config.yaml'


@pytest.mark.skipif(platform.system() == 'Windows',
                    reason='uses HOME based expansion')
def test_create_writes_default_config(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setattr(Config, 'config_dir', Config.config_dir)
    monkeypatch.setattr(Config, 'config_f', Config.config_f)

    Config.create()

    expected_dir = tmp_path / '.config' / 'scsm'
    assert (expected_dir / 'apps').is_dir()
    assert (expected_dir / 'config.yaml').is_file()
    assert Config.config_dir == expected_dir
    assert Config.config_f == expected_dir / 'config.yaml'
    assert _load_yaml_file(expected_dir / 'config.yaml') == _load_yaml_text(DEFAULTS)


@pytest.mark.skipif(platform.system() == 'Windows',
                    reason='uses HOME based expansion')
def test_create_is_idempotent_and_overwrites(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setattr(Config, 'config_dir', Config.config_dir)
    monkeypatch.setattr(Config, 'config_f', Config.config_f)

    Config.create()
    cfg = tmp_path / '.config' / 'scsm' / 'config.yaml'
    cfg.write_text('garbage: true\n')

    Config.create()

    assert _load_yaml_file(cfg) == _load_yaml_text(DEFAULTS)


def test_remove_deletes_config_file(tmp_path, monkeypatch):
    f = tmp_path / 'config.yaml'
    f.write_text('general: {}\n')
    monkeypatch.setattr(Config, 'config_f', f)

    Config.remove()

    assert not f.exists()


def test_remove_missing_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, 'config_f', tmp_path / 'nope.yaml')
    with pytest.raises(FileNotFoundError):
        Config.remove()
