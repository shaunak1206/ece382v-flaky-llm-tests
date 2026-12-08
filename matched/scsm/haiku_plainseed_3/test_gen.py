import platform
import textwrap
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from scsm.config import BASE_DIR, DEFAULTS, Config
from scsm.core import Index


INDEX_TEXT = textwrap.dedent("""\
    440:
      tf2:
        - tf2
        - dedicated
    232330:
      csgo:
        - cs
        - hltv
      cs2:
        - cs2-server
    376030:
      ark:
        - ark
    """)

needs_posix = pytest.mark.skipif(
    platform.system() == 'Windows',
    reason='config.create() uses posix paths and HOME on this branch')


def load_yaml(text):
    return YAML(typ='safe').load(text)


def app_yaml(app_id, app, servers):
    lines = [f'app_id: {app_id}', 'apps:', f'  {app}:',
             '    fname: Test App', '    servers:']
    for server in servers:
        lines.append(f'      {server}:')
        lines.append('        start: []')
        lines.append('        stop: []')
    return '\n'.join(lines) + '\n'


@pytest.fixture
def index_file(tmp_path, monkeypatch):
    f = tmp_path / 'app_index.yaml'
    f.write_text(INDEX_TEXT)
    monkeypatch.setattr(Index, 'f', f)
    return f


@pytest.fixture
def config_dirs(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    config_dir = tmp_path / 'config'
    monkeypatch.setattr(Config, 'data_dir', str(data_dir))
    monkeypatch.setattr(Config, 'config_dir', config_dir)
    return data_dir, config_dir


@pytest.fixture
def user_home(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setattr(Config, 'config_dir', Config.config_dir)
    monkeypatch.setattr(Config, 'config_f', Config.config_f)
    return home


# ---------------------------- Index.search ----------------------------

def test_search_by_app_id_integer(index_file):
    assert Index.search(440) == (440, None, None)


def test_search_by_app_id_string_is_converted(index_file):
    assert Index.search('232330') == (232330, None, None)


def test_search_by_app_name_without_matching_server(index_file):
    assert Index.search('cs2') == (232330, 'cs2', None)


def test_search_by_server_name_returns_app_and_server(index_file):
    assert Index.search('hltv') == (232330, 'csgo', 'hltv')


def test_search_server_named_same_as_app_returns_both(index_file):
    assert Index.search('ark') == (376030, 'ark', 'ark')


def test_search_unknown_returns_none_triple(index_file):
    assert Index.search('does-not-exist') == (None, None, None)
    assert Index.search(999999) == (None, None, None)


# ---------------------------- Index.list / list_all ----------------------------

def test_list_returns_id_for_single_app_and_names_for_multi_app(index_file, tmp_path):
    apps = tmp_path / 'apps'
    (apps / '440').mkdir(parents=True)
    (apps / '232330' / 'csgo').mkdir(parents=True)
    (apps / '232330' / 'cs2').mkdir(parents=True)

    result = sorted(Index.list(apps))

    assert result == ['440', 'cs2', 'csgo']


def test_list_missing_directory_yields_nothing(index_file, tmp_path):
    assert list(Index.list(tmp_path / 'missing')) == []


def test_list_all_yields_ids_and_names(index_file):
    result = sorted(Index.list_all(), key=str)

    assert result == sorted([440, 'csgo', 'cs2', 376030], key=str)


# ---------------------------- Index.config_dirs ----------------------------

def test_config_dirs_yields_only_existing_apps_folders(config_dirs):
    data_dir, config_dir = config_dirs
    (data_dir / 'apps').mkdir(parents=True)

    assert list(Index.config_dirs()) == [data_dir / 'apps']

    (config_dir / 'apps').mkdir(parents=True)
    assert list(Index.config_dirs()) == [data_dir / 'apps', config_dir / 'apps']


# ---------------------------- Index.update ----------------------------

def test_update_builds_index_from_app_config_files(config_dirs, tmp_path, monkeypatch):
    data_dir, _ = config_dirs
    index_path = tmp_path / 'app_index.yaml'
    monkeypatch.setattr(Index, 'f', index_path)

    apps = data_dir / 'apps'
    apps.mkdir(parents=True)
    (apps / '440.yaml').write_text(app_yaml(440, 'tf2', ['dedicated']))

    Index.update()

    assert index_path.exists()
    assert Index.search('dedicated') == (440, 'tf2', 'dedicated')
    assert Index.search(440) == (440, None, None)


def test_update_user_config_overrides_default_config(config_dirs, tmp_path, monkeypatch):
    data_dir, config_dir = config_dirs
    monkeypatch.setattr(Index, 'f', tmp_path / 'app_index.yaml')

    (data_dir / 'apps').mkdir(parents=True)
    (data_dir / 'apps' / '440.yaml').write_text(app_yaml(440, 'tf2', ['dedicated']))
    (config_dir / 'apps').mkdir(parents=True)
    (config_dir / 'apps' / '440.yaml').write_text(app_yaml(440, 'tf2', ['override']))

    Index.update()

    assert Index.search('override') == (440, 'tf2', 'override')
    assert Index.search('dedicated') == (None, None, None)


def test_update_ignores_non_yaml_files(config_dirs, tmp_path, monkeypatch):
    data_dir, _ = config_dirs
    monkeypatch.setattr(Index, 'f', tmp_path / 'app_index.yaml')

    apps = data_dir / 'apps'
    apps.mkdir(parents=True)
    (apps / 'notes.txt').write_text('not yaml at all: [')
    (apps / '730.yaml').write_text(app_yaml(730, 'csgo', ['cs']))

    Index.update()

    assert Index.search('cs') == (730, 'csgo', 'cs')


# ---------------------------- Config (module defaults) ----------------------------

def test_defaults_general_section_values():
    data = load_yaml(DEFAULTS)

    assert data['general'] == {
        'compression': 'gz',
        'steam_guard': True,
        'verbose': False,
        'max_backups': 5,
        'wait_time': 30,
    }


def test_defaults_directories_and_steam_sections():
    data = load_yaml(DEFAULTS)

    assert data['directories']['app_dir'] == str(Path(BASE_DIR, 'apps'))
    assert data['directories']['backup_dir'] == str(Path(BASE_DIR, 'backups'))
    assert data['steam'] == {'username': 'anonymous', 'password': None}


def test_base_dir_is_scsm_folder():
    assert Path(BASE_DIR).name == 'scsm'


def test_config_data_dir_is_named_data():
    assert isinstance(Config.data_dir, str)
    assert Path(Config.data_dir).name == 'data'


def test_config_paths_are_path_objects():
    assert isinstance(Config.config_dir, Path)
    assert Path(Config.config_dir).name == 'scsm'
    assert isinstance(Config.config_f, Path)
    assert isinstance(Config.app_dir, Path)
    assert isinstance(Config.backup_dir, Path)


# ---------------------------- Config.create / remove ----------------------------

@needs_posix
def test_create_writes_default_config_and_apps_folder(user_home):
    Config.create()

    config_dir = user_home / '.config' / 'scsm'
    assert Path(Config.config_dir) == config_dir
    assert (config_dir / 'apps').is_dir()
    saved = load_yaml((config_dir / 'config.yaml').read_text())
    assert saved == load_yaml(DEFAULTS)


@needs_posix
def test_create_overwrites_existing_config_file(user_home):
    config_dir = user_home / '.config' / 'scsm'
    config_dir.mkdir(parents=True)
    (config_dir / 'config.yaml').write_text('junk: 1\n')

    Config.create()

    saved = load_yaml((config_dir / 'config.yaml').read_text())
    assert saved == load_yaml(DEFAULTS)
    assert 'junk' not in saved


@needs_posix
def test_create_updates_class_level_config_paths(user_home):
    Config.create()

    config_dir = user_home / '.config' / 'scsm'
    assert Path(Config.config_f) == config_dir / 'config.yaml'


def test_remove_deletes_config_file(tmp_path, monkeypatch):
    cfg = tmp_path / 'config.yaml'
    cfg.write_text('general: {}\n')
    monkeypatch.setattr(Config, 'config_f', cfg)

    Config.remove()

    assert not cfg.exists()


def test_remove_missing_config_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, 'config_f', tmp_path / 'absent.yaml')

    with pytest.raises(FileNotFoundError):
        Config.remove()
