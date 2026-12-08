import platform
from pathlib import Path

import pytest
from ruamel.yaml import YAML

import scsm.config as config_module
from scsm.config import Config, DEFAULTS
from scsm.core import Index


IS_WINDOWS = platform.system() == 'Windows'
SAMPLE_INDEX = {
    730: {'csgo': ['csgo_server']},
    232: {'alpha': ['a1', 'a2'], 'beta': ['b1']},
}


def write_yaml(path, data):
    yaml = YAML(typ='safe')
    with open(path, 'w') as f:
        yaml.dump(data, f)


def read_yaml(path):
    yaml = YAML(typ='safe')
    with open(path, 'r') as f:
        return yaml.load(f)


@pytest.fixture
def index_file(tmp_path, monkeypatch):
    f = tmp_path / 'app_index.yaml'
    write_yaml(f, SAMPLE_INDEX)
    monkeypatch.setattr(Index, 'f', f)
    return f


@pytest.fixture
def config_dirs(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    config_dir = tmp_path / 'config'
    config_dir.mkdir()
    monkeypatch.setattr(Config, 'data_dir', str(data_dir))
    monkeypatch.setattr(Config, 'config_dir', config_dir)
    return data_dir, config_dir


# ---------------------------------------------------------------- config.py

def test_defaults_parse_to_expected_values():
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
    base = Path(config_module.BASE_DIR)
    assert Path(data['directories']['app_dir']) == base / 'apps'
    assert Path(data['directories']['backup_dir']) == base / 'backups'


def test_config_data_dir_is_package_data_folder():
    package_dir = Path(config_module.__file__).parent
    assert Path(Config.data_dir) == package_dir / 'data'


def test_config_attributes_have_expected_types():
    assert isinstance(Config.system_wide, bool)
    assert isinstance(Config.compression, str)
    assert isinstance(Config.steam_guard, bool)
    assert isinstance(Config.verbose, bool)
    assert isinstance(Config.max_backups, int)
    assert isinstance(Config.wait_time, int)
    assert isinstance(Config.config_dir, Path)
    assert isinstance(Config.app_dir, Path)
    assert isinstance(Config.backup_dir, Path)


@pytest.mark.skipif(IS_WINDOWS, reason='POSIX home directory logic')
def test_module_loads_user_config_file_when_present(tmp_path, monkeypatch):
    cfg_dir = tmp_path / '.config' / 'scsm'
    cfg_dir.mkdir(parents=True)
    (cfg_dir / 'config.yaml').write_text(
        DEFAULTS.replace('compression: gz', 'compression: bz2'))
    monkeypatch.setenv('HOME', str(tmp_path))

    namespace = {'__name__': 'scsm.config', '__file__': config_module.__file__}
    source = Path(config_module.__file__).read_text()
    exec(compile(source, config_module.__file__, 'exec'), namespace)

    assert namespace['Config'].compression == 'bz2'


@pytest.mark.skipif(IS_WINDOWS, reason='POSIX home directory logic')
def test_create_writes_default_config_file(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setattr(Config, 'config_dir', Config.config_dir)
    monkeypatch.setattr(Config, 'config_f', Config.config_f)

    Config.create()

    cfg_file = tmp_path / '.config' / 'scsm' / 'config.yaml'
    assert cfg_file.is_file()
    assert read_yaml(cfg_file) == YAML(typ='safe').load(DEFAULTS)


@pytest.mark.skipif(IS_WINDOWS, reason='POSIX home directory logic')
def test_create_makes_apps_subdirectory(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setattr(Config, 'config_dir', Config.config_dir)
    monkeypatch.setattr(Config, 'config_f', Config.config_f)

    Config.create()

    assert (tmp_path / '.config' / 'scsm' / 'apps').is_dir()


@pytest.mark.skipif(IS_WINDOWS, reason='POSIX home directory logic')
def test_create_updates_class_config_paths(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setattr(Config, 'config_dir', Config.config_dir)
    monkeypatch.setattr(Config, 'config_f', Config.config_f)

    Config.create()

    expected_dir = tmp_path / '.config' / 'scsm'
    assert Config.config_dir == expected_dir
    assert Config.config_f == expected_dir / 'config.yaml'


def test_remove_deletes_config_file(tmp_path, monkeypatch):
    cfg_file = tmp_path / 'config.yaml'
    cfg_file.write_text(DEFAULTS)
    monkeypatch.setattr(Config, 'config_f', cfg_file)

    Config.remove()

    assert not cfg_file.exists()


def test_remove_missing_config_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, 'config_f', tmp_path / 'missing.yaml')

    with pytest.raises(FileNotFoundError):
        Config.remove()


# ----------------------------------------------------------------- core.py Index

def test_search_numeric_app_id_returns_id_only(index_file):
    assert Index.search(730) == (730, None, None)


def test_search_string_numeric_is_converted_to_int(index_file):
    assert Index.search('730') == (730, None, None)


def test_search_by_app_name_returns_id_and_name(index_file):
    assert Index.search('csgo') == (730, 'csgo', None)


def test_search_by_server_name_returns_all_three(index_file):
    assert Index.search('a2') == (232, 'alpha', 'a2')


def test_search_by_app_name_in_multi_app_id(index_file):
    assert Index.search('alpha') == (232, 'alpha', None)


def test_search_unknown_app_returns_none_triplet(index_file):
    assert Index.search('does-not-exist') == (None, None, None)


def test_list_all_yields_app_id_for_single_app_and_names_for_multi(index_file):
    assert set(Index.list_all()) == {730, 'alpha', 'beta'}


def test_list_yields_directory_entries_for_single_and_multi_apps(tmp_path, index_file):
    apps = tmp_path / 'apps'
    (apps / '730').mkdir(parents=True)
    (apps / '232' / 'alpha').mkdir(parents=True)
    (apps / '232' / 'beta').mkdir()

    assert set(Index.list(apps)) == {'730', 'alpha', 'beta'}


def test_list_missing_directory_yields_nothing(tmp_path, index_file):
    assert list(Index.list(tmp_path / 'missing')) == []


def test_config_dirs_yields_only_existing_apps_directories(config_dirs):
    data_dir, config_dir = config_dirs
    (data_dir / 'apps').mkdir(parents=True)
    # config_dir/apps intentionally not created

    assert list(Index.config_dirs()) == [data_dir / 'apps']


def test_config_dirs_yields_data_before_config(config_dirs):
    data_dir, config_dir = config_dirs
    (data_dir / 'apps').mkdir(parents=True)
    (config_dir / 'apps').mkdir()

    assert list(Index.config_dirs()) == [data_dir / 'apps', config_dir / 'apps']


def test_update_builds_index_from_yaml_config_files(config_dirs, index_file):
    data_dir, config_dir = config_dirs
    apps = data_dir / 'apps'
    apps.mkdir(parents=True)
    write_yaml(apps / '730.yaml', {
        'app_id': 730,
        'apps': {
            'csgo': {
                'fname': 'Counter-Strike',
                'servers': {'csgo_server': {'start': [], 'stop': []}},
            }
        },
    })
    (apps / 'notes.txt').write_text('not a config')

    Index.update()

    assert read_yaml(index_file) == {730: {'csgo': ['csgo_server']}}


def test_update_reads_user_config_dir_too(config_dirs, index_file):
    data_dir, config_dir = config_dirs
    user_apps = config_dir / 'apps'
    user_apps.mkdir()
    write_yaml(user_apps / '232.yaml', {
        'app_id': 232,
        'apps': {
            'alpha': {
                'fname': 'Alpha',
                'servers': {'a1': {'start': [], 'stop': []}},
            }
        },
    })

    Index.update()

    assert read_yaml(index_file) == {232: {'alpha': ['a1']}}
