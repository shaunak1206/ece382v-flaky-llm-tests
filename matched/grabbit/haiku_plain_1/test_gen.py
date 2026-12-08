import os
from os.path import basename, isabs, join

import pytest

from grabbit.core import Layout


BASE_FILES = [
    'sub-01_task-rest_run-1_bold.nii',
    'sub-01_task-rest_run-2_bold.nii',
    'sub-01_task-rest_run-10_bold.nii',
    'sub-01_task-motor_bold.txt',
    'sub-02_task-rest_run-1_bold.nii',
    'sub-02_task-motor_bold.txt',
    'README.md',
]


def _make_config(name='test', subject_directory=None):
    subject = {'name': 'subject', 'pattern': 'sub-([0-9]+)'}
    if subject_directory is not None:
        subject['directory'] = subject_directory
    return {
        'name': name,
        'entities': [
            subject,
            {'name': 'task', 'pattern': 'task-([a-z]+)'},
            {'name': 'run', 'pattern': 'run-([0-9]+)'},
        ],
    }


@pytest.fixture
def indexed_dir(tmp_path):
    for name in BASE_FILES:
        (tmp_path / name).touch()
    return tmp_path


@pytest.fixture
def layout(indexed_dir):
    return Layout([(str(indexed_dir), [_make_config()])])


def test_get_default_returns_namedtuples_for_all_files(layout):
    result = layout.get()
    assert len(result) == len(BASE_FILES)
    for item in result:
        assert isinstance(item, tuple)
        assert hasattr(item, '_fields')
        assert hasattr(item, 'filename')


def test_get_tuple_exposes_entities_as_attributes(layout, indexed_dir):
    result = layout.get(subject='01', task='motor')
    assert len(result) == 1
    item = result[0]
    assert item.filename == join(str(indexed_dir), 'sub-01_task-motor_bold.txt')
    assert item.subject == '01'
    assert item.task == 'motor'


def test_get_file_returns_all_absolute_paths(layout):
    paths = layout.get(return_type='file')
    assert len(paths) == len(BASE_FILES)
    assert all(isinstance(p, str) and isabs(p) for p in paths)


def test_get_file_results_are_naturally_sorted(layout):
    paths = layout.get(return_type='file', subject='01', task='rest')
    names = [basename(p) for p in paths]
    assert names == [
        'sub-01_task-rest_run-1_bold.nii',
        'sub-01_task-rest_run-2_bold.nii',
        'sub-01_task-rest_run-10_bold.nii',
    ]


def test_entity_filter_requires_exact_match_by_default(layout):
    paths = layout.get(return_type='file', subject='01')
    assert len(paths) == 4
    assert all(basename(p).startswith('sub-01_') for p in paths)
    # '0' must not partially match '01' in exact mode
    assert layout.get(return_type='file', subject='0') == []


def test_numeric_filter_allows_leading_zeros(layout):
    assert len(layout.get(return_type='file', subject=1)) == 4
    assert len(layout.get(return_type='file', subject=2)) == 2


def test_regex_search_argument_enables_partial_matching(layout):
    assert layout.get(return_type='file', task='re') == []
    paths = layout.get(return_type='file', task='re', regex_search=True)
    assert len(paths) == 4
    assert all('task-rest' in basename(p) for p in paths)


def test_layout_level_regex_search_default_is_used(indexed_dir):
    layout = Layout([(str(indexed_dir), [_make_config()])],
                    regex_search=True)
    paths = layout.get(return_type='file', task='re')
    assert len(paths) == 4


def test_none_value_selects_files_missing_entity(layout):
    paths = layout.get(return_type='file', run=None)
    names = sorted(basename(p) for p in paths)
    assert names == sorted([
        'sub-01_task-motor_bold.txt',
        'sub-02_task-motor_bold.txt',
        'README.md',
    ])


def test_unknown_entity_filter_returns_nothing(layout):
    assert layout.get(return_type='file', foo='bar') == []


def test_extensions_string_filters_files(layout):
    paths = layout.get(return_type='file', extensions='txt')
    assert len(paths) == 2
    assert all(p.endswith('.txt') for p in paths)


def test_extensions_list_filters_files(layout):
    paths = layout.get(return_type='file', extensions=['txt', 'md'])
    assert len(paths) == 3


def test_combined_filters_are_intersected(layout):
    paths = layout.get(return_type='file', extensions='nii', subject='02')
    assert [basename(p) for p in paths] == ['sub-02_task-rest_run-1_bold.nii']


def test_domains_filter_restricts_results(tmp_path):
    dir_a = tmp_path / 'a'
    dir_b = tmp_path / 'b'
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / 'sub-01_task-rest_bold.nii').touch()
    (dir_b / 'sub-02_task-motor_bold.nii').touch()

    layout = Layout([
        (str(dir_a), [_make_config('alpha')]),
        (str(dir_b), [_make_config('beta')]),
    ])

    assert len(layout.get(return_type='file')) == 2
    alpha_only = layout.get(return_type='file', domains=['alpha'])
    assert alpha_only == [join(str(dir_a), 'sub-01_task-rest_bold.nii')]
    beta_only = layout.get(return_type='file', domains=['beta'])
    assert beta_only == [join(str(dir_b), 'sub-02_task-motor_bold.nii')]


def test_obj_return_type_returns_file_objects(layout):
    for return_type in ('obj', 'objects'):
        files = layout.get(return_type=return_type, subject='02')
        assert len(files) == 2
        for f in files:
            assert hasattr(f, 'path')
            assert f.entities['subject'] == '02'


def test_id_return_type_requires_target(layout):
    with pytest.raises(ValueError):
        layout.get(return_type='id')


def test_id_return_type_returns_unique_sorted_values(layout):
    assert layout.get(return_type='id', target='run') == ['1', '2', '10']
    assert layout.get(return_type='id', target='subject') == ['01', '02']


def test_id_return_type_respects_filters(layout):
    assert layout.get(return_type='id', target='run', subject='02') == ['1']


def test_dir_return_type_uses_directory_template(tmp_path):
    for sub in ('sub-01', 'sub-02'):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / ('%s_task-rest_bold.nii' % sub)).touch()

    config = _make_config(subject_directory=str(tmp_path) + '/{subject}')
    layout = Layout([(str(tmp_path), [config])])

    dirs = layout.get(return_type='dir', target='subject')
    assert dirs == [str(tmp_path / 'sub-01'), str(tmp_path / 'sub-02')]


def test_dir_return_type_without_template_raises(layout):
    with pytest.raises(ValueError):
        layout.get(return_type='dir', target='subject')


def test_invalid_return_type_raises(layout):
    with pytest.raises(ValueError):
        layout.get(return_type='bogus', target='subject')


def test_absolute_paths_false_returns_paths_relative_to_root(indexed_dir):
    layout = Layout([(str(indexed_dir), [_make_config()])],
                     root=str(indexed_dir), absolute_paths=False)
    paths = layout.get(return_type='file')
    assert 'README.md' in paths
    assert 'sub-01_task-rest_run-1_bold.nii' in paths
    assert not any(isabs(p) for p in paths)


def test_get_with_no_matches_returns_empty_list(layout):
    assert layout.get(return_type='file', subject='99') == []
    assert layout.get(subject='99') == []
