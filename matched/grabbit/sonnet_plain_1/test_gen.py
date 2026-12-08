import os

import pytest

from grabbit import Layout


CONFIG = {
    'name': 'test',
    'entities': [
        {'name': 'subject', 'pattern': r'sub-(\d+)', 'directory': '{subject}'},
        {'name': 'run', 'pattern': r'run-(\d+)', 'dtype': 'int'},
        {'name': 'type', 'pattern': r'_([a-z]+)\.[a-z]+$'},
    ]
}

FILES = [
    'sub-01/sub-01_run-1_bold.nii',
    'sub-01/sub-01_run-2_bold.nii',
    'sub-02/sub-02_run-1_bold.nii',
    'sub-02/sub-02_run-1_events.tsv',
    'sub-03/sub-03_anat.nii',
]


def _make_tree(root):
    for rel in FILES:
        full = os.path.join(str(root), rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, 'w') as f:
            f.write('data')


@pytest.fixture
def layout(tmp_path):
    _make_tree(tmp_path)
    return Layout([(str(tmp_path), CONFIG)], root=str(tmp_path))


def _names(paths):
    return sorted(os.path.basename(p) for p in paths)


def test_get_default_returns_all_files_as_tuples(layout):
    result = layout.get()
    assert len(result) == 5
    assert all(hasattr(r, 'filename') for r in result)
    names = [r.filename for r in result]
    assert names == sorted(names)


def test_get_tuple_has_entity_attributes(layout):
    result = layout.get(subject='01', run=2)
    assert len(result) == 1
    r = result[0]
    assert r.subject == '01'
    assert r.run == 2
    assert r.type == 'bold'
    assert r.filename.endswith('sub-01_run-2_bold.nii')


def test_get_file_return_type(layout):
    result = layout.get(return_type='file')
    assert len(result) == 5
    assert all(os.path.isabs(p) for p in result)
    assert _names(result) == sorted(os.path.basename(f) for f in FILES)


def test_get_obj_return_type(layout):
    result = layout.get(return_type='obj', subject='03')
    assert len(result) == 1
    assert result[0].path.endswith('sub-03_anat.nii')
    assert result[0].entities['type'] == 'anat'


def test_filter_by_single_entity_value(layout):
    result = layout.get(return_type='file', subject='01')
    assert _names(result) == ['sub-01_run-1_bold.nii',
                              'sub-01_run-2_bold.nii']


def test_filter_by_list_of_values(layout):
    result = layout.get(return_type='file', subject=['01', '02'])
    assert len(result) == 4


def test_filter_with_int_allows_leading_zeros(layout):
    result = layout.get(return_type='file', subject=1)
    assert len(result) == 2
    result = layout.get(return_type='file', run=1)
    assert len(result) == 3


def test_filter_multiple_entities(layout):
    result = layout.get(return_type='file', subject='02', run=1,
                        type='events')
    assert _names(result) == ['sub-02_run-1_events.tsv']


def test_filter_by_extension(layout):
    assert _names(layout.get(return_type='file', extensions='tsv')) == \
        ['sub-02_run-1_events.tsv']
    assert len(layout.get(return_type='file',
                          extensions=['tsv', 'nii'])) == 5


def test_regex_search_behaviour(layout):
    assert layout.get(return_type='file', subject='0[12]') == []
    result = layout.get(return_type='file', subject='0[12]',
                        regex_search=True)
    assert len(result) == 4


def test_regex_search_instance_default(tmp_path):
    _make_tree(tmp_path)
    lay = Layout([(str(tmp_path), CONFIG)], root=str(tmp_path),
                 regex_search=True)
    assert len(lay.get(return_type='file', subject='0[12]')) == 4
    # Can be overridden per call
    assert lay.get(return_type='file', subject='0[12]',
                   regex_search=False) == []


def test_none_value_selects_files_missing_entity(layout):
    result = layout.get(return_type='file', run=None)
    assert _names(result) == ['sub-03_anat.nii']


def test_unknown_entity_filter_returns_empty(layout):
    assert layout.get(return_type='file', nonexistent='x') == []


def test_domains_filter(layout):
    assert len(layout.get(return_type='file', domains='test')) == 5
    assert layout.get(return_type='file', domains='other') == []


def test_return_id_for_target(layout):
    assert layout.get(return_type='id', target='subject') == \
        ['01', '02', '03']
    assert layout.get(return_type='id', target='subject', run=2) == ['01']


def test_return_id_without_target_raises(layout):
    with pytest.raises(ValueError):
        layout.get(return_type='id')


def test_invalid_return_type_raises(layout):
    with pytest.raises(ValueError):
        layout.get(return_type='bogus', target='subject')


def test_return_dir(layout):
    dirs = layout.get(return_type='dir', target='subject')
    assert sorted(os.path.basename(d) for d in dirs) == \
        ['sub-01', 'sub-02', 'sub-03']


def test_return_dir_without_template_raises(layout):
    with pytest.raises(ValueError):
        layout.get(return_type='dir', target='run')


def test_relative_paths_when_absolute_paths_false(tmp_path):
    _make_tree(tmp_path)
    lay = Layout([(str(tmp_path), CONFIG)], root=str(tmp_path),
                 absolute_paths=False)
    result = lay.get(return_type='file', subject='03')
    assert result == [os.path.join('sub-03', 'sub-03_anat.nii')]


def test_dynamic_getters(tmp_path):
    _make_tree(tmp_path)
    lay = Layout([(str(tmp_path), CONFIG)], root=str(tmp_path),
                 dynamic_getters=True)
    assert lay.get_subjects() == ['01', '02', '03']
    assert lay.get_subjects(run=2) == ['01']
