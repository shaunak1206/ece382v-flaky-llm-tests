import os

import pytest

from grabbit.core import Layout, File


CONFIG = {
    'name': 'test',
    'entities': [
        {'name': 'subject', 'pattern': r'sub-(\d+)', 'dtype': 'str',
         'directory': '{{root}}/{subject}'},
        {'name': 'run', 'pattern': r'run-(\d+)', 'dtype': 'int'},
        {'name': 'suffix', 'pattern': r'_(T1w|bold)\.'},
    ]
}

FILES = [
    'sub-01/sub-01_run-1_T1w.nii',
    'sub-01/sub-01_run-2_bold.nii',
    'sub-02/sub-02_run-1_T1w.nii',
    'sub-02/sub-02_run-1_bold.json',
]


def _make_tree(root):
    for rel in FILES:
        full = os.path.join(str(root), *rel.split('/'))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, 'w') as f:
            f.write('data')


@pytest.fixture
def tree(tmp_path):
    _make_tree(tmp_path)
    return tmp_path


@pytest.fixture
def layout(tree):
    return Layout([(str(tree), [CONFIG])], root=str(tree))


def test_get_default_returns_namedtuples(layout):
    result = layout.get()
    assert len(result) == 4
    for r in result:
        assert hasattr(r, 'filename')
        assert hasattr(r, 'subject')
        assert hasattr(r, 'run')
        assert hasattr(r, 'suffix')
    names = [os.path.basename(r.filename) for r in result]
    assert names == sorted(names)


def test_get_file_return_type(layout, tree):
    result = layout.get(return_type='file')
    assert len(result) == 4
    assert all(isinstance(r, str) for r in result)
    assert all(os.path.isabs(r) for r in result)
    expected = {os.path.join(str(tree), *rel.split('/')) for rel in FILES}
    assert set(result) == expected


def test_filter_by_string_entity(layout):
    result = layout.get(return_type='file', subject='01')
    assert len(result) == 2
    assert all('sub-01' in os.path.basename(r) for r in result)


def test_filter_by_int_entity(layout):
    result = layout.get(return_type='file', run=1)
    assert len(result) == 3
    result = layout.get(return_type='file', run=2)
    assert len(result) == 1


def test_filter_with_list_of_values(layout):
    assert len(layout.get(return_type='file', run=[1, 2])) == 4
    assert len(layout.get(return_type='file', subject=['01', '02'])) == 4
    assert len(layout.get(return_type='file', subject=['01', '99'])) == 2


def test_multiple_filters_combined(layout):
    result = layout.get(return_type='file', subject='02', suffix='bold',
                        run=1)
    assert len(result) == 1
    assert result[0].endswith('sub-02_run-1_bold.json')


def test_extensions_filter(layout):
    json_files = layout.get(return_type='file', extensions='.json')
    assert len(json_files) == 1
    assert json_files[0].endswith('.json')
    nii_files = layout.get(return_type='file', extensions=['nii'])
    assert len(nii_files) == 3
    both = layout.get(return_type='file', extensions=['nii', 'json'])
    assert len(both) == 4


def test_return_type_id(layout):
    assert layout.get(return_type='id', target='subject') == ['01', '02']
    assert layout.get(return_type='id', target='run') == [1, 2]


def test_return_type_id_with_filter(layout):
    result = layout.get(return_type='id', target='run', subject='01')
    assert result == [1, 2]


def test_id_without_target_raises(layout):
    with pytest.raises(ValueError):
        layout.get(return_type='id')


def test_invalid_return_type_raises(layout):
    with pytest.raises(ValueError):
        layout.get(return_type='bogus', target='subject')


def test_return_type_obj(layout):
    result = layout.get(return_type='obj')
    assert len(result) == 4
    assert all(isinstance(r, File) for r in result)
    result2 = layout.get(return_type='objects', subject='02')
    assert len(result2) == 2
    assert all(r.entities['subject'] == '02' for r in result2)


def test_regex_search_override(layout):
    assert layout.get(return_type='file', subject='0[12]') == []
    result = layout.get(return_type='file', subject='0[12]',
                        regex_search=True)
    assert len(result) == 4


def test_regex_search_instance_default(tree):
    lay = Layout([(str(tree), [CONFIG])], root=str(tree), regex_search=True)
    assert len(lay.get(return_type='file', subject='0[12]')) == 4
    # explicit override back to exact matching
    assert lay.get(return_type='file', subject='0[12]',
                   regex_search=False) == []


def test_unmatched_filters_return_empty(layout):
    assert layout.get(return_type='file', subject='99') == []
    assert layout.get(return_type='file', nonexistent='x') == []
    assert layout.get(return_type='file', run=None) == []
    assert layout.get(subject='99') == []


def test_domains_filter(layout):
    assert len(layout.get(return_type='file', domains='test')) == 4
    assert len(layout.get(return_type='file', domains=['test'])) == 4
    assert layout.get(return_type='file', domains='other') == []


def test_relative_paths_when_not_absolute(tree):
    lay = Layout([(str(tree), [CONFIG])], root=str(tree),
                 absolute_paths=False)
    result = lay.get(return_type='file')
    assert len(result) == 4
    expected = sorted(os.path.join(*rel.split('/')) for rel in FILES)
    assert sorted(result) == expected
    assert not any(os.path.isabs(r) for r in result)


def test_return_type_dir(layout, tree):
    result = layout.get(return_type='dir', target='subject')
    expected = {os.path.join(str(tree), 'sub-01'),
                os.path.join(str(tree), 'sub-02')}
    assert set(result) == expected
    assert len(result) == 2


def test_dir_without_template_raises(layout):
    with pytest.raises(ValueError):
        layout.get(return_type='dir', target='run')


def test_dynamic_getters_use_get(tree):
    lay = Layout([(str(tree), [CONFIG])], root=str(tree),
                 dynamic_getters=True)
    assert lay.get_subjects() == ['01', '02']
    assert lay.get_runs() == [1, 2]
