import os
import pytest

from grabbit.core import Layout, File


CONFIG = {
    'name': 'test',
    'entities': [
        {'name': 'subject', 'pattern': 'sub-(\\d+)',
         'directory': '{{root}}/{subject}'},
        {'name': 'run', 'pattern': 'run-(\\d+)', 'dtype': 'int'},
        {'name': 'type', 'pattern': '_(bold|T1w|events)\\.'},
    ]
}

FILES = [
    'sub-01/sub-01_run-1_bold.nii.gz',
    'sub-01/sub-01_run-2_bold.nii.gz',
    'sub-01/sub-01_T1w.nii.gz',
    'sub-01/sub-01_events.tsv',
    'sub-02/sub-02_run-1_bold.nii.gz',
    'sub-02/sub-02_T1w.nii.gz',
]


@pytest.fixture
def root(tmp_path):
    for rel in FILES:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(u'')
    return str(tmp_path)


def make_layout(root, **kwargs):
    return Layout([(root, [dict(CONFIG)])], root=root, **kwargs)


@pytest.fixture
def layout(root):
    return make_layout(root)


def test_get_default_returns_namedtuples_for_all_files(layout):
    result = layout.get()
    assert len(result) == len(FILES)
    for r in result:
        assert hasattr(r, 'filename')
        assert hasattr(r, 'subject')
        assert hasattr(r, 'type')
    names = [r.filename for r in result]
    assert names == sorted(names)


def test_get_tuple_values_and_dtype(layout):
    result = layout.get(subject='01', run=2)
    assert len(result) == 1
    assert result[0].run == 2
    assert isinstance(result[0].run, int)
    assert result[0].subject == '01'
    assert result[0].type == 'bold'


def test_get_file_return_type(layout, root):
    result = layout.get(return_type='file')
    assert len(result) == len(FILES)
    assert all(isinstance(r, str) for r in result)
    assert all(os.path.isabs(r) for r in result)
    expected = sorted(os.path.join(root, f) for f in FILES)
    assert sorted(result) == expected


def test_get_obj_return_type(layout):
    result = layout.get(return_type='obj', subject='02')
    assert len(result) == 2
    assert all(isinstance(r, File) for r in result)
    assert all(r.entities['subject'] == '02' for r in result)


def test_filter_by_entity_value(layout):
    result = layout.get(return_type='file', subject='02')
    assert len(result) == 2
    assert all('sub-02' in os.path.basename(r) for r in result)


def test_filter_by_int_matches_zero_padded_value(layout):
    result = layout.get(return_type='file', subject=1)
    assert len(result) == 4
    assert all('sub-01' in os.path.basename(r) for r in result)


def test_filter_with_list_of_values(layout):
    result = layout.get(return_type='file', type=['T1w', 'events'])
    assert len(result) == 3
    assert not any('bold' in r for r in result)


def test_filter_with_multiple_entities(layout):
    result = layout.get(return_type='file', subject='01', type='bold', run=1)
    assert len(result) == 1
    assert result[0].endswith('sub-01_run-1_bold.nii.gz')


def test_filter_none_selects_files_missing_entity(layout):
    result = layout.get(return_type='file', run=None)
    assert len(result) == 3
    assert all('run-' not in os.path.basename(r) for r in result)


def test_no_match_returns_empty_list(layout):
    assert layout.get(subject='99') == []
    assert layout.get(return_type='file', type='nonexistent') == []


def test_extensions_filter(layout):
    tsv = layout.get(return_type='file', extensions='tsv')
    assert len(tsv) == 1
    assert tsv[0].endswith('.tsv')
    niis = layout.get(return_type='file', extensions=['nii.gz'])
    assert len(niis) == 5
    both = layout.get(return_type='file', extensions=['nii.gz', 'tsv'])
    assert len(both) == 6


def test_regex_search_override(layout):
    assert layout.get(return_type='file', subject='0[12]') == []
    result = layout.get(return_type='file', subject='0[12]',
                        regex_search=True)
    assert len(result) == len(FILES)


def test_regex_search_layout_default(root):
    lay = make_layout(root, regex_search=True)
    assert len(lay.get(return_type='file', subject='0[12]')) == len(FILES)
    # can be overridden per call
    assert lay.get(return_type='file', subject='0[12]',
                   regex_search=False) == []


def test_domains_filter(layout):
    assert len(layout.get(return_type='file', domains='test')) == len(FILES)
    assert layout.get(return_type='file', domains=['other']) == []


def test_return_type_id(layout):
    assert layout.get(return_type='id', target='subject') == ['01', '02']
    assert layout.get(return_type='id', target='run') == [1, 2]
    assert layout.get(return_type='id', target='type',
                      subject='02') == ['T1w', 'bold']


def test_id_without_target_raises(layout):
    with pytest.raises(ValueError):
        layout.get(return_type='id')


def test_invalid_return_type_raises(layout):
    with pytest.raises(ValueError):
        layout.get(return_type='bogus', target='subject')


def test_return_type_dir(layout, root):
    result = layout.get(return_type='dir', target='subject')
    assert result == [os.path.join(root, 'sub-01'),
                      os.path.join(root, 'sub-02')]


def test_dir_without_template_raises(layout):
    with pytest.raises(ValueError):
        layout.get(return_type='dir', target='run')


def test_relative_paths_when_absolute_paths_false(root):
    lay = make_layout(root, absolute_paths=False)
    result = lay.get(return_type='file', subject='02')
    assert sorted(result) == [
        os.path.join('sub-02', 'sub-02_T1w.nii.gz'),
        os.path.join('sub-02', 'sub-02_run-1_bold.nii.gz'),
    ]
    assert not any(os.path.isabs(r) for r in result)


def test_dynamic_getters_use_get(root):
    lay = make_layout(root, dynamic_getters=True)
    assert lay.get_subjects() == ['01', '02']
    assert lay.get_runs() == [1, 2]
