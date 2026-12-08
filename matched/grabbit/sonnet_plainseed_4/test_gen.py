import pytest

from grabbit.core import Layout, File


CONFIG = {
    'name': 'test',
    'entities': [
        {'name': 'subject', 'pattern': 'sub-(\\d+)',
         'directory': '{{root}}/{subject}'},
        {'name': 'run', 'pattern': 'run-(\\d+)', 'dtype': 'int'},
        {'name': 'type', 'pattern': '_(bold|T1w)\\.'},
    ]
}

FILES = [
    'sub-01/sub-01_run-1_bold.nii',
    'sub-01/sub-01_run-2_bold.nii',
    'sub-01/sub-01_run-1_bold.json',
    'sub-02/sub-02_run-1_bold.nii',
    'sub-02/sub-02_T1w.nii',
    'README.txt',
]


@pytest.fixture
def root(tmp_path):
    for f in FILES:
        p = tmp_path / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(u'content')
    return tmp_path


def make_layout(root, **kwargs):
    import copy
    return Layout([(str(root), copy.deepcopy(CONFIG))], root=str(root),
                  **kwargs)


@pytest.fixture
def layout(root):
    return make_layout(root)


def _names(paths):
    return sorted(p.replace('\\', '/').split('/')[-1] for p in paths)


def test_get_no_filters_returns_all_files_as_tuples(layout):
    result = layout.get()
    assert len(result) == len(FILES)
    assert all(hasattr(r, 'filename') for r in result)


def test_get_return_type_file(layout, root):
    result = layout.get(return_type='file')
    assert len(result) == len(FILES)
    assert all(isinstance(r, str) for r in result)
    assert str(root / 'README.txt') in result


def test_get_filter_by_subject(layout):
    result = layout.get(return_type='file', subject='01')
    assert len(result) == 3
    assert all('sub-01' in r for r in result)


def test_get_filter_by_int_entity(layout):
    result = layout.get(return_type='file', run=2)
    assert len(result) == 1
    assert result[0].endswith('sub-01_run-2_bold.nii')


def test_get_int_entity_allows_leading_zeros_in_query(layout):
    assert layout.get(return_type='file', run='1') == \
        layout.get(return_type='file', run=1)
    assert len(layout.get(return_type='file', run=1)) == 3


def test_get_multiple_filters_combined(layout):
    result = layout.get(return_type='file', subject='01', run=1,
                        extensions='nii')
    assert _names(result) == ['sub-01_run-1_bold.nii']


def test_get_list_of_values(layout):
    result = layout.get(return_type='file', subject=['01', '02'], run=[1, 2])
    assert len(result) == 4
    assert not any('T1w' in r for r in result)


def test_get_extensions_string_and_list(layout):
    json_files = layout.get(return_type='file', extensions='json')
    assert _names(json_files) == ['sub-01_run-1_bold.json']
    both = layout.get(return_type='file', extensions=['json', 'txt'])
    assert _names(both) == ['README.txt', 'sub-01_run-1_bold.json']


def test_get_entity_none_selects_files_missing_entity(layout):
    result = layout.get(return_type='file', subject=None)
    assert _names(result) == ['README.txt']


def test_get_exact_match_vs_regex_search(layout):
    assert layout.get(return_type='file', subject='0') == []
    assert len(layout.get(return_type='file', subject='0[12]',
                          regex_search=True)) == 5
    assert layout.get(return_type='file', subject='0[12]') == []


def test_get_regex_search_default_from_layout(root):
    lo = make_layout(root, regex_search=True)
    assert len(lo.get(return_type='file', subject='0[12]')) == 5
    # can be overridden per call
    assert lo.get(return_type='file', subject='0[12]',
                  regex_search=False) == []


def test_get_return_type_id(layout):
    assert layout.get(return_type='id', target='subject') == ['01', '02']
    assert sorted(layout.get(return_type='id', target='type')) == \
        ['T1w', 'bold']


def test_get_id_respects_filters(layout):
    assert layout.get(return_type='id', target='type', subject='02',
                      run=1) == ['bold']


def test_get_return_type_obj(layout):
    result = layout.get(return_type='obj', subject='02')
    assert len(result) == 2
    assert all(isinstance(f, File) for f in result)
    assert all(f.entities['subject'] == '02' for f in result)


def test_get_return_type_dir(layout, root):
    result = layout.get(return_type='dir', target='subject')
    assert result == [str(root / 'sub-01'), str(root / 'sub-02')]


def test_get_tuple_has_entity_attributes(layout):
    result = layout.get(subject='02', type='T1w')
    assert len(result) == 1
    t = result[0]
    assert t.subject == '02'
    assert t.type == 'T1w'
    assert t.filename.endswith('sub-02_T1w.nii')
    assert not hasattr(t, 'run')


def test_get_invalid_arguments_raise(layout):
    with pytest.raises(ValueError):
        layout.get(return_type='id')  # no target
    with pytest.raises(ValueError):
        layout.get(return_type='dir')  # no target
    with pytest.raises(ValueError):
        layout.get(return_type='bogus', target='subject')
    with pytest.raises(ValueError):
        # 'run' has no directory template
        layout.get(return_type='dir', target='run')


def test_get_domains_filter(layout):
    assert len(layout.get(return_type='file', domains='test')) == len(FILES)
    assert layout.get(return_type='file', domains=['nonexistent']) == []


def test_get_relative_paths_when_absolute_paths_false(root):
    lo = make_layout(root, absolute_paths=False)
    result = lo.get(return_type='file', subject='01', run=2)
    assert [r.replace('\\', '/') for r in result] == \
        ['sub-01/sub-01_run-2_bold.nii']
    # original indexed files are not modified
    assert all(p.startswith(str(root)) for p in lo.files)


def test_get_dynamic_getter(root):
    lo = make_layout(root, dynamic_getters=True)
    assert lo.get_subjects() == ['01', '02']
    assert lo.get_subjects(type='T1w') == ['02']
