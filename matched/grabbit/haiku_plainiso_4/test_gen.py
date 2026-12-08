import os
from grabbit.core import File, Layout


def _config(name='test'):
    return {
        'name': name,
        'entities': [
            {'name': 'subject', 'pattern': r'sub-([0-9]+)',
             'directory': '{{root}}/sub-{subject}'},
            {'name': 'task', 'pattern': r'task-([a-zA-Z0-9]+)'},
        ],
    }


FILES = [
    'sub-01/sub-01_task-rest_bold.nii.gz',
    'sub-01/sub-01_T1w.nii.gz',
    'sub-02/sub-02_task-motor_bold.nii.gz',
    'sub-02/notes.txt',
    'readme.txt',
]


def _touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write('')


def _p(root, rel):
    return os.path.join(str(root), *rel.split('/'))


def _make_dataset(root):
    for rel in FILES:
        _touch(_p(root, rel))
    return root


def _make_layout(root, **kwargs):
    return Layout([(str(root), _config())], root=str(root), **kwargs)


def test_get_file_returns_all_indexed_files(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root)
    result = layout.get(return_type='file')
    assert sorted(result) == sorted(_p(root, rel) for rel in FILES)


def test_get_default_return_type_is_tuple(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root)
    result = layout.get()
    assert len(result) == len(FILES)
    for r in result:
        assert hasattr(r, 'filename')


def test_tuple_exposes_entity_attributes(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root)
    results = layout.get(subject='02')
    assert len(results) == 2
    for r in results:
        assert r.subject == '02'
    names = {r.filename for r in results}
    assert names == {_p(root, 'sub-02/notes.txt'),
                     _p(root, 'sub-02/sub-02_task-motor_bold.nii.gz')}


def test_filter_by_entity_exact_match(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root)
    result = layout.get(return_type='file', subject='01')
    assert sorted(result) == sorted([
        _p(root, 'sub-01/sub-01_task-rest_bold.nii.gz'),
        _p(root, 'sub-01/sub-01_T1w.nii.gz'),
    ])


def test_default_exact_match_rejects_partial_value(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root, regex_search=False)
    assert layout.get(return_type='file', subject='1') == []


def test_layout_regex_search_allows_substring_match(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root, regex_search=True)
    result = layout.get(return_type='file', subject='1')
    assert sorted(result) == sorted([
        _p(root, 'sub-01/sub-01_task-rest_bold.nii.gz'),
        _p(root, 'sub-01/sub-01_T1w.nii.gz'),
    ])


def test_per_call_regex_search_overrides_instance_default(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root, regex_search=False)
    assert len(layout.get(return_type='file', subject='1',
                          regex_search=True)) == 2
    assert layout.get(return_type='file', subject='1',
                      regex_search=False) == []


def test_integer_filter_allows_leading_zeros(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root)
    result = layout.get(return_type='file', subject=1)
    assert len(result) == 2
    assert all('sub-01' in r for r in result)


def test_list_filter_matches_any_value(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root)
    result = layout.get(return_type='file', subject=['01', '02'])
    # Four files carry a subject entity; readme.txt does not.
    assert len(result) == 4
    assert _p(root, 'readme.txt') not in result


def test_none_filter_selects_files_missing_entity(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root)
    result = layout.get(return_type='file', task=None)
    assert sorted(result) == sorted([
        _p(root, 'sub-01/sub-01_T1w.nii.gz'),
        _p(root, 'sub-02/notes.txt'),
        _p(root, 'readme.txt'),
    ])


def test_extensions_filter_with_string(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root)
    result = layout.get(return_type='file', extensions='txt')
    assert sorted(result) == sorted([
        _p(root, 'sub-02/notes.txt'),
        _p(root, 'readme.txt'),
    ])


def test_extensions_filter_with_list(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root)
    result = layout.get(return_type='file', extensions=['nii.gz'])
    assert len(result) == 3
    assert all(r.endswith('.nii.gz') for r in result)


def test_combined_filters_intersect(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root)
    result = layout.get(return_type='file', subject='01', task='rest',
                        extensions='gz')
    assert result == [_p(root, 'sub-01/sub-01_task-rest_bold.nii.gz')]


def test_domain_filter_restricts_to_named_domains(tmp_path):
    a = tmp_path / 'a'
    b = tmp_path / 'b'
    _touch(str(a / 'one.txt'))
    _touch(str(b / 'two.txt'))
    layout = Layout([(str(a), _config('alpha')), (str(b), _config('beta'))],
                    root=str(tmp_path))
    assert layout.get(return_type='file', domains=['alpha']) == \
        [os.path.join(str(a), 'one.txt')]
    assert layout.get(return_type='file', domains='beta') == \
        [os.path.join(str(b), 'two.txt')]


def test_obj_return_type_returns_file_objects(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root)
    for rtype in ('obj', 'objects'):
        result = layout.get(return_type=rtype, subject='02')
        assert len(result) == 2
        for f in result:
            assert isinstance(f, File)
            assert f.entities['subject'] == '02'


def test_id_return_type_gives_unique_sorted_values(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root)
    assert layout.get(return_type='id', target='subject') == ['01', '02']
    assert layout.get(return_type='id', target='task') == ['motor', 'rest']


def test_id_return_type_uses_natural_sort(tmp_path):
    base = tmp_path / 'natural'
    for n in ('10', '2', '1'):
        _touch(str(base / ('sub-%s' % n) / ('sub-%s_T1w.nii.gz' % n)))
    layout = Layout([(str(base), _config())], root=str(base))
    assert layout.get(return_type='id', target='subject') == ['1', '2', '10']


def test_id_return_type_requires_target(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root)
    try:
        layout.get(return_type='id')
    except ValueError:
        pass
    else:
        raise AssertionError('ValueError not raised')


def test_dir_return_type_returns_matching_directories(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root)
    result = layout.get(return_type='dir', target='subject')
    assert result == [os.path.join(str(root), 'sub-01'),
                      os.path.join(str(root), 'sub-02')]


def test_dir_return_type_without_template_raises(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root)
    try:
        layout.get(return_type='dir', target='task')
    except ValueError:
        pass
    else:
        raise AssertionError('ValueError not raised')


def test_invalid_return_type_raises(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root)
    try:
        layout.get(return_type='bogus', target='subject')
    except ValueError:
        pass
    else:
        raise AssertionError('ValueError not raised')


def test_relative_paths_when_absolute_paths_disabled(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root, absolute_paths=False)
    result = layout.get(return_type='file', subject='02')
    assert sorted(result) == sorted([
        os.path.join('sub-02', 'notes.txt'),
        os.path.join('sub-02', 'sub-02_task-motor_bold.nii.gz'),
    ])
    # Underlying index keeps absolute paths.
    assert all(os.path.isabs(f.path) for f in layout.get(return_type='obj'))


def test_no_matches_returns_empty_results(tmp_path):
    root = _make_dataset(tmp_path)
    layout = _make_layout(root)
    assert layout.get(return_type='file', subject='99') == []
    assert layout.get(return_type='tuple', subject='99') == []
    assert layout.get(return_type='file', undefined_entity='x') == []
