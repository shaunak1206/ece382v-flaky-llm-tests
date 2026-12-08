import os

import pytest

from grabbit.core import File, Layout


SUBJECT = {'name': 'subject', 'pattern': r'sub-([a-zA-Z0-9]+)'}
TASK = {'name': 'task', 'pattern': r'task-([a-zA-Z0-9]+)'}
RUN = {'name': 'run', 'pattern': r'run-([0-9]+)', 'dtype': 'int'}


def _subject_with_dir():
    return dict(SUBJECT, directory='{{root}}/{subject}')


def _config(entities, name='bids'):
    return {'name': name, 'entities': [dict(e) for e in entities]}


def _touch(root, rel_paths):
    for rel in rel_paths:
        full = os.path.join(str(root), rel)
        parent = os.path.dirname(full)
        if not os.path.isdir(parent):
            os.makedirs(parent)
        with open(full, 'w') as f:
            f.write('')


def _p(root, rel):
    return os.path.join(str(root), rel)


def _layout(root, rel_paths, entities=(SUBJECT, TASK), **kwargs):
    _touch(root, rel_paths)
    return Layout([(str(root), _config(entities))], root=str(root), **kwargs)


def test_get_default_returns_named_tuples(tmp_path):
    layout = _layout(tmp_path, ['sub-01_task-rest_bold.nii'])
    results = layout.get()
    assert len(results) == 1
    r = results[0]
    assert r.filename == _p(tmp_path, 'sub-01_task-rest_bold.nii')
    assert r.subject == '01'
    assert r.task == 'rest'


def test_get_file_returns_naturally_sorted_paths(tmp_path):
    names = ['sub-10_task-rest_bold.nii',
             'sub-2_task-rest_bold.nii',
             'sub-1_task-rest_bold.nii']
    layout = _layout(tmp_path, names)
    result = layout.get(return_type='file')
    assert result == [_p(tmp_path, n) for n in
                      ['sub-1_task-rest_bold.nii',
                       'sub-2_task-rest_bold.nii',
                       'sub-10_task-rest_bold.nii']]


def test_get_obj_returns_file_objects(tmp_path):
    layout = _layout(tmp_path, ['sub-01_task-rest_bold.nii'])
    for rtype in ('obj', 'objects'):
        result = layout.get(return_type=rtype)
        assert len(result) == 1
        assert isinstance(result[0], File)
        assert result[0].path == _p(tmp_path, 'sub-01_task-rest_bold.nii')
        assert result[0].entities == {'subject': '01', 'task': 'rest'}


def test_get_id_returns_unique_sorted_values(tmp_path):
    layout = _layout(tmp_path, [
        'sub-01_task-rest_bold.nii',
        'sub-01_task-rest_events.tsv',
        'sub-02_task-rest_bold.nii',
    ])
    assert layout.get(return_type='id', target='subject') == ['01', '02']


def test_get_id_respects_filters(tmp_path):
    layout = _layout(tmp_path, [
        'sub-01_task-rest_bold.nii',
        'sub-02_task-nback_bold.nii',
        'sub-03_task-rest_bold.nii',
    ])
    result = layout.get(return_type='id', target='subject', task='rest')
    assert result == ['01', '03']


def test_get_id_without_target_raises(tmp_path):
    layout = _layout(tmp_path, ['sub-01_task-rest_bold.nii'])
    with pytest.raises(ValueError, match='valid target entity'):
        layout.get(return_type='id')


def test_get_invalid_return_type_raises(tmp_path):
    layout = _layout(tmp_path, ['sub-01_task-rest_bold.nii'])
    with pytest.raises(ValueError, match='Invalid return_type'):
        layout.get(return_type='bogus', target='subject')


def test_get_dir_returns_matching_directories(tmp_path):
    layout = _layout(tmp_path, [
        'sub-01/sub-01_task-rest_bold.nii',
        'sub-02/sub-02_task-rest_bold.nii',
    ], entities=(_subject_with_dir(), TASK))
    result = layout.get(return_type='dir', target='subject')
    assert result == [_p(tmp_path, 'sub-01'), _p(tmp_path, 'sub-02')]


def test_get_dir_without_directory_template_raises(tmp_path):
    layout = _layout(tmp_path, ['sub-01_task-rest_bold.nii'])
    with pytest.raises(ValueError, match='no directory template'):
        layout.get(return_type='dir', target='subject')


def test_get_filters_by_single_value(tmp_path):
    layout = _layout(tmp_path, [
        'sub-01_task-rest_bold.nii',
        'sub-02_task-rest_bold.nii',
    ])
    result = layout.get(return_type='file', subject='02')
    assert result == [_p(tmp_path, 'sub-02_task-rest_bold.nii')]


def test_get_filters_by_list_of_values(tmp_path):
    layout = _layout(tmp_path, [
        'sub-01_task-rest_bold.nii',
        'sub-02_task-rest_bold.nii',
        'sub-03_task-rest_bold.nii',
    ])
    result = layout.get(return_type='file', subject=['01', '03'])
    assert result == [_p(tmp_path, 'sub-01_task-rest_bold.nii'),
                      _p(tmp_path, 'sub-03_task-rest_bold.nii')]


def test_get_requires_all_filters_to_match(tmp_path):
    layout = _layout(tmp_path, [
        'sub-01_task-rest_bold.nii',
        'sub-01_task-nback_bold.nii',
        'sub-02_task-rest_bold.nii',
    ])
    result = layout.get(return_type='file', subject='01', task='rest')
    assert result == [_p(tmp_path, 'sub-01_task-rest_bold.nii')]


def test_get_none_value_selects_files_missing_entity(tmp_path):
    layout = _layout(tmp_path, [
        'sub-01_task-rest_bold.nii',
        'sub-02_bold.nii',
    ])
    result = layout.get(return_type='file', task=None)
    assert result == [_p(tmp_path, 'sub-02_bold.nii')]


def test_get_unknown_entity_filter_returns_nothing(tmp_path):
    layout = _layout(tmp_path, ['sub-01_task-rest_bold.nii'])
    assert layout.get(return_type='file', session='1') == []


def test_get_exact_match_by_default(tmp_path):
    layout = _layout(tmp_path, ['sub-01_task-rest_bold.nii'])
    assert layout.get(return_type='file', subject='1') == []
    assert len(layout.get(return_type='file', subject='01')) == 1


def test_get_regex_search_per_call_override(tmp_path):
    layout = _layout(tmp_path, ['sub-01_task-rest_bold.nii'])
    assert layout.get(return_type='file', task='es') == []
    result = layout.get(return_type='file', task='es', regex_search=True)
    assert len(result) == 1


def test_layout_regex_search_default_is_used(tmp_path):
    layout = _layout(tmp_path, ['sub-01_task-rest_bold.nii'],
                     regex_search=True)
    assert len(layout.get(return_type='file', task='es')) == 1


def test_get_extensions_filters_by_extension(tmp_path):
    layout = _layout(tmp_path, [
        'sub-01_task-rest_bold.nii',
        'sub-01_task-rest_events.tsv',
        'sub-01_task-rest_bold.json',
    ])
    assert layout.get(return_type='file', extensions='tsv') == [
        _p(tmp_path, 'sub-01_task-rest_events.tsv')]
    result = layout.get(return_type='file', extensions=['nii', 'json'])
    assert result == [_p(tmp_path, 'sub-01_task-rest_bold.json'),
                      _p(tmp_path, 'sub-01_task-rest_bold.nii')]


def test_get_extensions_no_match_returns_empty(tmp_path):
    layout = _layout(tmp_path, ['sub-01_task-rest_bold.nii'])
    assert layout.get(return_type='file', extensions='csv') == []


def test_get_domains_restricts_results(tmp_path):
    _touch(tmp_path, ['a/sub-01_bold.nii', 'b/sub-02_bold.nii'])
    dir_a = os.path.join(str(tmp_path), 'a')
    dir_b = os.path.join(str(tmp_path), 'b')
    layout = Layout([(dir_a, _config([SUBJECT], name='alpha')),
                     (dir_b, _config([SUBJECT], name='beta'))],
                    root=str(tmp_path))
    assert layout.get(return_type='file', domains=['alpha']) == [
        os.path.join(dir_a, 'sub-01_bold.nii')]
    assert layout.get(return_type='file', domains='beta') == [
        os.path.join(dir_b, 'sub-02_bold.nii')]
    assert len(layout.get(return_type='file')) == 2


def test_get_relative_paths_when_absolute_paths_disabled(tmp_path):
    layout = _layout(tmp_path, ['sub-01_task-rest_bold.nii'],
                     absolute_paths=False)
    assert layout.get(return_type='file') == ['sub-01_task-rest_bold.nii']


def test_get_int_dtype_entity_matches_and_converts(tmp_path):
    layout = _layout(tmp_path, [
        'sub-01_run-01_bold.nii',
        'sub-01_run-02_bold.nii',
        'sub-01_run-10_bold.nii',
    ], entities=(SUBJECT, RUN))
    results = layout.get(run=2)
    assert len(results) == 1
    assert results[0].run == 2
    assert isinstance(results[0].run, int)
    assert results[0].filename == _p(tmp_path, 'sub-01_run-02_bold.nii')


def test_get_on_empty_layout_returns_empty(tmp_path):
    layout = _layout(tmp_path, [])
    assert layout.get() == []
    assert layout.get(return_type='file') == []
    assert layout.get(return_type='id', target='subject') == []
