import os

import pytest

from grabbit.core import File, Layout

SUBJECT = {'name': 'subject', 'pattern': r'sub-([0-9]+)'}
RUN = {'name': 'run', 'pattern': r'run-([0-9]+)'}

TREE = [
    'sub-01/sub-01_run-2_bold.nii.gz',
    'sub-01/sub-01_run-10_bold.nii.gz',
    'sub-01/sub-01_T1w.json',
    'sub-02/sub-02_run-1_bold.nii.gz',
    'participants.tsv',
]


def make_tree(root, relpaths):
    for rel in relpaths:
        path = os.path.join(str(root), rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as fh:
            fh.write('')
    return str(root)


def make_layout(root, **kwargs):
    cfg = {'name': 'bids', 'entities': [SUBJECT, RUN]}
    return Layout([(root, cfg)], root=root, **kwargs)


@pytest.fixture
def bids_root(tmp_path):
    return make_tree(tmp_path, TREE)


def test_get_file_returns_absolute_paths_naturally_sorted(bids_root):
    layout = make_layout(bids_root)
    result = layout.get(return_type='file', extensions='.nii.gz')
    assert result == [
        os.path.join(bids_root, 'sub-01', 'sub-01_run-2_bold.nii.gz'),
        os.path.join(bids_root, 'sub-01', 'sub-01_run-10_bold.nii.gz'),
        os.path.join(bids_root, 'sub-02', 'sub-02_run-1_bold.nii.gz'),
    ]


def test_get_defaults_to_tuple_return_type(bids_root):
    layout = make_layout(bids_root)
    results = layout.get(subject='01')
    assert len(results) == 3
    for r in results:
        assert hasattr(r, 'filename')
        assert hasattr(r, 'subject')
        assert r.subject == '01'


def test_tuple_results_sorted_by_filename(bids_root):
    layout = make_layout(bids_root)
    results = layout.get(subject='01', extensions='.nii.gz')
    names = [os.path.basename(r.filename) for r in results]
    assert names == ['sub-01_run-2_bold.nii.gz', 'sub-01_run-10_bold.nii.gz']


def test_entity_filter_exact_match(bids_root):
    layout = make_layout(bids_root)
    results = layout.get(return_type='file', subject='02')
    assert results == [os.path.join(bids_root, 'sub-02',
                                    'sub-02_run-1_bold.nii.gz')]


def test_entity_filter_with_list_of_values(bids_root):
    layout = make_layout(bids_root)
    results = layout.get(return_type='file', subject=['01', '02'])
    assert len(results) == 4


def test_entity_filter_no_match_returns_empty_list(bids_root):
    layout = make_layout(bids_root)
    assert layout.get(subject='99') == []


def test_regex_search_false_requires_full_match(bids_root):
    layout = make_layout(bids_root, regex_search=False)
    assert layout.get(subject='0') == []


def test_regex_search_per_call_override_matches_substring(bids_root):
    layout = make_layout(bids_root, regex_search=False)
    results = layout.get(return_type='file', subject='0', regex_search=True)
    assert len(results) == 4


def test_layout_level_regex_search_default_is_used(bids_root):
    layout = make_layout(bids_root, regex_search=True)
    results = layout.get(return_type='file', subject='0')
    assert len(results) == 4


def test_integer_filter_matches_zero_padded_value(bids_root):
    layout = make_layout(bids_root)
    results = layout.get(return_type='file', subject=1)
    assert len(results) == 3
    assert all('sub-01' in r for r in results)


def test_extensions_filter_with_string(bids_root):
    layout = make_layout(bids_root)
    results = layout.get(return_type='file', extensions='.json')
    assert [os.path.basename(r) for r in results] == ['sub-01_T1w.json']


def test_extensions_filter_with_list(bids_root):
    layout = make_layout(bids_root)
    results = layout.get(return_type='file', extensions=['.json', '.tsv'])
    names = sorted(os.path.basename(r) for r in results)
    assert names == ['participants.tsv', 'sub-01_T1w.json']


def test_domains_filter_limits_results_to_domain_files(tmp_path):
    root = str(tmp_path)
    make_tree(tmp_path, ['a/sub-01_T1w.json', 'b/sub-02_T1w.json'])
    cfg_a = {'name': 'a', 'entities': [SUBJECT]}
    cfg_b = {'name': 'b', 'entities': [SUBJECT]}
    layout = Layout([(os.path.join(root, 'a'), cfg_a),
                     (os.path.join(root, 'b'), cfg_b)], root=root)
    results = layout.get(return_type='file', domains=['a'])
    assert results == [os.path.join(root, 'a', 'sub-01_T1w.json')]


def test_none_filter_selects_files_missing_entity(bids_root):
    layout = make_layout(bids_root)
    results = layout.get(return_type='file', subject=None)
    assert results == [os.path.join(bids_root, 'participants.tsv')]


def test_unknown_entity_filter_returns_nothing(bids_root):
    layout = make_layout(bids_root)
    assert layout.get(return_type='file', not_an_entity='x') == []


@pytest.mark.parametrize('return_type', ['obj', 'objects'])
def test_obj_return_type_returns_file_objects(bids_root, return_type):
    layout = make_layout(bids_root)
    results = layout.get(return_type=return_type)
    assert len(results) == 5
    assert all(isinstance(f, File) for f in results)


def test_id_returns_unique_sorted_values(bids_root):
    layout = make_layout(bids_root)
    assert layout.get(return_type='id', target='subject') == ['01', '02']


def test_id_returns_naturally_sorted_run_values(bids_root):
    layout = make_layout(bids_root)
    assert layout.get(return_type='id', target='run') == ['1', '2', '10']


def test_id_without_target_raises_value_error(bids_root):
    layout = make_layout(bids_root)
    with pytest.raises(ValueError):
        layout.get(return_type='id')


def test_invalid_return_type_raises_value_error(bids_root):
    layout = make_layout(bids_root)
    with pytest.raises(ValueError):
        layout.get(return_type='bogus', target='subject')


def test_dir_returns_unique_sorted_directories(tmp_path):
    root = make_tree(tmp_path, TREE)
    cfg = {'name': 'bids', 'entities': [
        {'name': 'subject', 'pattern': r'sub-([0-9]+)',
         'directory': '{{root}}/sub-{subject}'},
        RUN,
    ]}
    layout = Layout([(root, cfg)], root=root)
    dirs = layout.get(return_type='dir', target='subject')
    assert dirs == [os.path.join(root, 'sub-01'),
                    os.path.join(root, 'sub-02')]


def test_dir_without_directory_template_raises_value_error(bids_root):
    layout = make_layout(bids_root)
    with pytest.raises(ValueError):
        layout.get(return_type='dir', target='subject')


def test_absolute_paths_false_returns_relative_paths(bids_root):
    layout = make_layout(bids_root, absolute_paths=False)
    results = layout.get(return_type='file', subject='02')
    assert results == [os.path.join('sub-02', 'sub-02_run-1_bold.nii.gz')]


def test_absolute_paths_false_does_not_alter_stored_index(bids_root):
    layout = make_layout(bids_root, absolute_paths=False)
    layout.get(return_type='obj', subject='02')
    abs_path = os.path.join(bids_root, 'sub-02', 'sub-02_run-1_bold.nii.gz')
    assert layout.get_file(abs_path).path == abs_path
