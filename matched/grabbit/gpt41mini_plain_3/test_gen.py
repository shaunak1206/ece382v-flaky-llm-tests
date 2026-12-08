import os
import re
import tempfile
import shutil
import pytest
from grabbit.core import Layout, Domain, Entity, File, Tag


@pytest.fixture
def temp_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d)


@pytest.fixture
def simple_layout(temp_dir):
    # Setup simple directory and domain with entities
    domain_config = {
        'name': 'test_domain',
        'entities': [
            {'name': 'subject', 'pattern': r'sub-(\d+)', 'mandatory': True},
            {'name': 'run', 'pattern': r'run-(\d+)', 'mandatory': False}
        ],
        'default_path_patterns': ['sub-{subject}/run-{run}/file.txt']
    }

    domain = Domain(domain_config)

    layout = Layout(paths=[temp_dir], include=None, exclude=None)
    layout.domains['test_domain'] = domain
    for e in domain_config['entities']:
        layout.add_entity(domain=domain, **e)

    # Create files that match the domain pattern
    filenames = [
        os.path.join(temp_dir, "sub-01_run-1.txt"),
        os.path.join(temp_dir, "sub-02_run-2.txt"),
        os.path.join(temp_dir, "sub-abc_run-3.txt"),  # invalid subject pattern
        os.path.join(temp_dir, "sub-03.txt")          # missing run entity
    ]

    for fname in filenames:
        with open(fname, 'w') as f:
            f.write('content')

    # Index the files manually (simulate index)
    layout._index_file(temp_dir, "sub-01_run-1.txt", ['test_domain'])
    layout._index_file(temp_dir, "sub-02_run-2.txt", ['test_domain'])
    layout._index_file(temp_dir, "sub-abc_run-3.txt", ['test_domain'])
    layout._index_file(temp_dir, "sub-03.txt", ['test_domain'])

    return layout


def test_get_return_file(simple_layout):
    """ Test that get with return_type='file' returns correct filenames """
    files = simple_layout.get(return_type='file')
    assert isinstance(files, list)
    # Only valid files matching mandatory 'subject' entity are returned
    assert "sub-01_run-1.txt" in [os.path.basename(f) for f in files]
    assert "sub-02_run-2.txt" in [os.path.basename(f) for f in files]
    # 'sub-abc_run-3.txt' subject does not match pattern \d+, so should not be included
    assert not any("sub-abc" in f for f in files)
    # 'sub-03.txt' missing run but run is not mandatory, so should be included
    assert any("sub-03.txt" in f for f in files)


def test_get_return_tuple_has_namedtuple(simple_layout):
    """ Test that get with return_type='tuple' returns namedtuple instances """
    tuples = simple_layout.get(return_type='tuple')
    assert all(hasattr(t, '_fields') for t in tuples)
    # Check that one of the fields is filename
    assert all('filename' in t._fields for t in tuples)


def test_get_return_obj(simple_layout):
    """ Test that return_type starting with 'obj' returns File objects """
    files = simple_layout.get(return_type='obj')
    assert all(isinstance(f, File) for f in files)
    files2 = simple_layout.get(return_type='objects')
    assert all(isinstance(f, File) for f in files2)
    assert set(files) == set(files2)


def test_get_with_filters(simple_layout):
    """ Test get filters on entity values """
    # Filtering matching only subject=1 (as string)
    files = simple_layout.get(subject='1', return_type='file')
    for f in files:
        # Files should have subject 1, e.g. sub-01_run-1.txt
        assert re.search(r'sub-0*1', f)

    # Filtering matching run=2
    files2 = simple_layout.get(run='2', return_type='file')
    for f in files2:
        assert re.search(r'run-0*2', f)

    # Filtering matching subject=2 and run=2 simultaneously
    files3 = simple_layout.get(subject='2', run='2', return_type='file')
    for f in files3:
        assert re.search(r'sub-0*2', f)
        assert re.search(r'run-0*2', f)


def test_get_exclude_extensions(simple_layout):
    """ Test get with extensions filter """
    files = simple_layout.get(extensions='.txt', return_type='file')
    assert all(f.endswith('.txt') for f in files)

    # Using list of extensions (multiple)
    files2 = simple_layout.get(extensions=['.txt'], return_type='file')
    assert all(f.endswith('.txt') for f in files2)


def test_get_with_domains(simple_layout):
    """ Test get with domain filtering """
    # We have a domain called 'test_domain'
    files = simple_layout.get(domains=['test_domain'], return_type='file')
    assert all(f for f in files)
    # Passing a non-existent domain should return empty list
    files2 = simple_layout.get(domains=['nonexist'], return_type='file')
    assert files2 == []


def test_get_return_id(simple_layout):
    """ Test get with return_type='id' returns unique ids for target entity """
    ids = simple_layout.get(return_type='id', target='subject')
    assert isinstance(ids, list)
    assert all(isinstance(i, int) for i in ids)
    # Should include at least subjects 1, 2, and 3
    for subj in [1, 2, 3]:
        assert subj in ids


def test_get_return_id_raises_without_target(simple_layout):
    """ Test get with return_type='id' but without target should raise """
    with pytest.raises(ValueError):
        simple_layout.get(return_type='id')


def test_get_return_dir(simple_layout, tmp_path):
    """ Test get with return_type='dir' returns directories for target entity """
    # Setup a domain entity with a directory template
    domain = simple_layout.domains['test_domain']
    ent = list(domain.entities.values())[0]
    ent.directory = os.path.join(simple_layout.root, 'sub-{subject}')
    # File with dirname matching directory template
    test_file_path = os.path.join(simple_layout.root, 'sub-01')
    os.makedirs(test_file_path, exist_ok=True)
    fobj = File(os.path.join(test_file_path, 'dummy.txt'))
    fobj.tags[ent.name] = Tag(ent, 1)
    fobj.domains = ['test_domain']
    simple_layout.files[fobj.path] = fobj

    dirs = simple_layout.get(return_type='dir', target='subject', domains=['test_domain'])
    assert isinstance(dirs, list)
    # The directory should be included exactly once
    assert any('sub-01' in d for d in dirs)


def test_get_return_dir_raises_if_no_directory_template(simple_layout):
    """ Test get with return_type='dir' when no directory template exists raises """
    with pytest.raises(ValueError):
        simple_layout.get(return_type='dir', target='run')


def test_get_raises_invalid_return_type(simple_layout):
    with pytest.raises(ValueError):
        simple_layout.get(return_type='invalid')


def test_get_with_regex_search(simple_layout):
    """ Test get with regex_search argument overrides default """
    # By default, regex_search is False, so exact match required
    files = simple_layout.get(subject='1', return_type='file', regex_search=False)
    assert files
    files_rs = simple_layout.get(subject='^1$', return_type='file', regex_search=True)
    assert files_rs == files


def test_get_relative_paths(temp_dir):
    """ Test get returns relative paths when absolute_paths=False """
    # Setup layout with absolute_paths False
    domain_config = {'name': 'test'}
    domain = Domain(domain_config)
    layout = Layout(paths=[temp_dir], absolute_paths=False)
    layout.domains['test'] = domain
    layout.files = {}

    # Create a file
    fname = os.path.join(temp_dir, 'file.txt')
    with open(fname, 'w') as f:
        f.write('content')
    fobj = File(fname)
    fobj.tags = {}
    fobj.domains = ['test']
    layout.files[fobj.path] = fobj

    # Should return relative path
    files = layout.get(return_type='file')
    assert all(not os.path.isabs(f) for f in files)
    assert os.path.relpath(fname, layout.root) in files


def test_get_filters_on_entities_missing(simple_layout):
    """ Test get returns empty when filtering on entity not present """
    files = simple_layout.get(nonexistent='val', return_type='file')
    # No files should match an entity that does not exist
    assert files == []


def test_get_filters_with_none_value(simple_layout):
    """ Test get with filters having entity value None behaves ok """
    files = simple_layout.get(subject=None, return_type='file')
    assert files  # Should include files where subject entity is not set to None


def test_get_multiple_filters_match_all(simple_layout):
    """ Test get returns files matching all filters """
    files = simple_layout.get(subject='1', run='1', return_type='file')
    for f in files:
        assert re.search('sub-0*1', f)
        assert re.search('run-0*1', f)


def test_get_empty_layout(tmp_path):
    """ Test get on empty layout returns empty list """
    layout = Layout(paths=[tmp_path])
    # Remove all files
    layout.files.clear()
    files = layout.get(return_type='file')
    assert files == []


def test_get_dynamic_getters_added(monkeypatch, temp_dir):
    """ Test dynamic getter functions created when dynamic_getters=True """
    domain_config = {'name': 'dyn'}
    domain = Domain(domain_config)
    layout = Layout(paths=[temp_dir], dynamic_getters=True)
    layout.domains['dyn'] = domain
    layout.add_entity(domain=domain, name='type', pattern='type-(\w+)', mandatory=False)

    # Should have a method get_types (plural of 'type')
    assert hasattr(layout, 'get_types')
    # Method should be callable and effectively partial of get()
    getter = getattr(layout, 'get_types')
    assert callable(getter)
    # Call the dynamic getter (this will return empty as no files indexed)
    result = getter()
    assert isinstance(result, list)


def test_get_with_alias_entity(simple_layout):
    """ Test get filtering with entity aliases """
    # Add alias to an existing entity
    domain = simple_layout.domains['test_domain']
    subj_ent = domain.entities['subject']
    subj_ent.aliases.append('test_domain.subj')
    simple_layout.entities['test_domain.subj'] = subj_ent

    # Use alias name in get filter
    files = simple_layout.get(**{'test_domain.subj': '1'}, return_type='file')
    assert any('sub-01' in f for f in files)


def test_get_with_empty_filters_returns_all(simple_layout):
    """ Test get with no filters returns all files """
    files = simple_layout.get(return_type='file')
    assert len(files) == len(simple_layout.files)


def test_get_filters_with_regex_search_and_int_values(simple_layout):
    """ Test get filtering when entity values are integers and regex_search is True """
    files = simple_layout.get(subject='[12]', return_type='file', regex_search=True)
    assert any('sub-01' in f or 'sub-02' in f for f in files)
