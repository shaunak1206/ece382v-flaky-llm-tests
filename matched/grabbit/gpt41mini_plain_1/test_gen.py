import os
import re
import tempfile
import shutil
import warnings
from collections import namedtuple

import pytest

from grabbit.core import Layout, Domain, Entity, File, Tag


@pytest.fixture
def temp_dir():
    # Setup: create a temporary directory
    dirpath = tempfile.mkdtemp()
    yield dirpath
    # Teardown: remove directory
    shutil.rmtree(dirpath)


@pytest.fixture
def sample_file(temp_dir):
    # Create a sample file with a simple name
    filepath = os.path.join(temp_dir, 'sub-01_run-01_bold.nii.gz')
    with open(filepath, 'w') as f:
        f.write('dummy content')
    return filepath


@pytest.fixture
def sample_domain():
    config = {
        'name': 'testdomain',
        'entities': [
            {'name': 'subject', 'pattern': r'sub-(\d+)', 'mandatory': True},
            {'name': 'run', 'pattern': r'run-(\d+)'},
        ],
        'default_path_patterns': ['sub-{subject}/run-{run}/file']
    }
    return Domain(config)


@pytest.fixture
def layout_with_domain(temp_dir, sample_domain):
    # Create a Layout with a domain, indexing the temp_dir
    os.makedirs(os.path.join(temp_dir, 'sub-01/run-01'), exist_ok=True)
    file_path = os.path.join(temp_dir, 'sub-01_run-01_bold.nii.gz')
    with open(file_path, 'w') as f:
        f.write('dummy content')

    layout = Layout(paths=[temp_dir], root=temp_dir, dynamic_getters=False)
    # Manually add the sample domain and entities
    layout.domains[sample_domain.name] = sample_domain
    for e in sample_domain.config.get('entities', []):
        layout.add_entity(sample_domain, **e)
    # Index files now
    layout.index()
    return layout


def test_get_without_filters_returns_all_files(temp_dir):
    # Setup files and Layout
    f1 = os.path.join(temp_dir, 'file1.txt')
    f2 = os.path.join(temp_dir, 'file2.nii.gz')
    for f in (f1, f2):
        with open(f, 'w') as fh:
            fh.write('content')

    layout = Layout(paths=[temp_dir], root=temp_dir)
    # Add a domain with a trivial entity to avoid errors
    domain_conf = {'name': 'd'}
    domain = Domain(domain_conf)
    layout.domains['d'] = domain
    # add dummy entity to avoid errors in get()
    layout.entities['d.entity'] = Entity('entity', pattern=r'.*', domain=domain)
    domain.add_entity(layout.entities['d.entity'])
    layout.index()

    # Call get without filters
    results = layout.get(return_type='file')
    assert set(results) == set([f1, f2])


def test_get_with_entity_filter(layout_with_domain):
    # Get files filtering on subject entity
    files = layout_with_domain.get(return_type='file', subject='sub-01')
    assert files
    for f in files:
        assert 'sub-01' in f


def test_get_with_extension_filter(layout_with_domain, temp_dir):
    # Create files with different extensions
    f1 = os.path.join(temp_dir, 'file1.nii.gz')
    f2 = os.path.join(temp_dir, 'file2.txt')
    with open(f1, 'w') as fh:
        fh.write('content')
    with open(f2, 'w') as fh:
        fh.write('content')

    layout_with_domain.index()
    files = layout_with_domain.get(return_type='file', extensions='.nii.gz')
    assert all(f.endswith('.nii.gz') for f in files)


def test_get_with_domain_filter(layout_with_domain, sample_domain):
    # layout_with_domain has one domain 'testdomain'
    files = layout_with_domain.get(return_type='file', domains=[sample_domain.name])
    # Should return nonempty list of files with domain assigned
    assert files


def test_get_return_type_tuple_returns_namedtuples(layout_with_domain):
    results = layout_with_domain.get(return_type='tuple')
    assert all(isinstance(r, tuple) for r in results)
    # Each tuple should have 'filename' attribute
    for r in results:
        assert hasattr(r, 'filename')


def test_get_return_type_id_requires_target(layout_with_domain):
    with pytest.raises(ValueError):
        layout_with_domain.get(return_type='id')

    # Should work with target entity present
    result = layout_with_domain.get(return_type='id', target='subject')
    assert isinstance(result, list)


def test_get_return_type_id_returns_unique_ids(layout_with_domain):
    ids = layout_with_domain.get(return_type='id', target='subject')
    assert len(ids) == len(set(ids))


def test_get_return_type_dir_returns_directories(layout_with_domain):
    # Mark directory property for subject entity
    ent = layout_with_domain.entities.get('testdomain.subject')
    ent.directory = 'sub-{subject}'
    dirs = layout_with_domain.get(return_type='dir', target='subject')
    assert isinstance(dirs, list)
    for d in dirs:
        assert os.path.isdir(d)


def test_get_return_type_dir_no_directory_template(layout_with_domain):
    ent = layout_with_domain.entities.get('testdomain.subject')
    ent.directory = None
    with pytest.raises(ValueError):
        layout_with_domain.get(return_type='dir', target='subject')


def test_get_with_absolute_paths_false(layout_with_domain, temp_dir):
    layout_with_domain.absolute_paths = False
    files = layout_with_domain.get(return_type='file')
    for f in files:
        # Paths should be relative to root
        assert not os.path.isabs(f)


def test_get_invalid_return_type(layout_with_domain):
    with pytest.raises(ValueError):
        layout_with_domain.get(return_type='invalidtype')


def test_get_filters_with_regex_search_option(layout_with_domain):
    # Using regex_search=True, should allow partial matches
    filelist = layout_with_domain.get(return_type='file', subject='sub-0', regex_search=True)
    assert filelist


def test_dynamic_getters_added_when_enabled(sample_domain, temp_dir):
    # Create layout with dynamic_getters True
    layout = Layout(paths=[temp_dir], root=temp_dir, dynamic_getters=True)
    # Add domain and entity that would create getter "get_subjects"
    layout.domains[sample_domain.name] = sample_domain
    for e in sample_domain.config.get('entities', []):
        layout.add_entity(sample_domain, **e)
    # Check if dynamic getter created
    assert hasattr(layout, 'get_subjects')
    # The getter should call layout.get with target='subject'
    res = layout.get_subjects()
    assert isinstance(res, list)


def test_get_file_returns_file_object(layout_with_domain):
    # Pick one of the files
    some_file_path = next(iter(layout_with_domain.files))
    f_obj = layout_with_domain.get_file(some_file_path)
    assert isinstance(f_obj, File)
    assert f_obj.path == some_file_path


def test_get_with_filters_excludes_non_matching(layout_with_domain):
    # Use a filter that matches no files
    result = layout_with_domain.get(return_type='file', subject='nonexistent')
    assert result == []


def test_get_with_domains_and_entities(layout_with_domain, sample_domain):
    # Should filter by entities and domains successfully
    files = layout_with_domain.get(return_type='file', domains=[sample_domain.name], subject='sub-01')
    assert files


def test_get_with_multiple_entities(layout_with_domain):
    # Filter on subject and run
    files = layout_with_domain.get(return_type='file', subject='sub-01', run='run-01')
    assert files


def test_get_with_filter_entity_not_in_file(layout_with_domain):
    # Filter on a non-existent entity should return empty list
    files = layout_with_domain.get(return_type='file', nonexistententity='value')
    assert files == []


def test_get_obj_alias_return_type(layout_with_domain):
    objs = layout_with_domain.get(return_type='obj')
    # This alias should return File objects list
    assert all(isinstance(o, File) for o in objs)


def test_get_with_regex_search_none_uses_instance_setting(layout_with_domain):
    layout_with_domain.regex_search = True
    # Pass regex_search=None should use instance attribute True
    files = layout_with_domain.get(return_type='file', subject='sub-0', regex_search=None)
    assert files


def test_get_with_filter_and_extension(layout_with_domain):
    files = layout_with_domain.get(return_type='file', subject='sub-01', extensions='.nii.gz')
    assert all(f.endswith('.nii.gz') for f in files)


def test_get_returns_empty_when_no_files(layout_with_domain):
    # Artificially clear files
    layout_with_domain.files = {}
    result = layout_with_domain.get(return_type='file')
    assert result == []


def test_get_with_keyword_entity(monkeypatch, temp_dir):
    # Create an entity with a keyword name and test namedtuple creation
    config = {'name': 'mydomain'}
    domain = Domain(config)
    # Pattern matches digits
    entity_name = 'class'  # 'class' is a Python keyword
    entity = Entity(name=entity_name, pattern=r'class(\d+)', domain=domain)
    domain.add_entity(entity)
    layout = Layout(paths=[temp_dir], root=temp_dir)
    layout.domains[domain.name] = domain
    layout.add_entity(domain, name=entity_name, pattern=r'class(\d+)')

    # Create a file matching pattern
    filepath = os.path.join(temp_dir, 'class123.txt')
    with open(filepath, 'w') as f:
        f.write('dummy')

    layout.index()

    # Patch file.tags manually to include keyword entity
    fobj = layout.get_file(filepath)
    fobj.tags[entity_name] = Tag(entity, '123')

    # Call get with return_type='tuple' to invoke namedtuple creation
    # Capture warnings about keyword replacement
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tuples = layout.get(return_type='tuple')
        assert any("Entity names cannot be reserved keywords" in str(warn.message) for warn in w)
        # Namedtuple should include 'class_'
        for t in tuples:
            assert hasattr(t, 'class_')


def test_get_with_filter_val_none_layout(temp_dir):
    # test that passing value None as a filter skips entity requirement
    fpath = os.path.join(temp_dir, 'sub-01_run-01_bold.nii.gz')
    with open(fpath, 'w') as f:
        f.write('content')

    layout = Layout(paths=[temp_dir], root=temp_dir)
    domain_conf = {'name': 'd', 'entities':[{'name':'subject', 'pattern':r'sub-(\d+)'}]}
    domain = Domain(domain_conf)
    layout.domains['d'] = domain
    layout.add_entity(domain, name='subject', pattern=r'sub-(\d+)')

    layout.index()
    # filtering subject=None means skip check (should pass)
    files = layout.get(return_type='file', subject=None)
    assert files


def test_get_with_filter_and_no_match_extension(layout_with_domain):
    # Use extensions that match no files
    files = layout_with_domain.get(return_type='file', extensions='.xyz')
    assert files == []


def test_get_with_targets_with_multiple_entities_raises(layout_with_domain):
    # Create duplicate entities to cause multiple entities with same name
    domain = layout_with_domain.domains.get('testdomain')
    # Add an alias with same entity name to produce multiple
    ent = layout_with_domain.entities['testdomain.subject']
    layout_with_domain.entities['alias.subject'] = ent
    # manually add an entity with same name but different id to entities dict
    dup_ent = Entity(name='subject', pattern=r'sub-(\d+)', domain=domain)
    domain.add_entity(dup_ent)
    layout_with_domain.entities['domain.subject'] = dup_ent

    with pytest.raises(ValueError):
        layout_with_domain.get(return_type='id', target='subject')
