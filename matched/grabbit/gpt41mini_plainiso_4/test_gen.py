import os
import re
import shutil
import tempfile
import warnings
from collections import namedtuple

import pytest

from grabbit.core import Layout, Domain, Entity, File, Tag


@pytest.fixture
def tmp_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d)


@pytest.fixture
def simple_domain():
    # Minimal domain config dict
    return {
        'name': 'testdomain',
        'entities': [
            {'name': 'subject', 'pattern': r'sub-(\d+)', 'mandatory': True},
            {'name': 'run', 'pattern': r'run-(\d+)', 'mandatory': False},
        ],
        'default_path_patterns': ['sub-{subject}/run-{run}/file.txt']
    }


@pytest.fixture
def layout(tmp_dir, simple_domain):
    # Create domain config file in temp dir
    domain_json_path = os.path.join(tmp_dir, 'domain.json')
    with open(domain_json_path, 'w') as f:
        import json
        json.dump(simple_domain, f)

    # Create Layout with one path mapping to domain config file
    l = Layout(paths=[(tmp_dir, domain_json_path)],
               root=tmp_dir,
               config_filename='domain.json',
               dynamic_getters=False,
               absolute_paths=True)
    # Skip automatic indexing for test control
    l.files.clear()
    l.entities.clear()
    l.domains.clear()
    # Load domain explicitly for manual entity add
    domain = l._get_or_load_domain(simple_domain)
    # Add entities explicitly to layout
    for e in simple_domain['entities']:
        l.add_entity(domain=domain, **e)
    return l


def test_get_without_files_returns_empty(layout):
    # No files added so get should return empty for all types
    assert layout.get(return_type='file') == []
    assert layout.get(return_type='tuple') == []
    assert layout.get(return_type='obj') == []
    with pytest.raises(ValueError):
        layout.get(return_type='id', target='subject')
    with pytest.raises(ValueError):
        layout.get(return_type='dir', target='subject')


def test_get_with_single_file_and_file_return_type(layout, tmp_dir):
    # Create a file path and File with tags, add to layout.files
    filename = os.path.join(tmp_dir, 'sub-01_run-1.txt')
    with open(filename, 'w') as f:
        f.write('dummy')

    fobj = File(filename)
    # Manually add tag for subject entity
    subj_ent = layout._find_entity('testdomain.subject')
    run_ent = layout._find_entity('testdomain.run')
    fobj.tags['subject'] = Tag(subj_ent, '01')
    fobj.tags['run'] = Tag(run_ent, '1')
    fobj.domains = ['testdomain']
    layout.files[filename] = fobj

    # file return_type returns filenames, sorted natural_sort order
    files = layout.get(return_type='file')
    assert isinstance(files, list)
    assert filename in files

def test_get_tuple_return_type_returns_namedtuple(layout, tmp_dir):
    filename = os.path.join(tmp_dir, 'sub-02_run-2.txt')
    with open(filename, 'w') as f:
        f.write('dummy')

    fobj = File(filename)
    subj_ent = layout._find_entity('testdomain.subject')
    run_ent = layout._find_entity('testdomain.run')
    fobj.tags['subject'] = Tag(subj_ent, '02')
    fobj.tags['run'] = Tag(run_ent, '2')
    fobj.domains = ['testdomain']
    layout.files[filename] = fobj

    tuples = layout.get(return_type='tuple')
    assert isinstance(tuples, list) and len(tuples) > 0
    t = tuples[0]
    # namedtuple should have 'filename' and entities as attributes
    assert hasattr(t, 'filename')
    assert hasattr(t, 'subject')
    assert hasattr(t, 'run')
    # filename attribute is full path
    assert t.filename == filename
    # entity values match tags
    assert t.subject == '02'
    assert t.run == '2'


def test_get_obj_return_type_returns_file_objects(layout, tmp_dir):
    filename = os.path.join(tmp_dir, 'sub-03_run-3.txt')
    with open(filename, 'w') as f:
        f.write('dummy')

    fobj = File(filename)
    subj_ent = layout._find_entity('testdomain.subject')
    fobj.tags['subject'] = Tag(subj_ent, '03')
    fobj.domains = ['testdomain']
    layout.files[filename] = fobj

    objs = layout.get(return_type='obj')
    assert isinstance(objs, list) and objs
    assert all(isinstance(obj, File) for obj in objs)
    subs = [obj.tags['subject'].value for obj in objs if 'subject' in obj.tags]
    assert '03' in subs


def test_get_id_returns_unique_entity_ids(layout, tmp_dir):
    # Create multiple files with subject tags
    filenums = ['5', '7', '5']
    for i, val in enumerate(filenums):
        p = os.path.join(tmp_dir, f'sub-{val}_run-{i}.txt')
        with open(p, 'w') as f:
            f.write('dummy')
        fobj = File(p)
        subj_ent = layout._find_entity('testdomain.subject')
        fobj.tags['subject'] = Tag(subj_ent, val)
        fobj.domains = ['testdomain']
        layout.files[p] = fobj

    ids = layout.get(return_type='id', target='subject')
    assert sorted(ids) == ['5', '7']
    # Duplicate values collapsed to unique set


def test_get_id_missing_target_raises(layout):
    with pytest.raises(ValueError):
        layout.get(return_type='id')


def test_get_dir_return_type_returns_correct_dirs(tmp_dir, simple_domain):
    # Setup a domain with directory patterns
    domain = Domain(simple_domain)
    domain.path_patterns = ['sub-{subject}/run-{run}/']
    entity_subject = Entity(name='subject', pattern=r'sub-(\d+)', domain=domain,
                            directory='sub-{subject}')
    entity_run = Entity(name='run', pattern=r'run-(\d+)', domain=domain,
                        directory='sub-{subject}/run-{run}')
    domain.add_entity(entity_subject)
    domain.add_entity(entity_run)

    # Create Layout and add domain and entities manually
    layout = Layout(paths=[])
    layout.domains[domain.name] = domain
    for ent in domain.entities.values():
        layout.entities[f'{domain.name}.{ent.name}'] = ent

    # Create files with directory in their dirname matching directory templates
    fpaths = []
    for subj, run_ in [('001', '1'), ('002', '1'), ('001', '2')]:
        p = os.path.join(tmp_dir, f"sub-{subj}", f"run-{run_}", 'file.txt')
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w') as f:
            f.write("data")
        fobj = File(p)
        fobj.tags['subject'] = Tag(entity_subject, subj)
        fobj.tags['run'] = Tag(entity_run, run_)
        fobj.domains = [domain.name]
        layout.files[p] = fobj
        fpaths.append(p)

    # test get with return_type=dir, target=subject's directory pattern
    dirs = layout.get(return_type='dir', target='subject')
    # The directory names should reflect subject dirs
    for dirpath in dirs:
        assert re.match(r'sub-\d+', os.path.basename(dirpath))

    # test error when target has no directory template
    entity_subject.directory = None
    with pytest.raises(ValueError):
        layout.get(return_type='dir', target='subject')


def test_get_with_filters_match_entities(tmp_path):
    # Create domain with entity and domain config
    domain_conf = {
        'name': 'dd',
        'entities': [{'name': 'session', 'pattern': r'sess-(\d+)', 'mandatory': True}],
        'default_path_patterns': []
    }
    domain_json = tmp_path / 'domain.json'
    import json
    domain_json.write_text(json.dumps(domain_conf))

    layout = Layout(paths=[(str(tmp_path), str(domain_json))], root=str(tmp_path))

    # Create files matched by entity pattern
    fpaths = []
    for sess in ['01', '02']:
        fpath = tmp_path / f'sess-{sess}_file.txt'
        fpath.write_text('test')
        fobj = File(str(fpath))
        ent = layout._get_or_load_domain(domain_conf).entities['session']
        fobj.tags['session'] = Tag(ent, sess)
        fobj.domains = ['dd']
        layout.files[str(fpath)] = fobj
        fpaths.append(str(fpath))

    # Filtering files with session='01' should return one file
    results = layout.get(return_type='file', session='01')
    assert len(results) == 1
    assert 'sess-01' in results[0]

    # Filtering files with session regex that does not match any returns empty
    results = layout.get(return_type='file', session='99')
    assert results == []


def test_get_with_regex_search_option(layout, tmp_dir):
    # create file matching pattern
    fname = os.path.join(tmp_dir, 'sub-04_run-10.txt')
    with open(fname, 'w') as f:
        f.write('dummy')

    fobj = File(fname)
    subj_ent = layout._find_entity('testdomain.subject')
    run_ent = layout._find_entity('testdomain.run')
    fobj.tags['subject'] = Tag(subj_ent, '04')
    fobj.tags['run'] = Tag(run_ent, '10')
    fobj.domains = ['testdomain']
    layout.files[fname] = fobj

    # Filter using regex_search True - match run '1' as substring of '10'
    results_search = layout.get(return_type='file', run='1', regex_search=True)
    assert fname in results_search

    # regex_search False: exact match required, no result
    results_no_search = layout.get(return_type='file', run='1', regex_search=False)
    assert fname not in results_no_search


def test_get_relative_paths_returns_relative(layout, tmp_dir):
    layout.absolute_paths = False

    fname = os.path.join(tmp_dir, 'sub-05_run-1.txt')
    with open(fname, 'w') as f:
        f.write('dummy')

    fobj = File(fname)
    subj_ent = layout._find_entity('testdomain.subject')
    fobj.tags['subject'] = Tag(subj_ent, '05')
    fobj.domains = ['testdomain']
    layout.files[fname] = fobj

    files = layout.get(return_type='file')
    # Should return relative paths
    for f in files:
        assert not os.path.isabs(f)
        assert f.startswith('sub-05')


def test_get_filters_on_extensions(layout, tmp_dir):
    fname_txt = os.path.join(tmp_dir, 'sub-06_run-2.txt')
    fname_csv = os.path.join(tmp_dir, 'sub-06_run-2.csv')
    with open(fname_txt, 'w') as f:
        f.write('txt')
    with open(fname_csv, 'w') as f:
        f.write('csv')

    fobj_txt = File(fname_txt)
    subj_ent = layout._find_entity('testdomain.subject')
    fobj_txt.tags['subject'] = Tag(subj_ent, '06')
    fobj_txt.domains = ['testdomain']
    layout.files[fname_txt] = fobj_txt

    fobj_csv = File(fname_csv)
    fobj_csv.tags['subject'] = Tag(subj_ent, '06')
    fobj_csv.domains = ['testdomain']
    layout.files[fname_csv] = fobj_csv

    # Only .txt files returned when extensions='txt'
    files_txt = layout.get(return_type='file', extensions='txt')
    assert fname_txt in files_txt
    assert fname_csv not in files_txt

    # Extensions as list still works
    files_csv = layout.get(return_type='file', extensions=['csv'])
    assert fname_csv in files_csv
    assert fname_txt not in files_csv

    # If extension does not match any file, return empty list
    files_none = layout.get(return_type='file', extensions='pdf')
    assert files_none == []


def test_get_domains_filtering(layout, tmp_dir):
    # Create extra domain
    domain2_conf = {
        'name': 'domain2',
        'entities': [{'name': 'subject', 'pattern': r'sub-(\d+)', 'mandatory': True}],
        'default_path_patterns': []
    }
    domain2 = layout._get_or_load_domain(domain2_conf)
    layout.add_entity(domain=domain2, name='subject', pattern=r'sub-(\d+)', mandatory=True)

    # Create files for each domain
    f1 = os.path.join(tmp_dir, 'sub-10_run-1.txt')
    f2 = os.path.join(tmp_dir, 'sub-20_run-2.txt')
    with open(f1, 'w') as f:
        f.write('f1')
    with open(f2, 'w') as f:
        f.write('f2')

    fobj1 = File(f1)
    subj1 = layout.domains['testdomain'].entities['subject']
    fobj1.tags['subject'] = Tag(subj1, '10')
    fobj1.domains = ['testdomain']
    layout.files[f1] = fobj1

    fobj2 = File(f2)
    subj2 = layout.domains['domain2'].entities['subject']
    fobj2.tags['subject'] = Tag(subj2, '20')
    fobj2.domains = ['domain2']
    layout.files[f2] = fobj2

    # Filtering by domains=['testdomain'] includes only first file
    files1 = layout.get(return_type='file', domains=['testdomain'])
    assert f1 in files1
    assert f2 not in files1

    # Filtering by both domains includes both files
    files_both = layout.get(return_type='file', domains=['testdomain', 'domain2'])
    assert f1 in files_both and f2 in files_both

    # Filtering by domain that misses all results returns empty
    files_none = layout.get(return_type='file', domains=['nonexistent'])
    assert files_none == []


def test_get_filters_with_none_entities(layout, tmp_dir):
    # File with tags where filter entity has None as filter, meaning entity absent
    fname = os.path.join(tmp_dir, 'sub-07_run-1.txt')
    with open(fname, 'w') as f:
        f.write('dummy')
    fobj = File(fname)
    subj_ent = layout._find_entity('testdomain.subject')
    fobj.tags['subject'] = Tag(subj_ent, '07')
    fobj.domains = ['testdomain']
    layout.files[fname] = fobj

    # Use filter where run=None meaning file should have no run entity
    results = layout.get(return_type='file', run=None)
    # Because fobj has no 'run' tag, it should be included
    assert fname in results

    # If file has the entity and filter is None, it should be excluded
    fobj.tags['run'] = Tag(layout._find_entity('testdomain.run'), '1')
    results_again = layout.get(return_type='file', run=None)
    assert fname not in results_again


def test_get_with_keyword_entity_name_triggers_warning(tmp_dir):
    # Create a domain and entity with a python keyword as name for namedtuple
    dom = Domain({'name': 'kwdomain'})
    kw_name = 'class'  # python keyword
    ent = Entity(name=kw_name, pattern=r'kw-(\d+)', domain=dom)
    dom.add_entity(ent)

    layout = Layout(paths=[])
    layout.domains[dom.name] = dom
    layout.entities[f'{dom.name}.{kw_name}'] = ent

    fname = os.path.join(tmp_dir, 'kw-01.txt')
    with open(fname, 'w') as f:
        f.write('dummy')
    fobj = File(fname)
    fobj.tags[kw_name] = Tag(ent, '01')
    fobj.domains = [dom.name]
    layout.files[fname] = fobj

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tuples = layout.get(return_type='tuple')
    assert any("reserved keywords" in str(wrn.message) for wrn in w)


def test_get_with_invalid_return_type_raises(layout):
    with pytest.raises(ValueError):
        layout.get(return_type='invalid_type')


def test_get_file_and_entity_name_resolve_ambiguity(layout, simple_domain):
    # Add a second entity with same name but different domains to simulate ambiguity
    dom2 = Domain({'name': 'dom2'})
    ent1 = Entity(name='ambiguous', pattern=r'amb-(\d+)', domain=layout.domains['testdomain'])
    ent2 = Entity(name='ambiguous', pattern=r'amb-(\d+)', domain=dom2)
    layout.domains['dom2'] = dom2
    dom2.add_entity(ent2)
    layout.entities['testdomain.ambiguous'] = ent1
    layout.entities['dom2.ambiguous'] = ent2

    # Create files with ambiguous entity name in tags for both domains
    fname1 = '/tmp/file1.txt'
    fname2 = '/tmp/file2.txt'
    f1 = File(fname1)
    f1.tags['ambiguous'] = Tag(ent1, '1')
    f1.domains = ['testdomain']
    f2 = File(fname2)
    f2.tags['ambiguous'] = Tag(ent2, '2')
    f2.domains = ['dom2']

    layout.files[fname1] = f1
    layout.files[fname2] = f2

    # _find_entity with ambiguous name raises error
    # This is indirectly tested via get with target that matches ambiguous name
    with pytest.raises(ValueError):
        layout.get(return_type='id', target='ambiguous')


def test_get_with_target_entity_not_in_files(layout, tmp_dir):
    fname = os.path.join(tmp_dir, 'sub-08_run-1.txt')
    with open(fname, 'w') as f:
        f.write('dummy')
    fobj = File(fname)
    subj_ent = layout._find_entity('testdomain.subject')
    fobj.tags['subject'] = Tag(subj_ent, '08')
    fobj.domains = ['testdomain']
    layout.files[fname] = fobj

    # Request get files with target entity that is not on file tags -> expect empty
    result = layout.get(return_type='id', target='run')
    assert result == []


def test_get_dynamic_getter_created(layout):
    # dynamic_getters=True creates method get_subjects
    domain = Domain({'name': 'a'})
    entity_dict = {'name': 'subject', 'pattern': r'sub-(\d+)', 'mandatory': True}
    domain.entities = {}
    layout.domains[domain.name] = domain
    layout.dynamic_getters = True
    layout.add_entity(domain=domain, **entity_dict)
    # The layout should have a get_subjects method
    assert hasattr(layout, 'get_subjects')
    func = getattr(layout, 'get_subjects')
    # Call with return_type 'id'
    assert callable(func)
    # Should behave like get but with target='subject' and return_type='id'
    # Using the method without files returns empty list
    r = func()
    assert r == []


def test_get_with_multiple_filters(layout, tmp_dir):
    fname = os.path.join(tmp_dir, 'sub-09_run-10.txt')
    with open(fname, 'w') as f:
        f.write('dummy')
    fobj = File(fname)
    subj_ent = layout._find_entity('testdomain.subject')
    run_ent = layout._find_entity('testdomain.run')
    fobj.tags['subject'] = Tag(subj_ent, '09')
    fobj.tags['run'] = Tag(run_ent, '10')
    fobj.domains = ['testdomain']
    layout.files[fname] = fobj

    # Test filtering on both subject and run (exact match)
    results = layout.get(return_type='file', subject='09', run='10')
    assert fname in results

    # Test filtering on subject only
    results = layout.get(return_type='file', subject='09')
    assert fname in results

    # Test filtering on run only (doesn't match)
    results = layout.get(return_type='file', run='99')
    assert results == []


def test_get_ignores_files_not_matching_entities(layout, tmp_dir):
    fname = os.path.join(tmp_dir, 'somefile.txt')
    with open(fname, 'w') as f:
        f.write('dummy')
    fobj = File(fname)
    fobj.tags = {}  # No tags
    fobj.domains = ['testdomain']
    layout.files[fname] = fobj

    # Filter on subject which none have -> no files returned
    results = layout.get(return_type='file', subject='01')
    assert results == []

