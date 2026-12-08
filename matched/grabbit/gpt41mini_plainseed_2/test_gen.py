import os
import re
import tempfile
import shutil
import warnings
import pytest
from grabbit.core import Layout, Domain, Entity, File, Tag
from grabbit import core

# Helper function to create a temporary layout directory with files
def setup_layout_with_files(tmp_path, files_with_domains=None, domain_configs=None):
    """
    Create a directory tree with specified files and domain configs.
    - files_with_domains: list of tuples (filename, domains_list)
    - domain_configs: list of dicts representing domain JSON configs
    Returns: path to root directory
    """
    root = tmp_path / "layout_root"
    root.mkdir()
    # Write domain config files if specified
    domain_paths = []
    if domain_configs:
        for conf in domain_configs:
            conf_path = root / f"{conf['name']}_config.json"
            domain_paths.append(str(conf_path))
            with open(conf_path, 'w') as f:
                import json
                json.dump(conf, f)

    # Create files
    if files_with_domains:
        for fname, _ in files_with_domains:
            fpath = root / fname
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text("Test content %s" % fname)

    # Compose paths argument in Layout init
    # We pair the root with the domain config paths if given, else empty list
    if domain_paths:
        paths = [(str(root), domain_paths)]
    else:
        paths = [str(root)]

    return root, paths


def make_domain(name="testdomain", entities=None, include=None, exclude=None,
                default_path_patterns=None):
    if entities is None:
        entities = []
    domain_conf = {
        "name": name,
        "entities": entities,
    }
    if include is not None:
        domain_conf['include'] = include
    if exclude is not None:
        domain_conf['exclude'] = exclude
    if default_path_patterns is not None:
        domain_conf['default_path_patterns'] = default_path_patterns
    return domain_conf


def make_entity(name="testent", pattern=r"test-(\w+)", mandatory=False,
                directory=None, dtype=None, aliases=None):
    d = {
        "name": name,
        "pattern": pattern,
        "mandatory": mandatory,
        "directory": directory,
    }
    if dtype:
        d['dtype'] = dtype
    if aliases is not None:
        d['aliases'] = aliases
    return d


# ---- TESTS ----

def test_layout_init_with_nonexistent_path_raises(tmp_path):
    nonexist = tmp_path / "nope"
    with pytest.raises(ValueError):
        Layout(paths=str(nonexist))


def test_layout_init_with_include_and_exclude_raises(tmp_path):
    root, paths = setup_layout_with_files(tmp_path)
    with pytest.raises(ValueError):
        Layout(paths=paths, include=".*", exclude=".*")


def test_get_or_load_domain_with_existing_domain_object(tmp_path):
    layout = Layout(paths=[])
    domain_conf = make_domain("d1")
    domain = layout._get_or_load_domain(domain_conf)
    assert isinstance(domain, Domain)
    assert domain.name == "d1"


def test_get_or_load_domain_with_name_string_and_existing_domain(tmp_path):
    layout = Layout(paths=[])
    domain_conf = make_domain("domxyz")
    domobj = layout._get_or_load_domain(domain_conf)
    # add domain manually to simulate existing domain
    layout.domains["domxyz"] = domobj
    # Should return the existing domain
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = layout._get_or_load_domain("domxyz")
        assert result is domobj
        assert any("already exists" in str(warn.message) for warn in w)


def test_get_or_load_domain_with_string_nonexistent_and_file(tmp_path):
    root, paths = setup_layout_with_files(tmp_path)
    # Save a domain JSON file
    domain_conf = make_domain("foo_domain")
    domain_file = root / "domain.json"
    import json
    with open(domain_file, 'w') as f:
        json.dump(domain_conf, f)
    layout = Layout(paths=[])
    # Load domain from file path string
    domain = layout._get_or_load_domain(str(domain_file))
    assert isinstance(domain, Domain)
    assert domain.name == "foo_domain"


def test_get_or_load_domain_with_bad_string_raises(tmp_path):
    layout = Layout(paths=[])
    with pytest.raises(ValueError):
        layout._get_or_load_domain("nonexistent_domain_name")


def test_add_entity_and_dynamic_getters(tmp_path):
    dconf = make_domain("dd", entities=[make_entity(name="subj")])
    root, paths = setup_layout_with_files(tmp_path, domain_configs=[dconf])
    layout = Layout(paths=paths, dynamic_getters=True)
    domain = list(layout.domains.values())[0]
    # add a new entity with dynamic getters
    layout.add_entity(domain, name="type", pattern=r"type-(\w+)")
    # There should be a dynamic getter named get_types
    assert hasattr(layout, "get_types")
    result = layout.get_types()
    assert isinstance(result, list)


def test_get_with_file_return(tmp_path):
    ent = make_entity(name="subject", pattern=r"sub-(\w+)")
    domain_conf = make_domain("dom1", entities=[ent])
    root, paths = setup_layout_with_files(tmp_path, files_with_domains=[("sub-01_ses-1.txt", ["dom1"])], domain_configs=[domain_conf])
    layout = Layout(paths=paths)
    files = layout.get(return_type='file')
    assert any("sub-01_ses-1" in f for f in files)


def test_get_with_tuple_return(tmp_path):
    ent = make_entity(name="subject", pattern=r"sub-(\w+)")
    domain_conf = make_domain("dom2", entities=[ent])
    root, paths = setup_layout_with_files(tmp_path, files_with_domains=[("sub-02_task-run.txt", ["dom2"])], domain_configs=[domain_conf])
    layout = Layout(paths=paths)
    tuples = layout.get(return_type='tuple')
    # It should return namedtuples with filename attribute
    assert all(hasattr(t, "filename") for t in tuples)


def test_get_with_obj_return(tmp_path):
    ent = make_entity(name="subject", pattern=r"sub-(\w+)")
    domain_conf = make_domain("dom3", entities=[ent])
    root, paths = setup_layout_with_files(tmp_path, files_with_domains=[("sub-03_sample.txt", ["dom3"])], domain_configs=[domain_conf])
    layout = Layout(paths=paths)
    objs = layout.get(return_type='obj')
    assert all(isinstance(f, File) for f in objs)


def test_get_with_id_return(tmp_path):
    ent = make_entity(name="subject", pattern=r"sub-(\w+)")
    domain_conf = make_domain("dom4", entities=[ent])
    root, paths = setup_layout_with_files(tmp_path,
                                         files_with_domains=[("sub-04_test.txt", ["dom4"]),"sub-05_test.txt"],
                                         domain_configs=[domain_conf])
    layout = Layout(paths=paths)
    unique_ids = layout.get(return_type='id', target='subject')
    assert isinstance(unique_ids, list)
    assert "04" in ''.join(str(i) for i in unique_ids) or "sub-04" in ''.join(str(i) for i in unique_ids)


def test_get_with_dir_return(tmp_path):
    ent = make_entity(name="subject", pattern=r"sub-(\w+)", directory="{subject}/")
    domain_conf = make_domain("dom5", entities=[ent])
    root, paths = setup_layout_with_files(tmp_path, files_with_domains=[("sub-06_something.txt", ["dom5"])], domain_configs=[domain_conf])
    layout = Layout(paths=paths)
    dirs = layout.get(return_type='dir', target='subject')
    # Directories should include the subject name in path
    assert any(re.search(r"sub-06", d) for d in dirs)


def test_get_with_invalid_return_type_raises(tmp_path):
    layout = Layout(paths=[])
    with pytest.raises(ValueError):
        layout.get(return_type='invalid')


def test_get_requires_target_with_id_or_dir(tmp_path):
    layout = Layout(paths=[])
    with pytest.raises(ValueError):
        layout.get(return_type='id')
    with pytest.raises(ValueError):
        layout.get(return_type='dir')


def test_unique_and_count(tmp_path):
    ent = make_entity(name="sub", pattern=r"sub-(\w+)")
    domain_conf = make_domain("dom6", entities=[ent])
    root, paths = setup_layout_with_files(tmp_path, files_with_domains=[("sub-01_a.txt", ["dom6"]), ("sub-02_b.txt", ["dom6"])], domain_configs=[domain_conf])
    layout = Layout(paths=paths)
    uvals = layout.unique('dom6.sub')
    cnt_val = layout.count('dom6.sub')
    cnt_files = layout.count('dom6.sub', files=True)
    assert isinstance(uvals, list)
    assert cnt_val == len(uvals)
    assert cnt_files >= cnt_val


def test_parse_file_entities(tmp_path):
    ent = make_entity(name="run", pattern=r"run-(\d+)")
    domain_conf = make_domain("dom7", entities=[ent])
    root, paths = setup_layout_with_files(tmp_path, files_with_domains=[("sub-01_run-23.txt", ["dom7"])], domain_configs=[domain_conf])
    layout = Layout(paths=paths)
    fn = next(iter(layout.files.keys()))
    ents = layout.parse_file_entities(fn, domains=["dom7"])
    assert 'run' in ents


def test_build_path_from_entity_dict(tmp_path):
    ent = make_entity(name="subject", pattern=r"sub-(\w+)")
    domain_conf = make_domain("dom8", entities=[ent], default_path_patterns=["sub-{subject}/file.txt"])
    root, paths = setup_layout_with_files(tmp_path, domain_configs=[domain_conf])
    layout = Layout(paths=paths)
    d = {"subject": "X"}
    path = layout.build_path(d)
    assert "sub-X" in path


def test_get_nearest_basic_behavior(tmp_path):
    ent = make_entity(name="subject", pattern=r"sub-(\w+)")
    domain_conf = make_domain("dom9", entities=[ent])
    root, paths = setup_layout_with_files(tmp_path, files_with_domains=[("sub-99_file.txt", ["dom9"])], domain_configs=[domain_conf])
    layout = Layout(paths=paths)
    fn = next(iter(layout.files.keys()))
    nearest = layout.get_nearest(fn, return_type='file')
    assert isinstance(nearest, str)
    nearest_obj = layout.get_nearest(fn, return_type='tuple')
    assert hasattr(nearest_obj, 'filename')


def test_get_nearest_all_and_ignore_entities(tmp_path):
    ent1 = make_entity(name="subject", pattern=r"sub-(\w+)")
    ent2 = make_entity(name="type", pattern=r"type-(\w+)")
    domain_conf = make_domain("dom10", entities=[ent1, ent2])
    root, paths = setup_layout_with_files(tmp_path,
                                         files_with_domains=[("sub-01_type-A.txt", ["dom10"]),
                                                             ("sub-01_type-B.txt", ["dom10"])],
                                         domain_configs=[domain_conf])
    layout = Layout(paths=paths)
    fn = next(iter(layout.files.keys()))
    results = layout.get_nearest(fn, return_type='file', all_=True,
                                 ignore_strict_entities=['type'])
    assert isinstance(results, list)
    assert len(results) >= 1


def test_add_entity_with_non_callable_mapper_raises(tmp_path):
    dconf = make_domain("dnn")
    root, paths = setup_layout_with_files(tmp_path, domain_configs=[dconf])
    layout = Layout(paths=paths)
    domain = list(layout.domains.values())[0]
    with pytest.raises(ValueError):
        layout.add_entity(domain, name="ent", pattern=r"(\w+)", map_func="not_callable")


def test_file_copy_raises_when_source_missing(tmp_path):
    file_path = tmp_path / "nofile.txt"
    f = File(str(file_path))
    # attempt to copy when source file does not exist
    with pytest.raises(ValueError):
        f.copy(["{subject}"])


def test_file_matches_extensions_and_domains():
    f = File("foo.txt", domains=["d1"])
    f.tags = {"subject": Tag(entity=None, value="sub1")}
    assert f._matches(extensions=".txt")
    assert not f._matches(extensions=".csv")
    assert f._matches(domains="d1")
    assert not f._matches(domains="d2")
    # Test regex_search true disables anchoring
    f.tags["subject"] = Tag(entity=None, value="sub123")
    assert f._matches(entities={"subject": "sub1"}, regex_search=True)
    # Test integer valued entity matching with leading zeros
    f.tags["run"] = Tag(entity=None, value="03")
    assert f._matches(entities={"run": 3})


def test_file_as_named_tuple_replaces_keywords():
    f = File("test.py")
    f.tags = {"class": Tag(entity=None, value="value1"),
              "def": Tag(entity=None, value="value2")}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        nt = f.as_named_tuple()
        assert hasattr(nt, "class_")
        assert hasattr(nt, "def_")
        assert len(w) >= 1


def test_domain_include_exclude_mutually_exclusive_raises():
    config = make_domain("dinc", include=[".*"], exclude=[".*"])
    with pytest.raises(ValueError):
        Domain(config)


def test_entity_invalid_initialization():
    with pytest.raises(ValueError):
        Entity(name="bad", pattern=None, map_func=None)
    with pytest.raises(ValueError):
        Entity(name="bad", pattern=r"(\d+)", dtype="nonexistent")

# This test needs 'pandas' installed, skip if not available
@pytest.mark.skipif(core.pd is None, reason="pandas not installed")
def test_as_data_frame_returns_dataframe(tmp_path):
    ent = make_entity(name="subject", pattern=r"sub-(\w+)")
    domain_conf = make_domain("domdf", entities=[ent])
    root, paths = setup_layout_with_files(tmp_path, files_with_domains=[("sub-01_test.txt", ["domdf"])], domain_configs=[domain_conf])
    layout = Layout(paths=paths)
    df = layout.as_data_frame()
    import pandas as pd
    assert isinstance(df, pd.DataFrame)
    assert "subject" in df.columns or "domdf.subject" in df.columns


# Test filtering with include and exclude on layout and domains combined

def test_check_inclusions_behaves_correctly(tmp_path):
    domain_inc = make_domain("dinc", include=["myfile"])
    domain_exc = make_domain("dexc", exclude=["badfile"])
    root = tmp_path / "inc_exc"
    root.mkdir()
    layout = Layout(paths=[], include=["goodfile.*"])
    layout.domains["dinc"] = Domain(domain_inc)
    layout.domains["dexc"] = Domain(domain_exc)
    # File matching include regex of domain and layout returns True
    fpath = "mypath/myfile.txt"
    assert layout._check_inclusions(fpath, [layout.domains["dinc"]]) is True
    # File not matching any includes returns False
    assert layout._check_inclusions("other.txt", [layout.domains["dinc"]]) is False
    # File matching exclude regex returns False
    assert layout._check_inclusions("badfile.txt", [layout.domains["dexc"]]) is False
    # File not matching excludes returns True
    assert layout._check_inclusions("goodfile.txt", [layout.domains["dexc"]]) is True


# Test copy_files method selects intersection of provided files and those from get()
def test_copy_files_calls_copy_method(monkeypatch, tmp_path):
    ent = make_entity(name="subject", pattern=r"sub-(\w+)")
    domain_conf = make_domain("dcopy", entities=[ent])
    root, paths = setup_layout_with_files(tmp_path, files_with_domains=[("sub-01.txt", ["dcopy"]), ("sub-02.txt", ["dcopy"])], domain_configs=[domain_conf])
    layout = Layout(paths=paths)

    called_files = []

    class DummyFile(File):
        def copy(self, path_patterns, symbolic_link=False, root=None, conflicts='fail'):
            called_files.append(self.filename)
    
    # Patch Layout.files to contain DummyFile instances
    layout.files = {}
    for fname in ["sub-01.txt", "sub-02.txt"]:
        fp = root / fname
        layout.files[str(fp)] = DummyFile(str(fp))
    
    # Provide only one file, expect only it to be copied
    layout.copy_files(files=[layout.files[str(root / "sub-01.txt")]], path_patterns=["pattern"], symbolic_links=False)
    assert "sub-01.txt" in called_files
    assert "sub-02.txt" not in called_files


# Test entity _astype converts correctly
def test_entity_astype_conversion():
    e = Entity(name="e1", pattern=r"(\d+)", dtype="int", domain=None)
    assert e._astype("5") == 5
    e2 = Entity(name="e2", pattern=r"(\d+)", dtype="float", domain=None)
    assert isinstance(e2._astype("5.1"), float)
    e3 = Entity(name="e3", pattern=r"(true|false)", dtype="bool", domain=None)
    assert e3._astype("True") is True or e3._astype("true") is True


def test_entity_match_file_with_map_func(tmp_path):
    # map_func returns fixed value
    def map_func(f):
        return "mapped_value"
    fpath = tmp_path / "file.txt"
    fpath.write_text("abc")
    f = File(str(fpath))
    e = Entity(name="ent1", map_func=map_func, domain=None)
    val = e.match_file(f)
    assert val == "mapped_value"

def test_clone_returns_distinct_object(tmp_path):
    ent = make_entity(name="subject", pattern=r"sub-(\w+)")
    domain_conf = make_domain("clone_dom", entities=[ent])
    root, paths = setup_layout_with_files(tmp_path, domain_configs=[domain_conf])
    layout = Layout(paths=paths)
    clone = layout.clone()
    assert clone is not layout
    assert clone.files.keys() == layout.files.keys()


def test_save_and_load_index(tmp_path):
    ent = make_entity(name="test", pattern=r"test-(\w+)")
    domain_conf = make_domain("dom_save", entities=[ent])
    root, paths = setup_layout_with_files(tmp_path, files_with_domains=[("test-abc.txt", ["dom_save"])], domain_configs=[domain_conf])
    layout = Layout(paths=paths)
    index_fp = tmp_path / "index.json"
    layout.save_index(str(index_fp))
    assert index_fp.exists()
    # reload index disables reindex by default
    layout2 = Layout(paths=paths, index=str(index_fp))
    assert "test" in ''.join(layout2.entities.keys())


def test_save_and_load_index_with_reindex(tmp_path):
    ent = make_entity(name="test", pattern=r"test-(\w+)")
    domain_conf = make_domain("dom_save2", entities=[ent])
    root, paths = setup_layout_with_files(tmp_path, files_with_domains=[("test-xyz.txt", ["dom_save2"])], domain_configs=[domain_conf])
    layout = Layout(paths=paths)
    index_fp = tmp_path / "index2.json"
    layout.save_index(str(index_fp))
    layout2 = Layout(paths=paths, index=str(index_fp), dynamic_getters=True)
    layout2.load_index(str(index_fp), reindex=True)
    assert layout2.files

