import os
from collections import OrderedDict

import pytest

from grabbit.core import Layout, Domain, Entity, File, Tag


def make_entity(name, pattern=None, domain=None, dtype=None, directory=None):
    if pattern is None:
        pattern = r".*?(?:)"
    return Entity(
        name=name,
        pattern=pattern,
        domain=domain,
        dtype=dtype,
        directory=directory,
    )


def build_layout(tmp_path, absolute_paths=True, regex_search=False):
    layout = Layout.__new__(Layout)
    layout.entities = OrderedDict()
    layout.files = {}
    layout.mandatory = set()
    layout.dynamic_getters = False
    layout.regex_search = regex_search
    layout.entity_mapper = None
    layout.path_patterns = []
    layout.config_filename = "layout.json"
    layout.domains = OrderedDict()
    layout.include = []
    layout.exclude = []
    layout.absolute_paths = absolute_paths
    layout.root = str(tmp_path)
    layout._domain_map = {}
    layout._paths_to_index = {}
    return layout


def add_domain(layout, name, include=None, exclude=None):
    dom = Domain({"name": name, "include": include or [], "exclude": exclude or []})
    layout.domains[name] = dom
    return dom


def add_file(layout, path, domain_names, tags):
    f = File(path)
    f.domains = domain_names
    for ent_name, (ent_obj, val) in tags.items():
        f.tags[ent_name] = Tag(ent_obj, val)
        layout.entities[ent_obj.id] = ent_obj
        for alias in ent_obj.aliases:
            layout.entities[alias] = ent_obj
        for dom_name in domain_names:
            layout.domains[dom_name].entities.setdefault(ent_obj.name, ent_obj)
        ent_obj.add_file(f.path, val)
    layout.files[f.path] = f
    return f


def test_get_tuple_returns_namedtuples_sorted_by_filename(tmp_path):
    layout = build_layout(tmp_path)
    dom = add_domain(layout, "d")
    subj = make_entity("subject", r"sub-(\d+)", domain=dom, dtype=int)
    dom.add_entity(subj)

    add_file(layout, str(tmp_path / "b" / "sub-02.txt"), ["d"], {"subject": (subj, 2)})
    add_file(layout, str(tmp_path / "a" / "sub-01.txt"), ["d"], {"subject": (subj, 1)})

    result = layout.get()
    assert [r.filename for r in result] == sorted([str(tmp_path / "a" / "sub-01.txt"), str(tmp_path / "b" / "sub-02.txt")])
    assert result[0].subject == 1
    assert result[1].subject == 2


def test_get_file_return_type_returns_paths_sorted(tmp_path):
    layout = build_layout(tmp_path)
    dom = add_domain(layout, "d")
    subj = make_entity("subject", r"sub-(\d+)", domain=dom, dtype=int)
    dom.add_entity(subj)

    add_file(layout, str(tmp_path / "z.txt"), ["d"], {"subject": (subj, 2)})
    add_file(layout, str(tmp_path / "a.txt"), ["d"], {"subject": (subj, 1)})

    result = layout.get(return_type="file")
    assert result == [str(tmp_path / "a.txt"), str(tmp_path / "z.txt")]


def test_get_obj_returns_file_objects(tmp_path):
    layout = build_layout(tmp_path)
    dom = add_domain(layout, "d")
    subj = make_entity("subject", r"sub-(\d+)", domain=dom, dtype=int)
    dom.add_entity(subj)

    f = add_file(layout, str(tmp_path / "a.txt"), ["d"], {"subject": (subj, 1)})
    result = layout.get(return_type="obj")
    assert result == [f]
    assert isinstance(result[0], File)


def test_get_filters_by_entity_value_and_extension(tmp_path):
    layout = build_layout(tmp_path)
    dom = add_domain(layout, "d")
    subj = make_entity("subject", r"sub-(\d+)", domain=dom, dtype=int)
    dom.add_entity(subj)

    add_file(layout, str(tmp_path / "sub-01.nii"), ["d"], {"subject": (subj, 1)})
    add_file(layout, str(tmp_path / "sub-02.txt"), ["d"], {"subject": (subj, 2)})

    result = layout.get(return_type="file", subject=1, extensions=".nii")
    assert result == [str(tmp_path / "sub-01.nii")]


def test_get_filters_by_domain(tmp_path):
    layout = build_layout(tmp_path)
    dom1 = add_domain(layout, "d1")
    dom2 = add_domain(layout, "d2")
    subj1 = make_entity("subject", r"sub-(\d+)", domain=dom1, dtype=int)
    subj2 = make_entity("subject", r"sub-(\d+)", domain=dom2, dtype=int)
    dom1.add_entity(subj1)
    dom2.add_entity(subj2)

    add_file(layout, str(tmp_path / "one.txt"), ["d1"], {"subject": (subj1, 1)})
    add_file(layout, str(tmp_path / "two.txt"), ["d2"], {"subject": (subj2, 2)})

    result = layout.get(return_type="file", domains=["d2"])
    assert result == [str(tmp_path / "two.txt")]


def test_get_regex_search_false_requires_exact_match(tmp_path):
    layout = build_layout(tmp_path, regex_search=False)
    dom = add_domain(layout, "d")
    subj = make_entity("subject", r"sub-(\d+)", domain=dom, dtype=int)
    dom.add_entity(subj)

    add_file(layout, str(tmp_path / "x.txt"), ["d"], {"subject": (subj, 12)})

    assert layout.get(return_type="file", subject="1") == []
    assert layout.get(return_type="file", subject="12") == [str(tmp_path / "x.txt")]


def test_get_regex_search_true_allows_substring_match(tmp_path):
    layout = build_layout(tmp_path, regex_search=True)
    dom = add_domain(layout, "d")
    subj = make_entity("subject", r"sub-(\d+)", domain=dom, dtype=int)
    dom.add_entity(subj)

    add_file(layout, str(tmp_path / "x.txt"), ["d"], {"subject": (subj, 12)})

    assert layout.get(return_type="file", subject="1") == [str(tmp_path / "x.txt")]


def test_get_returns_relative_paths_when_absolute_paths_false(tmp_path):
    layout = build_layout(tmp_path, absolute_paths=False)
    dom = add_domain(layout, "d")
    subj = make_entity("subject", r"sub-(\d+)", domain=dom, dtype=int)
    dom.add_entity(subj)

    p = tmp_path / "sub-01.txt"
    add_file(layout, str(p), ["d"], {"subject": (subj, 1)})

    result = layout.get(return_type="file")
    assert result == ["sub-01.txt"]


def test_get_id_returns_unique_values_for_target(tmp_path):
    layout = build_layout(tmp_path)
    dom = add_domain(layout, "d")
    subj = make_entity("subject", r"sub-(\d+)", domain=dom, dtype=int)
    dom.add_entity(subj)

    add_file(layout, str(tmp_path / "a.txt"), ["d"], {"subject": (subj, 1)})
    add_file(layout, str(tmp_path / "b.txt"), ["d"], {"subject": (subj, 2)})
    add_file(layout, str(tmp_path / "c.txt"), ["d"], {"subject": (subj, 1)})

    result = layout.get(return_type="id", target="subject")
    assert result == [1, 2]


def test_get_dir_uses_target_directory_template(tmp_path):
    layout = build_layout(tmp_path)
    dom = add_domain(layout, "d")
    subj = make_entity("subject", r"sub-(\d+)", domain=dom, dtype=int, directory="{subject}")
    run = make_entity("run", r"run-(\d+)", domain=dom, dtype=int, directory=None)
    dom.add_entity(subj)
    dom.add_entity(run)

    add_file(
        layout,
        str(tmp_path / "sub-01" / "run-1.txt"),
        ["d"],
        {"subject": (subj, 1), "run": (run, 1)},
    )

    result = layout.get(return_type="dir", target="subject")
    assert result == [os.path.join(str(tmp_path), "sub-01")]


def test_get_dir_requires_target_argument(tmp_path):
    layout = build_layout(tmp_path)
    dom = add_domain(layout, "d")
    subj = make_entity("subject", r"sub-(\d+)", domain=dom, dtype=int, directory="{subject}")
    dom.add_entity(subj)
    add_file(layout, str(tmp_path / "sub-01" / "a.txt"), ["d"], {"subject": (subj, 1)})

    with pytest.raises(ValueError, match='target entity must also be specified'):
        layout.get(return_type="dir")


def test_get_dir_raises_when_no_directory_template(tmp_path):
    layout = build_layout(tmp_path)
    dom = add_domain(layout, "d")
    subj = make_entity("subject", r"sub-(\d+)", domain=dom, dtype=int, directory=None)
    dom.add_entity(subj)
    add_file(layout, str(tmp_path / "a.txt"), ["d"], {"subject": (subj, 1)})

    with pytest.raises(ValueError, match="no directory template is defined"):
        layout.get(return_type="dir", target="subject")


def test_get_invalid_return_type_raises(tmp_path):
    layout = build_layout(tmp_path)
    dom = add_domain(layout, "d")
    subj = make_entity("subject", r"sub-(\d+)", domain=dom, dtype=int)
    dom.add_entity(subj)
    add_file(layout, str(tmp_path / "a.txt"), ["d"], {"subject": (subj, 1)})

    with pytest.raises(ValueError, match="Invalid return_type specified"):
        layout.get(return_type="bogus")


def test_get_filters_with_keyword_argument_none_entity_ignored(tmp_path):
    layout = build_layout(tmp_path)
    dom = add_domain(layout, "d")
    subj = make_entity("subject", r"sub-(\d+)", domain=dom, dtype=int)
    sess = make_entity("session", r"ses-(\d+)", domain=dom, dtype=int)
    dom.add_entity(subj)
    dom.add_entity(sess)

    add_file(
        layout,
        str(tmp_path / "a.txt"),
        ["d"],
        {"subject": (subj, 1), "session": (sess, 2)},
    )

    assert layout.get(return_type="file", subject=None) == [str(tmp_path / "a.txt")]


def test_get_respects_instance_regex_search_when_argument_none(tmp_path):
    layout = build_layout(tmp_path, regex_search=True)
    dom = add_domain(layout, "d")
    subj = make_entity("subject", r"sub-(\d+)", domain=dom, dtype=int)
    dom.add_entity(subj)

    add_file(layout, str(tmp_path / "x.txt"), ["d"], {"subject": (subj, 123)})

    assert layout.get(return_type="file", subject="2") == [str(tmp_path / "x.txt")]
