import os
from collections import OrderedDict

import pytest

from grabbit.core import Domain, Entity, File, Layout, Tag


def make_layout(absolute_paths=True, regex_search=False):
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
    layout.root = "/project"
    layout._domain_map = {}
    layout._paths_to_index = {}
    return layout


def make_domain(name, include=None, exclude=None):
    return Domain({
        "name": name,
        "include": include or [],
        "exclude": exclude or [],
        "default_path_patterns": []
    })


def make_entity(layout, domain, name, pattern, directory=None, dtype=None, mandatory=False):
    ent = Entity(
        name=name,
        pattern=pattern,
        domain=domain,
        directory=directory,
        dtype=dtype,
        mandatory=mandatory,
    )
    domain.add_entity(ent)
    layout.entities[ent.id] = ent
    return ent


def add_file(layout, path, domains, tags):
    f = File(path, domains=[d.name for d in domains])
    for name, (ent, value) in tags.items():
        f.tags[name] = Tag(ent, value)
        ent.add_file(f.path, value)
    layout.files[f.path] = f
    for d in domains:
        d.add_file(f)
    return f


def test_get_tuple_returns_namedtuples_sorted_by_filename():
    layout = make_layout()
    dom = make_domain("d")
    layout.domains[dom.name] = dom
    subj = make_entity(layout, dom, "subject", r"sub-(\d+)")
    ses = make_entity(layout, dom, "session", r"ses-(\d+)")
    add_file(
        layout,
        "/project/sub-02_ses-1.txt",
        [dom],
        {"subject": (subj, 2), "session": (ses, 1)},
    )
    add_file(
        layout,
        "/project/sub-01_ses-1.txt",
        [dom],
        {"subject": (subj, 1), "session": (ses, 1)},
    )

    result = layout.get(return_type="tuple")
    assert [r.filename for r in result] == [
        "/project/sub-01_ses-1.txt",
        "/project/sub-02_ses-1.txt",
    ]
    assert result[0].subject == 1
    assert result[0].session == 1


def test_get_file_returns_paths_in_natural_sort_order():
    layout = make_layout()
    dom = make_domain("d")
    layout.domains[dom.name] = dom
    subj = make_entity(layout, dom, "subject", r"sub-(\d+)")
    add_file(layout, "/project/sub-10.txt", [dom], {"subject": (subj, 10)})
    add_file(layout, "/project/sub-2.txt", [dom], {"subject": (subj, 2)})

    assert layout.get(return_type="file") == ["/project/sub-2.txt", "/project/sub-10.txt"]


def test_get_obj_returns_file_objects():
    layout = make_layout()
    dom = make_domain("d")
    layout.domains[dom.name] = dom
    subj = make_entity(layout, dom, "subject", r"sub-(\d+)")
    f = add_file(layout, "/project/sub-1.txt", [dom], {"subject": (subj, 1)})

    result = layout.get(return_type="obj")
    assert result == [f]
    assert isinstance(result[0], File)


def test_get_filters_by_entity_exact_match():
    layout = make_layout()
    dom = make_domain("d")
    layout.domains[dom.name] = dom
    subj = make_entity(layout, dom, "subject", r"sub-(\d+)")
    add_file(layout, "/project/sub-1.txt", [dom], {"subject": (subj, 1)})
    add_file(layout, "/project/sub-2.txt", [dom], {"subject": (subj, 2)})

    result = layout.get(return_type="file", subject=1)
    assert result == ["/project/sub-1.txt"]


def test_get_filters_by_entity_regex_search_enabled():
    layout = make_layout(regex_search=True)
    dom = make_domain("d")
    layout.domains[dom.name] = dom
    subj = make_entity(layout, dom, "subject", r"sub-(\d+)")
    add_file(layout, "/project/sub-12.txt", [dom], {"subject": (subj, 12)})
    add_file(layout, "/project/sub-34.txt", [dom], {"subject": (subj, 34)})

    result = layout.get(return_type="file", subject="1")
    assert result == ["/project/sub-12.txt"]


def test_get_filters_by_entity_regex_search_override():
    layout = make_layout(regex_search=False)
    dom = make_domain("d")
    layout.domains[dom.name] = dom
    subj = make_entity(layout, dom, "subject", r"sub-(\d+)")
    add_file(layout, "/project/sub-12.txt", [dom], {"subject": (subj, 12)})
    add_file(layout, "/project/sub-34.txt", [dom], {"subject": (subj, 34)})

    result = layout.get(return_type="file", regex_search=True, subject="1")
    assert result == ["/project/sub-12.txt"]


def test_get_filters_by_extension_and_domain():
    layout = make_layout()
    dom1 = make_domain("d1")
    dom2 = make_domain("d2")
    layout.domains[dom1.name] = dom1
    layout.domains[dom2.name] = dom2
    subj1 = make_entity(layout, dom1, "subject", r"sub-(\d+)")
    subj2 = make_entity(layout, dom2, "subject", r"sub-(\d+)")
    add_file(layout, "/project/a/sub-1.txt", [dom1], {"subject": (subj1, 1)})
    add_file(layout, "/project/b/sub-2.csv", [dom2], {"subject": (subj2, 2)})

    result = layout.get(return_type="file", domains=["d1"], extensions=".txt")
    assert result == ["/project/a/sub-1.txt"]


def test_get_returns_relative_paths_when_absolute_paths_false():
    layout = make_layout(absolute_paths=False)
    dom = make_domain("d")
    layout.domains[dom.name] = dom
    subj = make_entity(layout, dom, "subject", r"sub-(\d+)")
    add_file(layout, "/project/nested/sub-1.txt", [dom], {"subject": (subj, 1)})

    result = layout.get(return_type="file")
    assert result == [os.path.relpath("/project/nested/sub-1.txt", "/project")]


def test_get_id_returns_unique_entity_values():
    layout = make_layout()
    dom = make_domain("d")
    layout.domains[dom.name] = dom
    subj = make_entity(layout, dom, "subject", r"sub-(\d+)")
    add_file(layout, "/project/sub-1.txt", [dom], {"subject": (subj, 1)})
    add_file(layout, "/project/sub-1b.txt", [dom], {"subject": (subj, 1)})
    add_file(layout, "/project/sub-2.txt", [dom], {"subject": (subj, 2)})

    assert layout.get(return_type="id", target="subject") == [1, 2]


def test_get_dir_returns_matching_directories():
    layout = make_layout()
    dom = make_domain("d")
    layout.domains[dom.name] = dom
    subject = make_entity(layout, dom, "subject", r"sub-(\d+)", directory="{subject}")
    session = make_entity(layout, dom, "session", r"ses-(\d+)")
    add_file(
        layout,
        "/project/sub-1/file.txt",
        [dom],
        {"subject": (subject, 1), "session": (session, 2)},
    )
    add_file(
        layout,
        "/project/sub-1/other.txt",
        [dom],
        {"subject": (subject, 1), "session": (session, 3)},
    )
    add_file(
        layout,
        "/project/sub-2/file.txt",
        [dom],
        {"subject": (subject, 2), "session": (session, 4)},
    )

    result = layout.get(return_type="dir", target="subject")
    assert result == ["/project/sub-1", "/project/sub-2"]


def test_get_dir_raises_when_target_has_no_directory_template():
    layout = make_layout()
    dom = make_domain("d")
    layout.domains[dom.name] = dom
    subj = make_entity(layout, dom, "subject", r"sub-(\d+)")
    add_file(layout, "/project/sub-1.txt", [dom], {"subject": (subj, 1)})

    with pytest.raises(ValueError, match="no directory template"):
        layout.get(return_type="dir", target="subject")


def test_get_raises_when_target_missing_for_id_or_dir():
    layout = make_layout()
    dom = make_domain("d")
    layout.domains[dom.name] = dom

    with pytest.raises(ValueError, match='a valid target entity must also be specified'):
        layout.get(return_type="id")

    with pytest.raises(ValueError, match='a valid target entity must also be specified'):
        layout.get(return_type="dir")


def test_get_raises_on_invalid_return_type():
    layout = make_layout()
    dom = make_domain("d")
    layout.domains[dom.name] = dom

    with pytest.raises(ValueError, match="Invalid return_type specified"):
        layout.get(return_type="bogus")


def test_get_uses_layout_domain_definitions_for_target_lookup():
    layout = make_layout()
    dom = make_domain("d")
    layout.domains[dom.name] = dom
    subj = make_entity(layout, dom, "subject", r"sub-(\d+)", directory="{subject}")
    add_file(layout, "/project/sub-1.txt", [dom], {"subject": (subj, 1)})

    entities = layout.get_domain_entities(["d"])
    assert "subject" in entities
    assert entities["subject"].directory == "{subject}"
    assert layout.get(return_type="dir", target="subject") == ["/project/sub-1"]


def test_get_with_no_matches_returns_empty_list_for_tuple_and_file():
    layout = make_layout()
    dom = make_domain("d")
    layout.domains[dom.name] = dom
    subj = make_entity(layout, dom, "subject", r"sub-(\d+)")
    add_file(layout, "/project/sub-1.txt", [dom], {"subject": (subj, 1)})

    assert layout.get(return_type="file", subject=999) == []
    assert layout.get(return_type="tuple", subject=999) == []


def test_get_filters_by_multiple_entity_constraints():
    layout = make_layout()
    dom = make_domain("d")
    layout.domains[dom.name] = dom
    subj = make_entity(layout, dom, "subject", r"sub-(\d+)")
    ses = make_entity(layout, dom, "session", r"ses-(\d+)")
    add_file(layout, "/project/sub-1_ses-1.txt", [dom], {"subject": (subj, 1), "session": (ses, 1)})
    add_file(layout, "/project/sub-1_ses-2.txt", [dom], {"subject": (subj, 1), "session": (ses, 2)})

    result = layout.get(return_type="file", subject=1, session=2)
    assert result == ["/project/sub-1_ses-2.txt"]
