import pytest

from grabbit.core import Layout, Domain, Entity, File, Tag


def make_layout(absolute_paths=True, regex_search=False):
    layout = Layout.__new__(Layout)
    layout.entities = {}
    layout.files = {}
    layout.mandatory = set()
    layout.dynamic_getters = False
    layout.regex_search = regex_search
    layout.entity_mapper = None
    layout.path_patterns = []
    layout.config_filename = "layout.json"
    layout.domains = {}
    layout.include = []
    layout.exclude = []
    layout.absolute_paths = absolute_paths
    layout.root = "/root"
    return layout


def make_entity(name, pattern=r"(.+)", directory=None, domain=None, dtype=None):
    return Entity(name=name, pattern=pattern, domain=domain, directory=directory, dtype=dtype)


def add_domain(layout, name, include=None, exclude=None, path_patterns=None):
    domain = Domain({"name": name, "include": include or [], "exclude": exclude or [], "default_path_patterns": path_patterns or []})
    layout.domains[name] = domain
    return domain


def add_file(layout, path, domains, tags):
    f = File(path, domains=domains)
    for k, v in tags.items():
        f.tags[k] = Tag(layout.entities[k], v)
    layout.files[path] = f
    return f


def attach_entity(layout, domain, entity):
    domain.add_entity(entity)
    layout.entities[entity.id] = entity
    for alias in entity.aliases:
        layout.entities[alias] = entity
    return entity


def test_get_returns_sorted_file_paths():
    layout = make_layout()
    add_domain(layout, "d")
    add_file(layout, "/root/sub-02/file.txt", ["d"], {"subject": "02"})
    add_file(layout, "/root/sub-01/file.txt", ["d"], {"subject": "01"})

    result = layout.get(return_type="file")
    assert result == ["/root/sub-01/file.txt", "/root/sub-02/file.txt"]


def test_get_returns_namedtuples_by_default():
    layout = make_layout()
    add_domain(layout, "d")
    add_file(layout, "/root/sub-01/file.txt", ["d"], {"subject": "01"})

    result = layout.get()
    assert len(result) == 1
    assert result[0].filename == "/root/sub-01/file.txt"
    assert result[0].subject == "01"


def test_get_return_type_obj_returns_file_objects():
    layout = make_layout()
    add_domain(layout, "d")
    f = add_file(layout, "/root/sub-01/file.txt", ["d"], {"subject": "01"})

    result = layout.get(return_type="obj")
    assert result == [f]
    assert isinstance(result[0], File)


def test_get_filters_by_entity_exact_match():
    layout = make_layout()
    add_domain(layout, "d")
    add_file(layout, "/root/sub-01/file.txt", ["d"], {"subject": "01"})
    add_file(layout, "/root/sub-02/file.txt", ["d"], {"subject": "02"})

    result = layout.get(return_type="file", subject="01")
    assert result == ["/root/sub-01/file.txt"]


def test_get_filters_by_entity_regex_search_true():
    layout = make_layout(regex_search=True)
    add_domain(layout, "d")
    add_file(layout, "/root/sub-01/file.txt", ["d"], {"subject": "01"})
    add_file(layout, "/root/sub-02/file.txt", ["d"], {"subject": "02"})

    result = layout.get(return_type="file", subject="0[12]")
    assert result == ["/root/sub-01/file.txt", "/root/sub-02/file.txt"]


def test_get_filters_by_extensions_and_domains():
    layout = make_layout()
    add_domain(layout, "d1")
    add_domain(layout, "d2")
    add_file(layout, "/root/a.txt", ["d1"], {"subject": "01"})
    add_file(layout, "/root/b.csv", ["d1"], {"subject": "02"})
    add_file(layout, "/root/c.txt", ["d2"], {"subject": "03"})

    result = layout.get(return_type="file", extensions="txt", domains=["d1"])
    assert result == ["/root/a.txt"]


def test_get_relative_paths_when_absolute_paths_false():
    layout = make_layout(absolute_paths=False)
    add_domain(layout, "d")
    add_file(layout, "/root/sub-01/file.txt", ["d"], {"subject": "01"})

    result = layout.get(return_type="file")
    assert result == ["sub-01/file.txt"]


def test_get_id_return_type_requires_target():
    layout = make_layout()
    add_domain(layout, "d")
    add_file(layout, "/root/sub-01/file.txt", ["d"], {"subject": "01"})

    with pytest.raises(ValueError, match='If return_type is "id" or "dir"'):
        layout.get(return_type="id")


def test_get_id_return_type_returns_unique_values():
    layout = make_layout()
    add_domain(layout, "d")
    add_file(layout, "/root/a.txt", ["d"], {"subject": "01"})
    add_file(layout, "/root/b.txt", ["d"], {"subject": "01"})
    add_file(layout, "/root/c.txt", ["d"], {"subject": "02"})

    result = layout.get(return_type="id", target="subject")
    assert result == ["01", "02"]


def test_get_dir_return_type_uses_entity_directory_template():
    layout = make_layout()
    dom = add_domain(layout, "d")

    subj = attach_entity(layout, dom, make_entity("subject", pattern=r"sub-(\d+)", directory="sub-{subject}"))
    sess = attach_entity(layout, dom, make_entity("session", pattern=r"ses-(\d+)"))

    add_file(layout, "/root/sub-01/ses-01/file.txt", ["d"], {"subject": "01", "session": "01"})
    add_file(layout, "/root/sub-01/ses-02/file.txt", ["d"], {"subject": "01", "session": "02"})
    add_file(layout, "/root/sub-02/ses-01/file.txt", ["d"], {"subject": "02", "session": "01"})

    result = layout.get(return_type="dir", target="subject")
    assert result == ["/root/sub-01", "/root/sub-02"]


def test_get_dir_raises_when_target_has_no_directory_template():
    layout = make_layout()
    dom = add_domain(layout, "d")
    attach_entity(layout, dom, make_entity("subject", pattern=r"sub-(\d+)", directory=None))

    add_file(layout, "/root/sub-01/file.txt", ["d"], {"subject": "01"})

    with pytest.raises(ValueError, match="no directory template is defined"):
        layout.get(return_type="dir", target="subject")


def test_get_uses_instance_regex_search_when_argument_none():
    layout = make_layout(regex_search=True)
    add_domain(layout, "d")
    add_file(layout, "/root/sub-01/file.txt", ["d"], {"subject": "01"})
    add_file(layout, "/root/sub-02/file.txt", ["d"], {"subject": "02"})

    result = layout.get(return_type="file", subject="0[12]")
    assert result == ["/root/sub-01/file.txt", "/root/sub-02/file.txt"]


def test_get_overrides_instance_regex_search_with_false():
    layout = make_layout(regex_search=True)
    add_domain(layout, "d")
    add_file(layout, "/root/sub-01/file.txt", ["d"], {"subject": "01"})
    add_file(layout, "/root/sub-02/file.txt", ["d"], {"subject": "02"})

    result = layout.get(return_type="file", regex_search=False, subject="0[12]")
    assert result == []


def test_get_domain_specific_filtering_with_shared_entity_name():
    layout = make_layout()
    d1 = add_domain(layout, "d1")
    d2 = add_domain(layout, "d2")

    attach_entity(layout, d1, make_entity("subject", pattern=r"sub-(\d+)"))
    attach_entity(layout, d2, make_entity("subject", pattern=r"sub-(\d+)"))

    add_file(layout, "/root/a.txt", ["d1"], {"subject": "01"})
    add_file(layout, "/root/b.txt", ["d2"], {"subject": "02"})

    result = layout.get(return_type="file", domains=["d2"], subject="02")
    assert result == ["/root/b.txt"]


def test_get_returns_empty_list_when_no_matches():
    layout = make_layout()
    add_domain(layout, "d")
    add_file(layout, "/root/a.txt", ["d"], {"subject": "01"})

    result = layout.get(return_type="file", subject="99")
    assert result == []
