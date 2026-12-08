import os
from collections import OrderedDict

import pytest

from grabbit.core import Layout, File, Entity, Domain, Tag


def make_entity(name, pattern=r'([A-Za-z0-9]+)', domain_name='dom', dtype=str,
                directory=None, mandatory=False):
    domain = Domain({'name': domain_name})
    return Entity(name=name, pattern=pattern, domain=domain, dtype=dtype,
                  directory=directory, mandatory=mandatory)


def make_layout(tmp_path, absolute_paths=True, regex_search=False):
    layout = Layout.__new__(Layout)
    layout.root = str(tmp_path)
    layout.absolute_paths = absolute_paths
    layout.regex_search = regex_search
    layout.files = {}
    layout.entities = OrderedDict()
    layout.domains = OrderedDict()
    layout.path_patterns = []
    layout.include = []
    layout.exclude = []
    layout.dynamic_getters = False
    layout.entity_mapper = None
    layout.mandatory = set()
    layout.config_filename = 'layout.json'
    layout._paths_to_index = {}
    layout._domain_map = {}
    return layout


def add_entity_to_layout(layout, entity):
    layout.entities[entity.id] = entity
    for alias in entity.aliases:
        layout.entities[alias] = entity
    layout.domains.setdefault(entity.domain.name, entity.domain)
    entity.domain.entities[entity.name] = entity
    return entity


def make_file(path, tags=None, domains=None):
    f = File(path, domains=domains or [])
    if tags:
        f.tags = tags
    return f


def add_file_to_layout(layout, f):
    layout.files[f.path] = f
    for tag in f.tags.values():
        if tag.entity.id in layout.entities:
            tag.entity.add_file(f.path, tag.value)
    return f


def test_get_returns_matching_files_as_sorted_filenames(tmp_path):
    layout = make_layout(tmp_path)
    subj = add_entity_to_layout(layout, make_entity('subject'))
    run = add_entity_to_layout(layout, make_entity('run', dtype=int))

    f1 = make_file(str(tmp_path / 'sub-02_run-1.txt'),
                   {'subject': Tag(subj, '02'), 'run': Tag(run, 1)},
                   domains=['dom'])
    f2 = make_file(str(tmp_path / 'sub-01_run-2.txt'),
                   {'subject': Tag(subj, '01'), 'run': Tag(run, 2)},
                   domains=['dom'])
    add_file_to_layout(layout, f1)
    add_file_to_layout(layout, f2)

    result = layout.get(return_type='file')
    assert result == [f1.path, f2.path]


def test_get_filters_by_entity_value_exact_match_by_default(tmp_path):
    layout = make_layout(tmp_path)
    subj = add_entity_to_layout(layout, make_entity('subject'))

    f1 = make_file(str(tmp_path / 'a.txt'), {'subject': Tag(subj, '01')})
    f2 = make_file(str(tmp_path / 'b.txt'), {'subject': Tag(subj, '02')})
    add_file_to_layout(layout, f1)
    add_file_to_layout(layout, f2)

    assert layout.get(return_type='file', subject='01') == [f1.path]


def test_get_filters_by_entity_value_regex_when_enabled(tmp_path):
    layout = make_layout(tmp_path, regex_search=True)
    subj = add_entity_to_layout(layout, make_entity('subject'))

    f1 = make_file(str(tmp_path / 'a.txt'), {'subject': Tag(subj, '01')})
    f2 = make_file(str(tmp_path / 'b.txt'), {'subject': Tag(subj, '12')})
    add_file_to_layout(layout, f1)
    add_file_to_layout(layout, f2)

    result = layout.get(return_type='file', subject='1')
    assert result == [f2.path]


def test_get_filters_by_extension(tmp_path):
    layout = make_layout(tmp_path)
    subj = add_entity_to_layout(layout, make_entity('subject'))

    f1 = make_file(str(tmp_path / 'a.nii.gz'), {'subject': Tag(subj, '01')})
    f2 = make_file(str(tmp_path / 'b.txt'), {'subject': Tag(subj, '02')})
    add_file_to_layout(layout, f1)
    add_file_to_layout(layout, f2)

    assert layout.get(return_type='file', extensions='gz') == [f1.path]


def test_get_filters_by_domain(tmp_path):
    layout = make_layout(tmp_path)
    subj = add_entity_to_layout(layout, make_entity('subject', domain_name='d1'))
    layout.domains['d1'] = subj.domain
    other_domain = Domain({'name': 'd2'})
    layout.domains['d2'] = other_domain

    f1 = make_file(str(tmp_path / 'a.txt'), {'subject': Tag(subj, '01')},
                   domains=['d1'])
    f2 = make_file(str(tmp_path / 'b.txt'), {'subject': Tag(subj, '02')},
                   domains=['d2'])
    add_file_to_layout(layout, f1)
    add_file_to_layout(layout, f2)

    assert layout.get(return_type='file', domains=['d1']) == [f1.path]


def test_get_returns_named_tuples_for_tuple_return_type(tmp_path):
    layout = make_layout(tmp_path)
    subj = add_entity_to_layout(layout, make_entity('subject'))
    run = add_entity_to_layout(layout, make_entity('run', dtype=int))

    f1 = make_file(str(tmp_path / 'sub-01_run-2.txt'),
                   {'subject': Tag(subj, '01'), 'run': Tag(run, 2)})
    add_file_to_layout(layout, f1)

    result = layout.get(return_type='tuple')
    assert len(result) == 1
    assert result[0].filename == f1.path
    assert result[0].subject == '01'
    assert result[0].run == 2


def test_get_returns_file_objects_for_obj_return_type(tmp_path):
    layout = make_layout(tmp_path)
    subj = add_entity_to_layout(layout, make_entity('subject'))
    f1 = make_file(str(tmp_path / 'a.txt'), {'subject': Tag(subj, '01')})
    add_file_to_layout(layout, f1)

    result = layout.get(return_type='obj')
    assert result == [f1]
    assert isinstance(result[0], File)


def test_get_returns_unique_ids_for_target_entity(tmp_path):
    layout = make_layout(tmp_path)
    subj = add_entity_to_layout(layout, make_entity('subject'))

    f1 = make_file(str(tmp_path / 'a.txt'), {'subject': Tag(subj, '01')})
    f2 = make_file(str(tmp_path / 'b.txt'), {'subject': Tag(subj, '02')})
    f3 = make_file(str(tmp_path / 'c.txt'), {'subject': Tag(subj, '01')})
    add_file_to_layout(layout, f1)
    add_file_to_layout(layout, f2)
    add_file_to_layout(layout, f3)

    result = layout.get(return_type='id', target='subject')
    assert result == ['01', '02']


def test_get_raises_for_id_return_type_without_target(tmp_path):
    layout = make_layout(tmp_path)
    subj = add_entity_to_layout(layout, make_entity('subject'))
    f1 = make_file(str(tmp_path / 'a.txt'), {'subject': Tag(subj, '01')})
    add_file_to_layout(layout, f1)

    with pytest.raises(ValueError, match='valid target entity'):
        layout.get(return_type='id')


def test_get_returns_directories_from_directory_template(tmp_path):
    layout = make_layout(tmp_path)
    subject = add_entity_to_layout(
        layout,
        make_entity('subject', pattern=r'sub-([0-9]+)', directory='{subject}')
    )
    run = add_entity_to_layout(
        layout,
        make_entity('run', pattern=r'run-([0-9]+)', directory=None)
    )

    layout.domains['dom'] = subject.domain
    subject.directory = os.path.join(layout.root, 'sub-{subject}')

    f1 = make_file(os.path.join(layout.root, 'sub-01', 'a.txt'),
                   {'subject': Tag(subject, '01'), 'run': Tag(run, '1')},
                   domains=['dom'])
    f2 = make_file(os.path.join(layout.root, 'sub-02', 'b.txt'),
                   {'subject': Tag(subject, '02'), 'run': Tag(run, '2')},
                   domains=['dom'])
    add_file_to_layout(layout, f1)
    add_file_to_layout(layout, f2)

    result = layout.get(return_type='dir', target='subject')
    assert result == [os.path.join(layout.root, 'sub-01'),
                      os.path.join(layout.root, 'sub-02')]


def test_get_raises_for_directory_return_type_without_directory_template(tmp_path):
    layout = make_layout(tmp_path)
    subj = add_entity_to_layout(layout, make_entity('subject'))
    f1 = make_file(str(tmp_path / 'a.txt'), {'subject': Tag(subj, '01')})
    add_file_to_layout(layout, f1)

    with pytest.raises(ValueError, match='no directory template'):
        layout.get(return_type='dir', target='subject')


def test_get_converts_paths_to_relative_when_absolute_paths_false(tmp_path):
    layout = make_layout(tmp_path, absolute_paths=False)
    subj = add_entity_to_layout(layout, make_entity('subject'))
    f1 = make_file(str(tmp_path / 'nested' / 'a.txt'),
                   {'subject': Tag(subj, '01')})
    add_file_to_layout(layout, f1)

    result = layout.get(return_type='file')
    assert result == [os.path.join('nested', 'a.txt')]


def test_get_respects_domain_specific_over_global_inclusions(tmp_path):
    layout = make_layout(tmp_path)
    subj = add_entity_to_layout(layout, make_entity('subject'))
    layout.include = ['keep']
    domain = Domain({'name': 'dom', 'include': ['keep']})
    domain.entities['subject'] = subj
    layout.domains['dom'] = domain

    f1 = make_file(str(tmp_path / 'keep_this.txt'), {'subject': Tag(subj, '01')},
                   domains=['dom'])
    f2 = make_file(str(tmp_path / 'drop_this.txt'), {'subject': Tag(subj, '02')},
                   domains=['dom'])
    add_file_to_layout(layout, f1)
    add_file_to_layout(layout, f2)

    assert layout.get(return_type='file') == [f1.path]


def test_get_returns_none_when_no_matches_for_objless_query(tmp_path):
    layout = make_layout(tmp_path)
    subj = add_entity_to_layout(layout, make_entity('subject'))
    f1 = make_file(str(tmp_path / 'a.txt'), {'subject': Tag(subj, '01')})
    add_file_to_layout(layout, f1)

    assert layout.get(return_type='file', subject='99') == []


def test_get_invalid_return_type_raises_value_error(tmp_path):
    layout = make_layout(tmp_path)
    subj = add_entity_to_layout(layout, make_entity('subject'))
    f1 = make_file(str(tmp_path / 'a.txt'), {'subject': Tag(subj, '01')})
    add_file_to_layout(layout, f1)

    with pytest.raises(ValueError, match='Invalid return_type'):
        layout.get(return_type='bogus')
