"""Cleaner patch (final report): an iFixFlakies style repair of order dependent victims, made from the suite's own tests.

iFixFlakies (Shi et al., FSE 2019) fixes a victim by running the statements of a cleaner, a test that resets what the
polluter changed, before the victim. This conftest does that without editing the test file: cleaners.json, next to it,
maps each victim (test function name) to the cleaner that cleaner_search.py found for it, and before each victim runs,
the whole cleaner test (setup, body and teardown) runs first, unlogged. A cleaner that fails is ignored. Nothing else in
the suite changes, so only the victims with a cleaner can be repaired.
"""
import json
import os

import pytest
from _pytest.runner import runtestprotocol

_MAP = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cleaners.json")))
_ITEMS = {}


def pytest_collection_modifyitems(session, config, items):
    for it in items:
        _ITEMS.setdefault(it.name.split("[")[0], it)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    cleaner = _ITEMS.get(_MAP.get(item.name.split("[")[0], ""))
    if cleaner is not None and cleaner is not item:
        try:
            runtestprotocol(cleaner, nextitem=item, log=False)
        except Exception:
            pass
    yield
