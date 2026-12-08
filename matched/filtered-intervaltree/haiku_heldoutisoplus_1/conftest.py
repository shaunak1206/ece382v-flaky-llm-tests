"""Mitigation M2+ (final report): M2 plus two resets M2 lacks, added for the two mechanisms M2 left in Progress Report 3.

Everything in isolate_conftest.py (M1 seeding, the up-front import, and restoring sys.modules, module globals,
sys.path, os.environ and the working directory after every test), and also, after every test:
  class attributes: every class defined in a project module (found in the globals of loaded project modules) gets its
    attributes back. BT-Tracker's decorator assigns cls.finished, which replaces a property with a boolean for the rest
    of the process; M2 restores module globals but not the classes they hold.
  temporary files: the garbage collector runs (so objects that clean up in __del__ do so now), and files and folders
    created in the temporary directory during the test are removed. kindle-maker's generated fixture names a folder
    after id(object()), and a reused address meets a folder that still exists.
Tuned on those two projects (BT-Tracker in the order dependent arm, kindle-maker in the held out sample), so the final
report evaluates it on the other projects too and counts the stable tests it breaks.
"""
import functools
import gc
import shutil
import tempfile
import os
import random
import sys
import types

import pytest

SKIP = ("_pytest", "pytest", "pluggy", "py", "_hypothesis", "hypothesis", "sys", "builtins", "__main__")


def _seed():
    random.seed(0)
    try:
        import numpy
        numpy.random.seed(0)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(0)
    except ImportError:
        pass


def pytest_collection_modifyitems(items):
    for item in items:
        fn = getattr(item, "obj", None)
        if not callable(fn) or not hasattr(item, "funcargs"):
            continue

        @functools.wraps(fn)
        def seeded(*args, __fn=fn, **kwargs):
            _seed()
            return __fn(*args, **kwargs)

        item.obj = seeded


def _project_packages(root):
    # top level packages and modules of the project checkout this suite was copied into (its parent folder)
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        mod = name[:-3] if name.endswith(".py") else name
        if not mod.isidentifier() or mod.startswith(("test", "zz_", "doc", "example", "setup", "conftest", "_")): continue
        if (os.path.isdir(path) and os.path.exists(os.path.join(path, "__init__.py"))) or (name.endswith(".py") and os.path.isfile(path)):
            yield mod
    if os.path.isdir(os.path.join(root, "src")):
        yield from _project_packages(os.path.join(root, "src"))


def pytest_sessionstart(session):
    # Import the code under test once before any test runs, so that its dependencies are never imported for the
    # first time inside a test that patches the import system (jmcm), where they would be left half initialized.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for mod in _project_packages(root):
        try:
            __import__(mod)
        except BaseException:
            pass


def _skip(name):
    return name.split(".")[0] in SKIP


_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROJECT = set()


def _project_classes(modules):
    # classes defined in the project's own modules, reachable from the globals of loaded project modules
    if not _PROJECT:
        _PROJECT.update(_project_packages(_ROOT))
    out = {}
    for n, m in modules.items():
        if m is None or n.split(".")[0] not in _PROJECT: continue
        for v in list(vars(m).values()):
            if isinstance(v, type) and (getattr(v, "__module__", "") or "").split(".")[0] in _PROJECT:
                out[id(v)] = v
    return list(out.values())


def _tmp_entries():
    try:
        return set(os.listdir(tempfile.gettempdir()))
    except OSError:
        return set()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    classes = _project_classes(sys.modules)
    class_attrs = [(c, dict(vars(c))) for c in classes]
    tmp_before = _tmp_entries()
    modules = dict(sys.modules)
    globals_ = {n: dict(vars(m)) for n, m in modules.items() if m is not None and not _skip(n) and hasattr(m, "__dict__")}
    path, environ, cwd = list(sys.path), dict(os.environ), os.getcwd()
    yield
    for n, m in modules.items():
        if sys.modules.get(n) is not m:
            sys.modules[n] = m
    for n, snap in globals_.items():
        d = vars(modules[n])
        # a submodule imported during the test is bound on its parent package; keep that binding
        for k in [k for k in d if k not in snap and not isinstance(d[k], types.ModuleType)]:
            del d[k]
        for k, v in snap.items():
            if d.get(k, d) is not v:
                d[k] = v
    sys.path[:] = path
    if dict(os.environ) != environ:
        os.environ.clear(); os.environ.update(environ)
    if os.getcwd() != cwd:
        os.chdir(cwd)
    for c, snap in class_attrs:
        d = vars(c)
        for k in [k for k in d if k not in snap and k not in ("__dict__", "__weakref__")]:
            try:
                delattr(c, k)
            except (AttributeError, TypeError):
                pass
        for k, v in snap.items():
            if k in ("__dict__", "__weakref__", "__doc__"): continue
            if d.get(k, d) is not v:
                try:
                    setattr(c, k, v)
                except (AttributeError, TypeError):
                    pass
    gc.collect()
    tmp = tempfile.gettempdir()
    for name in _tmp_entries() - tmp_before:
        p = os.path.join(tmp, name)
        if name.startswith(("pytest-of-", "pymp-")): continue  # pytest's own tmp_path root and multiprocessing
        try:
            shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.unlink(p)
        except OSError:
            pass
