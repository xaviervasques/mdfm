import importlib.util
import os
import re
import sys

import pytest

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TREE not in sys.path:
    sys.path.insert(0, TREE)
import mdfm  # noqa: E402,F401  (sets the torch cache folder before torch is imported)

# The GPU queue runner writes cache/runs/queue/SLOW while a long training runs slower than its baseline, and several
# probe scripts wait while that file exists. A test must never wait on the live queue: inside the tests the real
# tree's SLOW file reads as absent. Tests of the SLOW logic use their own temporary trees and are not affected.
_REAL_SLOW = os.path.normcase(os.path.normpath(os.path.join(TREE, "cache", "runs", "queue", "SLOW")))
_real_exists = os.path.exists


def _exists_without_live_slow(path):
    try:
        if os.path.normcase(os.path.normpath(os.fspath(path))) == _REAL_SLOW:
            return False
    except TypeError:
        pass
    return _real_exists(path)


@pytest.fixture(autouse=True)
def _ignore_live_slow_flag(monkeypatch):
    monkeypatch.setattr(os.path, "exists", _exists_without_live_slow)
    yield


# The v1 model's SMPL+H skeleton and the reference flag MDFM_SMPLH_REFERENCE left the working tree with plan decision
# P10 (2026-11-25): the flag opens nothing, so the suite no longer sets it and every test runs with the environment
# as a user's shell holds it.


# The marker "live" (task QROB): tests whose outcome follows files that queue jobs, readings or the MoveAtlas tree
# write or move, listed with their reasons in tests/live_tests.txt (helpers: tests/live_marker.py).
# scripts/run_suite.py decides its green marker with -m "not live" and runs -m live in a second pass that never
# blocks the queue.
_spec = importlib.util.spec_from_file_location("mdfm_tests_live_marker",
                                               os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_marker.py"))
LM = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LM)


def pytest_configure(config):
    config.addinivalue_line("markers", LM.LIVE_DOC)


# The public tree (a curated export, recognised by its generated PUBLIC_TREE.md) carries the code and the tests but
# not the run-time inputs of the working tree: the reports, the rule drafts, the proposals and the stores. There, and
# only there, a test that stops on one of those missing inputs is reported as skipped with the input's name, and a test
# that reads this tree's git history is skipped while the copy has none. In the working tree nothing changes: a
# missing input fails as before.
PUBLIC_COPY = os.path.isfile(os.path.join(TREE, "PUBLIC_TREE.md"))
if PUBLIC_COPY:
    # the public copy's machine defaults are placeholders: the synthetic patient's clip store goes to a folder of the
    # system's temporary directory, outside the tree, unless MDFM_SYNTH_VIEWER names one
    import tempfile
    os.environ.setdefault("MDFM_SYNTH_VIEWER", os.path.join(tempfile.gettempdir(), "mdfm_public_synth_viewer"))
_INPUT_DIRS = tuple(os.path.normcase(os.path.join(TREE, *d.split("/"))) + os.sep
                    for d in ("reports", "docs/rules", "docs/proposals", "docs/notes", "cache", "configs"))


def _missing_input(exc):
    """The tree-relative path of a missing run-time input named by a FileNotFoundError, or None."""
    names = [getattr(exc, "filename", None)] + [m.group(0) for m in re.finditer(r"[A-Za-z]:[\\/][^'\"\s]+", str(exc))]
    for n in names:
        if not n:
            continue
        p = os.path.normcase(os.path.normpath(os.path.join(TREE, os.fspath(n))))
        if p.startswith(_INPUT_DIRS) and not os.path.exists(p):
            return os.path.relpath(p, os.path.normcase(TREE)).replace(os.sep, "/")
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    if not PUBLIC_COPY or call.excinfo is None:
        return
    rep = outcome.get_result()
    exc = call.excinfo.value
    why = None
    placeholder = re.search(r"<(store|moveatlas|moveatlas-workdir|workdir|repo)>", str(exc))
    if isinstance(exc, FileNotFoundError) and _missing_input(exc):
        why = f"a run-time input of the working tree that this public copy does not carry: {_missing_input(exc)}"
    elif placeholder:
        # a machine default shipped as a placeholder (scripts/build_public_tree.py REDACTIONS): the reader sets its
        # variable (MOVEATLAS_ROOT, MDFM_OPEN_BODY_STORE, ...) to run the test
        why = f"a machine path shipped as <{placeholder.group(1)}>: set its variable to run this test"
    elif "not a git repository" in str(exc):
        why = "this public copy has no git history yet"
    if why and rep.failed:
        rep.outcome = "skipped"
        rep.longrepr = (str(item.path), item.location[1] or 0, why)


@pytest.hookimpl(tryfirst=True)            # before the deselection of -m reads the markers
def pytest_collection_modifyitems(config, items):
    LM.mark_items(items, TREE, pytest.mark.live)
