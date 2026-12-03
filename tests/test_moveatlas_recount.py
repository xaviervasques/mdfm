"""scripts/moveatlas_recount.py reproduces the figures frozen on 2026-09-15 at the commit that froze them (86ae535,
a fixed commit of the MoveAtlas history): the recount's rules are the freeze's. Skipped where the MoveAtlas tree or
that commit is absent."""
import importlib.util
import os
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MA = os.environ.get("MOVEATLAS_ROOT", "<moveatlas>").replace("\\", "/")
FREEZE_COMMIT = "86ae535"


def _has_commit():
    if not os.path.isdir(os.path.join(MA, ".git")):
        return False
    r = subprocess.run(["git", "-c", f"safe.directory={MA}", "-C", MA, "cat-file", "-e", f"{FREEZE_COMMIT}^{{commit}}"],
                       capture_output=True)
    return r.returncode == 0


@pytest.mark.skipif(not _has_commit(), reason="the MoveAtlas tree or its freeze commit is not on this machine")
def test_recount_reproduces_the_freeze():
    spec = importlib.util.spec_from_file_location("moveatlas_recount_t", os.path.join(ROOT, "scripts",
                                                                                      "moveatlas_recount.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    r = m.recount(MA, FREEZE_COMMIT)
    fz, h = r["frozen"], r["harmonized_all"]
    assert (r["registry_rows"], r["catalogued_datasets"], r["catalogued_human"]) == \
        (fz["registry_rows"], fz["catalogued_datasets"], fz["catalogued_human"])
    assert (h["datasets"], h["records"], h["subjects_distinct"], h["records_fps_unknown"]) == \
        (fz["harmonized_datasets"], fz["harmonized_records"], fz["subjects_distinct"], fz["records_fps_unknown"])
    assert round(h["hours"]) == fz["harmonized_hours"] and h["subjects_in_2plus_families"] == \
        fz["subjects_in_2plus_families"]
    assert r["zenodo_dataset_records"] == fz["published_records"] and r["harmonized_added_since_freeze"]["ids"] == []
