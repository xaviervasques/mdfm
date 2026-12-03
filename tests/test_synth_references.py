"""The blind kit's three reference bodies (mdfm/synth/references.py; protocol section 10.1, decision (a)): their own
ids and series, seeds no catalogue series or gait clip uses, and the same ids in the render script."""
import importlib.util
import os

from mdfm.synth import base as B
from mdfm.synth import gait as G
from mdfm.synth import references as RF
from mdfm.synth.catalogue import catalogue_set
from mdfm.synth.exam import SEED as EXAM_SEED
from mdfm.synth.physio import series_seed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_for_ref_test", os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_three_references_each_their_own_series():
    specs = RF.specs(background=False)
    assert tuple(s.clip_id for s in specs) == RF.REFERENCE_IDS
    assert all(s.family == "reference" and s.level0 is None and s.grade == 0 for s in specs)
    assert [s.segment for s in specs] == ["E1", "E7", "E8"] and specs[0].scene == "chair"


def test_reference_seeds_are_used_by_no_catalogue_clip():
    cat = catalogue_set(background=False)
    ids = {s.clip_id for s in cat}
    assert not ids & set(RF.REFERENCE_IDS)
    assert not {series_seed(c) for c in ids} & {series_seed(c) for c in RF.REFERENCE_IDS}
    assert not 0 <= RF.REF_WALK_SEED - G.SEED <= 1000 and abs(RF.REF_WALK_SEED - EXAM_SEED) > 1000
    assert RF.REF_WALK_SEED not in (G.GAP_SEED, G.VEST_CLOSED_SEED)


def test_seated_reference_posture_is_not_the_catalogues():
    sit = B.POSTURES["sit"]
    assert set(RF.SIT_REFERENCE) >= set(sit)
    assert any(RF.SIT_REFERENCE[j] != sit[j] for j in sit)
    assert RF.SIT_REFERENCE[0] != sit[0] and RF.SIT_REFERENCE[4] != sit[4]


def test_render_script_names_the_same_references():
    # the kit's own copy (blind_rating_kit.REF_RENDER_IDS) is checked in tests/test_blind_rating.py
    assert tuple(_script("render_skeleton_catalogue").REFERENCE_IDS) == RF.REFERENCE_IDS
