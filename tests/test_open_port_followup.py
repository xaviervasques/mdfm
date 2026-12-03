"""Step M4's follow-up on the open body (docs/MODEL_OPEN_PORT_PLAN.md): the rest-joint term, the dev and G1 splits of
the open store, G3's open self-check walks and the G1 harness on the open sets (the halves, the guards)."""
import importlib.util
import os
from dataclasses import replace

import numpy as np
import pytest
import torch

from mdfm.train import config as CF
from mdfm.train import losses as LS

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(TREE, "scripts", name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_sup_rest_is_off_and_out_of_the_canonical_json_by_default():
    v1 = CF.load(os.path.join(TREE, "configs", "stage1_pilot.yaml"))
    assert tuple(v1.losses.sup_rest) == (0.0, 0.0) and "sup_rest" not in CF.to_dict(v1)["losses"]
    assert LS.LossConfig().sup_rest == (0.0, 0.0)
    on = replace(v1, losses=replace(v1.losses, sup_rest=(1.0, 1.0)))
    assert any("open body's rest-joint term" in p for p in CF.body_problems(on))
    assert CF.to_dict(on)["losses"]["sup_rest"] in ([1.0, 1.0], (1.0, 1.0))


def test_sup_rest_scores_the_shape_and_its_gradient_closes_the_gap():
    from mdfm.body.openbody import LatentSkeletonBank
    sk = LatentSkeletonBank(torch.float64)
    true = torch.tensor([[0.5, -1.0, 0.0, 0.2, 0.3, 2.0]], dtype=torch.float64)
    mu = (true + 0.4).clone().requires_grad_(True)
    has = torch.tensor([True])
    t0 = LS.sup_rest(mu, true, torch.tensor([2]), sk, has)
    assert float(t0) > 0
    t0.sum().backward()
    with torch.no_grad():
        mu2 = mu - 1e-5 * mu.grad
    assert float(LS.sup_rest(mu2, true, torch.tensor([2]), sk, has)) < float(t0)
    assert float(LS.sup_rest(true, true, torch.tensor([2]), sk, has)) == 0.0
    assert float(LS.sup_rest(mu.detach(), true, torch.tensor([2]), sk, torch.tensor([False]))) == 0.0


def test_store_splits_have_their_own_roots():
    from mdfm.data import open_body_store as OS
    assert OS.store_root(None, "train") != OS.store_root(None, "dev") != OS.store_root(None, "g1")
    assert OS.store_root(None, "g1").replace("\\", "/").endswith("cache/g1/g1_open_v1/bodies")
    with pytest.raises(ValueError):
        OS.store_root(None, "lockbox")
    B = _script("build_open_body_store")
    assert B.SPLITS == ("train", "dev", "g1")
    assert B.store_root(None, "dev").endswith("bodies_open_v1_dev")


def test_g3_open_walk_rules_equal_g2s():
    from mdfm.gates import g3
    G2 = _script("g2_open_render")
    assert g3.OPEN_WALK_RULES == G2.WALK_RULES


def test_g1_open_halves_follow_the_rule():
    from mdfm.gates import g1_open as GO
    a = GO.halves("gait120", [f"gait120:S{i:03d}" for i in range(19)])
    b = GO.halves("gait120", [f"gait120:S{i:03d}" for i in reversed(range(19))])
    assert a == b and len(a[0]) == 10 and len(a[1]) == 9 and not set(a[0]) & set(a[1])
    c = GO.halves("stroke_gait_vancriekinge", [f"s{i}" for i in range(40)])
    assert len(c[0]) == 20 and len(c[1]) == 20


def test_g1_open_halves_file_is_the_draw_and_holds_no_lockbox_person():
    from mdfm.gates import g1_open as GO
    if not os.path.exists(GO.HALVES_JSON):
        pytest.skip("halves not drawn")
    hv = GO.read_halves()
    assert GO.check_halves(hv)
    for split in ("dev", "calib"):
        assert {s: len(v) for s, v in hv["halves"][split].items()} == \
            ({"gait120": 10, "stroke_gait_vancriekinge": 20} if split == "dev"
             else {"gait120": 9, "stroke_gait_vancriekinge": 20})


def test_g1_open_refuses_the_lockbox():
    from mdfm.data.canonical import Refused
    from mdfm.gates import g1_open as GO
    with pytest.raises(Refused):
        GO.OpenG1Set("lockbox")
    with pytest.raises(Refused):
        GO.build_shard("lockbox", "gait120", [], GO.default_root())


def test_g1_open_window_starts_keep_a_one_second_tail():
    from mdfm.gates import g1_open as GO
    assert GO.window_starts(1150) == [(0, 1000), (1000, 150)]
    assert GO.window_starts(1050) == [(0, 1000)]
    assert GO.window_starts(99) == []
    assert np.isclose(GO.MIN_WINDOW_S, 1.0)


def test_open_bodies_inherit_the_licence_rows_of_their_sources():
    from mdfm.train import provenance as PV
    lists = {PV.OPEN_BODIES: ["a"], "gait120": ["b"]}
    assert PV.licence_sources(lists, ["cmu_mocap", "style100"]) == ["cmu_mocap", "gait120", "style100"]
    with pytest.raises(PV.ProvenanceError):
        PV.licence_sources(lists, None)
    assert PV.licence_sources({"gait120": ["b"]}) == ["gait120"]
    rows = PV.licences(PV.licence_sources(lists, ["cmu_mocap", "style100"]))["rows"]
    assert set(rows) == {"cmu_mocap", "gait120", "style100"}


def test_straight_frames_reads_a_line_and_a_circle():
    from mdfm.readouts.straight import straight_frames, turn_deg
    t = np.arange(0, 10, 0.01)
    line = np.stack([0.0 * t, 1.2 * t], 1)
    assert straight_frames(line).all()
    circle = np.stack([3 * np.sin(0.4 * t), 3 * np.cos(0.4 * t)], 1)    # 0.4 rad/s, 23 deg/s
    assert not straight_frames(circle)[100:-100].any() and turn_deg(circle)[500] > 15


def test_open_turning_rule_names_the_g2_walks():
    from mdfm.gates import g3
    C = _script("check_learnability")
    assert C.OPEN_WALK_RULES == g3.OPEN_WALK_RULES
    assert C.OPEN_WALK_SPEED == 0.4 and C.OPEN_TURNING_SHARE == 0.25 and C.TURN_SEED == 31


def test_g3_open_walk_draw_is_one_walk_per_person():
    from mdfm.data import open_body_store as OS
    from mdfm.gates import g3
    if not os.path.exists(os.path.join(OS.store_root(None, "dev"), "hashes.json")):
        pytest.skip("the open dev store is not built")
    st = OS.OpenTrainStore(split="dev", check=False)
    a = g3.open_walk_draw(st, 20)
    assert a == g3.open_walk_draw(st, 20) and len(a) == 20
    persons = [st.takes.at[i, "person_id"] for i in a]
    assert len(set(persons)) == 20 and len({st.takes.at[i, "source"] for i in a}) > 1
