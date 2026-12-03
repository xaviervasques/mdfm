"""Tests of the leg-to-leg contact check of the synthetic patient, mdfm/synth/legcontact.py (shared change SH8):

- the leg skinning is the body model's one skinning call (viewer.knot_vertices) on the leg vertices, on the open
  body;
- the calibrations once read on the SMPL+H surface (the inner thigh band's width, the healthy walk's soft contacts,
  the distal band, the former walk's knees) were read again on the open body by their rules (open-body port, wave 3
  follow-up, D36 to D38; scripts/openbody_legcontact_calibration.py, reports/openbody/legcontact_calibration.json):
  the band is 0 (the rest thighs stand apart up to the crotch), the healthy walk holds both tolerances with its inner
  thighs apart, the former healthy walk fails the check (by its feet on the open body); the tests of the SMPL+H
  readings left with the reference (plan decision P10, 2026-11-25);
- the mesh gap agrees with a dense reference (barycentric samples against every nearby face) within ERR_TOL_M on
  knots of a healthy walk and of a walk whose knees pass into each other, near contact and in penetration; the
  fitted capsule model is recorded, not used;
- the sign: legs adducted step by step close their gap monotonically, cross zero and pass into each other; the
  validity entry fails beyond the tolerance and holds at rest;
- the classes: the soft zone is the thigh more than KNEE_ZONE_M above the knee (the foot never);
- the calibration on normal gait (2026-11-03): the healthy walk of gait.py (its base STEP_WIDTH_M, the swing guard)
  holds both tolerances, as the crouched narrow walk without the guard does not.
Procedural bodies in the neutral shape only; no store, lockbox, EVAL, CODY or care_pd record is read.
"""
import os
from dataclasses import replace

import numpy as np
import pytest
import torch

from mdfm import paths

HAVE_MA = os.path.exists(paths.smplh_model("neutral"))
pytestmark = pytest.mark.skipif(not HAVE_MA, reason="MoveAtlas SMPL+H model not found")


@pytest.fixture(scope="module")
def LC():
    torch.set_num_threads(2)
    from mdfm.synth import legcontact
    return legcontact


@pytest.fixture(scope="module")
def walk():
    from mdfm.synth import gait
    b, info = gait.generate(gait.NORMAL, duration_s=7.0, start_at_s=1.0, stop_at_s=5.0, seed=7)
    return b, info


@pytest.fixture(scope="module")
def narrow():
    """A crouched walk on a narrow base without the guard: the knees pass into each other."""
    from mdfm.synth import gait
    p = replace(gait.spastic_diplegic(2), swing_abduction_deg=(0.0, 0.0), swing_rotation_deg=(0.0, 0.0),
                toe_out_deg=(2.0, 2.0), step_width_m=0.05, leg_gap_m=None)
    b, info = gait.generate(p, duration_s=6.0, start_at_s=1.0, stop_at_s=4.5, seed=3)
    return b, info


def test_the_leg_skinning_is_the_mesh(LC, walk):
    from mdfm.synth.viewer import knot_vertices
    b, _ = walk
    ks = [0, 150, 333, 500]
    V = knot_vertices(b, ks)
    m = LC.leg_mesh()
    sk = LC.skin_legs(b.local_R().numpy()[ks], b.transl.numpy()[ks], m)
    for side in LC.SIDES:
        assert np.abs(sk[side] - V[:, m[side]["ids"]]).max() < 1e-9


def test_the_open_rest_legs_stand_apart(LC):
    """On the open body the rest legs stand apart with no band (the band's rule gives 0: the narrowest band whose rest
    gap is positive, D36) and the dense reference agrees."""
    assert LC.crotch_band_m() == LC.CROTCH_BAND_M == 0.0
    m = LC.leg_mesh()
    assert m["crotch_band_m"] == 0.0
    r = LC.rest_gap()
    assert 0.0 < r["gap_m"] < 0.2
    R = np.repeat(np.eye(3)[None, None], 22, 1)
    assert abs(LC.reference_gap(R, np.zeros((1, 3)), radius_m=0.08)[0] - r["gap_m"]) < LC.ERR_TOL_M
    for side in LC.SIDES:
        assert len(m[side]["ids"]) > 500 and m[side]["bnd"].any()
        assert m[side]["soft_point"].any() and not m[side]["soft_point"].all()


def test_the_open_healthy_walk_holds_both_tolerances(LC, walk):
    """The calibration read again on the open body (D37): the healthy walk of gait.py keeps its inner thighs apart
    (no soft contact: the SOFT_TOL_M rule holds with room) and no knee, shank or foot passes into the other leg
    beyond TOL_M."""
    b, _ = walk
    g = LC.leg_gap(b)
    v = LC.validity(b, g)
    assert v["ok"] and v["hard_min_m"] > -LC.TOL_M and v["soft_min_m"] > 0.0, v
    # the basis of the calibration still holds on the open body: the former healthy walk (the 0.09 m base without the
    # guard nor the turn's widening) fails the check, by its feet here (at the knee on SMPL+H)
    from mdfm.synth import gait
    p = replace(gait.NORMAL, step_width_m=0.09, leg_gap_m=None, turn_base_m=0.0)
    f, _ = gait.generate(p, duration_s=7.0, start_at_s=1.0, stop_at_s=5.0, seed=7)
    vf = LC.validity(f)
    assert not vf["ok"] and vf["hard_min_m"] < -LC.TOL_M and vf["hard_knots_beyond_tol"] > 0, vf


def test_the_mesh_gap_agrees_with_the_dense_reference(LC, walk, narrow):
    for b, _ in (walk, narrow):
        g = LC.leg_gap(b)
        h = g["gap_m"]
        # the deepest knot, a knot near contact and a knot a centimetre apart (when the walk has them)
        ks = sorted({int(np.argmin(h)), int(np.argmin(np.abs(h))), int(np.argmin(np.abs(h - 0.01)))})
        e = LC.mesh_error(b.local_R().numpy()[ks], b.transl.numpy()[ks])
        assert e["n_in_range"] >= 2
        assert e["max_error_m"] < LC.ERR_TOL_M, e
        # the fitted capsules are far coarser than the mesh (the reason the mesh is measured)
        assert e["capsule_max_error_m"] > 5 * LC.ERR_TOL_M


def test_adducted_legs_close_their_gap_and_pass_into_each_other(LC):
    from mdfm.synth.gait import _rot_axis
    deg = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    R = np.repeat(np.eye(3)[None, None], 22, 1).repeat(len(deg), 0)
    R[:, 1] = _rot_axis("z", -deg)                       # the left hip adducted (toward -x)
    R[:, 2] = _rot_axis("z", deg)                        # the right hip adducted (toward +x)
    g = LC.gap_from_pose(R, np.zeros((len(deg), 3)), cull_m=0.2)
    gap = g["gap_m"]
    assert np.all(np.diff(gap) < 0), gap
    assert gap[0] > 0.0 and gap[-1] < -LC.TOL_M
    assert g["hard_m"][-1] < -LC.TOL_M                   # the knees pass into each other


def test_the_validity_entry(LC, narrow):
    from mdfm.synth.body import Body
    b, _ = narrow
    v = LC.validity(b)
    assert not v["ok"] and v["hard_min_m"] < -LC.TOL_M and v["hard_knots_beyond_tol"] > 0
    assert v["hard_where"] is not None
    R = torch.eye(3, dtype=torch.float64).expand(3, 22, 3, 3)
    from mdfm.body.rotations import matrix_to_rot6d
    rest = Body(matrix_to_rot6d(R), torch.zeros(3, 3), torch.zeros(3, 2, dtype=torch.bool))
    vr = LC.validity(rest)
    assert vr["ok"] and vr["hard_min_m"] >= LC.CULL_M - 1e-12          # beyond the measured range


def test_the_soft_zone_is_the_thigh_above_the_knee(LC):
    m = LC.leg_mesh()
    from mdfm.synth.viewer import GENDERS, dominant_joint
    dom = dominant_joint(GENDERS[2])
    for side in LC.SIDES:
        s = m[side]
        a, f = LC.LEG[side][2:]
        foot = np.isin(dom[s["ids"]], (a, f))
        assert np.all(s["along_v"][foot] == LC.NO_ALONG)
        assert np.array_equal(s["soft_point"], s["along_point"] > LC.KNEE_ZONE_M)
        soft_v = s["along_v"] > LC.KNEE_ZONE_M
        # every soft vertex lies on the thigh (the hip's or the knee's, above the knee joint), most are the hip's
        assert np.all(np.isin(dom[s["ids"]][soft_v], LC.LEG[side][:2]))
        assert (dom[s["ids"]][soft_v] == LC.LEG[side][0]).mean() > 0.9
        assert s["soft_point"].any() and not s["soft_point"].all()

