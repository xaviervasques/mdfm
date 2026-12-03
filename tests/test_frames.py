"""Tests of the window frame, floor, contacts and treadmill belt frame (spec B4.4,
docs/MFM_MODEL_CODE_SPEC_2026-09-28.md sections 2.1 and 7): a world yaw leaves heading-frame joints
unchanged; frame_knots equals the frame of the joints through forward kinematics; hips_heading; the
floor rule; contact labels of one take and per-row floors; a foot that never stands gives no belt and no treadmill;
the Galilean shift. The frame tests run on a synthetic walk on the open body's rest skeleton (openbody.
LatentSkeletonBank at u = 0); joint velocities come from KnotBatch.kinematics in float64. (The tests on AMASS
takes, contacts on a KIT stand and walk and the BMLrub treadmill walk and jog, left with the AMASS reader and the
SMPL+H body: plan decision P10, 2026-11-25.)
"""
import math

import numpy as np
import pytest
import torch

from mdfm.body import frames as F
from mdfm.body.rotations import rot6d_to_matrix, rot_y, yaw_angle

F64 = torch.float64
WALK = "synthetic walk"
_CACHE = {}


def _take(take):
    """Body of the synthetic walk on the 100 Hz clock, float64 (6 s: every joint swinging, the root yawing slowly, the
    pelvis moving forward): r6, tr, rest (22, 3), joints J, velocities V (T, 22, 3) and global rotations R
    (T, 22, 3, 3) at every knot."""
    if take in _CACHE:
        return _CACHE[take]
    from mdfm.body.kinematics import KnotBatch
    from mdfm.body.openbody import LatentSkeletonBank
    from mdfm.body.rotations import axis_angle_to_matrix, matrix_to_rot6d
    with torch.no_grad():
        rest = LatentSkeletonBank(F64).rest(torch.zeros(1, 6, dtype=F64))[0]
    T = 600
    t = torch.arange(T, dtype=F64) / 100.0
    j = torch.arange(22, dtype=F64)[None, :, None]
    aa = 0.3 * torch.sin(2 * math.pi * 1.1 * t[:, None, None] + 0.4 * j) * torch.tensor([1.0, 0.5, 0.25], dtype=F64)
    aa[:, 0] = torch.stack([0.05 * torch.sin(2 * math.pi * 1.1 * t), 0.5 * torch.sin(2 * math.pi * 0.2 * t),
                            0.03 * torch.sin(2 * math.pi * 2.2 * t)], -1)
    r6 = matrix_to_rot6d(axis_angle_to_matrix(aa))
    tr = torch.stack([0.05 * torch.sin(2 * math.pi * 0.5 * t), 0.9 + 0.02 * torch.sin(2 * math.pi * 2.2 * t), 1.1 * t],
                     -1)
    kin = KnotBatch(r6[None], tr[None], rest[None]).kinematics(torch.zeros(T, dtype=torch.int64), t)
    out = {"r6": r6, "tr": tr, "rest": rest, "J": kin.p.detach(), "V": kin.v.detach(), "R": kin.R.detach()}
    _CACHE[take] = out
    return out


# ---------------------------------------------------------------- window frame

def test_world_yaw_leaves_heading_frame_joints_unchanged():
    b = _take(WALK)
    J, R = b["J"], b["R"]
    starts, T = (0, 150, 300), 200
    Jw = torch.stack([J[s:s + T] for s in starts])
    Rw = torch.stack([R[s:s + T, 0] for s in starts])
    centre = torch.tensor([100, 37, 150])
    Ry, o = F.heading_frame(Jw, Rw, centre)
    base = F.apply_frame(Jw, Ry, o)
    for theta, shift in ((0.7, (1.3, 0.0, -2.1)), (-2.9, (-0.4, 0.0, 5.0)), (math.pi, (0.0, 0.0, 0.0))):
        C = rot_y(torch.tensor(theta, dtype=F64))
        d = torch.tensor(shift, dtype=F64)
        J2 = Jw @ C.T + d
        R2 = C @ Rw
        Ry2, o2 = F.heading_frame(J2, R2, centre)
        assert torch.allclose(F.apply_frame(J2, Ry2, o2), base, atol=1e-6, rtol=0)
        assert torch.allclose(F.rotate_frame(R2, Ry2), F.rotate_frame(Rw, Ry), atol=1e-9, rtol=0)
    # at the centre knot: pelvis x and z at 0, heading +z, floor height kept
    rows = torch.arange(3)
    p = base[rows, centre, 0]
    assert torch.allclose(p[:, [0, 2]], torch.zeros(3, 2, dtype=F64), atol=1e-12)
    assert torch.allclose(p[:, 1], Jw[rows, centre, 0, 1], atol=1e-12)
    assert torch.allclose(yaw_angle(F.rotate_frame(Rw, Ry)[rows, centre]), torch.zeros(3, dtype=F64), atol=1e-12)


def test_frame_knots_equals_the_frame_of_the_joints():
    from mdfm.body.joints import fk
    b = _take(WALK)
    r6 = torch.stack([b["r6"][0:200], b["r6"][250:450]])
    tr = torch.stack([b["tr"][0:200], b["tr"][250:450]])
    rest = b["rest"].expand(2, 22, 3)
    J, Rg = fk(rot6d_to_matrix(r6), tr, rest[:, None])
    Ry, o = F.heading_frame(J, Rg[:, :, 0], 100)
    r6f, trf = F.frame_knots(r6, tr, rest[:, 0], Ry, o)
    Jf, Rf = fk(rot6d_to_matrix(r6f), trf, rest[:, None])
    assert torch.allclose(Jf, F.apply_frame(J, Ry, o), atol=1e-9, rtol=0)
    assert torch.allclose(Rf, F.rotate_frame(Rg, Ry), atol=1e-9, rtol=0)
    assert torch.equal(r6f[:, :, 1:], r6[:, :, 1:])


def test_hips_heading():
    from mdfm.kernels.camera import SMPL_TO_CANONICAL_15
    b = _take(WALK)
    c15 = b["J"][:, SMPL_TO_CANONICAL_15]
    valid = torch.ones(c15.shape[:2], dtype=torch.bool)
    h0 = F.hips_heading(c15, valid)
    for theta in (0.4, -1.7, 3.0):
        h = F.hips_heading(c15 @ rot_y(torch.tensor(theta, dtype=F64)).T, valid)
        assert abs(math.remainder(float(h - h0) - theta, 2 * math.pi)) < 1e-9
    # on the walk the hip line and the root heading agree within 0.2 rad at the centre knot
    c = c15.shape[0] // 2
    assert abs(math.remainder(float(h0 - yaw_angle(b["R"][c, 0])), 2 * math.pi)) < 0.2
    # the nearest frame with both hips valid is used; none raises
    pose = torch.zeros(5, 15, 3, dtype=F64)
    pose[:, F.C15_LEFT_HIP] = torch.tensor([0.1, 0.9, 0.0], dtype=F64)
    pose[:, F.C15_RIGHT_HIP] = torch.tensor([-0.1, 0.9, 0.0], dtype=F64)
    pose[1, F.C15_LEFT_HIP] = torch.tensor([0.0, 0.9, -0.1], dtype=F64)   # heading pi / 4 at frame 1
    ok = torch.ones(5, 15, dtype=torch.bool)
    assert float(F.hips_heading(pose, ok)) == 0.0
    assert abs(float(F.hips_heading(pose, ok, centre=1)) - math.pi / 4) < 1e-12
    ok[2, F.C15_RIGHT_HIP] = False
    assert abs(float(F.hips_heading(pose, ok)) - math.pi / 4) < 1e-12   # frames 1 and 3 tie: the earlier
    with pytest.raises(ValueError):
        F.hips_heading(pose, torch.zeros(5, 15, dtype=torch.bool))


# ---------------------------------------------------------------- floor and contacts

def test_floor_height_is_the_quantile_of_the_lowest_foot_joint():
    g = torch.Generator().manual_seed(0)
    J = torch.randn(2, 300, 22, 3, generator=g, dtype=F64)
    got = F.floor_height(J)
    low = np.minimum(J[..., 10, 1].numpy(), J[..., 11, 1].numpy())
    assert np.allclose(got.numpy(), np.percentile(low, 2.0, axis=-1), atol=1e-12)


# ---------------------------------------------------------------- treadmill and belt frame

def test_no_stance_knot_gives_no_belt_and_no_treadmill():
    # both feet 0.3 m above the given floor at every knot, moving fast: no stance knot, no belt
    T = 200
    J = torch.zeros(T, 22, 3, dtype=F64)
    J[:, :, 1] = 1.0
    J[:, list(F.FEET), 1] = 0.3
    J[:, F.NECK, 1] = 1.5
    J[:, list(F.FEET), 2] = torch.arange(T, dtype=F64)[:, None] / 100.0     # 1 m/s along z
    s = F.treadmill_stats(J, floor=0.0)
    assert s["n_stance"] == 0 and math.isnan(s["foot_speed"]) and s["balance"] == 0.0 and not s["treadmill"]
    assert torch.equal(s["belt"], torch.zeros(3, dtype=F64))
    tr = torch.randn(T, 3, dtype=F64)
    assert torch.equal(F.belt_frame(tr, J, floor=0.0), tr)
    assert not bool(F.contact_labels(J[None], floor=0.0).any())


def test_contact_labels_of_one_take_and_per_row_floors():
    # a single take (T, 22, 3) gives (T, 2); a floor per row equals row-by-row calls
    g = torch.Generator().manual_seed(1)
    J = torch.rand(2, 60, 22, 3, generator=g, dtype=F64) * 0.2
    V = torch.randn(2, 60, 22, 3, generator=g, dtype=F64) * 0.3
    floor = torch.tensor([0.02, 0.08], dtype=F64)
    both = F.contact_labels(J, vel=V, floor=floor)
    assert both.shape == (2, 60, 2) and 0 < int(both.sum()) < both.numel()
    for b in range(2):
        one = F.contact_labels(J[b], vel=V[b], floor=float(floor[b]))
        assert one.shape == (60, 2) and torch.equal(one, both[b])
        assert torch.equal(F.contact_labels(J[b], vel=V[b]), F.contact_labels(J[b:b + 1], vel=V[b:b + 1])[0])


def test_galilean_shift_is_linear_in_time():
    x = torch.zeros(5, 2, 3, dtype=F64)
    v = torch.tensor([1.0, 0.0, -2.0], dtype=F64)
    y = F.galilean_shift(x, v, rate=50.0)
    assert torch.allclose(y[:, 0], -torch.arange(5, dtype=F64)[:, None] / 50.0 * v)
    assert torch.equal(y[:, 0], y[:, 1])
