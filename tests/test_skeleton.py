"""Tests of the trainable body core (spec B4.2, docs/MFM_MODEL_CODE_SPEC_2026-09-28.md sections
2.1 and 7): the rsqrt Gram-Schmidt under nested jvp, yaw and geodesic helpers. The tests of the SMPL+H skeleton (its
joint-space shape basis, the gender-routed SkeletonBank, rest joints computed once per subject from betas, empty
state_dicts, forward kinematics against the MoveAtlas canonical record of an AMASS take, the GPU memory of its
forward kinematics) left with mdfm/body/smplh.py (plan decision P10); the open skeleton is tested in
tests/test_body_open.py and tests/test_mfm_open.py.
"""
import math

import torch
from torch.func import jvp

from mdfm.body.hermite import hermite
from mdfm.body.rotations import axis_angle_to_matrix, geodesic, rot6d_to_matrix, rot_y, yaw_angle

F64 = torch.float64


def _rot_x(phi):
    c, s = math.cos(phi), math.sin(phi)
    return torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=F64)


def _nested(f, t):
    """f(t), df/dt and d2f/dt2 by two nested torch.func.jvp calls."""
    ones = torch.ones_like(t)

    def df(tt):
        return jvp(f, (tt,), (ones,))

    (y, dy), (_, d2y) = jvp(df, (t,), (ones,))
    return y, dy, d2y


# rotations

def test_rot6d_backward_through_two_nested_jvp_passes_gradcheck():
    g = torch.Generator().manual_seed(0)
    y = torch.randn(4, 2, 6, generator=g, dtype=F64)  # 4 knots of 2 joints on the 100 Hz clock
    t = torch.tensor([0.004, 0.013, 0.026], dtype=F64)  # inside the three segments

    def derivs(yy):
        return _nested(lambda tt: rot6d_to_matrix(hermite(yy, tt, 100.0)), t)

    R, dR, d2R = derivs(y)
    assert d2R.abs().max() > 1.0  # a genuine second derivative, not a constant
    # the second derivative is the time derivative of the first (central difference inside a segment)
    h = 1e-6
    fd = (_nested(lambda tt: rot6d_to_matrix(hermite(y, tt, 100.0)), t + h)[1]
          - _nested(lambda tt: rot6d_to_matrix(hermite(y, tt, 100.0)), t - h)[1]) / (2 * h)
    assert (fd - d2R).abs().max() < 1e-5 * d2R.abs().max()
    assert torch.autograd.gradcheck(derivs, (y.clone().requires_grad_(True),))


def test_rot6d_gives_orthonormal_matrices():
    x = torch.randn(1000, 6, generator=torch.Generator().manual_seed(1), dtype=F64) * 3
    R = rot6d_to_matrix(x)
    eye = torch.eye(3, dtype=F64).expand_as(R)
    assert (R.transpose(-1, -2) @ R - eye).abs().max() < 1e-10
    assert (torch.linalg.det(R) - 1).abs().max() < 1e-10


def test_yaw_angle_and_geodesic():
    th = torch.linspace(-3.1, 3.1, 101, dtype=F64)
    assert (yaw_angle(rot_y(th)) - th).abs().max() < 1e-12
    # rot_y is the right-handed rotation about +y (the axis-angle (0, th, 0)): +z turns toward +x
    aa = torch.stack([torch.zeros_like(th), th, torch.zeros_like(th)], -1)
    assert (rot_y(th) - axis_angle_to_matrix(aa)).abs().max() < 1e-12
    ez = torch.tensor([0.0, 0.0, 1.0], dtype=F64)
    assert (rot_y(torch.tensor(math.pi / 2, dtype=F64)) @ ez - torch.tensor([1.0, 0.0, 0.0], dtype=F64)).abs().max() < 1e-12
    # a pitch about x after the yaw leaves the heading of +z unchanged
    assert (yaw_angle(rot_y(th) @ _rot_x(0.4)) - th).abs().max() < 1e-12
    # geodesic: rotation angle of R1^T R2, symmetric, zero on the diagonal
    d = geodesic(rot_y(th), rot_y(th.flip(0)))
    wrapped = torch.remainder(th - th.flip(0) + math.pi, 2 * math.pi) - math.pi
    assert (d - wrapped.abs()).abs().max() < 1e-9
    aa = torch.randn(200, 3, generator=torch.Generator().manual_seed(2), dtype=F64)
    aa = aa / aa.norm(dim=-1, keepdim=True) * torch.linspace(0.0, 3.1, 200, dtype=F64)[:, None]
    R = axis_angle_to_matrix(aa)
    Q = axis_angle_to_matrix(torch.randn(200, 3, generator=torch.Generator().manual_seed(3), dtype=F64))
    assert (geodesic(Q, Q @ R) - aa.norm(dim=-1)).abs().max() < 1e-9
    assert (geodesic(Q @ R, Q) - geodesic(Q, Q @ R)).abs().max() < 1e-12
    v = torch.zeros(3, dtype=F64, requires_grad=True)
    (geodesic(torch.eye(3, dtype=F64), axis_angle_to_matrix(v)) ** 2).backward()
    assert torch.isfinite(v.grad).all() and v.grad.abs().max() == 0
