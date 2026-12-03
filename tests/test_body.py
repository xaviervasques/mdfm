"""Unit tests of the body core: rotations and Hermite interpolation.

(The SMPL+H forward kinematics and skinning tests, against the joints MoveAtlas computed for AMASS, left with
mdfm/body/smplh.py and the AMASS reader: plan decision P10, 2026-11-25.)
"""
import math

import torch

from mdfm.body.hermite import hermite
from mdfm.body.rotations import axis_angle_to_matrix, matrix_to_axis_angle, matrix_to_rot6d, rot6d_to_matrix

torch.manual_seed(0)


def test_rotation_round_trips():
    aa = torch.randn(500, 3) * 1.5
    aa = aa * (torch.rand(500, 1) * math.pi / aa.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(max=1.0)
    R = axis_angle_to_matrix(aa)
    eye = torch.eye(3).expand_as(R)
    assert torch.allclose(R @ R.transpose(-1, -2), eye, atol=1e-5)
    assert torch.allclose(torch.linalg.det(R), torch.ones(500), atol=1e-5)
    assert torch.allclose(axis_angle_to_matrix(matrix_to_axis_angle(R)), R, atol=1e-4)
    assert torch.allclose(rot6d_to_matrix(matrix_to_rot6d(R)), R, atol=1e-5)
    assert torch.allclose(axis_angle_to_matrix(torch.zeros(1, 3)), torch.eye(3)[None], atol=1e-7)


def test_hermite_interpolates_and_differentiates():
    rate = 100.0
    ts = torch.arange(0, 2, 1 / rate, dtype=torch.float64)
    y = torch.stack([torch.sin(2 * math.pi * 1.3 * ts), torch.cos(2 * math.pi * 0.7 * ts)], -1)
    assert torch.allclose(hermite(y, ts, rate), y, atol=1e-12)
    tq = torch.linspace(0.3, 1.7, 57, dtype=torch.float64)
    dy = torch.func.jvp(lambda t: hermite(y, t, rate), (tq,), (torch.ones_like(tq),))[1]
    true = torch.stack([2 * math.pi * 1.3 * torch.cos(2 * math.pi * 1.3 * tq),
                        -2 * math.pi * 0.7 * torch.sin(2 * math.pi * 0.7 * tq)], -1)
    assert (dy - true).abs().max() < 0.02 * true.abs().max()

