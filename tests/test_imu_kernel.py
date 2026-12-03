"""Unit tests of the IMU kernel (design section 3) on a synthetic motion and on a static pose, on the open body's
rest skeleton (openbody.LatentSkeletonBank at u = 0). (The standing AMASS take on the SMPL+H skeleton these tests read,
and the plausibility of the IMU readings on it, left with plan decision P10, 2026-11-25.)"""
import math

import torch

from mdfm.body.rotations import axis_angle_to_matrix, matrix_to_rot6d, skew


def _open_rest():
    """(22, 3) m float64: the open body's rest skeleton at the latent origin."""
    from mdfm.body.openbody import LatentSkeletonBank
    with torch.no_grad():
        return LatentSkeletonBank(torch.float64).rest(torch.zeros(1, 6, dtype=torch.float64))[0]


def _trajectory():
    """A calm synthetic 2 s motion on the 100 Hz body clock: every joint swinging slowly about its own axes."""
    from mdfm.body.trajectory import BodyTrajectory
    t = torch.arange(200, dtype=torch.float64) / 100.0
    j = torch.arange(22, dtype=torch.float64)[None, :, None]
    aa = 0.2 * torch.sin(2 * math.pi * 0.8 * t[:, None, None] + 0.4 * j) * torch.tensor([1.0, 0.5, 0.25],
                                                                                       dtype=torch.float64)
    tr = torch.stack([0.03 * torch.sin(2 * math.pi * 0.5 * t), 0.9 + 0.01 * torch.sin(2 * math.pi * t), 0.2 * t], -1)
    return BodyTrajectory(None, matrix_to_rot6d(axis_angle_to_matrix(aa)), tr, None, rate=100.0,
                          rest=_open_rest()), 100.0


def test_static_pose_reads_gravity_and_no_rotation():
    from mdfm.body.trajectory import BodyTrajectory
    from mdfm.kernels.imu import G, imu
    R = torch.eye(3, dtype=torch.float64).expand(50, 22, 3, 3).clone()
    traj = BodyTrajectory(None, matrix_to_rot6d(R), torch.zeros(50, 3, dtype=torch.float64), None, rest=_open_rest())
    t = torch.linspace(0.05, 0.4, 20, dtype=torch.float64)
    acc, gyro = imu(traj, t, joint=4, offset=torch.tensor([0.0, -0.2, 0.05], dtype=torch.float64))
    assert torch.allclose(acc, torch.tensor([0.0, G, 0.0], dtype=torch.float64).expand_as(acc), atol=1e-9)
    assert gyro.abs().max() < 1e-9
    acc0, _ = imu(traj, t, joint=4, offset=torch.zeros(3, dtype=torch.float64), gravity_removed=True)
    assert acc0.abs().max() < 1e-9


def test_rigid_body_decomposition_and_gyro():
    from mdfm.body.hermite import hermite  # noqa: F401
    traj, fps = _trajectory()
    # mid-interval times: a finite difference across a knot of the C1 interpolant is not exact
    t = (torch.arange(20, 160, 3, dtype=torch.float64) + 0.5) / fps
    r = torch.tensor([0.03, -0.12, 0.04], dtype=torch.float64)
    k = 4  # left knee joint: the sensor sits on the left shank
    p0, v0, a0, R, w, wdot = traj.point_kinematics(t, k, torch.zeros(3, dtype=torch.float64))
    ps, vs, as_, Rs, ws, _ = traj.point_kinematics(t, k, r)
    rw = (R @ r[:, None])[..., 0]
    pred = a0 + torch.cross(wdot, rw, dim=-1) + torch.cross(w, torch.cross(w, rw, dim=-1), dim=-1)
    assert (as_ - pred).abs().max() < 1e-6 * max(1.0, as_.abs().max().item())
    # angular velocity against a central finite difference of the rotation
    dt = 1e-6
    _, Rp = traj.point_at(t + dt, k, r)
    _, Rm = traj.point_at(t - dt, k, r)
    Rdot = (Rp - Rm) / (2 * dt)
    w_fd = torch.stack([(Rdot @ R.transpose(-1, -2))[:, 2, 1], (Rdot @ R.transpose(-1, -2))[:, 0, 2],
                        (Rdot @ R.transpose(-1, -2))[:, 1, 0]], -1)
    assert (w - w_fd).abs().max() < 1e-4 * max(1.0, w.abs().max().item())
    # velocity against a finite difference of the position
    pp, _ = traj.point_at(t + dt, k, r)
    pm, _ = traj.point_at(t - dt, k, r)
    assert ((pp - pm) / (2 * dt) - vs).abs().max() < 1e-5 * max(1.0, vs.abs().max().item())


def test_skew_cross_consistency():
    a, b = torch.randn(10, 3), torch.randn(10, 3)
    assert torch.allclose((skew(a) @ b[..., None])[..., 0], torch.cross(a, b, dim=-1), atol=1e-6)
