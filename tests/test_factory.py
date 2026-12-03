"""Tests of the virtual IMU factory against the single-sensor kernel and the canonical contract.

The body is a synthetic 3 s motion on the open body's rest skeleton (openbody.LatentSkeletonBank at u = 0); the
standing AMASS take on the SMPL+H skeleton it used left with plan decision P10 (2026-11-25)."""
import math

import torch


def _open_rest():
    """(22, 3) m float64: the open body's rest skeleton at the latent origin."""
    from mdfm.body.openbody import LatentSkeletonBank
    with torch.no_grad():
        return LatentSkeletonBank(torch.float64).rest(torch.zeros(1, 6, dtype=torch.float64))[0]


def _traj():
    """A 3 s trajectory at 100 Hz: every joint swinging about its own axes, the pelvis walking forward and bobbing."""
    from mdfm.body.rotations import axis_angle_to_matrix, matrix_to_rot6d
    from mdfm.body.trajectory import BodyTrajectory
    t = torch.arange(300, dtype=torch.float64) / 100.0
    j = torch.arange(22, dtype=torch.float64)[None, :, None]
    ax = torch.tensor([1.0, 0.5, 0.25], dtype=torch.float64)
    aa = 0.3 * torch.sin(2 * math.pi * 1.1 * t[:, None, None] + 0.4 * j) * ax
    aa[:, 0] = aa[:, 0] * 0.3
    tr = torch.stack([0.05 * torch.sin(2 * math.pi * 0.5 * t), 0.02 * torch.sin(2 * math.pi * 2.2 * t), 1.1 * t], -1)
    return BodyTrajectory(None, matrix_to_rot6d(axis_angle_to_matrix(aa)), tr, None, rest=_open_rest())


def test_factory_matches_single_sensor_kernel():
    from mdfm.factory.imu_render import G0, SITES, render, site_table
    from mdfm.kernels.imu import imu
    traj = _traj()
    t = torch.linspace(0.3, 2.5, 23, dtype=torch.float64)
    sig, loc, ch = render(traj, t)
    assert sig.shape == (23, 14, 9) and loc.all() and ch[:, :6].all() and not ch[:, 6:].any()
    table = site_table(traj.rest)
    for s in ("shank_L", "wrist_R", "lower_back", "foot_R"):
        k, off = table[s]
        acc, gyro = imu(traj, t, joint=k, offset=off)
        j = SITES.index(s)
        assert torch.allclose(sig[:, j, 0:3].double(), acc / G0, atol=1e-5)
        assert torch.allclose(sig[:, j, 3:6].double(), torch.rad2deg(gyro), atol=1e-3)


def test_standing_reads_one_g_everywhere_and_device_model_behaves():
    from mdfm.body.rotations import matrix_to_rot6d
    from mdfm.body.trajectory import BodyTrajectory
    from mdfm.factory.imu_render import Device, render
    R = torch.eye(3, dtype=torch.float64).expand(40, 22, 3, 3).clone()
    traj = BodyTrajectory(None, matrix_to_rot6d(R), torch.zeros(40, 3, dtype=torch.float64), None, rest=_open_rest())
    t = torch.linspace(0.05, 0.3, 26, dtype=torch.float64)
    sig, _, _ = render(traj, t)
    norm = sig[..., 0:3].norm(dim=-1)
    assert torch.allclose(norm, torch.full_like(norm, 9.81 / 9.80665), atol=1e-5)
    assert sig[..., 3:6].abs().max() < 1e-6
    gen = torch.Generator().manual_seed(0)
    noisy, _, _ = render(traj, t, device=Device(), generator=gen)
    d = (noisy - sig)[..., 0:3]
    assert 0.001 < d.std() < 0.1
    sat, _, _ = render(traj, t, device=Device(acc_range_g=0.5), generator=torch.Generator().manual_seed(1))
    assert sat[..., 0:3].abs().max() <= 0.5 + 1e-6


def test_partial_layout_masks_absent_sites():
    from mdfm.factory.imu_render import SITES, render
    traj = _traj()
    t = torch.linspace(0.3, 0.6, 4, dtype=torch.float64)
    sig, loc, ch = render(traj, t, sites=["lower_back", "wrist_L"])
    assert loc.sum() == 2 and loc[SITES.index("lower_back")] and loc[SITES.index("wrist_L")]
    assert sig[:, ~loc].abs().max() == 0
