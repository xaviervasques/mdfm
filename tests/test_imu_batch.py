"""Tests of the batched IMU kernel (spec B4.7, docs/MFM_MODEL_CODE_SPEC_2026-09-28.md sections 2.3 and 7):
imu_predict against factory.imu_render.render per site on a synthetic walk on the open body's rest skeleton (two
windows, one mount set per window, all 14 sites; the KIT walk on the SMPL+H skeleton it used left with plan decision
P10) and against the single-sensor imu(); a standing body reads 1 g
(9.81 / 9.80665) and zero gyro under any mount; the causal FIR (identity, delay, DC gain); gains,
biases and gravity removal; imu_nll against torch's Student-t with masked channels contributing
zero; the refusal of half precision and of an active autocast.
"""
import math

import numpy as np
import pytest
import torch

from mdfm.body.kinematics import KnotBatch
from mdfm.body.rotations import axis_angle_to_matrix, matrix_to_rot6d
from mdfm.body.joints import PARENTS
from mdfm.kernels.imu import G, G0, fir_filter, imu, imu_nll, imu_predict

F64 = torch.float64


def _rest(W, seed, dtype=F64):
    """Plausible rest joints without the SMPL+H files: a random tree of 5 to 25 cm bones."""
    g = torch.Generator().manual_seed(seed)
    bones = torch.randn(W, 22, 3, generator=g, dtype=dtype)
    bones = bones / bones.norm(dim=-1, keepdim=True) * (0.05 + 0.2 * torch.rand(W, 22, 1, generator=g, dtype=dtype))
    pos = [torch.randn(W, 3, generator=g, dtype=dtype) * 0.1]
    for j in range(1, 22):
        pos.append(pos[PARENTS[j]] + bones[:, j])
    return torch.stack(pos, 1)


def _rotations(n, seed, scale=1.0, dtype=F64):
    g = torch.Generator().manual_seed(seed)
    return axis_angle_to_matrix(torch.randn(n, 3, generator=g, dtype=dtype) * scale)


def _static_batch(W, T, seed, dtype=F64, identity=False):
    """W windows holding one constant pose each (identity or random), constant translation."""
    g = torch.Generator().manual_seed(seed)
    if identity:
        R = torch.eye(3, dtype=dtype).expand(W, 22, 3, 3)
    else:
        R = axis_angle_to_matrix(torch.randn(W, 22, 3, generator=g, dtype=dtype) * 0.6)
    r6 = matrix_to_rot6d(R)[:, None].expand(W, T, 22, 6).contiguous()
    tr = torch.randn(W, 1, 3, generator=g, dtype=dtype).expand(W, T, 3).contiguous()
    return KnotBatch(r6, tr, _rest(W, seed + 1, dtype))


def test_units_follow_the_contract():
    from mdfm.factory.imu_render import G0 as G0_render
    assert G0 == G0_render == 9.80665 and G == 9.81


# ---------------------------------------------------------------- against the reference renderer

def _walk():
    """A synthetic 5 s walk at 100 Hz on the open body's rest skeleton (openbody.LatentSkeletonBank at u = 0): every
    joint swinging about its own axes, the root yawing slowly, the pelvis moving forward and bobbing. (r6, tr, rest)."""
    from mdfm.body.openbody import LatentSkeletonBank
    with torch.no_grad():
        rest = LatentSkeletonBank(F64).rest(torch.zeros(1, 6, dtype=F64))[0]
    t = torch.arange(500, dtype=F64) / 100.0
    j = torch.arange(22, dtype=F64)[None, :, None]
    aa = 0.3 * torch.sin(2 * math.pi * 1.1 * t[:, None, None] + 0.4 * j) * torch.tensor([1.0, 0.5, 0.25], dtype=F64)
    aa[:, 0] = torch.stack([0.05 * torch.sin(2 * math.pi * 1.1 * t), 0.5 * torch.sin(2 * math.pi * 0.2 * t),
                            0.03 * torch.sin(2 * math.pi * 2.2 * t)], -1)
    tr = torch.stack([0.05 * torch.sin(2 * math.pi * 0.5 * t), 0.9 + 0.02 * torch.sin(2 * math.pi * 2.2 * t), 1.1 * t],
                     -1)
    return matrix_to_rot6d(axis_angle_to_matrix(aa)), tr, rest


def test_imu_predict_equals_render_per_site_on_a_walk():
    from mdfm.body.trajectory import BodyTrajectory
    from mdfm.factory.imu_render import SITES, render, site_kinematics, site_table
    r6, tr, rest = _walk()
    # two windows of one padded buffer: knots 0 to 299 and 150 to the end, one mount set each
    starts, lengths = (0, 150), (300, r6.shape[0] - 150)
    T = max(lengths)
    K6 = torch.zeros(2, T, 22, 6, dtype=F64)
    K3 = torch.zeros(2, T, 3, dtype=F64)
    K6[..., 0], K6[..., 4] = 1.0, 1.0
    for k, (s, n) in enumerate(zip(starts, lengths)):
        K6[k, :n], K3[k, :n] = r6[s:s + n], tr[s:s + n]
    kb = KnotBatch(K6, K3, rest.expand(2, 22, 3), lengths=torch.tensor(lengths))
    S = len(SITES)
    mounts = _rotations(2 * S, seed=3).reshape(2, S, 3, 3)
    table = site_table(rest)
    joints = torch.tensor([table[s][0] for s in SITES])
    offsets = torch.stack([table[s][1] for s in SITES])
    g = torch.Generator().manual_seed(4)
    worst_acc, worst_gyro = 0.0, 0.0
    ws, ts = [], []
    for k, n in enumerate(lengths):
        t = torch.sort(torch.rand(150, generator=g, dtype=F64) * (n - 1) / 100.0).values
        ws.append(torch.full((150,), k, dtype=torch.int64))
        ts.append(t)
    w, t = torch.cat(ws), torch.cat(ts)
    kin = kb.kinematics(w, t)
    acc, gyro = imu_predict(kin, joints, offsets, mounts[w])
    assert acc.shape == gyro.shape == (300, S, 3)
    assert gyro.abs().max() > 100.0                                   # a walk: shank rates of hundreds of deg/s
    for k, (s, n) in enumerate(zip(starts, lengths)):
        traj = BodyTrajectory(None, r6[s:s + n], tr[s:s + n], None, rest=rest)
        sel = w == k
        sig, _, _ = render(traj, t[sel], sites=SITES, mount={name: mounts[k, j] for j, name in enumerate(SITES)})
        ref_a, ref_g = sig[..., 0:3].double(), sig[..., 3:6].double()
        worst_acc = max(worst_acc, (acc[sel] - ref_a).abs().max().item())
        # render() returns float32: compare deg/s rates relative to their size
        worst_gyro = max(worst_gyro, ((gyro[sel] - ref_g).abs() / ref_g.abs().clamp_min(1.0)).max().item())
        # and the renderer's own float64 path before that cast, to 1e-9
        _, a, R, om = site_kinematics(traj, t[sel], SITES, table)
        R = R @ mounts[k]
        f = a - torch.tensor([0.0, -G, 0.0], dtype=F64)
        assert (acc[sel] - (R.transpose(-1, -2) @ f[..., None])[..., 0] / G0).abs().max() < 1e-9
        assert (gyro[sel] - torch.rad2deg((R.transpose(-1, -2) @ om[..., None])[..., 0])).abs().max() < 1e-9
        # the single-sensor kernel (m/s^2, rad/s) agrees on one site
        j = SITES.index("shank_L")
        a1, g1 = imu(traj, t[sel], joint=int(joints[j]), offset=offsets[j], mount=mounts[k, j])
        assert (a1 / G0 - acc[sel, j]).abs().max() < 1e-9
        assert (torch.rad2deg(g1) - gyro[sel, j]).abs().max() < 1e-7
    assert worst_acc < 1e-5, worst_acc
    assert worst_gyro < 1e-5, worst_gyro
    # per-point placements (N, S, 3) and mounts (N, S, 3, 3) with biases, point by point against imu() plus
    # the biases in contract units
    offN = offsets[None] + 0.02 * torch.randn(len(w), S, 3, generator=g, dtype=F64)
    mountN = _rotations(len(w) * S, seed=15).reshape(len(w), S, 3, 3)
    ba, bg = 0.02 * torch.randn(S, 3, generator=g, dtype=F64), torch.randn(S, 3, generator=g, dtype=F64)
    accN, gyroN = imu_predict(kin, joints, offN, mountN, ba, bg)
    trajs = [BodyTrajectory(None, r6[s:s + n], tr[s:s + n], None, rest=rest) for s, n in zip(starts, lengths)]
    for i in range(0, len(w), 37):
        for j in (0, 7, 12):
            a1, g1 = imu(trajs[int(w[i])], t[i:i + 1], joint=int(joints[j]), offset=offN[i, j], mount=mountN[i, j])
            assert (a1[0] / G0 + ba[j] - accN[i, j]).abs().max() < 1e-9
            assert (torch.rad2deg(g1[0]) + bg[j] - gyroN[i, j]).abs().max() < 1e-7


# ---------------------------------------------------------------- standing body

# float32: the second time derivative multiplies knot rounding by about 6 rate^2 (spec risk 3), so a
# still body at a metre from the origin reads 1 g to about 1e-3 g there
@pytest.mark.parametrize("dtype,tol,tol_gyro", [(torch.float64, 1e-9, 1e-8), (torch.float32, 1e-3, 1e-2)])
def test_a_standing_body_reads_one_g_and_zero_gyro(dtype, tol, tol_gyro):
    W, T, S = 3, 30, 5
    kb = _static_batch(W, T, seed=5, dtype=dtype)
    g = torch.Generator().manual_seed(6)
    w = torch.arange(W).repeat_interleave(40)
    t = torch.rand(len(w), generator=g, dtype=dtype) * (T - 1) / 100.0
    joints = torch.tensor([0, 4, 15, 20, 11])
    offsets = torch.randn(S, 3, generator=g, dtype=dtype) * 0.1
    mounts = _rotations(W * S, seed=7, dtype=dtype).reshape(W, S, 3, 3)
    acc, gyro = imu_predict(kb.kinematics(w, t), joints, offsets, mounts[w])
    one_g = G / G0
    assert (acc.norm(dim=-1) - one_g).abs().max() < tol
    assert gyro.abs().max() < tol_gyro
    # the rest pose with identity mounts reads +y (segment up) in every sensor
    kb0 = _static_batch(1, T, seed=8, dtype=dtype, identity=True)
    w0 = torch.zeros(10, dtype=torch.int64)
    t0 = torch.linspace(0.0, (T - 1) / 100.0, 10, dtype=dtype)
    acc0, gyro0 = imu_predict(kb0.kinematics(w0, t0), joints, offsets)
    up = torch.tensor([0.0, one_g, 0.0], dtype=dtype)
    assert (acc0 - up).abs().max() < tol and gyro0.abs().max() < tol_gyro
    # biases add in contract units; gravity removal leaves the biases alone on a still body
    ba = torch.randn(S, 3, generator=g, dtype=dtype) * 0.02
    bg = torch.randn(S, 3, generator=g, dtype=dtype)
    acc1, gyro1 = imu_predict(kb0.kinematics(w0, t0), joints, offsets, bias_acc=ba, bias_gyro=bg,
                              gravity_removed=True)
    assert (acc1 - ba).abs().max() < tol and (gyro1 - bg).abs().max() < tol_gyro


def test_gains_and_per_point_gravity_flags():
    kb = _static_batch(2, 20, seed=9)
    w = torch.tensor([0, 0, 1, 1])
    t = torch.tensor([0.02, 0.1, 0.03, 0.15], dtype=F64)
    kin = kb.kinematics(w, t)
    joints, offsets = torch.tensor([7, 18]), torch.zeros(2, 3, dtype=F64)
    acc, gyro = imu_predict(kin, joints, offsets)
    acc2, _ = imu_predict(kin, joints, offsets, gain_acc=torch.full((2, 1), 1.05, dtype=F64))
    assert (acc2 - 1.05 * acc).abs().max() < 1e-12
    flags = torch.tensor([True, False, False, True])
    acc3, _ = imu_predict(kin, joints, offsets, gravity_removed=flags[:, None])
    assert acc3[flags].abs().max() < 1e-10 and (acc3[~flags] - acc[~flags]).abs().max() < 1e-12
    # per-site flags (S,): a source that ships gravity-free acceleration at one site only
    acc4, _ = imu_predict(kin, joints, offsets, gravity_removed=torch.tensor([False, True]))
    assert acc4[:, 1].abs().max() < 1e-10 and (acc4[:, 0] - acc[:, 0]).abs().max() < 1e-12
    assert (acc[:, 1].norm(dim=-1) - G / G0).abs().max() < 1e-9                    # still body: 1 g before


# ---------------------------------------------------------------- FIR

def test_fir_identity_delay_and_dc_gain():
    g = torch.Generator().manual_seed(10)
    L, n_seg, S = 16, 3, 2
    x = torch.randn(n_seg * L, S, 3, generator=g, dtype=F64)
    assert torch.equal(fir_filter(x, torch.ones(S, 1, dtype=F64), L), x)
    ident = torch.tensor([[1.0, 0.0, 0.0]] * S, dtype=F64)
    assert (fir_filter(x, ident, L) - x).abs().max() == 0
    delay = torch.tensor([[0.0, 1.0]] * S, dtype=F64)
    y = fir_filter(x, delay, L).reshape(n_seg, L, S, 3)
    xs = x.reshape(n_seg, L, S, 3)
    assert torch.equal(y[:, 1:], xs[:, :-1]) and torch.equal(y[:, 0], xs[:, 0])
    const = torch.ones(n_seg * L, S, 3, dtype=F64)
    taps = torch.rand(S, 5, generator=g, dtype=F64)
    assert (fir_filter(const, taps, L) - taps.sum(1)[None, :, None]).abs().max() < 1e-12
    with pytest.raises(ValueError):
        fir_filter(x, delay, 5)                                      # 48 samples are not segments of 5
    with pytest.raises(ValueError):
        fir_filter(x, delay[:1], L)                                  # one row of taps for two sites


def test_fir_equals_scipy_lfilter_with_the_first_sample_held():
    from scipy.signal import lfilter
    g = torch.Generator().manual_seed(16)
    L, n_seg, S, K = 50, 3, 2, 7
    x = torch.randn(n_seg * L, S, 3, generator=g, dtype=F64)
    taps = torch.rand(S, K, generator=g, dtype=F64)
    y = fir_filter(x, taps, L).reshape(n_seg, L, S, 3).numpy()
    xs = x.reshape(n_seg, L, S, 3).numpy()
    for q in range(n_seg):
        for s in range(S):
            for c in range(3):
                held = np.concatenate([np.full(K - 1, xs[q, 0, s, c]), xs[q, :, s, c]])
                ref = lfilter(taps[s].numpy(), [1.0], held)[K - 1:]
                assert np.abs(ref - y[q, :, s, c]).max() < 1e-12


def test_imu_predict_fir_is_identity_by_default_and_filters_per_channel_group():
    r6 = matrix_to_rot6d(axis_angle_to_matrix(
        0.5 * torch.sin(torch.arange(40, dtype=F64) / 7.0)[None, :, None, None] * torch.ones(1, 40, 22, 3, dtype=F64)))
    kb = KnotBatch(r6, torch.zeros(1, 40, 3, dtype=F64), _rest(1, 11))
    t = (torch.arange(32, dtype=F64) + 3) / 100.0                    # two segments of 16 consecutive samples
    w = torch.zeros(32, dtype=torch.int64)
    kin = kb.kinematics(w, t)
    joints, offsets = torch.tensor([4, 19]), torch.zeros(2, 3, dtype=F64)
    acc, gyro = imu_predict(kin, joints, offsets)
    one = torch.ones(2, 1, dtype=F64)
    acc1, gyro1 = imu_predict(kin, joints, offsets, fir=one, segment_len=16)
    assert (acc1 - acc).abs().max() < 1e-12 and (gyro1 - gyro).abs().max() < 1e-12
    taps = torch.zeros(2, 2, 2, dtype=F64)
    taps[:, 0, 1] = 1.0                                              # acc delayed by one sample
    taps[:, 1, 0] = 0.5                                              # gyro halved
    acc2, gyro2 = imu_predict(kin, joints, offsets, fir=taps, segment_len=16)
    assert (gyro2 - 0.5 * gyro).abs().max() < 1e-12
    a, a2 = acc.reshape(2, 16, 2, 3), acc2.reshape(2, 16, 2, 3)
    assert (a2[:, 1:] - a[:, :-1]).abs().max() < 1e-12
    with pytest.raises(ValueError):
        imu_predict(kin, joints, offsets, fir=one)                   # a FIR needs its segments
    with pytest.raises(ValueError):
        imu_predict(kin, joints, offsets, fir=torch.zeros(2, 3, 2, dtype=F64), segment_len=16)   # (S, 2, K) only


# ---------------------------------------------------------------- likelihood

def test_imu_nll_is_the_student_t_per_window_and_masked_channels_contribute_zero():
    g = torch.Generator().manual_seed(12)
    N, S, W, nu = 50, 4, 3, 4.0
    pred = torch.randn(N, S, 6, generator=g, dtype=F64, requires_grad=True)
    obs = torch.randn(N, S, 6, generator=g, dtype=F64)
    log_scale = torch.randn(N, S, 2, generator=g, dtype=F64) - 2.0
    weight = torch.rand(N, generator=g, dtype=F64) + 0.5
    w = torch.randint(0, W, (N,), generator=g)
    valid = torch.rand(N, S, 6, generator=g) > 0.3
    obs_nan = torch.where(valid, obs, torch.full_like(obs, float("nan")))
    out = imu_nll(pred, obs_nan, valid, log_scale, weight, w, W, nu=nu)
    assert out.shape == (W,)
    sigma = (torch.tensor([0.01, 1.0], dtype=F64) + log_scale.exp()).repeat_interleave(3, -1)
    lp = torch.distributions.StudentT(nu, pred.detach(), sigma).log_prob(obs)
    ref = torch.zeros(W, dtype=F64).index_add(0, w, -(lp * valid).sum((1, 2)) * weight)
    assert (out.detach() - ref).abs().max() < 1e-10
    (grad,) = torch.autograd.grad(out.sum(), pred)
    assert torch.isfinite(grad).all() and grad[~valid].abs().max() == 0 and grad[valid].abs().max() > 0
    # the (acc, gyro) pair of imu_predict is accepted; the floors hold at very negative log scales
    pair = imu_nll((pred[..., :3], pred[..., 3:]), obs, valid, log_scale, weight, w, W, nu=nu)
    assert (pair - imu_nll(pred, obs, valid, log_scale, weight, w, W, nu=nu)).abs().max() < 1e-12
    floor = imu_nll(pred, pred.detach(), True, torch.full((N, S, 2), -50.0, dtype=F64), weight, w, W, nu=nu)
    c = math.lgamma(nu / 2) - math.lgamma((nu + 1) / 2) + 0.5 * math.log(nu * math.pi)
    per = 3 * (c + math.log(0.01)) + 3 * (c + math.log(1.0))
    assert (floor.detach() - torch.zeros(W, dtype=F64).index_add(0, w, per * S * weight)).abs().max() < 1e-9


def test_masked_channels_give_no_gradient_to_the_noise_scales_and_zero_weight_points_drop_out():
    g = torch.Generator().manual_seed(14)
    N, S, W = 30, 3, 2
    pred = torch.randn(N, S, 6, generator=g, dtype=F64)
    obs = torch.randn(N, S, 6, generator=g, dtype=F64)
    log_scale = torch.randn(N, S, 2, generator=g, dtype=F64).requires_grad_(True)
    weight = (torch.rand(N, generator=g, dtype=F64) + 0.5).requires_grad_(True)
    w = torch.arange(N) % W
    valid = torch.ones(N, S, 6, dtype=torch.bool)
    valid[:, 0, 0:3] = False                                         # site 0: acc masked (gyro-only layout)
    valid[:, 2] = False                                              # site 2 absent
    valid[5] = False                                                 # one point without any channel
    obs = torch.where(valid, obs, torch.full_like(obs, float("inf")))
    out = imu_nll(pred, obs, valid, log_scale, weight, w, W)
    ls_grad, w_grad = torch.autograd.grad(out.sum(), (log_scale, weight))
    assert torch.isfinite(out).all() and torch.isfinite(ls_grad).all()
    assert ls_grad[:, 0, 0].abs().max() == 0 and ls_grad[:, 2].abs().max() == 0 and ls_grad[5].abs().max() == 0
    live = torch.arange(N) != 5
    assert ls_grad[live, 0, 1].abs().min() > 0 and ls_grad[live, 1].abs().min() > 0
    assert w_grad[5] == 0                                            # the point with no channel contributes nothing
    zero_w = weight.detach().clone()
    zero_w[w == 1] = 0.0
    out0 = imu_nll(pred, obs, valid, log_scale.detach(), zero_w, w, W)
    assert out0[1] == 0 and (out0[0] - out.detach()[0]).abs() < 1e-12


def test_half_precision_and_autocast_are_refused():
    kb = _static_batch(1, 10, seed=13, dtype=torch.float32)
    w, t = torch.zeros(3, dtype=torch.int64), torch.tensor([0.0, 0.03, 0.05])
    kin = kb.kinematics(w, t)
    joints = torch.tensor([4])
    with pytest.raises(TypeError):
        imu_predict(kin, joints, torch.zeros(1, 3, dtype=torch.float16))
    with pytest.raises(TypeError):
        imu_predict(kin, joints, torch.zeros(1, 3), mount=torch.eye(3, dtype=torch.bfloat16)[None])
    with pytest.raises(TypeError):
        imu_nll(torch.zeros(3, 1, 6, dtype=torch.bfloat16), torch.zeros(3, 1, 6), True, torch.zeros(3, 1, 2),
                torch.ones(3), w, 1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError):
            imu_predict(kin, joints, torch.zeros(1, 3))
