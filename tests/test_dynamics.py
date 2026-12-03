"""Tests of the leg inverse dynamics (spec B4.9, docs/MFM_MODEL_CODE_SPEC_2026-09-28.md sections 2.3 and 7):
quiet standing gives the gravity moment only (any still posture, both sexes, rotated into the parent frames);
a free-swinging leg with zero ground reaction satisfies the compound-pendulum equation about the hip (zero hip
moment on the free swing, I delta for a driven one); the anatomical sign conventions on sagittal flexions and
hip abduction; joint angles and rates; the joint powers against the rate of the leg's mechanical energy; the
reaction vector split; gradients and the refusal of half precision.
The skeleton is a hand-made adult of round numbers (no SMPL+H array), so these tests need no MoveAtlas file.
"""
import math

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from mdfm.body.kinematics import BodyKin, KnotBatch, fk_levels
from mdfm.body.rotations import axis_angle_to_matrix, matrix_to_rot6d
from mdfm.body.joints import PARENTS
from mdfm.kernels import dynamics as D
from mdfm.kernels.imu import G

F64 = torch.float64
# y up, x to the subject's left, z forward (the SMPL axes), metres
REST = torch.tensor([
    [0.00, 0.95, 0.00], [0.09, 0.87, 0.00], [-0.09, 0.87, 0.00], [0.00, 1.05, -0.01],
    [0.10, 0.48, 0.01], [-0.10, 0.48, 0.01], [0.00, 1.18, 0.00], [0.11, 0.08, -0.03],
    [-0.11, 0.08, -0.03], [0.00, 1.24, 0.01], [0.13, 0.02, 0.10], [-0.13, 0.02, 0.10],
    [0.00, 1.46, -0.01], [0.08, 1.38, 0.00], [-0.08, 1.38, 0.00], [0.00, 1.55, 0.03],
    [0.18, 1.40, -0.01], [-0.18, 1.40, -0.01], [0.43, 1.40, -0.02], [-0.43, 1.40, -0.02],
    [0.68, 1.40, -0.01], [-0.68, 1.40, -0.01]], dtype=F64)
HIP, KNEE, ANKLE, FOOT = 1, 4, 7, 10          # left leg


def rx(a):
    a = torch.as_tensor(a, dtype=F64)
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([torch.stack([o, z, z], -1), torch.stack([z, c, -s], -1), torch.stack([z, s, c], -1)], -2)


def rz(a):
    a = torch.as_tensor(a, dtype=F64)
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1), torch.stack([z, z, o], -1)], -2)


def static_kin(R_local, transl=None):
    """A still body posed by local rotations (N, 22, 3, 3): positions and rotations by forward kinematics."""
    N = R_local.shape[0]
    b = torch.cat([REST[:1], REST[1:] - REST[list(PARENTS[1:])]], 0).expand(N, 22, 3).clone()
    if transl is not None:
        b[:, 0] += transl
    p, R = fk_levels(R_local, b)
    z = torch.zeros_like(p)
    return BodyKin(p, z, z.clone(), R, z.clone(), z.clone())


def identity(N):
    return torch.eye(3, dtype=F64).expand(N, 22, 3, 3).clone()


def seg_params(code):
    return [(float(D.MASS[code, k]), float(D.COMF[code, k])) for k in range(3)]


def gravity_moments(kin, grf_bw, cop, code):
    """The static moments (N, 2, 3, 3) in the parent frames: minus the moments of segment weights and of the
    ground reaction about each joint, summed over the segments below it."""
    out = torch.zeros(kin.p.shape[0], 2, 3, 3, dtype=F64)
    g = torch.tensor([0.0, -G, 0.0], dtype=F64)
    for leg, ids in enumerate(D.LEGS):
        F = torch.zeros(kin.p.shape[0], 3, dtype=F64)
        F[:, 1] = grf_bw[:, leg] * G
        params = seg_params(code)
        for j in range(3):
            pj = kin.p[:, ids[j]]
            M = -torch.cross(cop[:, leg] - pj, F, dim=-1)
            for s in range(j, 3):
                m, f = params[s]
                c = kin.p[:, ids[s]] + f * (kin.p[:, ids[s + 1]] - kin.p[:, ids[s]])
                M = M - torch.cross(c - pj, m * g.expand_as(c), dim=-1)
            parent = kin.R[:, 0] if j == 0 else kin.R[:, ids[j - 1]]
            out[:, leg, j] = (parent.transpose(-1, -2) @ M[..., None])[..., 0]
    return out


# ---------------------------------------------------------------- statics
def test_quiet_standing_gives_the_gravity_moment_only():
    kin = static_kin(identity(1))
    grf = torch.full((1, 2), 0.5, dtype=F64)
    for code in (0, 1):
        tau = D.leg_torques(kin, grf, sex=torch.tensor([code]), floor=0.0)
        cop = 0.5 * (kin.p[:, [7, 8]] + kin.p[:, [10, 11]])
        cop[..., 1] = 0.0
        ref = gravity_moments(kin, grf, cop, code)
        assert (tau - ref).abs().max() < 1e-12
    # standing symmetric: mirror-image moments, and a centre of pressure ahead of the ankle loads the
    # plantarflexors (a negative dorsiflexion moment)
    ch = D.moment_channels(tau)
    assert torch.allclose(ch[:, 0, :3], ch[:, 1, :3], atol=1e-12) and (ch[:, :, 2] < 0).all()


def test_any_still_posture_gives_the_gravity_moment_only():
    g = torch.Generator().manual_seed(0)
    N = 16
    R = axis_angle_to_matrix(torch.randn(N, 22, 3, generator=g, dtype=F64) * 0.5)
    kin = static_kin(R, transl=torch.randn(N, 3, generator=g, dtype=F64))
    grf = torch.rand(N, 2, generator=g, dtype=F64) * 1.5
    cop = kin.p[:, [7, 8]] + torch.randn(N, 2, 3, generator=g, dtype=F64) * 0.1
    for code in (0, 1):
        tau = D.leg_torques(kin, grf, cop=cop, sex=torch.full((N,), code))
        assert (tau - gravity_moments(kin, grf, cop, code)).abs().max() < 1e-12
    # unknown sex: the mean of the two de Leva tables, between the female and male moments
    t0, t1, t2 = (D.leg_torques(kin, grf, cop=cop, sex=s) for s in (0, 1, None))
    assert torch.allclose(t2, D.leg_torques(kin, grf, cop=cop, sex="neutral"), atol=0)
    lo, hi = torch.minimum(t0, t1), torch.maximum(t0, t1)
    assert ((t2 >= lo - 1e-9) & (t2 <= hi + 1e-9)).float().mean() > 0.9
    # a floor per point (N,) for the default centre of pressure equals per-point calls, two points included
    k2 = kin._replace(**{f: getattr(kin, f)[:2] for f in kin._fields})
    floor = torch.tensor([-0.02, 0.04], dtype=F64)
    got = D.leg_torques(k2, grf[:2], sex=1, floor=floor)
    for i in range(2):
        ki = kin._replace(**{f: getattr(kin, f)[i:i + 1] for f in kin._fields})
        assert (got[i] - D.leg_torques(ki, grf[i:i + 1], sex=1, floor=float(floor[i]))[0]).abs().max() < 1e-12


# ---------------------------------------------------------------- the free-swinging leg
def swing_kin(theta, dtheta, ddtheta):
    """The left leg rigid (knee and ankle at rest) swinging about the hip's x axis by theta (N,), pelvis still;
    exact rigid-body kinematics of every leg joint."""
    N = theta.shape[0]
    R_local = identity(N)
    R_local[:, HIP] = rx(theta)
    kin = static_kin(R_local)
    p = kin.p
    ex = torch.tensor([1.0, 0.0, 0.0], dtype=F64)
    om = dtheta[:, None] * ex
    al = ddtheta[:, None] * ex
    v, a, W, A = (torch.zeros_like(p) for _ in range(4))
    for j in (HIP, KNEE, ANKLE, FOOT):
        r = p[:, j] - p[:, HIP]
        v[:, j] = torch.cross(om, r, dim=-1)
        a[:, j] = torch.cross(al, r, dim=-1) + torch.cross(om, torch.cross(om, r, dim=-1), dim=-1)
        W[:, j], A[:, j] = om, al
    return BodyKin(p, v, a, kin.R, W, A)


def pendulum(code):
    """Moment of inertia about the hip's x axis and the gravity torque function of the rigid left leg, from the
    segment masses, centres of mass and radii (parallel-axis theorem)."""
    kin0 = static_kin(identity(1))
    P = kin0.p[0]
    ids = D.LEGS[0]
    hip = P[HIP]
    I_x, parts = 0.0, []
    for s in range(3):
        m, f = seg_params(code)[s]
        a, b = P[ids[s]], P[ids[s + 1]]
        L = (b - a).norm()
        u = (b - a) / L
        e1 = torch.tensor([1.0, 0.0, 0.0], dtype=F64) - u[0] * u
        e1 = e1 / e1.norm()
        e2 = torch.cross(u, e1, dim=0)
        r_sag, r_trans, r_long = (float(x) for x in D.RADII_T[code, s])
        I = m * L ** 2 * (r_trans ** 2 * torch.outer(e1, e1) + r_sag ** 2 * torch.outer(e2, e2)
                          + r_long ** 2 * torch.outer(u, u))
        c = a + f * (b - a)
        d = c - hip
        I_x += float(I[0, 0]) + m * float(d[1] ** 2 + d[2] ** 2)
        parts.append((m, d))

    def torque(theta):
        # gravity torque about +x: sum m G d_z(theta), d rotated about x by theta
        return sum(m * G * (d[1] * math.sin(theta) + d[2] * math.cos(theta)) for m, d in parts)

    return I_x, torque


def test_free_swinging_leg_matches_the_compound_pendulum():
    for code in (0, 1):
        I_x, torque = pendulum(code)
        sol = solve_ivp(lambda t, y: [y[1], torque(y[0]) / I_x], (0.0, 2.0), [0.6, 0.0], rtol=1e-11, atol=1e-12,
                        dense_output=True)
        t = np.linspace(0.0, 2.0, 41)
        th, dth = sol.sol(t)
        ddth = np.array([torque(x) / I_x for x in th])
        assert th.min() < -0.3 and th.max() > 0.5                       # it swings through
        kin = swing_kin(*(torch.tensor(x, dtype=F64) for x in (th, dth, ddth)))
        tau = D.leg_torques(kin, torch.zeros(len(t), 2, dtype=F64), sex=torch.full((len(t),), code))
        # free swing: no hip moment about the swing axis (pelvis frame = world here)
        assert tau[:, 0, 0, 0].abs().max() < 1e-10
        # a driven swing needs I_x delta about the axis
        delta = torch.linspace(-3.0, 3.0, len(t), dtype=F64)
        kin = swing_kin(torch.tensor(th), torch.tensor(dth), torch.tensor(ddth) + delta)
        tau = D.leg_torques(kin, torch.zeros(len(t), 2, dtype=F64), sex=torch.full((len(t),), code))
        assert (tau[:, 0, 0, 0] - I_x * delta).abs().max() < 1e-10
    # the right leg, still and unloaded, holds its own weight only: no dynamics term appears
    assert tau[:, 1].abs().max() < 1.0


# ---------------------------------------------------------------- sign conventions
def test_sign_convention_on_sagittal_flexion_and_abduction():
    ones = torch.tensor([[0.0, 1.0]], dtype=F64)            # all weight on the right foot, the left leg free
    # hip flexed 60 degrees: the knee moves forward (+z); the leg's weight is held by the hip flexors, the
    # straight knee by its extensors, the foot (toes up) by the dorsiflexors
    R = identity(1)
    R[:, HIP] = rx(-math.pi / 3)
    kin = static_kin(R)
    assert kin.p[0, KNEE, 2] > kin.p[0, HIP, 2] + 0.3
    ch = D.moment_channels(D.leg_torques(kin, ones, sex=0))
    assert ch[0, 0, 0] > 0 and ch[0, 0, 1] < 0 and ch[0, 0, 2] > 0
    ang, _ = D.joint_angles(kin)
    assert ang[0, 0, 0] == pytest.approx(math.pi / 3, abs=1e-12)
    # knee flexed 90 degrees, thigh vertical: the shank points backward (-z), held up by the knee flexors
    R = identity(1)
    R[:, KNEE] = rx(math.pi / 2)
    kin = static_kin(R)
    assert kin.p[0, ANKLE, 2] < kin.p[0, KNEE, 2] - 0.3
    ch = D.moment_channels(D.leg_torques(kin, ones, sex=1))
    assert ch[0, 0, 1] > 0
    ang, _ = D.joint_angles(kin)
    assert ang[0, 0, 1] == pytest.approx(math.pi / 2, abs=1e-12)
    # ankle dorsiflexed 20 degrees: the toes rise
    R = identity(1)
    R[:, ANKLE] = rx(-math.radians(20))
    kin = static_kin(R)
    assert kin.p[0, FOOT, 1] > static_kin(identity(1)).p[0, FOOT, 1]
    ang, _ = D.joint_angles(kin)
    assert ang[0, 0, 2] == pytest.approx(math.radians(20), abs=1e-12)
    # one-leg stance with the centre of pressure under the midline: the stance hip abductors hold the pelvis;
    # hip abduction moves each knee outward and reads positive on both legs
    kin = static_kin(identity(1))
    for leg in (0, 1):
        grf = torch.zeros(1, 2, dtype=F64)
        grf[0, leg] = 1.0
        cop = torch.zeros(1, 2, 3, dtype=F64)
        cop[..., 2] = 0.05
        ch = D.moment_channels(D.leg_torques(kin, grf, cop=cop, sex=0))
        assert ch[0, leg, 3] > 0.1
        R = identity(1)
        R[:, D.LEGS[leg][0]] = rz(math.radians(15) * D.ABDUCTION_SIGN[leg])
        k2 = static_kin(R)
        knee = D.LEGS[leg][1]
        assert abs(k2.p[0, knee, 0]) > abs(kin.p[0, knee, 0]) + 0.05
        ang, _ = D.joint_angles(k2)
        assert ang[0, leg, 3] == pytest.approx(math.radians(15), abs=1e-12)


def test_joint_rates_follow_the_angles_on_a_moving_body():
    T = 101
    ts = torch.arange(T, dtype=F64) / 100.0
    theta = 0.4 * torch.sin(3 * ts)
    R = identity(T)
    R[:, HIP] = rx(-theta)                                   # hip flexion theta
    R[:, KNEE] = rx(0.5 * theta + 0.3)                       # knee flexion 0.5 theta + 0.3
    kb = KnotBatch(matrix_to_rot6d(R)[None], torch.zeros(1, T, 3, dtype=F64), REST[None])
    t = torch.linspace(0.2, 0.8, 25, dtype=F64)
    kin = kb.kinematics(torch.zeros(25, dtype=torch.int64), t)
    ang, rate = D.joint_angles(kin)
    th, dth = 0.4 * torch.sin(3 * t), 1.2 * torch.cos(3 * t)
    assert (ang[:, 0, 0] - th).abs().max() < 1e-4 and (rate[:, 0, 0] - dth).abs().max() < 1e-3
    assert (ang[:, 0, 1] - (0.5 * th + 0.3)).abs().max() < 1e-4 and (rate[:, 0, 1] - 0.5 * dth).abs().max() < 1e-3
    assert rate[:, 1].abs().max() < 1e-9                     # the right leg does not move


def _inertia(code, s, p0, p1, R):
    """World inertia (N, 3, 3) per kg of body mass of segment s about its centre of mass: de Leva radii, the
    transverse radius about the segment x axis made orthogonal to the bone, the sagittal radius about the third
    axis, the longitudinal radius about the bone."""
    r_sag, r_trans, r_long = (float(x) for x in D.RADII_T[code, s])
    L = (p1 - p0).norm(dim=-1)
    u = (p1 - p0) / L[:, None]
    x = R[..., 0]
    e1 = x - (x * u).sum(-1, keepdim=True) * u
    e1 = e1 / e1.norm(dim=-1, keepdim=True)
    e2 = torch.cross(u, e1, dim=-1)
    outer = lambda e: e[:, :, None] * e[:, None, :]
    return float(D.MASS[code, s]) * L[:, None, None] ** 2 * (r_trans ** 2 * outer(e1) + r_sag ** 2 * outer(e2)
                                                               + r_long ** 2 * outer(u))


def test_whole_leg_balance_about_the_hip_and_knee_on_a_moving_body():
    """Top-down check of the bottom-up recursion: with a ground reaction vector on a moving body, the hip moment
    equals, about the hip, the rate of angular momentum of thigh, shank and foot plus minus the moments of their
    weights and of the ground reaction, summed segment by segment; the knee likewise over shank and foot."""
    g = torch.Generator().manual_seed(5)
    T, N = 80, 30
    tk = torch.arange(T, dtype=F64) / 100.0
    aa = (torch.randn(1, 1, 22, 3, generator=g, dtype=F64) * 0.2 + torch.randn(1, 1, 22, 3, generator=g, dtype=F64)
          * 0.4 * torch.sin(2 * math.pi * 1.3 * tk)[None, :, None, None])
    r6 = matrix_to_rot6d(axis_angle_to_matrix(aa))
    tr = torch.stack([0.05 * torch.sin(4 * tk), 0.03 * torch.cos(5 * tk), 1.2 * tk], -1)[None]
    kin = KnotBatch(r6, tr, REST[None]).kinematics(torch.zeros(N, dtype=torch.int64),
                                                    torch.linspace(0.05, 0.7, N, dtype=F64))
    assert kin.alpha.abs().max() > 1.0 and kin.a.abs().max() > 1.0
    grf = torch.randn(N, 2, 3, generator=g, dtype=F64) * 0.3 + torch.tensor([0.0, 0.6, 0.0], dtype=F64)
    cop = kin.p[:, [7, 8]] + torch.randn(N, 2, 3, generator=g, dtype=F64) * 0.05
    gv = torch.tensor([0.0, -G, 0.0], dtype=F64)
    for code in (0, 1):
        tau = D.leg_torques(kin, grf, cop=cop, sex=torch.full((N,), code))
        for leg, ids in enumerate(D.LEGS):
            F = grf[:, leg] * G
            for j in (0, 1):
                pj = kin.p[:, ids[j]]
                M = -torch.cross(cop[:, leg] - pj, F, dim=-1)
                for s in range(j, 3):
                    p0, p1 = kin.p[:, ids[s]], kin.p[:, ids[s + 1]]
                    f = float(D.COMF[code, s])
                    c = p0 + f * (p1 - p0)
                    ac = kin.a[:, ids[s]] + f * (kin.a[:, ids[s + 1]] - kin.a[:, ids[s]])
                    I = _inertia(code, s, p0, p1, kin.R[:, ids[s]])
                    om, al = kin.omega[:, ids[s]], kin.alpha[:, ids[s]]
                    dH = (I @ al[..., None])[..., 0] + torch.cross(om, (I @ om[..., None])[..., 0], dim=-1)
                    M = M + dH + torch.cross(c - pj, float(D.MASS[code, s]) * (ac - gv), dim=-1)
                parent = kin.R[:, 0] if j == 0 else kin.R[:, ids[j - 1]]
                ref = (parent.transpose(-1, -2) @ M[..., None])[..., 0]
                assert (tau[:, leg, j] - ref).abs().max() < 1e-10, (code, leg, j)


def test_joint_powers_balance_the_leg_energy_on_a_moving_body():
    """An energy check that does not rerun the recursion: the rate of kinetic plus potential energy of thigh,
    shank and foot, by central differences of the kinematics off the knots, equals the power of the pelvis on the
    thigh (hip force from Newton on the whole leg, hip moment on the thigh's angular velocity), of the knee and
    ankle moments on the relative angular velocities, and of the ground reaction at the foot's material point
    under the centre of pressure. It holds the moments to the world frame through the parent rotations."""
    g = torch.Generator().manual_seed(7)
    T = 80
    tk = torch.arange(T, dtype=F64) / 100.0
    aa = (torch.randn(1, 1, 22, 3, generator=g, dtype=F64) * 0.2 + torch.randn(1, 1, 22, 3, generator=g, dtype=F64)
          * 0.4 * torch.sin(2 * math.pi * 1.3 * tk)[None, :, None, None])
    r6 = matrix_to_rot6d(axis_angle_to_matrix(aa))
    tr = torch.stack([0.05 * torch.sin(4 * tk), 0.03 * torch.cos(5 * tk), 1.2 * tk], -1)[None]
    kb = KnotBatch(r6, tr, REST[None])
    t = (torch.arange(5, 70, 2, dtype=F64) + 0.37) / 100.0            # off the knots, where accelerations jump
    N, h = len(t), 1e-5
    z = torch.zeros(N, dtype=torch.int64)
    kin, k_m, k_p = (kb.kinematics(z, t + d) for d in (0.0, -h, h))
    grf = torch.randn(N, 2, 3, generator=g, dtype=F64) * 0.3 + torch.tensor([0.0, 0.6, 0.0], dtype=F64)
    cop = kin.p[:, [7, 8]] + torch.randn(N, 2, 3, generator=g, dtype=F64) * 0.05
    lift = torch.tensor([0.0, G, 0.0], dtype=F64)
    for code in (0, 1):
        tau = D.leg_torques(kin, grf, cop=cop, sex=torch.full((N,), code))
        seg = [(float(D.MASS[code, s]), float(D.COMF[code, s])) for s in range(3)]

        def energy(k, ids):
            E = torch.zeros(N, dtype=F64)
            for s, (m, f) in enumerate(seg):
                p0, p1 = k.p[:, ids[s]], k.p[:, ids[s + 1]]
                vc = k.v[:, ids[s]] + f * (k.v[:, ids[s + 1]] - k.v[:, ids[s]])
                om = k.omega[:, ids[s]]
                Iom = (_inertia(code, s, p0, p1, k.R[:, ids[s]]) @ om[..., None])[..., 0]
                E = E + 0.5 * m * (vc * vc).sum(-1) + 0.5 * (om * Iom).sum(-1) + m * G * (p0 + f * (p1 - p0))[:, 1]
            return E

        for leg, ids in enumerate(D.LEGS):
            dE = (energy(k_p, ids) - energy(k_m, ids)) / (2 * h)
            F = grf[:, leg] * G
            F_hip = sum(m * (kin.a[:, ids[s]] + f * (kin.a[:, ids[s + 1]] - kin.a[:, ids[s]]) + lift)
                        for s, (m, f) in enumerate(seg)) - F
            parents = (kin.R[:, 0], kin.R[:, ids[0]], kin.R[:, ids[1]])
            M = [(parents[j] @ tau[:, leg, j, :, None])[..., 0] for j in range(3)]
            w_thigh, w_shank, w_foot = (kin.omega[:, ids[s]] for s in range(3))
            v_cop = kin.v[:, ids[2]] + torch.cross(w_foot, cop[:, leg] - kin.p[:, ids[2]], dim=-1)
            power = ((F_hip * kin.v[:, ids[0]]).sum(-1) + (M[0] * w_thigh).sum(-1) + (M[1] * (w_shank - w_thigh)).sum(-1)
                     + (M[2] * (w_foot - w_shank)).sum(-1) + (F * v_cop).sum(-1))
            assert power.abs().max() > 0.5
            assert (dE - power).abs().max() < 1e-5, (code, leg, float((dE - power).abs().max()))


def test_reaction_vector_torques_and_gradients():
    g = torch.Generator().manual_seed(3)
    T = 60
    aa = torch.randn(1, 1, 22, 3, generator=g, dtype=F64) * 0.2 + torch.randn(1, 1, 22, 3, generator=g, dtype=F64) \
        * 0.3 * torch.sin(2 * math.pi * torch.arange(T, dtype=F64) / 100.0)[None, :, None, None]
    r6 = matrix_to_rot6d(axis_angle_to_matrix(aa)).requires_grad_(True)
    tr = torch.zeros(1, T, 3, dtype=F64)
    kin = KnotBatch(r6, tr, REST[None]).kinematics(torch.zeros(20, dtype=torch.int64),
                                                    torch.linspace(0.05, 0.5, 20, dtype=F64))
    acc = torch.randn(20, 3, generator=g, dtype=F64)
    bw = torch.rand(20, 2, generator=g, dtype=F64)
    vec = D.grf_vector(bw, acc)
    # vertical part unchanged; horizontal parts sum to the whole-body horizontal reaction
    assert torch.allclose(vec[..., 1], bw) and torch.allclose(vec[..., [0, 2]].sum(1), acc[:, [0, 2]] / G)
    # a vertical-only vector equals the (N, 2) form
    vert = torch.zeros_like(vec)
    vert[..., 1] = bw
    assert torch.allclose(D.leg_torques(kin, vert, sex=1), D.leg_torques(kin, bw, sex=1), atol=1e-12)
    tau = D.leg_torques(kin, vec, sex=torch.ones(20, dtype=torch.int64))
    tau.pow(2).sum().backward()
    assert torch.isfinite(r6.grad).all() and r6.grad.abs().sum() > 0
    with pytest.raises(TypeError):
        D.leg_torques(kin._replace(p=kin.p.to(torch.bfloat16)), bw.to(torch.bfloat16))
