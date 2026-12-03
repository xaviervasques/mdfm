"""Tests of the batched body kinematics (spec B4.3, docs/MFM_MODEL_CODE_SPEC_2026-09-28.md sections
2.1 and 7): hermite_gather and support against hermite(); KnotBatch against
BodyTrajectory.point_kinematics in float64 on a synthetic walk on the open body's rest skeleton (the KIT walk of the
AMASS take index on the SMPL+H skeleton left with plan decision P10), with padded windows of unequal lengths; batched
against a per-window loop; point_kin against the nested jvp of the attached point; fk_levels against joints.fk; gradcheck of
the backward in float64 (2 windows, 8 times); the refusal of half precision and of an active
autocast; the one-sided derivatives at a window's end knots in both precisions; float32 on the GPU
against float64 (skipped without a GPU).
"""
import math

import pytest
import torch

from mdfm.body.hermite import hermite, hermite_gather, support
from mdfm.body.kinematics import LEVELS, KnotBatch, fk_levels, point_kin
from mdfm.body.rotations import axis_angle_to_matrix, matrix_to_rot6d
from mdfm.body.joints import PARENTS
from mdfm.body.trajectory import BodyTrajectory, second_order

F64 = torch.float64


# ---------------------------------------------------------------- synthetic knots

def _knots(W, T, seed, dtype=F64):
    """Smooth random motion: rot6d (W, T, 22, 6), transl (W, T, 3) m."""
    g = torch.Generator().manual_seed(seed)
    ts = torch.arange(T, dtype=dtype) / 100.0
    base = torch.randn(W, 1, 22, 3, generator=g, dtype=dtype) * 0.4
    amp = torch.randn(W, 1, 22, 3, generator=g, dtype=dtype) * 0.3
    aa = base + amp * torch.sin(2 * torch.pi * 1.3 * ts)[None, :, None, None]
    vel = torch.randn(W, 1, 3, generator=g, dtype=dtype)
    tr = vel * ts[None, :, None] + torch.randn(W, 1, 3, generator=g, dtype=dtype)
    return matrix_to_rot6d(axis_angle_to_matrix(aa)), tr


def _rest(W, seed, dtype=F64):
    """Plausible rest joints without the SMPL+H files: a random tree of 5 to 25 cm bones."""
    g = torch.Generator().manual_seed(seed)
    bones = torch.randn(W, 22, 3, generator=g, dtype=dtype)
    length = 0.05 + 0.2 * torch.rand(W, 22, 1, generator=g, dtype=dtype)
    bones = bones / bones.norm(dim=-1, keepdim=True) * length
    pos = [torch.randn(W, 3, generator=g, dtype=dtype) * 0.1]
    for j in range(1, 22):
        pos.append(pos[PARENTS[j]] + bones[:, j])
    return torch.stack(pos, 1)


def _queries(W, T, n, seed, dtype=F64, lengths=None):
    """n random queries per window, plus both ends and one query beyond each end."""
    g = torch.Generator().manual_seed(seed)
    w, t = [], []
    for k in range(W):
        end = ((T if lengths is None else int(lengths[k])) - 1) / 100.0
        tk = torch.cat([torch.rand(n, generator=g, dtype=dtype) * end,
                        torch.tensor([0.0, end, -0.03, end + 0.02, 0.004, end - 0.004], dtype=dtype)])
        w.append(torch.full((len(tk),), k, dtype=torch.int64))
        t.append(tk)
    return torch.cat(w), torch.cat(t)


# ---------------------------------------------------------------- hermite_gather and support

def test_hermite_gather_equals_hermite_per_window():
    g = torch.Generator().manual_seed(0)
    W, T = 5, 40
    y = torch.randn(W, T, 7, 2, generator=g, dtype=F64)
    w = torch.randint(0, W, (10000,), generator=g)
    # uniform over the span plus 5 percent outside each end: first and last segments included
    t = (torch.rand(10000, generator=g, dtype=F64) * 1.1 - 0.05) * (T - 1) / 100.0
    t[:4] = torch.tensor([0.0, (T - 1) / 100.0, 0.003, (T - 1.5) / 100.0], dtype=F64)
    out = hermite_gather(y, w, t)
    assert out.shape == (10000, 7, 2)
    first = (t * 100.0 < 1).sum()
    last = (t * 100.0 > T - 2).sum()
    assert first > 100 and last > 100
    lengths = torch.tensor([40, 2, 17, 3, 39])
    out_l = hermite_gather(y, w, t, lengths=lengths)
    for k in range(W):
        sel = w == k
        assert (out[sel] - hermite(y[k], t[sel])).abs().max() < 1e-12
        # a padded window reads its own knots only, with its own end tangent and clamp
        assert (out_l[sel] - hermite(y[k, :int(lengths[k])], t[sel])).abs().max() < 1e-12
    # first and second time derivatives: equal to those of hermite()
    sel = w == 2
    d_ref = second_order(lambda tt: hermite(y[2], tt), t[sel])
    d_new = second_order(lambda tt: hermite_gather(y, w[sel], tt), t[sel])
    for a, b in zip(d_new, d_ref):
        assert (a - b).abs().max() < 1e-8 * max(1.0, b.abs().max().item())
    assert d_ref[2].abs().max() > 1.0


def test_support_lists_the_knots_the_value_reads():
    g = torch.Generator().manual_seed(1)
    W, T = 3, 12
    y = torch.randn(W, T, 4, generator=g, dtype=F64, requires_grad=True)
    w = torch.tensor([0, 1, 2, 0, 1, 2, 1])
    t = torch.tensor([0.0, 0.005, 0.047, 0.11, 0.2, 0.034, 0.109], dtype=F64)
    sup = support(t, T)
    assert sup.dtype == torch.int64 and sup.shape == (7, 4)
    assert sup.tolist()[0] == [0, 0, 1, 2] and sup.tolist()[3] == [9, 10, 11, 11]
    for n in range(len(t)):
        (grad,) = torch.autograd.grad(hermite_gather(y, w[n:n + 1], t[n:n + 1]).sum(), y)
        used = {(int(a), int(b)) for a, b in (grad.abs().sum(-1) > 0).nonzero()}
        assert used and used <= {(int(w[n]), int(k)) for k in sup[n]}
    # per-query knot counts (padded windows)
    L = torch.tensor([12, 5, 12, 12, 5, 12, 5])
    sup_l = support(t, L)
    assert int(sup_l[4].max()) == 4 and sup_l[1].tolist() == [0, 0, 1, 2]


def test_hermite_gather_refuses_bad_queries():
    y = torch.zeros(2, 5, 3, dtype=F64)
    t = torch.zeros(3, dtype=F64)
    with pytest.raises(ValueError):
        hermite_gather(y, torch.tensor([0, 2, 1]), t)             # window id out of range
    with pytest.raises(ValueError):
        hermite_gather(y, torch.tensor([0, 1, 1], dtype=torch.int32), t)
    with pytest.raises(ValueError):
        hermite_gather(y, torch.tensor([0, 1, 1]), t, lengths=torch.tensor([5, 1]))
    with pytest.raises(ValueError):
        hermite_gather(y, torch.tensor([0, 1, 1]), t, lengths=torch.tensor([6, 5]))
    with pytest.raises(ValueError):
        hermite_gather(y[:, :1], torch.tensor([0, 1, 1]), t)       # one knot


# ---------------------------------------------------------------- forward kinematics

def test_fk_levels_equals_smplh_fk():
    from mdfm.body.joints import fk                 # the fk mdfm/body/smplh.py re-exported
    g = torch.Generator().manual_seed(2)
    R = axis_angle_to_matrix(torch.randn(50, 22, 3, generator=g, dtype=F64))
    tr = torch.randn(50, 3, generator=g, dtype=F64)
    rest = _rest(50, 3)
    p0, R0 = fk(R, tr, rest)
    b = torch.cat([rest[:, :1] + tr[:, None], rest[:, 1:] - rest[:, list(PARENTS[1:])]], 1)
    p1, R1 = fk_levels(R, b)
    assert (p1 - p0).abs().max() < 1e-12 and (R1 - R0).abs().max() < 1e-12
    # the plan covers joints 1 to 21 once, level by level, each parent in the level above
    covered = [j for (a, e), _ in LEVELS for j in range(a, e)]
    assert covered == list(range(1, 22)) and len(LEVELS) == 7


# ---------------------------------------------------------------- KnotBatch on a walk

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


def test_knot_batch_equals_point_kinematics_on_a_walk():
    from mdfm.factory.imu_render import site_table
    r6, tr, rest = _walk()
    # three windows of unequal length in one padded buffer; the padding holds other knots
    starts, lengths = (0, 150, 300), (200, 150, r6.shape[0] - 300)
    T = max(lengths)
    g = torch.Generator().manual_seed(4)
    K6 = matrix_to_rot6d(axis_angle_to_matrix(torch.randn(3, T, 22, 3, generator=g, dtype=F64)))
    K3 = torch.randn(3, T, 3, generator=g, dtype=F64)
    for k, (s, n) in enumerate(zip(starts, lengths)):
        K6[k, :n], K3[k, :n] = r6[s:s + n], tr[s:s + n]
    L = torch.tensor(lengths)
    kb = KnotBatch(K6, K3, rest.expand(3, 22, 3), lengths=L)
    w, t = _queries(3, T, 40, seed=5, lengths=L)
    kin = kb.kinematics(w, t)
    table = site_table(rest)
    sites = ("head", "wrist_R", "shank_L", "foot_R", "lower_back")
    joints = torch.tensor([table[s][0] for s in sites])
    offsets = torch.stack([table[s][1] for s in sites])
    pk = point_kin(kin, joints, offsets)
    assert kin.a.abs().max() > 1.0 and kin.omega.abs().max() > 0.5   # a walk, not a still pose
    zero = torch.zeros(3, dtype=F64)
    worst = 0.0
    for k, (s, n) in enumerate(zip(starts, lengths)):
        traj = BodyTrajectory(None, r6[s:s + n], tr[s:s + n], None, rest=rest)
        sel = w == k
        for j in range(22):
            ref = traj.point_kinematics(t[sel], j, zero)
            got = tuple(x[sel, j] for x in kin)
            worst = max(worst, max((x - r).abs().max().item() for x, r in zip(got, ref)))
        for m in range(len(sites)):
            ref = traj.point_kinematics(t[sel], int(joints[m]), offsets[m])
            got = tuple(x[sel, m] for x in pk)
            worst = max(worst, max((x - r).abs().max().item() for x, r in zip(got, ref)))
    assert worst < 1e-6, f"max abs difference {worst}"
    # the primal path equals the jvp path
    p, R = kb.pose(w, t)
    assert (p - kin.p).abs().max() == 0 and (R - kin.R).abs().max() == 0


# ---------------------------------------------------------------- batching, point_kin, gradients

def test_batched_equals_a_per_window_loop():
    r6, tr = _knots(4, 30, seed=6)
    rest = _rest(4, 7)
    w, t = _queries(4, 30, 25, seed=8)
    perm = torch.randperm(len(w), generator=torch.Generator().manual_seed(9))
    w, t = w[perm], t[perm]                                         # interleaved windows
    kin = KnotBatch(r6, tr, rest).kinematics(w, t)
    for k in range(4):
        sel = w == k
        alone = KnotBatch(r6[k:k + 1], tr[k:k + 1], rest[k:k + 1])
        one = alone.kinematics(torch.zeros(int(sel.sum()), dtype=torch.int64), t[sel])
        for a, b in zip(kin, one):
            assert (a[sel] - b).abs().max() < 1e-12
    # no_grad gives the same values (the synthetic render path)
    with torch.no_grad():
        kin_ng = KnotBatch(r6, tr, rest).kinematics(w, t)
    assert all((a - b).abs().max() == 0 for a, b in zip(kin, kin_ng))


def test_point_kin_equals_the_jvp_of_the_attached_point():
    r6, tr = _knots(2, 20, seed=10)
    kb = KnotBatch(r6, tr, _rest(2, 11))
    w, t = _queries(2, 20, 30, seed=12)
    g = torch.Generator().manual_seed(13)
    joints = torch.tensor([4, 20, 15])
    offsets = torch.randn(3, 3, generator=g, dtype=F64) * 0.1
    kin = kb.kinematics(w, t)
    pk = point_kin(kin, joints, offsets)

    def attached(tt):
        p, R = kb.pose(w, tt)
        Rj = R[:, joints]
        return p[:, joints] + (Rj @ offsets[..., None])[..., 0], Rj

    (p, R), (v, dR), (a, ddR) = second_order(attached, t)
    omega = 0.5 * torch.cross(R, dR, dim=-2).sum(-1)
    alpha = 0.5 * torch.cross(R, ddR, dim=-2).sum(-1)
    for x, ref in zip(pk, (p, v, a, R, omega, alpha)):
        assert (x - ref).abs().max() < 1e-9 * max(1.0, ref.abs().max().item())
    # the vee of dR R^T gives the same angular velocity
    from mdfm.body.rotations import vee
    assert (vee(dR @ R.transpose(-1, -2)) - omega).abs().max() < 1e-10 * max(1.0, omega.abs().max().item())
    # per-query offsets (N, S, 3) equal the broadcast (S, 3)
    pk2 = point_kin(kin, joints, offsets.expand(len(w), 3, 3))
    assert all((x - y).abs().max() < 1e-12 for x, y in zip(pk, pk2))
    with pytest.raises(ValueError):
        point_kin(kin, joints, offsets[:2])
    # a negative id would otherwise read joint 21 through negative indexing
    for bad in ([4, -1, 15], [4, 22, 15]):
        with pytest.raises(ValueError):
            point_kin(kin, torch.tensor(bad), offsets)


def test_backward_passes_gradcheck_in_float64():
    """2 windows of 5 knots, 8 query times (inside, at the ends, clamped outside), gradients to
    the knots and the rest joints of the joint kinematics and of two attached points."""
    r6, tr = _knots(2, 5, seed=14)
    rest = _rest(2, 15)
    w = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    t = torch.tensor([0.0, 0.013, 0.027, 0.041, 0.005, 0.02, 0.04, 0.06], dtype=F64)
    joints = torch.tensor([7, 21])
    offsets = torch.tensor([[0.05, -0.02, 0.1], [0.0, 0.03, -0.04]], dtype=F64)

    def f(k6, k3, rj):
        kin = KnotBatch(k6, k3, rj).kinematics(w, t)
        pk = point_kin(kin, joints, offsets)
        return kin.p, kin.v, kin.a, kin.R, kin.omega, kin.alpha, pk.v, pk.a

    inputs = tuple(x.clone().requires_grad_(True) for x in (r6, tr, rest))
    # fast mode: random projections u of the inputs and v of the outputs, v^T J u by backward
    # against a central difference (the full Jacobian over 1,482 inputs is too slow for the
    # suite); three draws from a forked generator, so that the global random state of later
    # tests is untouched
    for seed in range(3):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            assert torch.autograd.gradcheck(f, inputs, fast_mode=True)
    # the gradient reaches every knot of the supports and the rest joints
    out = f(*inputs)
    grads = torch.autograd.grad(sum(o.square().sum() for o in out), inputs)
    assert all(torch.isfinite(x).all() for x in grads) and grads[2].abs().sum() > 0


def test_half_precision_and_autocast_are_refused():
    r6, tr = _knots(2, 10, seed=16, dtype=torch.float32)
    rest = _rest(2, 17, dtype=torch.float32)
    w, t = _queries(2, 10, 5, seed=18, dtype=torch.float32)
    for half in (torch.bfloat16, torch.float16):
        with pytest.raises(TypeError):
            KnotBatch(r6.to(half), tr.to(half), rest)
        with pytest.raises(TypeError):
            KnotBatch(r6, tr, rest.to(half))
        kb = KnotBatch(r6, tr, rest)
        with pytest.raises(TypeError):
            kb.kinematics(w, t.to(half))
        kin = kb.kinematics(w, t)
        with pytest.raises(TypeError):
            point_kin(kin, torch.tensor([3]), torch.zeros(1, 3, dtype=half))
    with pytest.raises(TypeError):
        KnotBatch(r6, tr.double(), rest)                            # mixed knot dtypes
    kb = KnotBatch(r6, tr, rest)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError):
            kb.kinematics(w, t)
        with pytest.raises(RuntimeError):
            kb.pose(w, t)
        with torch.autocast("cpu", enabled=False):
            kin = kb.kinematics(w, t)
    assert kin.a.dtype == torch.float32


def test_shapes_are_checked():
    r6, tr = _knots(2, 10, seed=19)
    rest = _rest(2, 20)
    with pytest.raises(ValueError):
        KnotBatch(r6, tr, rest[0])                                 # one rest row per window
    with pytest.raises(ValueError):
        KnotBatch(r6, tr[:, :9], rest)
    with pytest.raises(ValueError):
        KnotBatch(r6[..., :3], tr, rest)
    with pytest.raises(ValueError):
        KnotBatch(r6, tr, rest, lengths=torch.tensor([10, 11]))
    kb = KnotBatch(r6, tr, rest)
    with pytest.raises(ValueError):
        kb.kinematics(torch.tensor([0, 2]), torch.zeros(2, dtype=F64))
    with pytest.raises(ValueError):
        kb.kinematics(torch.tensor([0, 1]), torch.zeros(3, dtype=F64))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_end_knots_keep_the_end_segment_derivatives(dtype):
    """A query on a window's first or last knot gets the one-sided derivatives of the end segment
    whichever way t x rate rounds (some of the 199 last-knot times below round beyond the knot),
    through hermite() and through the padded batched path; within 1e-3 knot outside the span, the
    same; 0.01 knot outside, the end knot's value and zero derivatives."""
    g = torch.Generator().manual_seed(24)
    Ls = torch.arange(2, 201)
    W, T, rate = len(Ls), int(Ls.max()), 100.0
    y = torch.randn(W, T, 3, generator=g, dtype=F64).to(dtype)
    yd = y.double()
    w = torch.arange(W)
    last = ((Ls - 1).double() / rate).to(dtype)
    first = torch.zeros(W, dtype=dtype)
    assert int((last * rate > (Ls - 1).to(dtype)).sum()) > 0           # rounding beyond the knot occurs
    rows = torch.arange(W)

    def knot(k):
        return yd[rows, k]

    # one-sided Hermite derivatives of the end segments (tangents times h, central where 3 knots exist)
    three = (Ls >= 3)[:, None]
    hm_last = knot(Ls - 1) - knot(Ls - 2)
    hm_prev = torch.where(three, (knot(Ls - 1) - knot((Ls - 3).clamp(min=0))) / 2, hm_last)
    v_last = rate * hm_last
    a_last = rate ** 2 * (6 * knot(Ls - 2) + 2 * hm_prev - 6 * knot(Ls - 1) + 4 * hm_last)
    hm_0 = knot(torch.ones_like(Ls)) - knot(torch.zeros_like(Ls))
    hm_1 = torch.where(three, (knot(torch.full_like(Ls, 2).clamp(max=Ls - 1)) - knot(torch.zeros_like(Ls))) / 2,
                       hm_0)
    v_first = rate * hm_0
    a_first = rate ** 2 * (-6 * knot(torch.zeros_like(Ls)) - 4 * hm_0 + 6 * knot(torch.ones_like(Ls)) - 2 * hm_1)
    # rounding scale of the value and of its first and second derivatives; in float32 t x rate on
    # the last knot of a 200-knot window is off by up to one ulp (1.5e-5 knot), which moves the
    # second derivative along the jerk of the cubic
    tol = (1e-11 if dtype == F64 else 1e-4) * yd.abs().max().item()
    scale = (tol, tol * rate, tol * rate ** 2)
    cases = ((first, v_first, a_first, knot(torch.zeros_like(Ls))),
             (first - 5e-4 / rate, v_first, a_first, knot(torch.zeros_like(Ls))),
             (last, v_last, a_last, knot(Ls - 1)),
             (last + 5e-4 / rate, v_last, a_last, knot(Ls - 1)))
    for t, v_ref, a_ref, p_ref in cases:
        p, v, a = second_order(lambda tt: hermite_gather(y, w, tt, lengths=Ls), t)
        assert a_ref.abs().max() > 1e3                                  # not a vanishing second derivative
        for x, ref, s in zip((p, v, a), (p_ref, v_ref, a_ref), scale):
            assert (x.double() - ref).abs().max() < s
    for t, p_ref in ((first - 0.01 / rate, knot(torch.zeros_like(Ls))), (last + 0.01 / rate, knot(Ls - 1))):
        p, v, a = second_order(lambda tt: hermite_gather(y, w, tt, lengths=Ls), t)
        assert (p.double() - p_ref).abs().max() == 0 and v.abs().max() == 0 and a.abs().max() == 0
    # hermite() of one window agrees, knots of the rounding cases included
    for k in [0, 1, 31, 32, 33] + [int(j) for j in (last * rate > (Ls - 1).to(dtype)).nonzero()[:4, 0]]:
        L = int(Ls[k])
        tk = torch.stack([first[k], last[k], last[k] + 5e-4 / rate])
        ref = second_order(lambda tt: hermite(y[k, :L], tt), tk)
        got = second_order(lambda tt: hermite_gather(y, w[[k] * 3], tt, lengths=Ls), tk)
        for x, r, s in zip(got, ref, scale):
            assert (x - r).abs().max() < s


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")
def test_float32_on_the_gpu_matches_float64():
    """Padded windows of 2 to 200 knots, queries on and beyond the ends included."""
    r6, tr = _knots(8, 200, seed=21)
    rest = _rest(8, 22)
    L = torch.tensor([200, 150, 34, 33, 120, 2, 199, 77])
    w, t = _queries(8, 200, 200, seed=23, lengths=L)
    ref = KnotBatch(r6, tr, rest, lengths=L).kinematics(w, t)
    dev = torch.device("cuda")
    kb = KnotBatch(r6.float().to(dev), tr.float().to(dev), rest.float().to(dev), lengths=L.to(dev))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError):
            kb.kinematics(w.to(dev), t.float().to(dev))
    got = kb.kinematics(w.to(dev), t.float().to(dev))
    for a, b in zip(got, ref):
        assert a.dtype == torch.float32
        # knot rounding (6e-8 relative) is amplified by 1e4 in the second derivative
        assert (a.double().cpu() - b).abs().max() < 1e-3 * max(1.0, b.abs().max().item())
