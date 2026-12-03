"""Tests of the assembled model (spec docs/MFM_MODEL_CODE_SPEC_2026-09-28.md, 2.5 and task B4.15): the pilot
configuration holds 57M to 62M parameters; the tiny configuration runs forward (encode, sample, decode,
render, every kernel NLL, both KL terms) and backward on the CPU in under 5 s, first call included, with a
finite gradient on every parameter but the empty stage-4 session slot; the state_dict audit passes on the
pilot model and on an optimizer state, screens nested containers at every depth, and trips on SMPL+H array
names and on 6,890-row and 52-column tensors (the v1 screen against the SMPL+H arrays left with plan decision P10);
outputs are float32 under a bf16 autocast (CPU, and CUDA when present); log_joint is finite and, with a body
given, is log_lik plus the nuisance prior; the batch builder and Batch.subsample keep the point weights'
sums and cover the Hermite supports in float32 and float64; the last knot lies at or after every sample;
the model starts at the mean pose, standing at the decoder's anchor; decode refuses a call without the window
lengths (the root is integrated from the centre knot, reports/bench/root_motion_diagnosis.md, fix 1); the builder
refuses CODY sources and person ids without the evaluation flag; posterior_samples decodes every knot, with a CUDA
generator on the GPU. The tests that build a skeleton run on the open tiny model (OPEN_TINY).
"""
import time
from dataclasses import replace

import numpy as np
import pytest
import torch

from mdfm.body.hermite import support
from mdfm.body.kinematics import KnotBatch
from mdfm.body.rotations import rot6d_to_matrix
from mdfm.data.canonical import Refused
from mdfm.model import mfm as M
from mdfm.model.encoder import n_parameters
from mdfm.model.posterior import sample

import model_fixture as FX


def _windows():
    return [FX.make_window(2.0, seed=0), FX.make_window(1.5, seed=3, person="p1", sex=0),
            FX.make_pose_window(1.0, seed=5, person="p2")]


def _step(model, batch, generator=None):
    """encode, sample, decode, render, NLL and KL: the loss of a micro-step without the B4.16 terms."""
    post = model.encode(batch)
    z = sample(post.mu_z, post.logvar_z, generator=generator) * post.mask[..., None]
    beta = sample(post.mu_b, post.logvar_b, generator=generator)
    body = model.dense(model.decode(z, beta, batch.knots, batch.tokens.n_patches, batch.lengths), beta, batch)
    pred = model.render(body, batch, post.nuis)
    kl = model.prior.kl(post.mu_z, post.logvar_z, z, batch.cond(beta), mask=post.mask) \
        + model.shape_prior.kl(post.mu_b, post.logvar_b, batch.gender)
    return (-model.log_lik(pred, batch) + kl).mean(), post, pred


def test_pilot_configuration_holds_57m_to_62m_parameters():
    model = M.MFM(replace(M.PILOT, skeleton=False))
    n = n_parameters(model)
    assert M.PILOT_RANGE[0] <= n <= M.PILOT_RANGE[1], n
    assert n == M.n_parameters_of(M.PILOT)
    assert n_parameters(model.encoder) == 37_829_632
    parts = sum(n_parameters(m) for m in model.children()) + 2      # force and EMG log sigmas
    assert parts == n


def test_tiny_forward_and_backward_on_cpu_under_5_s():
    torch.manual_seed(0)
    model = M.MFM(M.OPEN_TINY)
    batch = M.batch_from_windows(_windows(), points_per_stream=64, gen=0)
    t0 = time.perf_counter()
    loss, _, pred = _step(model, batch, torch.Generator().manual_seed(1))
    loss.backward()
    dt = time.perf_counter() - t0
    assert dt < 5.0, dt
    assert set(pred) == set(M.MODALITIES)
    assert torch.isfinite(loss)
    missing = sorted(n for n, p in model.named_parameters() if p.grad is None)
    assert missing == ["prior.session.weight"]
    bad = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad


def test_state_dict_audit_passes_and_trips():
    """The shape and name screen (audit_state_dict without arrays, the open body's audit; the v1 screen against the
    SMPL+H arrays themselves left with mdfm/body/smplh.py, plan decision P10)."""
    model = M.MFM(M.OPEN_PILOT)
    sd = model.state_dict()
    assert not [k for k in sd if k.startswith("skeleton.")]
    assert M.audit_state_dict(sd) == []
    injected = (("x.shapedirs_copy", torch.zeros(5, 3, 16)), ("x.verts", torch.zeros(6890, 3)),
                ("x.hands", torch.zeros(4, 52)))
    for name, x in injected:
        problems = M.audit_state_dict({"ok": torch.zeros(3), name: x.clone()})
        assert problems and all(p.startswith(name) for p in problems), (name, problems)
    assert M.audit_state_dict({"decoder.shapedirs": torch.zeros(2)})
    # the optimizer state after a step (the moments of every parameter) passes too
    tiny = M.MFM(M.OPEN_TINY)
    batch = M.batch_from_windows(_windows(), points_per_stream=32, gen=7)
    opt = torch.optim.AdamW(tiny.parameters(), lr=1e-4)
    _step(tiny, batch, torch.Generator().manual_seed(8))[0].backward()
    opt.step()
    flat = {f"{i}.{k}": v for i, st in opt.state_dict()["state"].items() for k, v in st.items() if torch.is_tensor(v)}
    assert len(flat) > 2 * len(list(tiny.parameters())) - 2
    assert M.audit_state_dict(flat) == [] and M.audit_state_dict(tiny.state_dict()) == []
    # nested containers (the optimizer state_dict as torch returns it, a checkpoint dict) are screened at
    # every depth, never passed unread
    osd = opt.state_dict()
    assert M.audit_state_dict({"model": tiny.state_dict(), "opt": osd}) == []
    first = next(iter(osd["state"]))
    osd["state"][first]["moment"] = torch.zeros(6890, 3)
    osd["param_groups"][0]["extra"] = [torch.zeros(2, 6890)]
    problems = M.audit_state_dict({"opt": osd})
    assert any(p.startswith(f"opt.state.{first}.moment:") for p in problems), problems
    assert any(p.startswith("opt.param_groups.0.extra.0:") for p in problems), problems


def test_outputs_are_float32_under_bf16_autocast():
    torch.manual_seed(0)
    model = M.MFM(M.OPEN_TINY).requires_grad_(False)
    batch = M.batch_from_windows(_windows(), points_per_stream=32, gen=1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, post, pred = _step(model, batch, torch.Generator().manual_seed(2))
    for x in (post.mu_z, post.logvar_z, post.mu_b, post.logvar_b, *post.nuis.tensors().values()):
        assert x.dtype == torch.float32
    assert pred["imu"]["acc"].dtype == torch.float32 and pred["pose3d"]["joints"].dtype == torch.float32
    assert pred["force"]["bw"].dtype == torch.float32 and pred["emg"]["log_env"].dtype == torch.float32
    assert torch.isfinite(loss)


def test_log_joint_is_finite_and_the_body_mode_drops_the_latent_terms():
    torch.manual_seed(0)
    model = M.MFM(M.OPEN_TINY).requires_grad_(False)
    batch = M.batch_from_windows(_windows(), gen=2)
    post = model.encode(batch)
    lj = model.log_joint(post.mu_z, post.mu_b, post.nuis, batch)
    assert tuple(lj.shape) == (3,) and torch.isfinite(lj).all()
    body = model.dense(model.decode(post.mu_z, post.mu_b, batch.knots, batch.tokens.n_patches, batch.lengths),
                       post.mu_b, batch)
    pred = model.render(body, batch, post.nuis)
    ll = model.log_lik(pred, batch)
    prior = model.prior.log_prob(post.mu_z, batch.cond(post.mu_b), post.mask, dropout=False) \
        + model.shape_prior.log_prob(post.mu_b, batch.gender)
    assert torch.allclose(lj, ll + model.nuis_log_prior(post.nuis, batch) + prior, rtol=1e-5, atol=1e-2)
    lb = model.log_joint(None, None, post.nuis, batch, body=body)
    assert torch.allclose(lb, ll + model.nuis_log_prior(post.nuis, batch), rtol=1e-5, atol=1e-2)
    terms = model.nll_terms(pred, batch)
    assert terms["imu"][2] == 0 and terms["force"][2] == 0 and terms["pose3d"][2] != 0   # the pose-only window


def test_batch_builder_weights_supports_and_refusals():
    wins = _windows()
    batch = M.batch_from_windows(wins, points_per_stream=32, gen=3)
    assert batch.sources == M.SOURCES and batch.families == M.mount_families()
    assert batch.lengths.tolist() == [201, 151, 101]
    assert batch.source_id.tolist() == [0, 0, M.SOURCES.index("gait120")]
    imu = batch.points["imu"]
    s0 = wins[0].streams[0]
    in0 = imu.w == 0
    assert np.isclose(float(imu.weight[in0].sum()), len(s0.t))
    assert int(in0.sum()) <= 32 and int(in0.sum()) % 16 == 0
    assert batch.win["imu_family"].tolist()[:2] == [M.mount_families().index("xsens13")] * 2
    assert batch.win["imu_present"][0].nonzero()[:, 0].tolist() == [2, 7, 8]
    assert bool(imu.valid[:, [0, 1, 3, 4, 5, 6, 9, 10, 11, 12, 13]].any()) is False
    # knots cover the Hermite support of every point in float32 and float64, also after subsampling (a point
    # on a knot can floor to different segments in the two precisions)
    for seed in range(10):
        b = M.batch_from_windows(wins, points_per_stream=16, gen=seed).subsample(5, torch.Generator().manual_seed(seed))
        have = set(zip(b.knots[0].tolist(), b.knots[1].tolist()))
        for p in b.points.values():
            for dt in (torch.float32, torch.float64):
                k = support(p.t.to(dt), b.lengths[p.w], 100.0)
                assert {(int(w), int(x)) for w, row in zip(p.w, k) for x in row} <= have
    # subsample: at most n per stream-window, weights keep their sums per stream-window
    sub = batch.subsample(8, torch.Generator().manual_seed(4))
    for m, p in batch.points.items():
        q = sub.points[m]
        for g in p.group.unique():
            assert int((q.group == g).sum()) == min(8, int((p.group == g).sum()))
            assert np.isclose(float(q.weight[q.group == g].sum()), float(p.weight[p.group == g].sum()), rtol=1e-5)
    full = M.batch_from_windows(wins, gen=3)
    assert int((full.points["imu"].w == 0).sum()) == len(s0.t) and float(full.points["imu"].weight.max()) == 1.0
    two = FX.make_window(1.0)
    two.streams.append(FX.imu_stream(1.0, seed=9))
    with pytest.raises(ValueError, match="one per window"):
        M.batch_from_windows([two])
    alien = FX.make_window(1.0, source="walking_lab")
    with pytest.raises(ValueError, match="not one of"):
        M.batch_from_windows([alien])
    # a pose stream never enters the metric kernels with a default scale or unit
    for key, value, match in (("unit_to_si", None, "unknown unit"), ("scale", None, "positive scale")):
        odd = FX.make_pose_window(1.0)
        odd.streams[0].meta[key] = value
        with pytest.raises(ValueError, match=match):
            M.batch_from_windows([odd])


def test_the_last_knot_lies_at_or_after_every_sample():
    # a duration off the 10 ms grid and a 128 Hz stream: a sample 1.5 ms past a floored last knot would read
    # the end knot's value with zero derivatives
    from mdfm.data import windows as WN
    dur = 1.2345
    win = WN.Window("synthetic", "p9", "k9", True, 0.0, dur, [FX.imu_stream(dur, fps=128.0)],
                    {"sex": 1, "age_band": WN.AGE_UNKNOWN, "task": 0})
    b = M.batch_from_windows([win, FX.make_window(2.0)])
    assert b.lengths.tolist() == [125, 201]
    for p in b.points.values():
        assert bool((p.t.double() <= (b.lengths[p.w].double() - 1) / 100.0).all())
    # a truth body shorter than its streams is refused, never read past its end
    short = FX.make_window(1.0)
    short.body = {"lengths": 90, "gender": 1, "rot6d": np.zeros((90, 22, 6), np.float32),
                  "transl": np.zeros((90, 3), np.float32), "betas": np.zeros(16, np.float32)}
    with pytest.raises(ValueError, match="beyond the last truth knot"):
        M.batch_from_windows([short])


def test_the_model_starts_at_the_mean_pose():
    from mdfm.model.decoder import mean_rotations
    model = M.MFM(replace(M.TINY, skeleton=False)).requires_grad_(False)
    g = torch.Generator().manual_seed(3)
    z, beta = torch.randn(2, 8, 32, generator=g), torch.randn(2, 16, generator=g)
    out = model.decode(z, beta, (torch.tensor([0, 0, 1, 1]), torch.tensor([0, 150, 3, 200])), torch.tensor([8, 5]),
                       torch.tensor([201, 201]))
    R_mean = mean_rotations(model.decoder.mean_pose.double()).float()
    assert float((rot6d_to_matrix(out.rot6d) - R_mean).abs().max()) <= 1e-6
    assert float((R_mean[1:] - rot6d_to_matrix(model.decoder.mean_pose)[1:]).abs().max()) <= 1e-6
    d = model.decoder
    start = torch.stack([d.anchor_xz[0], d.transl0[1], d.anchor_xz[1]])
    assert torch.equal(out.transl, start.expand_as(out.transl))
    # the dense buffers fill the undecoded knots with the mean rotations and transl0
    assert torch.equal(model.dense(out, beta, M.batch_from_windows([FX.make_window(2.0), FX.make_window(2.0, seed=1)],
                                                                   gen=0)).transl[0, 1], d.transl0)


def test_decode_needs_the_window_lengths():
    model = M.MFM(replace(M.TINY, skeleton=False)).requires_grad_(False)
    z, beta = torch.zeros(2, 8, 32), torch.zeros(2, 16)
    knots = (torch.tensor([0, 1]), torch.tensor([3, 4]))
    with pytest.raises(ValueError, match="lengths"):
        model.decode(z, beta, knots, torch.tensor([8, 5]))
    out = model.decode(z, beta, knots, torch.tensor([8, 5]), torch.tensor([101, 81]))
    assert out.root is not None and out.root.valid.sum().tolist() == 11 + 9


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


@needs_cuda
def test_gpu_bf16_outputs_and_seeded_posterior_samples():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    model = M.MFM(M.OPEN_TINY).to(dev)
    batch = M.batch_from_windows(_windows()[:2], points_per_stream=32, gen=4).to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, post, pred = _step(model, batch, torch.Generator(device=dev).manual_seed(1))
    for x in (post.mu_z, post.logvar_b, *post.nuis.tensors().values(), pred["imu"]["acc"], pred["pose2d"]["joints"]):
        assert x.dtype == torch.float32
    loss.backward()
    assert torch.isfinite(loss)
    # one CUDA generator serves the latent draws and the refinement's point draws alike
    subs = [batch.subsample(8, torch.Generator(device=dev).manual_seed(5)) for _ in range(2)]
    for m in subs[0].points:
        assert torch.equal(subs[0].points[m].t, subs[1].points[m].t)
    s = model.posterior_samples(batch, n=2, refine_steps=2, points_per_stream=16,
                                generator=torch.Generator(device=dev).manual_seed(5))
    assert tuple(s.joints.shape) == (2, 2, batch.T, 22, 3) and torch.isfinite(s.joints).all()


def test_batch_builder_refuses_cody_without_the_evaluation_flag():
    for source, person in (("cody_1", "adult:P01"), ("cody_3", "p0"), ("synthetic", "cody_2:S07")):
        w = FX.make_window(1.0, source=source, person=person)
        with pytest.raises(Refused, match="evaluation-only"):
            M.batch_from_windows([w])
        with pytest.raises(Refused):
            M.batch_from_windows([FX.make_window(1.0), w], sources=M.SOURCES + (source,))
    # an evaluation stage may pass the flag (the gates harness, never training)
    w = FX.make_window(1.0, source="cody_1", person="adult:P01")
    b = M.batch_from_windows([w], sources=M.SOURCES + ("cody_1",), allow_eval=True)
    assert b.n_windows == 1


def test_posterior_samples_decode_every_knot():
    torch.manual_seed(0)
    model = M.MFM(M.OPEN_TINY).eval()
    batch = M.batch_from_windows(_windows()[:2], gen=5)
    s = model.posterior_samples(batch, n=2, refine_steps=2, points_per_stream=32,
                                generator=torch.Generator().manual_seed(6))
    W, T = 2, batch.T
    assert tuple(s.joints.shape) == (2, W, T, 22, 3) and tuple(s.rot6d.shape) == (2, W, T, 22, 6)
    assert tuple(s.pos_logvar.shape) == (2, W, T, 22) and tuple(s.beta.shape) == (2, W, model.n_shape)
    assert torch.isfinite(s.joints).all()
    L = int(batch.lengths[1])
    rest = model.skeleton.rest(s.beta[0], batch.gender)
    kb = KnotBatch(s.rot6d[0], s.transl[0], rest, 100.0, batch.lengths)
    w = torch.full((L,), 1, dtype=torch.int64)
    p = kb.pose(w, torch.arange(L, dtype=torch.float32) / 100.0)[0]
    assert torch.allclose(p, s.joints[0, 1, :L], atol=1e-5)
    assert not any(p.grad is not None for p in model.parameters())
