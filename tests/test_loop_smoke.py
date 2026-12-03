"""Tests of the training loop, mdfm/train/loop.py (spec docs/MFM_MODEL_CODE_SPEC_2026-09-28.md, 2.6 and section
5, task B4.18), on the CPU with the tiny model, the fake body store, the fake window store and the fake
renderer of tests/sampler_fixture.py (no record opened for training).

- The 20-step smoke run: phase A of a tiny configuration, 20 optimizer steps, lowers the loss (the mean of the
  last five steps against the first five), writes log.jsonl ('start', 'log' with memory, token shares, time
  split, gradient norm and the health fields of each interval, 'checkpoint', 'phase_end', 'end') and a
  checkpoint that checkpoint.load accepts (hashes, person lists, audit) with no drift.
- Alarms (reports/bench/phaseA_diagnosis.md, fix 8): a saturated decoder attention (attention_stats
  monkeypatched to 0.01 nat) after step 500 logs 'alarm', writes a loadable checkpoint and raises AlarmError;
  with stop_on_alarm false the run only logs it; before step 500 nothing fires; the dev alarms read the dev
  hook's 'model' entry (spread ratio, the z = 0 error against the dev error; from step 5,000 the root speed
  ratio and the heading gain, reports/bench/root_motion_diagnosis.md, fix 6).
- Root motion (fix 6): the dev numbers read the truth (a decoder patched to the truth scores 1, a standing
  body 0) at the grid points of the heading-observable truth windows; RootMotion on a circle walk.
- The pieces: the learning rate (warmup from 0 in phase A, re-warmup from lr_min in phase B, cosine to lr_min);
  the parameter groups (nn.Linear weights decay, norms, biases, embeddings, token vectors and source offsets do
  not, every parameter in one group); the EMA formula; encode and forward_draw equal MFM.encode and
  losses.forward; the refinement cadence (phase B only, every N-th step); the losses scaled by the windows of
  the optimizer step; evaluate (dev numbers, deterministic, no gradient, the model's mode kept).
- A resumed run reproduces the losses of the uninterrupted run exactly (phase A then phase B across the
  checkpoint at the end of phase A, and inside phase B), prefetch included.
- Phase B on the fake window store refines on its N-th steps (amortization term positive, the objective
  logged) and the synthetic share of its micro-steps stays at or under 0.45.
- The memory bound raises MemoryBudgetError; a run folder inside the versioned tree is refused.
- CODY is evaluation-only: a micro-step holding a CODY window is refused (canonical.Refused) before any
  forward, and the sampler's guard refuses a CODY person; with prefetch the refusal raised in the thread stops
  the run (and the thread).
- Run order: phase B alone refuses a fresh trainer and a checkpoint written inside phase A, and starts from a
  checkpoint at the end of phase A; a call whose budget ends with phase A leaves the schedule in phase A.
- A non-finite micro-step skips its optimizer step (weights, EMA untouched, gradients cleared, 'nonfinite'
  logged); the third in a row raises FloatingPointError; a finite step resets the count.
- Checkpoints every checkpoint_every steps and at the stop and the phase end; the dev hook at 'start',
  'interval' (dev_every), 'stop' and 'phase_end'; log lines every log_every steps and at the phase end.
- The synthetic cap: the projected share of the run from hand-set tallies; a projection above the cap after
  one log interval of phase B logs 'synthetic_cap', writes a loadable checkpoint and raises SyntheticCapError;
  fewer phase B micro-steps than one log interval leave it unread.
- bench(): the cadence override (refined and unrefined micro-steps), tokens, the time split with refinement,
  no log line, the trainer's cadence and sampler restored.
- scripts/train_stage1.py: verify() re-reads the call's last checkpoint (drift, persons, SHA-256, first and
  last logs) or the resumed one when the call wrote none; run_folder() continues in the resumed checkpoint's
  folder.
- JEPA (task J2a; tests/test_jepa.py holds its own tests): with the jepa section off the log carries no jepa
  field and the model no JEPA module; the EMA copy of a model with one leaves it out.
"""
import json
import os
from dataclasses import replace

import numpy as np
import pytest
import torch

from mdfm import paths
from mdfm.data import canonical as C
from mdfm.data import collate as CO
from mdfm.data import sampler as S
from mdfm.model import mfm as M
from mdfm.train import checkpoint as CK
from mdfm.train import config as CF
from mdfm.train import loop as LP
from mdfm.train import losses as LS

import sampler_fixture as SF

HAVE_MANIFEST = os.path.exists(C.manifest_path())
HAVE_MA = os.path.exists(paths.smplh_model("neutral"))
needs_all = pytest.mark.skipif(not (HAVE_MANIFEST and HAVE_MA), reason="tiers records file or SMPL+H model not found")
CPU = torch.device("cpu")


def tiny_config(steps_a=20, steps_b=None, micro=1, lr=1e-3, log_every=5, refine_every=2, name="tiny_loop",
                tokens=1500, body="open"):
    """A checked RunConfig of the tiny model on the fake data: `tokens` per micro-step, 1.5 s windows,
    IMU-only layouts, the fake real sources; steps_a and steps_b (default 3 steps_a, so that the cumulative
    synthetic share stays under 0.60) optimizer steps. body: 'open' (the open tiny model, its trainers take
    FakeBodyStore(n_betas=6)) or 'smplh' (the v1 body, for the stage-2 configurations, which stay v1: a v1 config
    checks and samples, its model builds with skeleton=False only since plan decision P10)."""
    steps_b = 3 * steps_a if steps_b is None else steps_b
    mixture = replace(CF.MixtureSection(), tokens_per_micro=tokens, win_s=1.5, layouts=SF.IMU_ONLY, sources=tuple(SF.PLAN))
    total = steps_a + steps_b
    sched = replace(CF.ScheduleSection(), micro_per_step=micro, tokens_total=float(total * micro * tokens),
                    share_a=steps_a / total, lr=lr, lr_min=lr / 10, warmup_steps=2, rewarmup_steps=2, fused="auto",
                    refine_every=refine_every, refine_steps=2, refine_points=16, checkpoint_every=10_000,
                    log_every=log_every, dev_every=0)
    cfg = replace(CF.RunConfig(name=name, seed=11, status="test"), model=CF.ModelSection("tiny"), mixture=mixture,
                  collate=replace(CF.CollateSection(), segments=1, supervision_knots=16), schedule=sched)
    if body == "open":
        cfg = SF.open_run(cfg)                 # the open tiny model (the v1 SMPL+H skeleton left, P10)
    assert CF.step_counts(cfg) == (steps_a, steps_b)
    return CF.check(cfg)


@pytest.fixture(scope="module")
def fake_store(tmp_path_factory):
    return SF.build_fake_store(tmp_path_factory.mktemp("loop_store"))


def trainer(cfg, run_dir, store=None, **kw):
    kw.setdefault("echo", None)
    return LP.Trainer(cfg, SF.FakeBodyStore(n_betas=6), store, SF.FakeRenderer(), CPU, run_dir, check_reports=False,
                      layouts=None, **kw)


def read_log(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# ---------------------------------------------------------------- the smoke run
@needs_all
def test_a_20_step_cpu_smoke_run_lowers_the_loss(tmp_path):
    cfg = tiny_config(steps_a=20, tokens=800)
    tr = trainer(cfg, tmp_path / "run")
    steps = []
    real = tr.optimizer_step

    def step(timed=False):
        out = real(timed)
        steps.append(tr.last["loss"])
        return out
    tr.optimizer_step = step
    summary = tr.run(phases=("A",))
    assert summary["phase"] == "A" and summary["step"] == 20 and summary["optimizer_steps"] == 20
    assert len(steps) == 20 and all(np.isfinite(steps))
    first, last = float(np.mean(steps[:5])), float(np.mean(steps[-5:]))
    assert last < 0.5 * first, (first, last)
    recs = read_log(tmp_path / "run" / "log.jsonl")
    events = [r["event"] for r in recs]
    assert events[0] == "start" and events[-1] == "end" and events.count("log") == 4
    assert "phase_end" in events and "checkpoint" in events
    assert all("jepa" not in r for r in recs) and "jepa_grad" not in events      # the jepa section is off
    assert tr.model.jepa is None and tr.ema.jepa is None
    logs = [r for r in recs if r["event"] == "log"]
    assert [r["step"] for r in logs] == [5, 10, 15, 20]
    assert logs[-1]["loss"] < 0.5 * logs[0]["loss"]
    for r in logs:
        assert set(r["terms"]) == set(LS.TERMS) and r["token_share"] == {"synthetic": 1.0}
        assert r["cumulative_synthetic_share"] == 1.0 and r["grad_norm"]["mean"] > 0
        assert r["time_split_s"] is not None and set(r["time_split_s"]) == set(LP.PARTS)
        assert r["memory_gb"] == {} and r["tokens_per_s"] > 0 and r["active_dims"] is not None
        h = r["health"]
        assert len(h["decoder"]) == M.OPEN_TINY.dec_layers and all(b["entropy"] > 0 for b in h["decoder"])
        assert set(h["rotation_rms_rad"]) == {"root_tilt", "joints"} and h["logvar_z"] < 5
        assert set(h["root_rates_rms"]) == {"omega", "u"} and h["root_rates_rms"]["u"] >= 0
        assert h["beta_error"] >= 0 and 0.5 < h["rest_height_ratio"] < 1.5 and h["mu_z_sd_within"] >= 0
        assert set(r["diagnostics"]) == set(LP.SIDE_TERMS)
    assert logs[0]["health"]["rotation_rms_rad"]["joints"] == 0.0               # the zero-initialized head
    assert logs[0]["health"]["root_rates_rms"] == {"omega": 0.0, "u": 0.0}
    assert logs[-1]["health"]["rotation_rms_rad"]["joints"] > 0.0 and logs[-1]["health"]["root_rates_rms"]["u"] > 0.0
    path = summary["checkpoints"][-1]
    assert os.path.basename(path) == "ckpt_A_000020.pt"
    ck = CK.load(path, cfg=cfg)
    assert ck["drift"] == [] and ck["step"] == 20 and ck["sched"]["in_phase"] == "A" and ck["sched"]["step"] == 20
    assert set(ck["provenance"]["persons"]) == {"amass"}
    assert ck["sampler"]["step"] == 20 and ck["sampler"]["phase"] == "A"


# ---------------------------------------------------------------- pieces
def test_learning_rate_schedule():
    sc = replace(CF.ScheduleSection(), lr=1e-3, lr_min=1e-4, warmup_steps=10, rewarmup_steps=4)
    s = LP.Schedule(sc, (100, 50))
    assert s.lr("A", 0) == pytest.approx(1e-4) and s.lr("A", 9) == pytest.approx(1e-3)
    assert s.lr("A", 10) == pytest.approx(1e-3) and s.lr("A", 55) == pytest.approx(5.5e-4)
    assert s.lr("A", 99) > 1e-4 and s.lr("A", 99) == pytest.approx(1e-4, abs=1e-6)
    assert s.lr("B", 0) == pytest.approx(1e-4 + 0.9e-3 / 4) and s.lr("B", 3) == pytest.approx(1e-3)
    assert s.lr("B", 27) == pytest.approx(5.5e-4)
    lrs = [s.lr("A", k) for k in range(10, 100)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))
    st = s.state_dict()
    s2 = LP.Schedule(sc, (100, 50))
    s2.load_state_dict(st)
    assert s2.state_dict() == st
    with pytest.raises(ValueError):
        LP.Schedule(sc, (100, 51)).load_state_dict(st)


def test_parameter_groups_decay_linear_weights_only():
    model = M.MFM(replace(M.TINY, skeleton=False))
    decay, rest = LP.param_groups(model, 0.05)
    assert decay["weight_decay"] == 0.05 and rest["weight_decay"] == 0.0
    ids = [id(p) for p in decay["params"]] + [id(p) for p in rest["params"]]
    assert sorted(ids) == sorted(id(p) for p in model.parameters()) and len(set(ids)) == len(ids)
    names = {id(p): n for n, p in model.named_parameters()}
    no = {names[id(p)] for p in rest["params"]}
    yes = {names[id(p)] for p in decay["params"]}
    assert "source_offsets.offsets" in no and "tokenizer.latent" in no and "force_log_sigma" in no
    assert any(n.startswith("tokenizer.stem_embed") for n in no) and any(n.endswith(".bias") for n in no)
    assert any("n1.weight" in n for n in no) and not any("n1.weight" in n for n in yes)
    assert all(p.ndim == 2 for p in decay["params"]) and not any(n.endswith(".bias") for n in yes)


def test_ema_update():
    m = torch.nn.Linear(3, 2)
    e = LP.make_ema(m)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    before = [p.clone() for p in e.parameters()]
    LP.ema_update(e, m, 0.9)
    for b, pe, pm in zip(before, e.parameters(), m.parameters()):
        assert torch.allclose(pe, 0.9 * b + 0.1 * pm)
        assert not pe.requires_grad


def test_the_ema_leaves_the_jepa_module_out():
    """A model with a JEPA module (task J2a): the EMA copy holds no jepa entry, the model keeps its module, and
    ema_update follows every other parameter."""
    torch.manual_seed(0)
    model = M.MFM(replace(M.TINY, skeleton=False))
    model.attach_jepa(width=16, depth=1, heads=2)
    e = LP.make_ema(model)
    assert e.jepa is None and model.jepa is not None and list(model._modules)[-1] == "jepa"
    assert not any(k.startswith("jepa.") for k in e.state_dict())
    assert [k for k in model.state_dict() if not k.startswith("jepa.")] == list(e.state_dict())
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    before = [p.clone() for p in e.parameters()]
    LP.ema_update(e, model, 0.9)
    online = [p for n, p in model.named_parameters() if not n.startswith("jepa.")]
    assert len(online) == len(before)
    for b, pe, pm in zip(before, e.parameters(), online):
        assert torch.allclose(pe, 0.9 * b + 0.1 * pm)


def test_the_side_terms_are_the_diagnostics_of_the_losses():
    assert LP.SIDE_TERMS == tuple(LS.DIAGNOSTICS)


def test_refinement_cadence():
    assert [LP.refined("B", s, 4) for s in range(9)] == [True, False, False, False, True, False, False, False, True]
    assert not any(LP.refined("A", s, 1) for s in range(5))
    assert not any(LP.refined("B", s, 0) for s in range(5))


def test_the_optimizer_kind_follows_the_config():
    model = torch.nn.Linear(3, 2)
    sc = CF.ScheduleSection()
    assert LP.build_optimizer(model, replace(sc, fused="auto"), CPU)[1] == "foreach"
    assert LP.build_optimizer(model, replace(sc, fused="foreach"), CPU)[1] == "foreach"
    with pytest.raises(ValueError):
        LP.build_optimizer(model, replace(sc, fused="fused"), CPU)
    with pytest.raises(ValueError):
        LP.build_optimizer(model, replace(sc, fused="maybe"), CPU)
    assert LP.fused_smoke(CPU) is False


@needs_all
def test_encode_and_forward_draw_equal_the_model_path(tmp_path):
    cfg = tiny_config()
    sm = S.MixtureSampler(SF.FakeBodyStore(n_betas=6), None, SF.FakeRenderer(), "A", 3, cfg.mixture)
    st = sm.next()
    mb = CO.collate(st.windows, cfg=CO.collate_config(cfg), gen=st.seed)
    torch.manual_seed(0)
    model = M.MFM(M.OPEN_TINY).eval()
    with torch.no_grad():
        a, b = model.encode(mb.batch), LP.encode(model, mb.batch, LP.Timer())
        for k in ("mu_z", "logvar_z", "mu_b", "logvar_b"):
            assert torch.equal(getattr(a, k), getattr(b, k)), k
        d1, p1 = LS.forward(model, mb.batch, a, generator=torch.Generator().manual_seed(5))
        d2, p2 = LP.forward_draw(model, mb.batch, a, torch.Generator().manual_seed(5), LP.Timer())
    assert torch.equal(d1.z, d2.z) and torch.equal(d1.beta, d2.beta) and torch.equal(d1.dense.rot6d, d2.dense.rot6d)
    assert torch.equal(p1["imu"]["acc"], p2["imu"]["acc"]) and torch.equal(p1["imu"]["gyro"], p2["imu"]["gyro"])


@needs_all
def test_the_losses_are_scaled_by_the_windows_of_the_optimizer_step():
    cfg = tiny_config()
    sm = S.MixtureSampler(SF.FakeBodyStore(n_betas=6), None, SF.FakeRenderer(), "A", 4, cfg.mixture)
    st = sm.next()
    mb = CO.collate(st.windows, cfg=CO.collate_config(cfg), gen=st.seed)
    grads = []
    for n in (None, 3 * mb.batch.n_windows):
        torch.manual_seed(0)
        model = M.MFM(M.OPEN_TINY)
        LP.micro_step(model, mb, "A", device=CPU, n_windows=n, seed=st.seed)
        grads.append(model.latent_head.proj.weight.grad.clone())
    assert float((grads[1] * 3 - grads[0]).abs().max()) <= 1e-5 * float(grads[0].abs().max())


@needs_all
def test_evaluate_gives_dev_numbers_and_keeps_the_mode():
    cfg = tiny_config()
    sm = S.MixtureSampler(SF.FakeBodyStore(n_betas=6), None, SF.FakeRenderer(), "A", 6, cfg.mixture)
    mbs = [CO.collate(st.windows, cfg=CO.collate_config(cfg), gen=st.seed) for st in (sm.next(), sm.next())]
    torch.manual_seed(0)
    model = M.MFM(M.OPEN_TINY).train()
    r = LP.evaluate(model, mbs, "A", device=CPU, seed=1)
    assert model.training and r["windows"] == sum(mb.batch.n_windows for mb in mbs)
    assert r["joint_error_mm"] > 0 and r["joint_knots"] > 0 and np.isfinite(r["terms"]["per_window"])
    assert set(r["terms"]) == set(LP.TERM_KEYS)
    for k in ("joint_error_true_skeleton_mm", "joint_error_z0_mm", "prior_joint_error_mm", "root_orient_deg",
              "spread_ratio"):
        assert r[k] is not None and np.isfinite(r[k]) and r[k] >= 0, k
    # at initialization the decoder ignores z (zero output layer) and decodes the mean pose: z = 0 scores as
    # z = mu and the body does not move
    assert r["joint_error_z0_mm"] == pytest.approx(r["joint_error_mm"], abs=1e-3) and r["spread_ratio"] < 1e-3
    assert r["root_points"] > 0 and r["root_speed_ratio"] == 0.0 and r["heading_gain"] == 0.0
    assert r["heading_corr"] is None and r["heading_zero_deg"] > 0 and r["heading_err_deg"] == r["heading_zero_deg"]
    assert LP.evaluate(model, mbs, "A", device=CPU, seed=1) == r
    assert all(p.grad is None for p in model.parameters())


# ---------------------------------------------------------------- resume
def recorded(tr):
    """tr with its optimizer_step wrapped to append (phase, step, loss) to the returned list."""
    out = []
    real = tr.optimizer_step

    def step(timed=False):
        res = real(timed)
        out.append((tr.sched.in_phase, tr.sched.step, tr.last["loss"]))
        return res
    tr.optimizer_step = step
    return out


@pytest.fixture
def one_thread():
    """One intra-op CPU thread: BLAS reductions split over a load-dependent thread count differ in the last bits
    between two runs of the same step."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@needs_all
@pytest.mark.parametrize("prefetch", [0, 2])
def test_resume_reproduces_the_uninterrupted_run(tmp_path, fake_store, prefetch, one_thread):
    cfg = tiny_config(steps_a=1, steps_b=3, refine_every=2)
    full = trainer(cfg, tmp_path / "full", fake_store, prefetch=prefetch)
    want = recorded(full)
    s = full.run()
    assert s["phase"] == "B" and s["step"] == 3 and len(want) == 4 and len(full.checkpoints) == 2
    assert [w[:2] for w in want] == [("A", 1), ("B", 1), ("B", 2), ("B", 3)]
    # the same run cut at the end of phase A and after 2 steps of phase B (a refined and an unrefined one),
    # resumed twice
    first = trainer(cfg, tmp_path / "cut", fake_store, prefetch=prefetch)
    a = recorded(first)
    first.run(max_steps=1)
    assert first.checkpoints == [str(tmp_path / "cut" / "ckpt_A_000001.pt")]
    second = trainer(cfg, tmp_path / "cut", fake_store, prefetch=prefetch)
    b = recorded(second)
    second.run(max_steps=2, resume=first.checkpoints[-1])
    assert second.checkpoints == [str(tmp_path / "cut" / "ckpt_B_000002.pt")]
    third = trainer(cfg, tmp_path / "cut", fake_store, prefetch=prefetch)
    c = recorded(third)
    third.run(resume=second.checkpoints[-1])
    assert a + b + c == want
    for a, b in zip(full.model.state_dict().values(), third.model.state_dict().values()):
        assert torch.equal(a, b)
    for a, b in zip(full.ema.state_dict().values(), third.ema.state_dict().values()):
        assert torch.equal(a, b)
    assert full.sched.tallies == third.sched.tallies
    events = [r["event"] for r in read_log(tmp_path / "cut" / "log.jsonl")]
    assert events.count("resume") == 2 and events.count("start") == 3


@needs_all
def test_resume_refuses_another_configuration(tmp_path):
    cfg = tiny_config(steps_a=4)
    tr = trainer(cfg, tmp_path / "run")
    tr.run(max_steps=2)
    other = trainer(replace(cfg, seed=12), tmp_path / "run")
    with pytest.raises(ValueError):
        other.run(resume=tr.checkpoints[-1])


# ---------------------------------------------------------------- phase B
@needs_all
def test_phase_b_refines_on_its_nth_steps(tmp_path, fake_store):
    cfg = tiny_config(steps_a=1, steps_b=4, refine_every=2)
    tr = trainer(cfg, tmp_path / "run", fake_store)
    tr.sched.in_phase = "B"
    tr._start_sampler("B")
    amort = []
    for k in range(4):
        stats = tr.optimizer_step()
        assert tr.last["refined"] == (k % 2 == 0)
        for st in stats:
            assert (st.refine is not None) == (k % 2 == 0)
            amort.append(st.sums["amortization"])
    assert amort[0] > 0 and amort[1] == 0.0
    tb = tr.sched.tallies["B"]
    assert tb["tokens"]["synthetic"] <= 0.45 * sum(tb["tokens"].values()) + 1e-9
    assert set(tb["tokens"]) - {"synthetic"}
    tr._close_prefetch()


# ---------------------------------------------------------------- guards
@needs_all
def test_the_memory_bound_raises(tmp_path, monkeypatch):
    cfg = tiny_config()
    tr = trainer(cfg, tmp_path / "run")
    tr.device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda d=None: 15.0e9)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d=None: 1.0e9)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d=None: 15.0e9)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d=None: 2.0e9)
    with pytest.raises(LP.MemoryBudgetError):
        tr.check_memory()
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda d=None: 14.0e9)
    tr.check_memory()
    assert read_log(tmp_path / "run" / "log.jsonl")[-1]["event"] == "memory_exceeded"


def test_a_run_folder_inside_the_versioned_tree_is_refused():
    cfg = tiny_config()
    with pytest.raises(PermissionError):
        LP.Trainer(cfg, SF.FakeBodyStore(n_betas=6), None, SF.FakeRenderer(), CPU, os.path.join(paths.TREE, "reports", "run"),
                   check_reports=False, echo=None)
    with pytest.raises(PermissionError):
        LP.Trainer(cfg, SF.FakeBodyStore(n_betas=6), None, SF.FakeRenderer(), CPU, os.path.join(paths.MOVEATLAS, "run"),
                   check_reports=False, echo=None)


@needs_all
def test_cody_windows_are_refused_before_any_forward(tmp_path):
    cfg = tiny_config()
    sm = S.MixtureSampler(SF.FakeBodyStore(n_betas=6), None, SF.FakeRenderer(), "A", 5, cfg.mixture)
    st = sm.next()
    for bad in ("cody_2:P01", "adult:P01"):
        wins = list(st.windows)
        wins[0] = replace(wins[0], person_id=bad)
        with pytest.raises(C.Refused):
            CO.collate(wins, cfg=CO.collate_config(cfg), gen=st.seed)
        with pytest.raises(C.Refused):
            sm.guard(wins)
    # a trainer whose sampler yields a CODY window stops at the guard
    tr = trainer(cfg, tmp_path / "run")
    tr._start_sampler("A")
    real_next = tr.sampler.next

    def poisoned():
        step = real_next()
        step.windows[0] = replace(step.windows[0], person_id="cody_1:P03")
        return step
    tr.sampler.next = poisoned
    with pytest.raises(C.Refused):
        tr.optimizer_step()


@needs_all
def test_a_refusal_in_the_prefetch_thread_stops_the_run(tmp_path, monkeypatch):
    cfg = tiny_config()
    real_next = S.MixtureSampler.next

    def poisoned(self):
        step = real_next(self)
        step.windows[0] = replace(step.windows[0], person_id="cody_1:P03")
        return step
    monkeypatch.setattr(S.MixtureSampler, "next", poisoned)
    tr = trainer(cfg, tmp_path / "run", prefetch=2)
    with pytest.raises(C.Refused):
        tr.run(phases=("A",))
    assert tr._pre is None and tr.sched.step == 0 and tr.checkpoints == []


# ---------------------------------------------------------------- run order, events, guards
@needs_all
def test_phase_b_starts_from_the_end_of_phase_a(tmp_path, fake_store):
    cfg = tiny_config(steps_a=2, steps_b=8)
    fresh = trainer(cfg, tmp_path / "fresh", fake_store)
    with pytest.raises(ValueError):
        fresh.run(phases=("B",))
    assert fresh.sched.tallies["B"]["micro"] == 0 and fresh.checkpoints == []
    cut = trainer(cfg, tmp_path / "run", fake_store)
    cut.run(max_steps=1)                                            # stops inside phase A
    assert cut.checkpoints[-1].endswith("ckpt_A_000001.pt")
    with pytest.raises(ValueError):
        trainer(cfg, tmp_path / "run", fake_store).run(phases=("B",), resume=cut.checkpoints[-1])
    end = trainer(cfg, tmp_path / "run", fake_store)
    s = end.run(max_steps=1, resume=cut.checkpoints[-1])           # the budget ends with phase A
    assert (s["phase"], s["step"]) == ("A", 2) and end.checkpoints[-1].endswith("ckpt_A_000002.pt")
    b = trainer(cfg, tmp_path / "run", fake_store)
    s = b.run(phases=("B",), max_steps=1, resume=end.checkpoints[-1])
    assert (s["phase"], s["step"]) == ("B", 1) and b.checkpoints[-1].endswith("ckpt_B_000001.pt")


@needs_all
def test_nonfinite_steps_are_skipped_and_the_third_raises(tmp_path, monkeypatch):
    cfg = tiny_config(steps_a=6)
    tr = trainer(cfg, tmp_path / "run")
    tr._start_sampler("A")
    real = LP.micro_step

    def nonfinite(*a, **k):
        st = real(*a, **k)
        st.finite = False
        return st
    monkeypatch.setattr(LP, "micro_step", nonfinite)
    weights = [p.detach().clone() for p in tr.model.parameters()]
    ema = [p.detach().clone() for p in tr.ema.parameters()]
    for k in range(2):
        tr.optimizer_step()
        assert tr.nonfinite == k + 1 and tr.sched.step == k + 1 and tr.acc["skipped"] == k + 1
    with pytest.raises(FloatingPointError):
        tr.optimizer_step()
    assert all(torch.equal(a, b) for a, b in zip(weights, tr.model.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(ema, tr.ema.parameters()))
    assert all(p.grad is None for p in tr.model.parameters())
    assert [r["event"] for r in read_log(tmp_path / "run" / "log.jsonl")] == ["nonfinite"] * 3
    monkeypatch.setattr(LP, "micro_step", real)
    tr.optimizer_step()
    assert tr.nonfinite == 0 and not all(torch.equal(a, b) for a, b in zip(weights, tr.model.parameters()))


@needs_all
def test_checkpoints_and_dev_events_follow_the_schedule(tmp_path):
    base = tiny_config(steps_a=5)
    cfg = replace(base, schedule=replace(base.schedule, checkpoint_every=2, dev_every=3, log_every=2))
    events = []

    def hook(tr, event):
        events.append((event, tr.sched.step))
        return {"x": 1.0}
    tr = trainer(cfg, tmp_path / "run", dev_hook=hook)
    s = tr.run(phases=("A",), max_steps=4)
    assert [os.path.basename(p) for p in s["checkpoints"]] == ["ckpt_A_000002.pt", "ckpt_A_000004.pt"]
    assert events == [("start", 0), ("interval", 3), ("stop", 4)]
    again = trainer(cfg, tmp_path / "run", dev_hook=hook)
    s = again.run(phases=("A",), resume=s["checkpoints"][-1])
    assert [os.path.basename(p) for p in s["checkpoints"]] == ["ckpt_A_000005.pt"]
    assert events[3:] == [("phase_end", 5)]
    recs = read_log(tmp_path / "run" / "log.jsonl")
    assert [r["step"] for r in recs if r["event"] == "log"] == [2, 4, 5]
    assert [r["trigger"] for r in recs if r["event"] == "dev"] == ["start", "interval", "stop", "phase_end"]


@needs_all
def test_the_synthetic_cap_is_checked_on_the_projection(tmp_path, fake_store, monkeypatch):
    cfg = tiny_config(steps_a=2, steps_b=8, log_every=1)
    hand = trainer(cfg, tmp_path / "hand")
    assert hand.projected_synthetic_share() is None
    hand.sched.tallies["A"] = {"tokens": {"synthetic": 300}, "windows": {}, "micro": 2, "padded": 0}
    hand.sched.tallies["B"] = {"tokens": {"synthetic": 45, "gait120": 55}, "windows": {}, "micro": 1, "padded": 0}
    # 8 phase B micro-steps in all: 7 more at 100 tokens, 45 of them synthetic
    assert hand.projected_synthetic_share() == pytest.approx((300 + 8 * 45) / (300 + 8 * 100))
    hand.check_synthetic_cap()                                     # 660 / 1100 = 0.60, at the cap
    early = trainer(tiny_config(steps_a=2, steps_b=8, log_every=5), tmp_path / "early")
    early.sched.tallies = hand.sched.tallies
    early.sched.tallies["B"]["tokens"]["synthetic"] = 90
    assert early.projected_synthetic_share() > 0.6
    early.check_synthetic_cap()                                    # 1 micro-step of the 5 of a log interval
    run = trainer(cfg, tmp_path / "run", fake_store)
    real = run.projected_synthetic_share
    monkeypatch.setattr(run, "projected_synthetic_share", lambda: None if real() is None else 0.61)
    with pytest.raises(LP.SyntheticCapError):
        run.run()
    assert (run.sched.in_phase, run.sched.step) == ("B", 1)
    assert run.checkpoints[-1].endswith("ckpt_B_000001.pt") and CK.load(run.checkpoints[-1], cfg=cfg)["drift"] == []
    events = [r["event"] for r in read_log(tmp_path / "run" / "log.jsonl")]
    assert events[-2:] == ["synthetic_cap", "checkpoint"] and "end" not in events


@needs_all
def test_bench_measures_a_phase_and_restores_the_trainer(tmp_path, fake_store):
    cfg = tiny_config(steps_a=2, steps_b=8, refine_every=3)
    tr = trainer(cfg, tmp_path / "run", fake_store)
    res = LP.bench(tr, "B", steps=2, timed=True, refine_every=2, warmup=1)
    assert res["phase"] == "B" and res["steps"] == 2 and res["refine_every"] == 2 and res["optimizer"] == "foreach"
    assert [m["refined"] for m in res["micro"]] == [False, True]    # steps 1 and 2 of the phase, N = 2
    assert res["tokens"] == sum(m["useful"] for m in res["micro"]) and res["wall_s"] > 0
    assert res["peak_reserved_gb"] is None and all(m["peak_allocated_gb"] is None for m in res["micro"])
    t0, t1 = res["micro"][0]["time"], res["micro"][1]["time"]
    assert set(LP.PARTS) <= set(t1) and t0["refinement"] == 0.0 and t1["refinement"] > 0.0
    assert tr.refine_every is None and tr.cadence() == 3 and tr.sampler is None and tr._pre is None
    assert not os.path.exists(tmp_path / "run" / "log.jsonl")


def _saturated(monkeypatch, entropy=0.01):
    """BodyDecoder.attention_stats returning a saturated attention (entropy nats in every block)."""
    from mdfm.model.decoder import BodyDecoder

    def stats(self, *a, **k):
        return [{"entropy": entropy, "entropy_min_head": entropy, "gap_max": 50.0, "gap_median": 30.0,
                 "near_mass": 0.05, "residual_norm": 1.0, "scale": 5.0} for _ in self.blocks]
    monkeypatch.setattr(BodyDecoder, "attention_stats", stats)


@needs_all
def test_an_alarm_checkpoints_and_stops_the_run(tmp_path, monkeypatch):
    _saturated(monkeypatch)
    cfg = tiny_config(steps_a=600, log_every=2)
    tr = trainer(cfg, tmp_path / "run")
    tr.sched.step = 496                              # the tiny run starts just before the alarm's first step
    with pytest.raises(LP.AlarmError, match="attention_entropy"):
        tr.run(phases=("A",))
    assert (tr.sched.in_phase, tr.sched.step) == ("A", 500)
    assert tr.checkpoints[-1].endswith("ckpt_A_000500.pt") and CK.load(tr.checkpoints[-1], cfg=cfg)["drift"] == []
    recs = read_log(tmp_path / "run" / "log.jsonl")
    events = [r["event"] for r in recs]
    assert events[-2:] == ["alarm", "checkpoint"] and "end" not in events
    alarm = recs[-2]
    assert alarm["step"] == 500 and [a["name"] for a in alarm["alarms"]] == ["attention_entropy"]
    assert [r["step"] for r in recs if r["event"] == "log"] == [498, 500]   # the log at 498 fired nothing
    # stop_on_alarm false: logged, the run goes on
    soft = replace(cfg, schedule=replace(cfg.schedule, stop_on_alarm=False))
    tr2 = trainer(soft, tmp_path / "soft")
    tr2.sched.step = 498
    s = tr2.run(phases=("A",), max_steps=4)
    assert s["step"] == 502 and [r["step"] for r in read_log(tmp_path / "soft" / "log.jsonl")
                                  if r["event"] == "alarm"] == [500, 502]


def test_the_dev_alarms_read_the_model_entry(tmp_path):
    cfg = tiny_config(steps_a=3000)
    tr = trainer(cfg, tmp_path / "run")
    tr.sched.step = 2000
    ok = {"model": {"joint_error_mm": 120.0, "joint_error_z0_mm": 140.0, "spread_ratio": 0.6}, "ema": {}}
    assert tr.check_alarms(ok, "dev") == []
    soft = LP.Trainer(replace(cfg, schedule=replace(cfg.schedule, stop_on_alarm=False)), SF.FakeBodyStore(n_betas=6), None,
                      SF.FakeRenderer(), CPU, tmp_path / "soft", check_reports=False, echo=None)
    soft.sched.step = 2000
    collapsed = {"model": {"joint_error_mm": 120.0, "joint_error_z0_mm": 120.5, "spread_ratio": 0.2}}
    assert sorted(h["name"] for h in soft.check_alarms(collapsed, "dev")) == ["spread_ratio", "z0_margin_mm"]
    soft.sched.step = 1999
    assert soft.check_alarms(collapsed, "dev") == []
    assert LP.ALARMS["attention_entropy"] == ("log", "below", 0.5, 500)


@needs_all
def test_the_train_script_verifies_its_last_checkpoint(tmp_path):
    import importlib.util
    old = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    try:                                                            # the script sets the variable at import
        spec = importlib.util.spec_from_file_location("train_stage1_script",
                                                      os.path.join(paths.TREE, "scripts", "train_stage1.py"))
        TS = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(TS)
    finally:
        if old is None:
            os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        else:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = old
    run = tmp_path / "run"
    assert TS.run_folder(None, None) is None and TS.run_folder(str(tmp_path), str(run / "c.pt")) == str(tmp_path)
    assert TS.run_folder(None, str(run / "ckpt_A_000002.pt")) == str(run)
    cfg = tiny_config(steps_a=2)
    tr = trainer(cfg, run)
    tr.run(phases=("A",))
    out = TS.verify(tr, cfg)
    assert out["path"] == tr.checkpoints[-1] and out["drift"] == [] and (out["phase"], out["step"]) == ("A", 2)
    assert out["persons"] == {"amass": 6} and out["first_log"]["step"] == out["last_log"]["step"] == 2
    with open(tr.checkpoints[-1] + ".sha256", encoding="utf-8") as f:
        assert out["sha256"] == f.read().split()[0]
    again = trainer(cfg, run)
    again.run(phases=("A",), resume=tr.checkpoints[-1])            # phase A done: nothing to train
    assert again.checkpoints == [] and TS.verify(again, cfg) is None
    out = TS.verify(again, cfg, fallback=tr.checkpoints[-1])
    assert out["path"] == tr.checkpoints[-1] and out["first_log"] is None and out["drift"] == []
    assert [r["event"] for r in read_log(run / "log.jsonl")].count("verify") == 2


# ---------------------------------------------------------------- root motion (reports/bench/root_motion_diagnosis.md)
def _circle_truth(T=1001, omega=0.4, v=1.2):
    """A KnotBody of one window: the root turning at omega rad/s on a circle of speed v about the centre knot (the
    window frame), the other joints at rest."""
    from mdfm.body.rotations import matrix_to_rot6d, rot_y
    t = torch.arange(T, dtype=torch.float64) / 100.0
    tau = t - t[T // 2]
    R = torch.eye(3, dtype=torch.float64).expand(T, 22, 3, 3).clone()
    R[:, 0] = rot_y(omega * tau)
    r = v / omega
    X = torch.stack([r * (1 - torch.cos(omega * tau)), torch.zeros_like(tau), r * torch.sin(omega * tau)], -1)
    return M.KnotBody(matrix_to_rot6d(R)[None], X[None], None, torch.zeros(1, 16, dtype=torch.float64),
                      torch.tensor([2]), torch.tensor([T]))


def test_the_root_motion_numbers_read_the_truth():
    """RootMotion on a circle walk: the truth's own grid scores speed ratio, heading gain and lateral slope 1 and a
    heading error 0; a body standing at the anchor scores 0, 0 and 0 and the heading error of a body that never
    turns; accelerometer-only windows (windows False) are left out."""
    truth = _circle_truth()
    tg = LS.truth_root_grid(truth, 100.0, truth.lengths)
    m = LP.RootMotion()
    m.add(tg, tg, torch.tensor([True]), 100.0, truth.lengths)
    r = m.numbers()
    for key in ("root_speed_ratio", "root_speed_ratio_far", "heading_gain", "heading_corr", "lateral_slope"):
        assert r[key] == pytest.approx(1.0, abs=1e-9), key
    assert r["heading_err_deg"] == pytest.approx(0.0, abs=1e-9) and r["heading_zero_deg"] > 20.0
    assert r["root_points"] == 101
    still = tg._replace(psi=torch.zeros_like(tg.psi), omega=torch.zeros_like(tg.omega), u=torch.zeros_like(tg.u),
                        X=torch.zeros_like(tg.X))
    m = LP.RootMotion()
    m.add(still, tg, torch.tensor([True]), 100.0, truth.lengths)
    r0 = m.numbers()
    assert r0["root_speed_ratio"] == 0.0 and r0["heading_gain"] == 0.0 and r0["lateral_slope"] == 0.0
    assert r0["heading_corr"] is None and r0["heading_err_deg"] == pytest.approx(r["heading_zero_deg"])
    m = LP.RootMotion()
    m.add(tg, tg, torch.tensor([False]), 100.0, truth.lengths)
    assert m.numbers()["root_points"] == 0 and m.numbers()["root_speed_ratio"] is None


@needs_all
def test_root_motion_dev_numbers_read_the_truth(monkeypatch):
    """evaluate with model.decode patched to return the truth knots and the truth's root grid scores
    root_speed_ratio and heading_gain 1 to 1e-4 at the grid points of the heading-observable truth windows (the fake
    bodies walk straight: no lateral displacement, lateral_slope None); patched to a body standing at the anchor it
    scores 0."""
    from mdfm.model.decoder import BodyOut
    cfg = tiny_config()
    sm = S.MixtureSampler(SF.FakeBodyStore(n_betas=6), None, SF.FakeRenderer(), "A", 6, cfg.mixture)
    st = sm.next()
    mb = CO.collate(st.windows, cfg=CO.collate_config(cfg), gen=st.seed)
    truth = mb.batch.truth
    assert bool(LS.heading_observable(mb.batch).any())
    torch.manual_seed(0)
    model = M.MFM(M.OPEN_TINY)

    def decoded(still):
        def decode(z, beta, knots, n_patches=None, lengths=None):
            w, k = knots
            g = LS.truth_root_grid(truth, mb.batch.rate, lengths)
            if still:
                g = g._replace(psi=torch.zeros_like(g.psi), omega=torch.zeros_like(g.omega), u=torch.zeros_like(g.u),
                               X=torch.zeros_like(g.X))
            return BodyOut(truth.rot6d[w, k], truth.transl[w, k], torch.zeros(len(w), 2),
                           torch.full((len(w), 22), -5.0), w, k, g)
        return decode

    monkeypatch.setattr(model, "decode", decoded(False))
    r = LP.evaluate(model, [mb], "A", device=CPU, seed=1)
    assert r["root_speed_ratio"] == pytest.approx(1.0, abs=1e-4) and r["heading_gain"] == pytest.approx(1.0, abs=1e-4)
    assert r["root_points"] > 0 and r["heading_err_deg"] == pytest.approx(0.0, abs=1e-6) and r["lateral_slope"] is None
    monkeypatch.setattr(model, "decode", decoded(True))
    r0 = LP.evaluate(model, [mb], "A", device=CPU, seed=1)
    assert r0["root_speed_ratio"] == 0.0 and r0["heading_gain"] == 0.0 and r0["root_points"] == r["root_points"]


@needs_all
def test_a_slow_root_raises_the_speed_alarm(tmp_path):
    """A dev entry with root_speed_ratio 0.2 at step 5,000 logs 'alarm', writes a checkpoint and raises AlarmError;
    the same at step 4,000 does not; a heading_gain under 0.3 fires its own alarm (phaseA_fix_full read 0.039 and
    0.210 at steps 4,000 and 6,000 in the root-motion diagnosis)."""
    cfg = tiny_config(steps_a=6000)
    tr = trainer(cfg, tmp_path / "run")
    tr._start_sampler("A")
    base = {"joint_error_mm": 60.0, "joint_error_z0_mm": 120.0, "spread_ratio": 0.9}
    slow = {"model": dict(base, root_speed_ratio=0.2, heading_gain=0.8), "ema": {}}
    tr.sched.step = 4000
    assert tr.check_alarms(slow, "dev") == []
    tr.sched.step = 5000
    with pytest.raises(LP.AlarmError, match="root_speed_ratio"):
        tr.check_alarms(slow, "dev")
    assert tr.checkpoints[-1].endswith("ckpt_A_005000.pt") and CK.load(tr.checkpoints[-1], cfg=cfg)["drift"] == []
    events = [r["event"] for r in read_log(tmp_path / "run" / "log.jsonl")]
    assert events[-2:] == ["alarm", "checkpoint"]
    soft = LP.Trainer(replace(cfg, schedule=replace(cfg.schedule, stop_on_alarm=False)), SF.FakeBodyStore(n_betas=6), None,
                      SF.FakeRenderer(), CPU, tmp_path / "soft", check_reports=False, echo=None)
    soft.sched.step = 5000
    turning = {"model": dict(base, root_speed_ratio=0.9, heading_gain=0.1)}
    assert [h["name"] for h in soft.check_alarms(turning, "dev")] == ["heading_gain"]
    assert soft.check_alarms({"model": dict(base, root_speed_ratio=0.9, heading_gain=0.7)}, "dev") == []
    assert LP.ALARMS["root_speed_ratio"] == ("dev", "below", 0.5, 5000)
    assert LP.ALARMS["heading_gain"] == ("dev", "below", 0.3, 5000)
    assert LP.ALARMS["jepa_collapse"] == ("log", "below", 0.01, 0)          # read only from a jepa run's log
