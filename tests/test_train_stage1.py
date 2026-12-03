"""Tests of the init-from path of scripts/train_stage1.py and mdfm/train/loop.py (Trainer.init_from) and of
configs/stage1_pilot_jepa.yaml (task J2b), on the CPU with the tiny model and the fake stores of
tests/sampler_fixture.py (no record opened for training).

- Init-from with the jepa section disabled reproduces a resume: a phase A run of a tiny configuration to its end;
  then a trainer of that configuration resumes the phase A end checkpoint and runs 3 phase B steps (refined,
  unrefined, refined, with a log interval), and a trainer of the same configuration renamed and with a disabled,
  non-default jepa section (another config SHA-256, which a resume refuses) starts phase B from the same checkpoint
  with init_from and runs 3 steps: the losses, the model, EMA and optimizer states, the schedule and the global torch
  generator after the run are equal bit for bit, with and without prefetch. The init-from run logs 'init_from'
  (source path, the SHA-256 of its .sha256 file, step, config SHA-256, drift) and no dev event at the start; its
  checkpoint loads with checkpoint.load and records the lineage under extra.init_from of its provenance.
- Init-from with the jepa section enabled, under a config whose lr, betas, eps and weight decay differ from the
  source's: the JEPA target equals the loaded tokenizer and encoder, the predictor keeps its initialization, the
  optimizer holds the stored states of the old parameters and none for the predictor, with this run's
  hyperparameters (each differing from the stored one); the schedule at phase B step 0 with phase A's tallies;
  'jepa_grad' events; a run cut after one step and resumed with run(resume=..., init_from=...) (the form of the GPU
  queue's crash resume) reproduces the uninterrupted init-from run bit for bit; a resume claiming another source is
  refused; eval/infer.load_checkpoint loads its checkpoint (model and EMA weights) into a model without JEPA.
- Refusals: a checkpoint written inside phase A or in phase B, a run folder that holds a checkpoint, a trainer that
  has trained, a source whose training persons include a person this run holds out (canonical.Refused, nothing
  loaded); on the command line: --init-from without --phase B or --run-dir, with the checkpoint's own folder as
  --run-dir, a negative --jepa-grad-steps; --jepa-grad-steps with the jepa section disabled.
- configs/stage1_pilot_jepa.yaml: configs/stage1_pilot.yaml with the name stage1_pilot_jepa and the jepa section
  enabled, and nothing else; its jepa values are those of the proposal (docs/proposals/JEPA_EXPLORATION_DRAFT.md,
  section 2), the weight positive and finite; the pilot configs keep their config SHA-256.
"""
import importlib.util
import json
import math
import os
from dataclasses import replace

import pytest
import torch

from mdfm import paths
from mdfm.data import canonical as C
from mdfm.eval import infer as IN
from mdfm.train import checkpoint as CK
from mdfm.train import config as CF
from mdfm.train import loop as LP
from mdfm.train import provenance as PV

import sampler_fixture as SF

HAVE_MANIFEST = os.path.exists(C.manifest_path())
HAVE_MA = os.path.exists(paths.smplh_model("neutral"))
needs_all = pytest.mark.skipif(not (HAVE_MANIFEST and HAVE_MA), reason="tiers records file or SMPL+H model not found")
CPU = torch.device("cpu")
SCRIPT = os.path.join(paths.TREE, "scripts", "train_stage1.py")
PILOT_SHA256 = {"stage1_pilot.yaml": "7f761b1ac425a2dfefc4e546908fa766e2545d915f9c2a88dcb8d199f140b2b5",
                "stage1_pilot_s2.yaml": "a81f22e914d39dfd9cacee422dcfd3cd2f05cf36d9df7741abf47e8500c7470c"}
# the jepa values of docs/proposals/JEPA_EXPLORATION_DRAFT.md, sections 2.2 to 2.6
PROPOSAL = {"min_patches": 14, "real_only": True, "pose3d": False, "mask_min": 0.15, "mask_max": 0.30,
            "block_min": 4, "block_max": 8, "max_blocks": 4, "pred_depth": 4, "pred_width": 256, "pred_heads": 4,
            "ema_start": 0.996, "ema_end": 1.0, "recompute": True}
# optimizer settings of an init-from config that differ from those of tiny() (lr 1e-3, betas (0.9, 0.95), eps 1e-8,
# weight decay 0.05): the init-from optimizer must hold these, not the source checkpoint's
NEW_HP = {"lr": 2e-3, "betas": (0.8, 0.99), "eps": 1e-6, "weight_decay": 0.2}


def tiny(jepa=None, steps_a=1, steps_b=4, log_every=2, tokens=2400, name="tiny_init"):
    """A checked RunConfig of the tiny model on the fake data with 4 s windows (16 patches: the IMU windows of the
    fake real sources carry a JEPA term when the section is enabled); jepa: a JepaSection (default: absent)."""
    mixture = replace(CF.MixtureSection(), tokens_per_micro=tokens, win_s=4.0, layouts=SF.IMU_ONLY,
                      sources=tuple(SF.PLAN), source_cap=0.3)
    total = steps_a + steps_b
    sched = replace(CF.ScheduleSection(), micro_per_step=2, tokens_total=float(total * 2 * tokens),
                    share_a=steps_a / total, lr=1e-3, lr_min=1e-4, warmup_steps=2, rewarmup_steps=2, fused="auto",
                    refine_every=2, refine_steps=2, refine_points=16, checkpoint_every=10_000, log_every=log_every,
                    dev_every=0)
    cfg = replace(CF.RunConfig(name=name, seed=11, status="test"), model=CF.ModelSection("tiny"), mixture=mixture,
                  collate=replace(CF.CollateSection(), segments=1, supervision_knots=16), schedule=sched,
                  jepa=CF.JepaSection() if jepa is None else jepa)
    assert CF.step_counts(cfg) == (steps_a, steps_b)
    return CF.check(SF.open_run(cfg))          # the open tiny model (the v1 SMPL+H skeleton left, P10)


def small_jepa(enabled=True, **kw):
    return CF.JepaSection(**dict({"enabled": enabled, "pred_width": 32, "pred_depth": 1, "pred_heads": 2}, **kw))


@pytest.fixture(scope="module")
def fake_store(tmp_path_factory):
    return SF.build_fake_store(tmp_path_factory.mktemp("init_store"))


@pytest.fixture
def one_thread():
    """One intra-op CPU thread (BLAS reductions split over a load-dependent thread count differ in the last bits)."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def trainer(cfg, run_dir, store, **kw):
    kw.setdefault("echo", None)
    return LP.Trainer(cfg, SF.FakeBodyStore(n_betas=6), store, SF.FakeRenderer(), CPU, run_dir, check_reports=False,
                      layouts=None, **kw)


def read_log(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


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


def same_state(a, b):
    return list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)


def same_optimizer(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    if sa["param_groups"] != sb["param_groups"] or sorted(sa["state"]) != sorted(sb["state"]):
        return False
    return all(sorted(sa["state"][i]) == sorted(sb["state"][i])
               and all(torch.equal(sa["state"][i][k], sb["state"][i][k]) for k in sa["state"][i]) for i in sa["state"])


def sidecar(path):
    with open(str(path) + ".sha256", encoding="utf-8") as f:
        return f.read().split()[0]


@pytest.fixture(scope="module")
def phase_a_end(tmp_path_factory, fake_store):
    """(config, path) of a checkpoint written at the end of phase A of a tiny run (one step)."""
    cfg = tiny()
    tr = trainer(cfg, tmp_path_factory.mktemp("src") / "run", fake_store)
    tr.run(phases=("A",))
    assert tr.checkpoints[-1].endswith("ckpt_A_000001.pt")
    return cfg, tr.checkpoints[-1]


def script():
    old = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    try:                                                            # the script sets the variable at import
        spec = importlib.util.spec_from_file_location("train_stage1_script_j2b", SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if old is None:
            os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        else:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = old
    return mod


# ---------------------------------------------------------------- init-from against resume
@needs_all
@pytest.mark.parametrize("prefetch", [0, 2])
def test_init_from_with_jepa_disabled_reproduces_the_resume(tmp_path, fake_store, phase_a_end, prefetch, one_thread):
    cfg, ck_a = phase_a_end
    off = replace(cfg, name="tiny_init_jepa_off", jepa=small_jepa(enabled=False, weight=123.0))
    assert CF.sha256(off) != CF.sha256(cfg) and not off.jepa.enabled
    with pytest.raises(ValueError):                                 # a resume refuses the other configuration
        trainer(off, tmp_path / "refused", fake_store).run(phases=("B",), resume=ck_a)
    calls = {"resume": [], "init": []}

    def hook(name):
        return lambda tr, event: calls[name].append(event)          # no dev numbers, the calls recorded
    res = trainer(cfg, tmp_path / "resume", fake_store, prefetch=prefetch, dev_hook=hook("resume"))
    want = recorded(res)
    res.run(phases=("B",), max_steps=3, resume=ck_a)
    rng_res = torch.get_rng_state()
    ini = trainer(off, tmp_path / "init", fake_store, prefetch=prefetch, dev_hook=hook("init"))
    got = recorded(ini)
    ini.run(phases=("B",), max_steps=3, init_from=ck_a)
    rng_ini = torch.get_rng_state()
    assert calls["resume"] == calls["init"] == ["stop"]             # no dev hook at the start of either
    assert [w[:2] for w in want] == [("B", 1), ("B", 2), ("B", 3)] and got == want
    assert ini.model.jepa is None
    assert same_state(res.model.state_dict(), ini.model.state_dict())
    assert same_state(res.ema.state_dict(), ini.ema.state_dict())
    assert same_optimizer(res.opt, ini.opt)
    assert res.sched.state_dict() == ini.sched.state_dict() and torch.equal(rng_res, rng_ini)
    assert [h["loss"] for h in res.history] == [h["loss"] for h in ini.history]
    recs = read_log(tmp_path / "init" / "log.jsonl")
    events = [r["event"] for r in recs]
    assert events[:2] == ["start", "init_from"] and "resume" not in events
    ev = recs[1]
    src = ev["source"]
    assert src["path"] == os.path.abspath(ck_a).replace("\\", "/") and src["sha256"] == sidecar(ck_a)
    assert src["sha256_from"] == "sidecar" and src["step"] == 1 and src["name"] == cfg.name
    assert src["config_sha256"] == CF.sha256(cfg) and ev["config_sha256"] == CF.sha256(off)
    assert "config_sha256" in ev["drift"] and (ev["phase"], ev["step"]) == ("B", 0)
    stored = CK.load(ck_a)["opt"]
    assert ev["optimizer_states"] == {"loaded": len(stored["state"]),                     # phase A's states
                                      "parameters": sum(len(g["params"]) for g in stored["param_groups"])}
    assert ev["model_entries_not_in_checkpoint"]["n"] == 0 and ev["jepa_target_ready"] is None
    ck = CK.load(ini.checkpoints[-1], cfg=off)
    assert ck["drift"] == [] and ck["sched"]["in_phase"] == "B" and ck["step"] == 3
    lineage = ck["provenance"]["extra"]["init_from"]
    assert lineage["sha256"] == sidecar(ck_a) and lineage["step"] == 1
    assert "init_from" not in (CK.load(res.checkpoints[-1], cfg=cfg)["provenance"]["extra"])


# ---------------------------------------------------------------- init-from with JEPA
@needs_all
def test_init_from_starts_the_jepa_module_from_the_loaded_weights(tmp_path, fake_store, phase_a_end):
    cfg, ck_a = phase_a_end
    # another optimizer setting than the source's (lr, betas, eps, weight decay), as an F2 lever config may hold
    jcfg = CF.check(replace(cfg, name="tiny_init_jepa_hp", jepa=small_jepa(),
                            schedule=replace(cfg.schedule, **NEW_HP)))
    tr = trainer(jcfg, tmp_path / "probe", fake_store)
    jm = tr.model.jepa
    pred0 = [p.detach().clone() for p in jm.predictor.parameters()]
    fresh_groups = [{k: v for k, v in g.items() if k != "params"} for g in tr.opt.state_dict()["param_groups"]]
    rec = tr.init_from(ck_a)
    ck = CK.load(ck_a)
    online = [ck["model"][f"tokenizer.{k}"] for k, _ in tr.model.tokenizer.named_parameters()] + \
             [ck["model"][f"encoder.{k}"] for k, _ in tr.model.encoder.named_parameters()]
    assert jm.is_ready() and all(torch.equal(a, b) for a, b in zip(jm.target_parameters(), online))
    assert all(torch.equal(a, b) for a, b in zip(pred0, jm.predictor.parameters()))
    assert same_state(tr.ema.state_dict(), ck["ema"])
    assert (tr.sched.in_phase, tr.sched.step) == ("B", 0) and tr.sched.tallies["A"] == ck["sched"]["tallies"]["A"]
    assert tr.sched.tallies["B"]["micro"] == 0
    pids = {id(p) for p in jm.predictor.parameters()}
    assert len(tr.opt.param_groups) == len(ck["opt"]["param_groups"]) == 2
    for i, (go, g, fg) in enumerate(zip(ck["opt"]["param_groups"], tr.opt.param_groups, fresh_groups)):
        # this run's hyperparameters (loop.param_groups: the decaying group first), not the checkpoint's
        hp = {k: g[k] for k in NEW_HP}
        assert hp == dict(NEW_HP, weight_decay=NEW_HP["weight_decay"] if i == 0 else 0.0)
        assert all(go[k] != hp[k] for k in ("lr", "betas", "eps"))
        assert (go["weight_decay"] != hp["weight_decay"]) == (i == 0)
        n_old = len(go["params"])
        assert all(id(p) in pids for p in g["params"][n_old:]) and not any(id(p) in pids for p in g["params"][:n_old])
        for j, p in enumerate(g["params"][:n_old]):
            stored = ck["opt"]["state"].get(go["params"][j])
            assert (p in tr.opt.state) == (stored is not None)
            if stored is not None:
                assert all(torch.equal(tr.opt.state[p][k], stored[k]) for k in stored)
        assert not any(p in tr.opt.state for p in g["params"][n_old:])
        assert {k: v for k, v in g.items() if k != "params"} == fg          # this run's hyperparameters
    assert rec["jepa_target_ready"] is True and rec["model_entries_not_in_checkpoint"]["n"] == len(jm.state_dict())
    assert rec["optimizer_states"]["loaded"] == len(ck["opt"]["state"])
    assert rec["optimizer_states"]["parameters"] == sum(len(g["params"]) for g in tr.opt.param_groups)
    with pytest.raises(ValueError):                                 # a trainer starts once
        tr.init_from(ck_a)


@needs_all
def test_an_init_from_jepa_run_resumes_bit_for_bit(tmp_path, fake_store, phase_a_end, one_thread):
    cfg, ck_a = phase_a_end
    jcfg = replace(cfg, name="tiny_init_jepa", jepa=small_jepa())
    full = trainer(jcfg, tmp_path / "full", fake_store, jepa_grad_steps=2)
    want = recorded(full)
    full.run(phases=("B",), max_steps=3, init_from=ck_a)
    first = trainer(jcfg, tmp_path / "cut", fake_store, jepa_grad_steps=2)
    a = recorded(first)
    first.run(phases=("B",), max_steps=1, init_from=ck_a)
    second = trainer(jcfg, tmp_path / "cut", fake_store, jepa_grad_steps=2)
    b = recorded(second)
    second.run(phases=("B",), max_steps=2, resume=first.checkpoints[-1], init_from=ck_a)
    assert a + b == want and len(want) == 3
    assert same_state(full.model.state_dict(), second.model.state_dict())
    assert same_state(full.ema.state_dict(), second.ema.state_dict())
    assert second.init_source == full.init_source
    ck = CK.load(second.checkpoints[-1], cfg=jcfg)
    assert ck["provenance"]["extra"]["init_from"]["sha256"] == sidecar(ck_a)
    grads = [(r["phase"], r["step"]) for r in read_log(tmp_path / "full" / "log.jsonl") if r["event"] == "jepa_grad"]
    assert grads == [("B", 0), ("B", 1)]
    cut = [(r["phase"], r["step"]) for r in read_log(tmp_path / "cut" / "log.jsonl") if r["event"] == "jepa_grad"]
    assert cut == grads
    # a resume whose checkpoint does not descend from the given source is refused
    with pytest.raises(ValueError, match="descends"):
        trainer(jcfg, tmp_path / "cut", fake_store).run(phases=("B",), max_steps=1, resume=second.checkpoints[-1],
                                                        init_from=first.checkpoints[-1])
    # the evaluations load the checkpoint into a model without JEPA
    for weights, live in (("model", full.model), ("ema", full.ema)):
        ld = IN.load_checkpoint(full.checkpoints[-1], weights=weights)
        assert ld.model.jepa is None and (ld.phase, ld.step) == ("B", 3)
        assert torch.equal(ld.model.encoder.norm.weight, live.encoder.norm.weight)


# ---------------------------------------------------------------- refusals
@needs_all
def test_init_from_refuses_what_is_not_a_phase_a_end(tmp_path, fake_store, phase_a_end):
    cfg2 = tiny(steps_a=2, steps_b=6)
    a = trainer(cfg2, tmp_path / "a", fake_store)
    a.run(max_steps=1)
    inside_a = a.checkpoints[-1]
    with pytest.raises(ValueError, match="end of phase A"):
        trainer(cfg2, tmp_path / "x", fake_store).init_from(inside_a)
    b = trainer(cfg2, tmp_path / "a", fake_store)
    b.run(max_steps=2, resume=inside_a)                            # the end of phase A, then one phase B step
    assert b.checkpoints[-1].endswith("ckpt_B_000001.pt")
    with pytest.raises(ValueError, match="end of phase A"):
        trainer(cfg2, tmp_path / "y", fake_store).init_from(b.checkpoints[-1])
    with pytest.raises(ValueError, match="holds checkpoints"):     # the source's folder, or any used folder
        trainer(cfg2, tmp_path / "a", fake_store).init_from(b.checkpoints[0])
    cfg, ck_a = phase_a_end
    used = trainer(cfg, tmp_path / "z", fake_store)
    used.run(phases=("A",), max_steps=1)
    with pytest.raises(ValueError):
        used.init_from(ck_a)


@needs_all
def test_init_from_refuses_a_source_that_trained_on_a_held_out_person(tmp_path, fake_store, phase_a_end,
                                                                     monkeypatch):
    """The person guard of init_from: a source checkpoint whose training persons include a person this run holds
    out (provenance.held_out_persons, here given one of the source's training persons beside the fake window
    store's and the take index's) is refused before anything is loaded."""
    cfg, ck_a = phase_a_end
    persons = CK.load(ck_a)["provenance"]["persons"]           # phase A trains on the body store: amass only
    source = next(s for s in sorted(persons) if persons[s])
    pid = persons[source][0]
    real = PV.held_out_persons

    def held_out(window_store=None, fold="train"):
        out = real(window_store, fold)
        return dict(out, **{source: sorted(set(out.get(source, [])) | {pid})})
    tr = trainer(cfg, tmp_path / "held", fake_store)
    before = {k: v.clone() for k, v in tr.model.state_dict().items()}
    assert pid not in {p for ids in real(fake_store).values() for p in ids}   # the source is clean as it is
    monkeypatch.setattr(PV, "held_out_persons", held_out)
    with pytest.raises(C.Refused, match="held out"):
        tr.init_from(ck_a)
    assert tr.init_source is None and (tr.sched.in_phase, tr.sched.step) == ("A", 0)
    assert same_state(before, tr.model.state_dict())


def test_the_command_line_of_init_from(tmp_path):
    TS = script()
    ck = str(tmp_path / "src" / "ckpt_A_010681.pt")
    a = TS.parse_args(["--phase", "B", "--init-from", ck, "--run-dir", str(tmp_path / "new"),
                       "--jepa-grad-steps", "50"])
    assert a.init_from == ck and a.jepa_grad_steps == 50 and a.resume is None
    a = TS.parse_args(["--phase", "B", "--init-from", ck, "--run-dir", str(tmp_path / "new"), "--resume",
                       str(tmp_path / "new" / "ckpt_B_002000.pt")])  # the queue's crash resume adds --resume
    assert a.resume.endswith("ckpt_B_002000.pt") and a.init_from == ck
    assert TS.parse_args([]).init_from is None and TS.parse_args([]).jepa_grad_steps == 0
    for bad in (["--phase", "B", "--init-from", ck],
                ["--phase", "AB", "--init-from", ck, "--run-dir", str(tmp_path / "new")],
                ["--phase", "B", "--init-from", ck, "--run-dir", str(tmp_path / "src")],
                ["--jepa-grad-steps", "-1"]):
        with pytest.raises(SystemExit):
            TS.parse_args(bad)
    with pytest.raises(SystemExit, match="not enabled"):
        TS.main(["--config", os.path.join(paths.TREE, "configs", "stage1_pilot.yaml"), "--jepa-grad-steps", "5",
                 "--device", "cpu"])


# ---------------------------------------------------------------- the E1 config
def test_the_e1_config_is_the_pilot_config_with_the_jepa_section():
    a = CF.load(os.path.join(paths.TREE, "configs", "stage1_pilot.yaml"))
    b = CF.load(os.path.join(paths.TREE, "configs", "stage1_pilot_jepa.yaml"))
    da, db = CF.to_dict(a), CF.to_dict(b)
    assert sorted(k for k in set(da) | set(db) if da.get(k) != db.get(k)) == ["jepa", "name"]
    assert "jepa" not in da and b.name == "stage1_pilot_jepa" and b.seed == a.seed and b.status == a.status
    assert b.jepa.enabled is True and math.isfinite(b.jepa.weight) and b.jepa.weight > 0
    assert {k: getattr(b.jepa, k) for k in PROPOSAL} == PROPOSAL
    assert replace(b.jepa, weight=CF.JepaSection().weight) == CF.JepaSection(enabled=True)
    assert CF.step_counts(b) == CF.step_counts(a) == (10681, 32044)
    for name, sha in PILOT_SHA256.items():
        assert CF.sha256(CF.load(os.path.join(paths.TREE, "configs", name))) == sha
