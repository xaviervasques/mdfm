"""Tests of the run configuration and the checkpoints, mdfm/train/config.py and mdfm/train/checkpoint.py (spec
docs/MFM_MODEL_CODE_SPEC_2026-09-28.md, 2.6 and section 5, task B4.17).

- configs/stage1_pilot.yaml loads and passes its checks: phase A synthetic only, the cumulative synthetic
  share under 0.60 (OD9), the loss weights of mdfm.train.losses; the config hash is that of the parsed values
  (a YAML spelling of the same value does not move it, a value does); unknown keys, wrong types and each
  violated rule are refused.
- A checkpoint round trip restores every state; the run folder receives provenance.json, config.json,
  config.sha256 and the person lists; torch.load with weights_only=True reads it.
- A failed audit (an SMPL+H array in the model, the EMA or the optimizer state), a refused person or a
  held-out person in the training lists blocks the write: no file appears. Paths inside MoveAtlas, the
  gates-only store or the versioned tree are refused.
- The cumulative synthetic share weighs the two phases by their tokens per micro-step (OD9 read on tokens).
- load re-checks the file, config, person-list, records and lockbox hashes and lists the drift of the others
  (code, the store hashes of the reports, the config against the current one).
- Records drift (T16), with temporary records files and history: an unchanged records state loads with no
  drift and no log; an fps change in a source outside the run (li_taati) loads with records_sha256 under drift,
  its evidence in drift_evidence and one line in drift_log.jsonl beside the checkpoint plus a warning; an fps
  change in a training source (amass), a tier column or lockbox flag change outside the run, a records state
  the history does not hold and a lockbox change (with the records drift tolerated) raise, and log nothing.
- Resume: a tiny configuration trained on the fake store with the fake renderer, saved after two optimizer
  steps and restored into fresh objects, reproduces the next 10 losses exactly, on one CPU thread. With more
  threads the step itself is not bitwise reproducible, checkpoint or not: the float32 index_put_ with
  accumulate (the backward of advanced indexing) adds with atomics in parallel from 32,768 elements up, so two
  runs of one step from the same state differ in the last bit of some gradients.
"""
import copy
import json
import os
from dataclasses import replace

import pytest
import torch

from mdfm import paths
from mdfm.data import canonical as C
from mdfm.data import collate as CO
from mdfm.data import sampler as S
from mdfm.train import checkpoint as CK
from mdfm.train import config as CF
from mdfm.train import losses as LS
from mdfm.train import provenance as PV

import sampler_fixture as SF

PILOT_YAML = os.path.join(paths.TREE, "configs", "stage1_pilot.yaml")
HAVE_MANIFEST = os.path.exists(C.manifest_path())
needs_all = pytest.mark.skipif(not HAVE_MANIFEST, reason="tiers records file not found")


# ---------------------------------------------------------------- config
def test_the_pilot_config_loads_and_holds_its_rules():
    cfg = CF.load(PILOT_YAML)
    assert CF.problems(cfg) == []
    assert cfg.mixture.synthetic_share[0] == 1.0
    assert CF.cumulative_synthetic_share(cfg) <= cfg.mixture.synthetic_cap
    assert {k: tuple(v) for k, v in cfg.losses.weights.items()} == LS.WEIGHTS
    assert tuple(cfg.mixture.sources) == CF.REAL_SOURCES
    assert cfg.model.mfm_config() == CF.SIZES[cfg.model.size]
    a, b = CF.step_counts(cfg)
    assert a + b == round(cfg.schedule.tokens_total / CF.tokens_per_step(cfg))
    assert a == round(cfg.schedule.share_a * (a + b))
    lc = cfg.losses.loss_config()
    assert lc.weights == LS.WEIGHTS and lc.free_bits == cfg.losses.free_bits
    assert lc.sigmas == LS.SIGMAS and cfg.schedule.stop_on_alarm is True    # the phase A diagnosis, fixes 6 and 8


def test_the_cumulative_synthetic_share_weighs_the_phases_by_their_tokens():
    cfg = CF.load(PILOT_YAML)
    assert CF.cumulative_synthetic_share(cfg) == pytest.approx(0.25 * 1.0 + 0.75 * 0.45)
    # equal tokens per micro-step: the step share is the token share
    assert CF.cumulative_synthetic_share(cfg, tokens=(9000, 9000)) == pytest.approx(0.5875)
    # phase A fuller than phase B: phase A holds more than share_a of the tokens
    got = CF.cumulative_synthetic_share(cfg, tokens=(16000, 14000), shares=(1.0, 0.44))
    a = 0.25 * 16000 / (0.25 * 16000 + 0.75 * 14000)
    assert got == pytest.approx(a + (1 - a) * 0.44) and got > 0.25 + 0.75 * 0.44


def test_the_config_hash_is_that_of_the_parsed_values(tmp_path):
    cfg = CF.load(PILOT_YAML)
    h = CF.sha256(cfg)
    assert h == CF.sha256(CF.from_json(CF.canonical_json(cfg))) == CF.sha256(CF.from_dict(CF.to_dict(cfg)))
    text = open(PILOT_YAML, encoding="utf-8").read()
    respelled = tmp_path / "a.yaml"
    respelled.write_text(text.replace("synthetic_share: [1.0, 0.45]", "synthetic_share: [1, 0.450]")
                         .replace("tokens_per_micro: 16384", "tokens_per_micro: 16384.0"), encoding="utf-8")
    assert "[1, 0.450]" in respelled.read_text(encoding="utf-8")
    assert CF.sha256(CF.load(str(respelled))) == h
    moved = tmp_path / "b.yaml"
    moved.write_text(text.replace("pair_share: 0.25", "pair_share: 0.3"), encoding="utf-8")
    assert CF.sha256(CF.load(str(moved))) != h


def test_config_refusals():
    base = CF.to_dict(CF.RunConfig())
    with pytest.raises(ValueError):
        CF.from_dict(dict(base, extra=1))
    with pytest.raises(ValueError):
        CF.from_dict(dict(base, mixture=dict(base["mixture"], tokens_per_micro=1.5)))
    with pytest.raises(ValueError):
        CF.from_dict(dict(base, losses=dict(base["losses"], hsic_synthetic="yes")))
    with pytest.raises(ValueError):
        CF.from_dict(dict(base, model={"size": "pilot", "overrides": {}, "width": 3}))
    cfg = CF.RunConfig()
    assert CF.problems(cfg) == []
    bad = {
        "cumulative synthetic share": replace(cfg, mixture=replace(cfg.mixture, synthetic_share=(1.0, 0.5))),
        "phase A": replace(cfg, mixture=replace(cfg.mixture, synthetic_share=(0.9, 0.45))),
        "real share": replace(cfg, mixture=replace(cfg.mixture, sources=CF.REAL_SOURCES[:3])),
        "max_points": replace(cfg, collate=replace(cfg.collate, max_points=512 * 16 - 1)),
        "rows": replace(cfg, mixture=replace(cfg.mixture, rows=(640, 128))),
        "loss weights": replace(cfg, losses=replace(cfg.losses, weights={"imu_nll": (1.0, 1.0)})),
        "model size": replace(cfg, model=CF.ModelSection("huge")),
        "sources outside": replace(cfg, mixture=replace(cfg.mixture, sources=("capture24",) + CF.REAL_SOURCES)),
        "sigma keys": replace(cfg, losses=replace(cfg.losses, sigmas={k: v for k, v in LS.SIGMAS.items()
                                                                      if k != "root_y"})),
        "sigma extra key": replace(cfg, losses=replace(cfg.losses, sigmas=dict(LS.SIGMAS, root=0.02))),
        "sigma zero": replace(cfg, losses=replace(cfg.losses, sigmas=dict(LS.SIGMAS, root_xz=0.0))),
        "sigma nan": replace(cfg, losses=replace(cfg.losses, sigmas=dict(LS.SIGMAS, acc=float("nan")))),
    }
    for name, c in bad.items():
        assert CF.problems(c), name
        with pytest.raises(ValueError):
            CF.check(c)


# ---------------------------------------------------------------- checkpoint files
def test_checkpoint_paths_inside_moveatlas_the_gates_store_or_the_tree_are_refused(tmp_path):
    assert CK.check_path(tmp_path / "run" / "c.pt") == os.path.abspath(tmp_path / "run" / "c.pt")
    assert CK.check_path(os.path.join(paths.TREE, "runs", "x", "c.pt"))
    assert CK.check_path(os.path.join(paths.CACHE, "runs", "c.pt"))
    for bad in (os.path.join(paths.TREE, "docs", "c.pt"), os.path.join(paths.TREE, "mdfm", "c.pt"),
                os.path.join(paths.MOVEATLAS, "c.pt"), os.path.join(paths.GATES_STORE, "c.pt"),
                os.path.join(paths.CACHE, "gates_only", "c.pt")):
        with pytest.raises(PermissionError):
            CK.check_path(bad)


def _small(seed=0):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.GELU(), torch.nn.Linear(8, 2))
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 4))
    model(torch.randn(3, 4)).sum().backward()
    opt.step()
    sched.step()
    return model, ema, opt, sched


def _provenance(persons=None, held=None):
    persons = {"amass": ["fake:amass:P01"], "gait120": ["fake:gait120:P01", "fake:gait120:P02"]} if persons is None \
        else persons
    held = {"gait120": ["fake:gait120:P09"]} if held is None else held
    return {"format": PV.FORMAT, "hashes": PV.hashes({"name": "t"}), "persons": persons,
            "persons_sha256": PV.list_hashes(persons), "held_out": held, "held_out_sha256": PV.list_hashes(held),
            "report_mismatches": []}


@needs_all
def test_a_checkpoint_round_trip_restores_every_state(tmp_path):
    model, ema, opt, sched = _small()
    prov = _provenance()
    cfg = CF.RunConfig()
    path = tmp_path / "run" / "ckpt_000001.pt"
    sampler_state = {"format": "x", "step": 3, "rng": {"state": {"state": 2 ** 100 + 7, "inc": 5}}}
    sha = CK.save(path, model, ema, opt, sched, sampler_state, CK.rng_state(), cfg, prov, step=1)
    assert sha == PV.sha256_file(path) and open(str(path) + ".sha256", encoding="utf-8").read().split()[0] == sha
    folder = tmp_path / "run"
    for name in ("provenance.json", "config.json", "config.sha256", "persons/amass.txt", "persons/gait120.txt"):
        assert (folder / name).exists(), name
    assert (folder / "persons" / "gait120.txt").read_text(encoding="utf-8") == "fake:gait120:P01\nfake:gait120:P02\n"
    assert (folder / "config.sha256").read_text(encoding="utf-8").strip() == CF.sha256(cfg)
    raw = torch.load(path, weights_only=True)
    assert raw["sampler"] == sampler_state and raw["step"] == 1
    ck = CK.load(path, cfg=cfg)
    assert ck["drift"] == [] and CF.from_json(ck["config"]) == cfg
    assert ck["drift_evidence"] == {} and not (folder / CK.DRIFT_LOG).exists()
    m2, e2, o2, s2 = _small(seed=5)
    step = CK.restore(ck, m2, e2, o2, s2, rng=False)
    assert step == 1
    for a, b in zip(model.state_dict().values(), m2.state_dict().values()):
        assert torch.equal(a, b)
    for a, b in zip(ema.state_dict().values(), e2.state_dict().values()):
        assert torch.equal(a, b)
    assert str(o2.state_dict()) == str(opt.state_dict()) and s2.state_dict() == sched.state_dict()


@needs_all
def test_a_failed_audit_blocks_the_write(tmp_path, monkeypatch):
    from mdfm.body import backend as BK
    # tensors the open audit's screen flags injected (a dimension of 6,890 or 52; the SMPL+H arrays of the v1 audit
    # left with mdfm/body/smplh.py, plan decision P10)
    monkeypatch.delenv(BK.MODEL_BODY_ENV, raising=False)
    model, ema, opt, sched = _small()
    cases = {"model": dict(model.state_dict(), extra=torch.zeros(52, 3)),
             "ema": dict(ema.state_dict(), extra=torch.zeros(6890, 3))}
    osd = opt.state_dict()
    first = next(iter(osd["state"]))
    osd["state"][first] = dict(osd["state"][first], exp_avg=torch.zeros(52, 3, 16))
    cases["opt"] = osd
    for part, bad in cases.items():
        path = tmp_path / part / "c.pt"
        args = {"model": model, "ema": ema, "opt": opt}
        args[part] = bad
        with pytest.raises(PV.ProvenanceError):
            CK.save(path, args["model"], args["ema"], args["opt"], sched, None, CK.rng_state(), CF.RunConfig(),
                    _provenance())
        assert not (tmp_path / part).exists() or not os.listdir(tmp_path / part), part


@needs_all
def test_a_refused_or_held_out_person_blocks_the_write(tmp_path):
    import csv
    model, ema, opt, sched = _small()
    with open(PV.LOCKBOX_CSV, encoding="utf-8", newline="") as f:
        locked = next(csv.DictReader(f))["person_id"]
    for k, (persons, err) in enumerate(((dict(amass=[locked]), C.Refused),
                                        (dict(amass=["cody_2:P1"]), C.Refused),
                                        (dict(gait120=["fake:gait120:P09"]), PV.ProvenanceError))):
        path = tmp_path / f"r{k}" / "c.pt"
        with pytest.raises(err):
            CK.save(path, model, ema, opt, sched, None, CK.rng_state(), CF.RunConfig(), _provenance(persons))
        assert not path.exists()
    prov = _provenance()
    prov["persons_sha256"] = dict(prov["persons_sha256"], gait120="0" * 64)
    with pytest.raises(PV.ProvenanceError):
        CK.save(tmp_path / "h" / "c.pt", model, ema, opt, sched, None, CK.rng_state(), CF.RunConfig(), prov)


@needs_all
def test_load_rechecks_the_hashes(tmp_path, monkeypatch):
    model, ema, opt, sched = _small()
    path = tmp_path / "run" / "c.pt"
    cfg = CF.RunConfig()
    CK.save(path, model, ema, opt, sched, None, CK.rng_state(), cfg, _provenance())
    assert CK.load(path, cfg=replace(cfg, seed=1))["drift"] == ["config_sha256"]
    real = PV.hashes
    monkeypatch.setattr(PV, "hashes", lambda *a, **k: dict(real(*a, **k), code_sha256="0" * 64))
    assert CK.load(path)["drift"] == ["code_sha256"]
    # a rebuilt store moves the hashes its report holds: listed as drift
    for key in ("body_store_report", "window_store_report"):
        monkeypatch.setattr(PV, "hashes", lambda *a, key=key, **k: dict(real(*a, **k), **{key: {"x": "0" * 64}}))
        assert CK.load(path)["drift"] == [key]
    monkeypatch.setattr(PV, "hashes", lambda *a, **k: dict(real(*a, **k), lockbox_sha256="0" * 64))
    with pytest.raises(PV.ProvenanceError):
        CK.load(path)
    # a records hash the live records file does not hash to stays fatal
    monkeypatch.setattr(PV, "hashes", lambda *a, **k: dict(real(*a, **k), records_sha256="0" * 64))
    with pytest.raises(PV.ProvenanceError):
        CK.load(path)
    assert not (tmp_path / "run" / CK.DRIFT_LOG).exists()
    monkeypatch.setattr(PV, "hashes", real)
    data = bytearray(path.read_bytes())
    data[-10] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(PV.ProvenanceError):
        CK.load(path)


RECORD_COLS = ["source", "manifest_source", "modality", "subject_ns", "person_id", "key", "fps", "n_frames", "tier",
               "lane", "scope", "lockbox", "group"]


def _records(tmp_path, name, **edits):
    """A temporary tiers records file in the build's order (amass and gait120, the sources of _provenance(), and
    li_taati and remap_open outside the run), with edits {source: {column: value}} on every row of a source;
    returns its tier hash entry."""
    import csv
    import gzip
    rows = []
    for s, fps in (("amass", "120.0"), ("gait120", "100.0"), ("li_taati", ""), ("remap_open", "")):
        for k in range(2):
            r = {"source": s, "manifest_source": s, "modality": "pose", "subject_ns": f"{s}:S{k}",
                 "person_id": f"fake:{s}:P{k}", "key": f"take{k}", "fps": fps, "n_frames": str(50 + k),
                 "tier": "RELEASE", "lane": "body", "scope": "in", "lockbox": "False", "group": "all"}
            rows.append(dict(r, **edits.get(s, {})))
    path = tmp_path / f"{name}.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RECORD_COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return PV.tier_hash_entry(str(path))


@needs_all
def test_load_tolerates_an_fps_drift_outside_the_run_and_logs_it(tmp_path, monkeypatch, caplog):
    rec = tmp_path / "records"
    rec.mkdir()
    old = _records(rec, "old")
    doc, _ = PV.add_tier_entry(None, dict(old, lockbox_sha256=PV.lockbox_sha256()))
    hist = tmp_path / "tier_hash_history.json"
    hist.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(PV, "HISTORY_JSON", str(hist))
    model, ema, opt, sched = _small()
    prov = _provenance()
    prov["hashes"] = dict(prov["hashes"], records_sha256=old["records_sha256"],
                          records_file_sha256=old["records_file_sha256"])
    path = tmp_path / "run" / "c.pt"
    CK.save(path, model, ema, opt, sched, None, CK.rng_state(), CF.RunConfig(), prov, step=4)
    log = tmp_path / "run" / CK.DRIFT_LOG
    real = PV.hashes

    def state(entry, **extra):
        monkeypatch.setattr(PV, "hashes", lambda *a, **k: dict(real(*a, **k), records_sha256=entry["records_sha256"],
                                                               records_file_sha256=entry["records_file_sha256"],
                                                               **extra))
        monkeypatch.setattr(PV, "current_tier_entry", lambda: entry)

    state(old)                                                     # the records state of the checkpoint
    ck = CK.load(path)
    assert ck["drift"] == [] and ck["drift_evidence"] == {} and not log.exists()
    new = _records(rec, "new", li_taati={"fps": "30.0"})
    state(new)
    with caplog.at_level("WARNING", logger="mdfm.train.checkpoint"):
        ck = CK.load(path)
    assert ck["drift"] == ["records_sha256", "records_file_sha256"]
    ev = ck["drift_evidence"]["records_sha256"]
    assert ev["records_sha256"] == [old["records_sha256"], new["records_sha256"]]
    assert ev["run_sources"] == ["amass", "gait120"]
    assert [(c["source"], c["columns"], c["values"]["fps"]) for c in ev["changes"]] == \
        [("li_taati", ["fps"], {"before": {"": 2}, "after": {"30.0": 2}})]
    assert ev["history_entry_sha256"] == doc["entries"][old["records_sha256"]]["entry_sha256"]
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    logged = json.loads(lines[0])
    assert logged["event"] == "records_drift" and logged["step"] == 4 and logged["evidence"] == ev
    assert logged["checkpoint_sha256"] == PV.sha256_file(path)
    assert any("records drift" in r.getMessage() and "li_taati (source of 2 rows): fps (empty) 2 -> 30.0 2"
               in r.getMessage() for r in caplog.records)
    other = tmp_path / "elsewhere" / "drift.jsonl"
    CK.load(path, drift_log=other)
    assert len(other.read_text(encoding="utf-8").splitlines()) == 1 and len(log.read_text().splitlines()) == 1
    refused = {"fps of a training source": _records(rec, "a", amass={"fps": "60.0"}),
               "tier outside the run": _records(rec, "t", li_taati={"fps": "30.0", "tier": "EVAL"}),
               "lockbox flag outside the run": _records(rec, "l", remap_open={"lockbox": "True"}),
               "n_frames outside the run": _records(rec, "n", li_taati={"n_frames": "9"})}
    for why, entry in refused.items():
        state(entry)
        with pytest.raises(PV.ProvenanceError) as e:
            CK.load(path)
        assert "records_sha256" in str(e.value) and e.value.problems, why
    state(new, lockbox_sha256="0" * 64)                            # the lockbox is never relaxed
    with pytest.raises(PV.ProvenanceError):
        CK.load(path)
    hist.write_text(json.dumps(PV.add_tier_entry(None, new)[0]), encoding="utf-8")
    state(new)                                                     # the history lacks the checkpoint's state
    with pytest.raises(PV.ProvenanceError):
        CK.load(path)
    assert len(log.read_text(encoding="utf-8").splitlines()) == 1  # nothing refused was logged


# ---------------------------------------------------------------- resume
def _run_config():
    mixture = replace(CF.MixtureSection(), tokens_per_micro=1500, win_s=1.5, layouts=SF.IMU_ONLY,
                      sources=tuple(SF.PLAN))
    # the open body (the v1 SMPL+H skeleton of the tiny model left with plan decision P10)
    return replace(CF.RunConfig(name="tiny_resume", seed=7, status="test"),
                   model=CF.ModelSection("tiny", overrides={"body": "open"}),
                   mixture=mixture, collate=replace(CF.CollateSection(), segments=1, supervision_knots=16))


class _OpenFakeBodyStore(SF.FakeBodyStore):
    """SF.FakeBodyStore with the open body's shape vector: the phenotype latent u (6,) at the origin."""

    def windows(self, takes, starts, win_s=10.0):
        bw = super().windows(takes, starts, win_s)
        return bw._replace(betas=torch.zeros(len(takes), 6))


def _objects(cfg, store, init_seed):
    from mdfm.model import mfm as M
    torch.manual_seed(init_seed)
    model = M.MFM(cfg.model.mfm_config())
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)
    sc = cfg.schedule
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=tuple(sc.betas), eps=sc.eps,
                            weight_decay=sc.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 4))
    sampler = S.MixtureSampler(_OpenFakeBodyStore(), store, SF.FakeRenderer(), "B", cfg.seed, cfg.mixture)
    return model, ema, opt, sched, sampler


def _train_step(cfg, model, ema, opt, sched, sampler):
    st = sampler.next()
    mb = CO.collate(st.windows, cfg=CO.collate_config(cfg), gen=st.seed, guard=sampler.guard)
    post = model.encode(mb.batch)
    body, pred = LS.forward(model, mb.batch, post, generator=torch.Generator().manual_seed(st.seed % 2 ** 63))
    out = LS.stage1_losses(model, mb.batch, post, body, pred, "B", targets=mb.targets, cfg=cfg.losses.loss_config())
    opt.zero_grad(set_to_none=True)
    out["total"].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.schedule.clip)
    opt.step()
    sched.step()
    with torch.no_grad():
        for pe, p in zip(ema.parameters(), model.parameters()):
            pe.lerp_(p, 0.1)
    return float(out["total"].detach())


@pytest.fixture
def one_thread():
    """torch on one CPU thread for the test, the previous count restored after it (module docstring)."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(n)


@needs_all
def test_resume_reproduces_the_next_10_losses(tmp_path, one_thread):
    assert torch.get_num_threads() == 1
    store = SF.build_fake_store(tmp_path / "store")
    cfg = _run_config()
    model, ema, opt, sched, sampler = _objects(cfg, store, init_seed=cfg.seed)
    for _ in range(2):
        _train_step(cfg, model, ema, opt, sched, sampler)
    prov = PV.record(cfg, SF.FakeBodyStore(), store)
    assert prov["persons"]["amass"] and set(prov["persons"]) == {"amass"} | set(SF.PLAN)
    path = tmp_path / "run" / "ckpt_000002.pt"
    CK.save(path, model, ema, opt, sched, sampler.state_dict(), CK.rng_state(), cfg, prov, step=2)
    want = [_train_step(cfg, model, ema, opt, sched, sampler) for _ in range(10)]
    assert all(torch.isfinite(torch.tensor(want)))
    fresh = _objects(cfg, store, init_seed=123)
    ck = CK.load(path, cfg=cfg)
    assert ck["drift"] == [] and CK.restore(ck, *fresh) == 2
    got = [_train_step(cfg, *fresh) for _ in range(10)]
    assert got == want
    assert fresh[4].step == sampler.step == 12
