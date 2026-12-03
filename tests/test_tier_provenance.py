"""Tests of the tier and licence provenance (spec docs/MFM_STAGE2_CODE_SPEC_DRAFT.md, section 4.3 and the S2.4 row of
section 7): mdfm/train/provenance.py, checkpoint.py, config.py, mdfm/data/window_store.py and mdfm/eval/infer.py.

- The run config's tier: RELEASE by default and left out of the canonical JSON there, so that every
  configs/stage1_*.yaml keeps its SHA-256 (pinned); INTERNAL enters the JSON and round-trips; another value is
  refused; run_tier reads a RunConfig, a dict, its JSON text, None and the run part of a G12 combined configuration.
- The deny lists hold the INTERNAL persons of the tiers records file, hashed as tier_person_list_sha256 of
  reports/manifest_tiers/hashes.json (a differing hash raises), and the sources holding an INTERNAL row, those of
  reports/manifest_tiers/tiers_by_source.csv.
- An injected koa_pd_nm id aborts a RELEASE save (under a training source or under koa_pd_nm) and nothing is written;
  an INTERNAL save of it passes, its provenance.json lists tier INTERNAL and the koa_pd_nm licence row.
- provenance.json lists the tier and each training source's licence row with the matrix SHA-256 and the inherited
  terms; a training source without a row is refused, on save and in licences(); the matrix is read once per process
  (rows and SHA-256 of the same read), so that a correction of it during a run changes no save of that run.
- A RELEASE save refuses an INTERNAL provenance (the migration case) and an INTERNAL lineage entry, whatever tier the
  record says; an INTERNAL save of a RELEASE provenance is INTERNAL; a copied licence record is recomputed.
- RELEASE init, resume and migration from an INTERNAL checkpoint are refused (Trainer.init_from and Trainer.resume
  of a tiny run on the fake data, migrate.migrate of a tiny checkpoint), nothing written in the refused run folders;
  the INTERNAL counterparts pass and stay INTERNAL; a migration recomputes the licence record it copies.
- A checkpoint without a tier field loads as RELEASE: the provenance.json of every run folder written before S2.4
  (PRE_S24_RUNS, the running E1 folder left out) reads RELEASE and passes the RELEASE person guard;
  cache/runs/phaseA_root_full/ckpt_A_010681.pt (skipped when absent) loads with tier RELEASE asked; a checkpoint
  without a tier field whose lists hold an INTERNAL person is refused on load; infer.load_checkpoint states the tier.
- WindowStore.check refuses an INTERNAL person in a RELEASE store and admits it in an INTERNAL one; provenance.record
  refuses a RELEASE run on an INTERNAL store.
"""
import csv
import glob
import json
import os
from dataclasses import replace

import pandas as pd
import pytest
import torch

from mdfm import paths
from mdfm.data import canonical as C
from mdfm.data import window_store as WS
from mdfm.eval import infer as IN
from mdfm.model import mfm as M
from mdfm.train import checkpoint as CK
from mdfm.train import config as CF
from mdfm.train import loop as LP
from mdfm.train import names as NM
from mdfm.train import provenance as PV

import sampler_fixture as SF

HAVE_MANIFEST = os.path.exists(C.manifest_path())
HAVE_MA = os.path.exists(paths.smplh_model("neutral"))
HAVE_MATRIX = os.path.exists(PV.LICENSE_MATRIX)
needs_manifest = pytest.mark.skipif(not HAVE_MANIFEST, reason="tiers records file not found")
needs_all = pytest.mark.skipif(not (HAVE_MANIFEST and HAVE_MA and HAVE_MATRIX),
                               reason="tiers records file, SMPL+H model or licence matrix not found")
CPU = torch.device("cpu")
REAL = os.path.join(paths.CACHE, "runs", "phaseA_root_full", "ckpt_A_010681.pt")
# archived records states (scripts/archive_records_state.py, reports/provenance_history/records_archive.json)
STATE_CA5A = "ca5a2d9eaada02b70f834d20ebc77f19de7b89719a0aed32e352faed0abdb8d8"
STATE_0A45 = "0a453d1ce2335cee32374f410987446ab84f5d146dddc07349eccfa30bc680bf"


def _archived_or_skip(*states):
    """Skip when an archived records file is absent from this machine; a state missing from the archive record
    fails."""
    arch = PV.records_archive()
    for s in states:
        assert s in arch, f"records state {s} is not in {PV.ARCHIVE_JSON}"
        if not os.path.exists(PV.archive_path(arch[s])):
            pytest.skip(f"the archived records file of state {s[:12]} is absent from this machine "
                        f"({PV.archive_path(arch[s])}; scripts/archive_records_state.py)")
# the run folders of cache/runs holding a provenance.json written before task S2.4 (no tier field). pilot_e1_jepa is
# left out: its job rewrites that file at each save while it runs, and a test never reads a running job's files. A
# folder written from S2.4 on carries its own tier and may be INTERNAL.
PRE_S24_RUNS = ("b418_phaseA_1000_20260929", "b418_phaseA_1000_final_20260929", "b418_resume_check_20260929",
                "jepa_smoke", "phaseA_20260929", "phaseA_fix_2", "phaseA_fix_full", "phaseA_root_1", "phaseA_root_full",
                "pilot_f2l2", "pilot_v1_s2")
# config SHA-256 of every configs/stage1_*.yaml (the S23 pins; the jepa ones at their written weight)
CONFIG_SHA256 = {
    "stage1_200m.yaml": "627d6e53b94eda199b932558167872da8e638f975696ff76a775eecee83f3efe",
    "stage1_pilot.yaml": "7f761b1ac425a2dfefc4e546908fa766e2545d915f9c2a88dcb8d199f140b2b5",
    "stage1_pilot_f2l2.yaml": "26503b1edfe1fe3f9f2161d0687ed482fc6d790fbe458a23af3d73a3f312ca6a",
    "stage1_pilot_f2l2_jepa.yaml": "a819c5ec821a34ad9f5919ecdfa475ccd63d8d6ea2ae73f9b60455aab3626b73",
    "stage1_pilot_f2l4.yaml": "f9296067811308de569d023fc5f572b0ce5056e6ede7e6ba56be9f27d0d4701c",
    "stage1_pilot_jepa.yaml": "ca9d1dd4b8f53cdd216bfbd2d5f3dc5c53bbb530cbc7f902d244da219fc6e166",
    "stage1_pilot_s2.yaml": "a81f22e914d39dfd9cacee422dcfd3cd2f05cf36d9df7741abf47e8500c7470c",
    "stage1_pilot_s3.yaml": "10b63ee15f66c5e5c9f80083e3e6e9cb694fed265469f795667d47c173cc136e",   # body seed 3 (20261013, owner 2026-10-13): seed 2's config, name and seed only
    # the open configuration of the model's port (step M4) and its seed copies, named in the comparison rule's draft
    "stage1_open.yaml": "e81486e7f7c8d53277d0cddbc8eb4831b76cc4a7e5a87e259ada5e4253f00d91",
    "stage1_open_s2.yaml": "66ddadda585a0f38721ad6952c129809d4a96d2a843b8261113befe6b677ed03",
    "stage1_open_s3.yaml": "6e42d3f39071e0e3fec43d29c1dc872f8b7c08e45448340e325344f672b19388"}
JEPA_W1 = {"stage1_pilot_jepa.yaml": "b87dbc00594a7f01755585fe4781e1d214c6c647a419e7e1f1269c670ef48de6",
           "stage1_pilot_f2l2_jepa.yaml": "a819c5ec821a34ad9f5919ecdfa475ccd63d8d6ea2ae73f9b60455aab3626b73"}


def _internal_cfg(cfg=None):
    return replace(CF.RunConfig() if cfg is None else cfg, tier=PV.INTERNAL)


def _small(seed=0):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.GELU(), torch.nn.Linear(8, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return model, opt


def _provenance(persons=None, held=None, **kw):
    persons = {"amass": ["fake:amass:P01"], "gait120": ["fake:gait120:P01"]} if persons is None else persons
    held = {"gait120": ["fake:gait120:P09"]} if held is None else held
    return dict({"format": PV.FORMAT, "hashes": PV.hashes({"name": "t"}), "persons": persons,
                 "persons_sha256": PV.list_hashes(persons), "held_out": held,
                 "held_out_sha256": PV.list_hashes(held), "report_mismatches": []}, **kw)


def _save(path, cfg, prov):
    model, opt = _small()
    return CK.save(path, model, None, opt, None, None, CK.rng_state(), cfg, prov, step=1)


def _rewrite(path, change):
    """Rewrite the payload of a checkpoint file through change(payload), with its .sha256 sidecar: the file an older
    code (or another process) would have written."""
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    change(ck)
    torch.save(ck, str(path))
    with open(str(path) + ".sha256", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{PV.sha256_file(path)}  {os.path.basename(str(path))}\n")


def _koa_person():
    """A koa_pd_nm person of the tiers records file outside the lockbox and every other deny list: refused by the
    INTERNAL rule alone."""
    deny = PV.deny_lists()
    ids = sorted(p for p in deny.internal if p.startswith("koa_pd_nm:") and p not in deny.lockbox
                 and p not in deny.eval and p not in deny.excluded and p not in deny.cody)
    assert ids, "no koa_pd_nm person outside the lockbox"
    return ids[0]


# ---------------------------------------------------------------- the config field
def test_the_tier_constants_agree():
    assert PV.TIERS == WS.TIERS == ("RELEASE", "INTERNAL") and CF.RunConfig().tier == PV.RELEASE
    assert PV.check_tier("INTERNAL") == "INTERNAL"
    for bad in ("release", "EVAL", "", None):
        with pytest.raises(ValueError):
            PV.check_tier(bad)


def test_every_stage1_config_keeps_its_sha256_and_reads_release():
    files = sorted(glob.glob(os.path.join(paths.TREE, "configs", "stage1_*.yaml")))
    names = sorted(os.path.basename(p) for p in files)
    if os.path.isfile(os.path.join(paths.TREE, "PUBLIC_TREE.md")):
        # the public copy leaves the v1 configurations out (scripts/build_public_tree.py CONFIGS_LEFT_OUT)
        assert names and set(names) <= set(CONFIG_SHA256), names
    else:
        assert names == sorted(CONFIG_SHA256)
    for p in files:
        cfg = CF.load(p)
        name = os.path.basename(p)
        assert cfg.tier == PV.RELEASE and "tier" not in CF.to_dict(cfg), name
        assert CF.sha256(cfg) == CONFIG_SHA256[name], name
        if name in JEPA_W1:
            assert CF.sha256(replace(cfg, jepa=replace(cfg.jepa, weight=1.0))) == JEPA_W1[name], name
        assert PV.run_tier(cfg) == PV.run_tier(CF.canonical_json(cfg)) == PV.run_tier(CF.to_dict(cfg)) == PV.RELEASE


def test_an_internal_tier_enters_the_json_and_round_trips():
    cfg = _internal_cfg()
    d = CF.to_dict(cfg)
    assert d["tier"] == "INTERNAL" and CF.sha256(cfg) != CF.sha256(CF.RunConfig())
    assert CF.from_json(CF.canonical_json(cfg)) == cfg and CF.check(cfg) is cfg
    assert PV.run_tier(cfg) == PV.run_tier(d) == PV.run_tier(CF.canonical_json(cfg)) == PV.INTERNAL
    assert PV.run_tier(None) == PV.run_tier({}) == PV.RELEASE
    assert CF.from_dict({"tier": "RELEASE"}) == CF.RunConfig()
    assert any("tier" in s for s in CF.problems(replace(CF.RunConfig(), tier="PUBLIC")))
    with pytest.raises(ValueError):
        CF.from_dict({"tier": 1})
    with pytest.raises(ValueError):
        PV.run_tier({"tier": "PUBLIC"})
    # the combined configuration of a G12 baseline holds the tier in its run part (baselines/config.combined)
    from mdfm.baselines import config as GC
    for tier in PV.TIERS:
        both = GC.combined(GC.G12Config(), replace(CF.RunConfig(), tier=tier))
        assert set(both) == {"g12", "run"}
        assert PV.run_tier(both) == PV.run_tier(json.dumps(both)) == tier
    assert "tier" not in GC.combined(GC.G12Config(), CF.RunConfig())["run"]
    with pytest.raises(ValueError):
        PV.run_tier({"g12": {}, "run": {"tier": "PUBLIC"}})


# ---------------------------------------------------------------- the deny lists
@needs_manifest
def test_the_deny_lists_hold_the_internal_persons_and_sources(monkeypatch):
    deny = PV.deny_lists()
    with open(os.path.join(PV.REPORTS, "manifest_tiers", "tiers_by_source.csv"), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert deny.internal_sources == {r["source"] for r in rows if r["tier"] == "INTERNAL"}
    assert "koa_pd_nm" in deny.internal_sources and deny.internal
    released = {r["source"] for r in rows if r["tier"] == "RELEASE"}
    assert not deny.internal_sources & released
    assert not deny.internal & (deny.eval | deny.excluded)
    real = PV.tiers()
    monkeypatch.setattr(PV, "tiers", lambda: dict(real, tier_person_list_sha256={"INTERNAL": "0" * 64}))
    PV.deny_lists.cache_clear()
    try:
        with pytest.raises(PV.ProvenanceError, match="INTERNAL"):
            PV.deny_lists()
    finally:
        monkeypatch.undo()
        PV.deny_lists.cache_clear()
    assert PV.deny_lists() == deny


@needs_manifest
def test_the_guard_refuses_internal_persons_at_release_only():
    koa = _koa_person()
    clean = {"gait120": ["fake:gait120:P01"], "amass": ["fake:amass:P01"]}
    for persons in (dict(clean, gait120=clean["gait120"] + [koa]), dict(clean, koa_pd_nm=[koa]),
                    dict(clean, koa_pd_nm=["fake:koa:P1"])):
        with pytest.raises(C.Refused, match="INTERNAL"):
            PV.assert_clean(persons)
        PV.assert_clean(persons, tier=PV.INTERNAL)
    assert PV.problems([("gait120", koa)]) == [f"gait120 {koa}: INTERNAL"]
    assert PV.problems([("gait120", koa)], tier=PV.INTERNAL) == []
    locked = sorted(PV.deny_lists().lockbox)[0]
    assert "lockbox" in PV.problems([("gait120", locked)], tier=PV.INTERNAL)[0]
    with pytest.raises(ValueError):
        PV.problems([("gait120", koa)], tier="PUBLIC")


# ---------------------------------------------------------------- saves
@needs_all
def test_an_injected_koa_pd_nm_id_aborts_a_release_save(tmp_path):
    koa = _koa_person()
    base = _provenance()["persons"]
    for k, persons in enumerate((dict(base, gait120=base["gait120"] + [koa]), dict(base, koa_pd_nm=[koa]))):
        folder = tmp_path / f"r{k}"
        with pytest.raises(C.Refused) as e:
            _save(folder / "c.pt", CF.RunConfig(), _provenance(persons))
        assert koa in str(e.value) and "INTERNAL" in str(e.value)
        assert not folder.exists()
    # the same person in an INTERNAL run passes, under its own licence row
    path = tmp_path / "internal" / "c.pt"
    _save(path, _internal_cfg(), _provenance(dict(base, koa_pd_nm=[koa])))
    doc = json.loads((tmp_path / "internal" / "provenance.json").read_text(encoding="utf-8"))
    assert doc["tier"] == "INTERNAL"
    assert doc["licences"]["rows"]["koa_pd_nm"] == PV.licence_rows()["koa_pd_nm"]
    ck = CK.load(path, drift_log=tmp_path / "d.jsonl")
    assert ck["tier"] == "INTERNAL" and ck["provenance"] == doc
    with pytest.raises(PV.ProvenanceError, match="INTERNAL"):
        CK.load(path, tier=PV.RELEASE)
    with pytest.raises(PV.ProvenanceError, match="INTERNAL"):
        CK.load(path, cfg=CF.RunConfig())
    assert CK.load(path, cfg=_internal_cfg())["tier"] == "INTERNAL"


@needs_all
def test_a_checkpoint_without_a_tier_field_holding_an_internal_person_is_refused_on_load(tmp_path):
    """A checkpoint as written before S2.4 (no tier, no licences, a RELEASE config) reads as RELEASE, so its person
    lists are checked at RELEASE: an INTERNAL person in them is refused, whoever loads it."""
    koa = _koa_person()
    base = _provenance()["persons"]
    path = tmp_path / "old" / "c.pt"
    _save(path, _internal_cfg(), _provenance(dict(base, gait120=base["gait120"] + [koa])))
    rel = CF.canonical_json(CF.RunConfig())

    def older(ck):
        for k in ("tier", "licences"):
            del ck["provenance"][k]
        ck["config"], ck["config_sha256"] = rel, PV.sha256_bytes(rel.encode("utf-8"))
    _rewrite(path, older)
    for kw in ({}, {"tier": PV.INTERNAL}, {"cfg": _internal_cfg()}):
        with pytest.raises(C.Refused) as e:
            CK.load(path, drift_log=tmp_path / "d.jsonl", **kw)
        assert koa in str(e.value) and "INTERNAL" in str(e.value), kw
    # the same file with its tier field back loads, as INTERNAL
    _rewrite(path, lambda ck: ck["provenance"].update(tier=PV.INTERNAL))
    assert CK.load(path, drift_log=tmp_path / "d.jsonl")["tier"] == PV.INTERNAL


@needs_all
def test_provenance_json_lists_the_tier_and_the_licence_rows(tmp_path):
    path = tmp_path / "run" / "c.pt"
    prov = _provenance()
    assert "tier" not in prov and "licences" not in prov
    _save(path, CF.RunConfig(), prov)
    doc = json.loads((tmp_path / "run" / "provenance.json").read_text(encoding="utf-8"))
    rows = PV.licence_rows()
    lic = doc["licences"]
    assert doc["tier"] == "RELEASE"
    assert lic["matrix"] == os.path.abspath(PV.LICENSE_MATRIX).replace("\\", "/")
    assert lic["matrix_sha256"] == PV.sha256_file(PV.LICENSE_MATRIX)
    assert lic["rows"] == {"amass": rows["amass"], "gait120": rows["gait120"]}
    assert set(rows["amass"]) == set(PV.LICENSE_COLUMNS) and rows["amass"]["id"] == "amass"
    assert lic["inherited"] == sorted([{"license": rows["amass"]["license"], "sources": ["amass"]},
                                       {"license": rows["gait120"]["license"], "sources": ["gait120"]}],
                                      key=lambda x: x["license"])
    ck = CK.load(path, drift_log=tmp_path / "d.jsonl")
    assert ck["provenance"] == doc and ck["tier"] == "RELEASE"
    # a training source without a row of the licence matrix is refused, nothing written
    bad = tmp_path / "bad"
    with pytest.raises(PV.ProvenanceError, match="licence matrix"):
        _save(bad / "c.pt", CF.RunConfig(), _provenance({"amass": ["fake:amass:P01"], "nosuch": ["fake:n:P1"]}))
    assert not bad.exists()
    # record() of a run carries the tier and the licences of its stores' sources
    rec = PV.record(_internal_cfg(), SF.FakeBodyStore(), None)
    assert rec["tier"] == "INTERNAL" and set(rec["licences"]["rows"]) == {"amass"}
    assert PV.record(None, SF.FakeBodyStore(), None, tier="INTERNAL")["tier"] == "INTERNAL"


def test_licences_group_the_inherited_terms_and_refuse_a_source_without_a_row(tmp_path):
    m = tmp_path / "license_matrix.csv"
    m.write_text("id,license,redistribution,portal_action\n"
                 "a,CC BY 4.0,yes,host\nb,\"CC BY-NC-SA 4.0 (x, y)\",yes,host\nc,CC BY 4.0,yes,host\n",
                 encoding="utf-8", newline="")
    lic = PV.licences(["c", "b", "a", "a"], path=m)
    assert list(lic["rows"]) == ["a", "b", "c"] and lic["rows"]["b"]["license"] == "CC BY-NC-SA 4.0 (x, y)"
    assert lic["inherited"] == [{"license": "CC BY 4.0", "sources": ["a", "c"]},
                                {"license": "CC BY-NC-SA 4.0 (x, y)", "sources": ["b"]}]
    assert lic["matrix_sha256"] == PV.sha256_file(m)
    with pytest.raises(PV.ProvenanceError, match=r"\['d', 'e'\]"):
        PV.licences(["a", "e", "d"], path=m)
    m2 = tmp_path / "repeated.csv"
    m2.write_text("id,license,redistribution,portal_action\na,x,y,z\na,x,y,z\n", encoding="utf-8", newline="")
    with pytest.raises(PV.ProvenanceError, match="repeated"):
        PV.licence_rows(m2)
    m3 = tmp_path / "columns.csv"
    m3.write_text("id,license\na,x\n", encoding="utf-8", newline="")
    with pytest.raises(PV.ProvenanceError, match="missing"):
        PV.licence_rows(m3)


def test_the_licence_matrix_is_read_once_per_process(tmp_path):
    """A correction of the matrix during a run (a row removed, the file rewritten) changes no later save of the run:
    rows and SHA-256 come from the first read of the process; the rows a caller gets are copies; a new process (the
    cache cleared) reads the corrected file."""
    m = tmp_path / "license_matrix.csv"
    head = "id,license,redistribution,portal_action\n"
    m.write_text(head + "a,CC BY 4.0,yes,host\nb,CC BY-NC 4.0,yes,host\n", encoding="utf-8", newline="")
    first = PV.licences(["a", "b"], path=m)
    sha = PV.sha256_file(m)
    assert first["matrix_sha256"] == sha
    try:
        m.write_text(head + "b,CC BY-NC 4.0,yes,host\n", encoding="utf-8", newline="")
        assert PV.sha256_file(m) != sha
        assert PV.licences(["a", "b"], path=m) == first
        rows = PV.licence_rows(m)
        rows["a"]["license"] = "changed"
        assert PV.licence_rows(m)["a"]["license"] == "CC BY 4.0"
        assert PV.licences(["a"], path=m)["rows"]["a"]["license"] == "CC BY 4.0"
        PV.licence_matrix.cache_clear()
        with pytest.raises(PV.ProvenanceError, match=r"\['a'\]"):
            PV.licences(["a", "b"], path=m)
        assert PV.licences(["b"], path=m)["matrix_sha256"] == PV.sha256_file(m)
    finally:
        PV.licence_matrix.cache_clear()


@needs_all
def test_a_release_save_refuses_an_internal_provenance_or_lineage(tmp_path):
    init_int = {"init_from": {"path": "x", "tier": "INTERNAL"}}
    mig_int = {"migration": {"migrated_from": {"path": "x", "tier": "INTERNAL"}}}
    # the lineage is checked whether the record has a tier field (every record() since S2.4) or none
    for k, prov in enumerate((_provenance(tier="INTERNAL"), _provenance(extra=init_int), _provenance(extra=mig_int),
                              _provenance(tier="RELEASE", extra=init_int), _provenance(tier="RELEASE", extra=mig_int))):
        with pytest.raises(PV.ProvenanceError, match="INTERNAL"):
            _save(tmp_path / f"r{k}" / "c.pt", CF.RunConfig(), prov)
        assert not (tmp_path / f"r{k}").exists()
    with pytest.raises(PV.ProvenanceError):
        _save(tmp_path / "odd" / "c.pt", CF.RunConfig(), _provenance(tier="EVAL"))
    # an INTERNAL run may descend from a RELEASE record: it is stored INTERNAL
    path = tmp_path / "up" / "c.pt"
    _save(path, _internal_cfg(), _provenance(tier="RELEASE", extra={"init_from": {"path": "x", "tier": "RELEASE"}}))
    assert CK.load(path, drift_log=tmp_path / "d.jsonl")["provenance"]["tier"] == "INTERNAL"
    # a RELEASE record saved under a RELEASE config stays RELEASE, and tiered() leaves its input untouched
    prov = _provenance(tier="RELEASE")
    out = PV.tiered(prov, PV.RELEASE)
    assert out["tier"] == "RELEASE" and "licences" in out and "licences" not in prov
    # a licence record copied with the provenance (the migration case) is recomputed, at either tier
    stale = dict(prov, licences={"matrix": "x", "matrix_sha256": "0" * 64, "rows": {}, "inherited": []})
    for tier in PV.TIERS:
        assert PV.tiered(stale, tier)["licences"] == PV.licences(sorted(prov["persons"])) == out["licences"]


# ---------------------------------------------------------------- init, resume and migration
def tiny(steps_a=1, steps_b=3, tokens=2400, name="tiny_tier", tier=PV.RELEASE):
    """A checked RunConfig of the tiny model on the fake data (the tiny() of tests/test_train_stage1.py) with
    `tier`."""
    mixture = replace(CF.MixtureSection(), tokens_per_micro=tokens, win_s=4.0, layouts=SF.IMU_ONLY,
                      sources=tuple(SF.PLAN), source_cap=0.3)
    total = steps_a + steps_b
    sched = replace(CF.ScheduleSection(), micro_per_step=2, tokens_total=float(total * 2 * tokens),
                    share_a=steps_a / total, lr=1e-3, lr_min=1e-4, warmup_steps=2, rewarmup_steps=2, fused="auto",
                    refine_every=2, refine_steps=2, refine_points=16, checkpoint_every=10_000, log_every=2,
                    dev_every=0)
    cfg = replace(CF.RunConfig(name=name, seed=11, status="test"), model=CF.ModelSection("tiny"), mixture=mixture,
                  collate=replace(CF.CollateSection(), segments=1, supervision_knots=16), schedule=sched, tier=tier)
    return CF.check(SF.open_run(cfg))          # the open tiny model (the v1 SMPL+H skeleton left, P10)


def trainer(cfg, run_dir, store):
    return LP.Trainer(cfg, SF.FakeBodyStore(n_betas=6), store, SF.FakeRenderer(), CPU, run_dir, check_reports=False,
                      layouts=None, echo=None)


def _ckpts(folder):
    return sorted(n for n in os.listdir(folder) if n.endswith(".pt")) if os.path.isdir(folder) else []


@pytest.fixture(scope="module")
def fake_store(tmp_path_factory):
    return SF.build_fake_store(tmp_path_factory.mktemp("tier_store"))


@needs_all
def test_release_init_and_resume_from_an_internal_checkpoint_are_refused(tmp_path, fake_store):
    src = trainer(tiny(tier=PV.INTERNAL), tmp_path / "internal", fake_store)
    src.run(phases=("A",))
    ck_a = src.checkpoints[-1]
    assert ck_a.endswith("ckpt_A_000001.pt")
    doc = json.loads((tmp_path / "internal" / "provenance.json").read_text(encoding="utf-8"))
    assert doc["tier"] == "INTERNAL" and set(doc["licences"]["rows"]) == {"amass"}      # phase A: bodies only
    # RELEASE init from the INTERNAL phase A end: refused before anything is loaded or written
    rel = trainer(tiny(), tmp_path / "release_init", fake_store)
    with pytest.raises(PV.ProvenanceError, match="INTERNAL"):
        rel.run(phases=("B",), init_from=ck_a)
    assert rel.sched.in_phase == "A" and rel.sched.step == 0 and not _ckpts(tmp_path / "release_init")
    # RELEASE resume of the INTERNAL checkpoint: refused by the tier, before the configuration comparison
    res = trainer(tiny(), tmp_path / "release_resume", fake_store)
    with pytest.raises(PV.ProvenanceError, match="INTERNAL"):
        res.run(resume=ck_a)
    assert not _ckpts(tmp_path / "release_resume")
    # the INTERNAL run inits and resumes from it and stays INTERNAL
    ini = trainer(tiny(tier=PV.INTERNAL), tmp_path / "internal_init", fake_store)
    ini.run(phases=("B",), max_steps=1, init_from=ck_a)
    ck = CK.load(ini.checkpoints[-1], cfg=ini.cfg)
    assert ck["tier"] == "INTERNAL" and ck["provenance"]["extra"]["init_from"]["sha256"] == PV.sha256_file(ck_a)
    assert set(ck["provenance"]["licences"]["rows"]) == {"amass"} | set(SF.PLAN)
    again = trainer(tiny(tier=PV.INTERNAL), tmp_path / "internal_init", fake_store)
    again.run(phases=("B",), resume=ini.checkpoints[-1], init_from=ck_a)
    assert CK.load(again.checkpoints[-1], cfg=again.cfg)["tier"] == "INTERNAL"
    # a RELEASE phase A end may start an INTERNAL run
    rsrc = trainer(tiny(), tmp_path / "release", fake_store)
    rsrc.run(phases=("A",))
    up = trainer(tiny(tier=PV.INTERNAL), tmp_path / "internal_from_release", fake_store)
    up.run(phases=("B",), max_steps=1, init_from=rsrc.checkpoints[-1])
    assert CK.load(up.checkpoints[-1], cfg=up.cfg)["tier"] == "INTERNAL"
    assert CK.load(rsrc.checkpoints[-1], cfg=rsrc.cfg)["tier"] == "RELEASE"


@needs_all
def test_a_release_migration_from_an_internal_checkpoint_is_refused(tmp_path):
    from mdfm.train import migrate as MG
    s1 = NM.STAGE1
    new = NM.NameTables(sources=s1.sources + ("pads",), vocabulary_path=NM.VOCABULARY_V2, layouts=s1.layouts,
                        devices=s1.devices, cameras=s1.cameras, mount_families=s1.mount_families)
    tiny_m = replace(M.TINY, skeleton=False)
    torch.manual_seed(2)
    model = MG.build_model(tiny_m, s1).eval()
    opt = torch.optim.AdamW(LP.param_groups(model, 0.05), lr=1e-3)
    codes = MG.stage1_codes(streams=([], []))
    cfg_int = _internal_cfg(CF.RunConfig(model=CF.ModelSection("tiny")))
    src = tmp_path / "src" / "ckpt_B_000004.pt"
    CK.save(src, model, LP.make_ema(model), opt, None, None, CK.rng_state(), cfg_int, _provenance(), step=4)
    # the source's stored licence record made stale (another matrix): the migrated checkpoint holds a recomputed one
    stale = {"matrix": "x", "matrix_sha256": "0" * 64, "rows": {}, "inherited": []}
    _rewrite(src, lambda ck: ck["provenance"].update(licences=stale))
    release_cfg = CF.to_dict(CF.RunConfig(model=CF.ModelSection("tiny")))
    assert "tier" not in release_cfg
    out = tmp_path / "rel" / "ckpt_B_000004_s2.pt"
    with pytest.raises(PV.ProvenanceError, match="INTERNAL"):
        MG.migrate(src, out, drift_log=tmp_path / "d.jsonl", new=new, codes=codes, cfg=release_cfg)
    assert not _ckpts(tmp_path / "rel")
    # without a config the migrated checkpoint keeps the source's INTERNAL tier
    out2 = tmp_path / "int" / "ckpt_B_000004_s2.pt"
    MG.migrate(src, out2, drift_log=tmp_path / "d.jsonl", new=new, codes=codes)
    ck = CK.load(out2, drift_log=tmp_path / "d2.jsonl")
    assert ck["tier"] == "INTERNAL" and json.loads(ck["config"])["tier"] == "INTERNAL"
    assert torch.load(str(src), map_location="cpu", weights_only=True)["provenance"]["licences"] == stale
    lic = ck["provenance"]["licences"]
    assert lic == PV.licences(sorted(ck["provenance"]["persons"])) and lic["matrix_sha256"] != stale["matrix_sha256"]
    with pytest.raises(PV.ProvenanceError, match="INTERNAL"):
        CK.load(out2, drift_log=tmp_path / "d3.jsonl", tier=PV.RELEASE)
    # a RELEASE source migrates to RELEASE, and to INTERNAL under an INTERNAL config
    rsrc = tmp_path / "rsrc" / "ckpt_B_000004.pt"
    cfg_rel = CF.RunConfig(model=CF.ModelSection("tiny"))
    CK.save(rsrc, model, LP.make_ema(model), opt, None, None, CK.rng_state(), cfg_rel, _provenance(), step=4)
    out3 = tmp_path / "rel_ok" / "ckpt_B_000004_s2.pt"
    MG.migrate(rsrc, out3, drift_log=tmp_path / "d.jsonl", new=new, codes=codes)
    assert CK.load(out3, drift_log=tmp_path / "d4.jsonl", tier=PV.RELEASE)["tier"] == "RELEASE"
    out4 = tmp_path / "int_ok" / "ckpt_B_000004_s2.pt"
    MG.migrate(rsrc, out4, drift_log=tmp_path / "d.jsonl", new=new, codes=codes, cfg=CF.to_dict(cfg_int))
    assert CK.load(out4, drift_log=tmp_path / "d5.jsonl")["tier"] == "INTERNAL"


# ---------------------------------------------------------------- existing checkpoints
def _run_provenances():
    """The provenance.json files of PRE_S24_RUNS present on this disk (never a glob over cache/runs: a running job's
    folder and the folders of INTERNAL runs stay out)."""
    found = (os.path.join(paths.CACHE, "runs", n, "provenance.json") for n in PRE_S24_RUNS)
    return [p for p in found if os.path.exists(p)]


@needs_manifest
@pytest.mark.skipif(not _run_provenances(), reason="no run folder of PRE_S24_RUNS under cache/runs")
def test_existing_run_folders_read_release_and_pass_the_release_guard():
    assert "pilot_e1_jepa" not in PRE_S24_RUNS
    for p in _run_provenances():
        with open(p, encoding="utf-8") as f:
            prov = json.load(f)
        assert PV.tier_of(prov) == PV.RELEASE, p
        assert PV.problems(prov["persons"], tier=PV.RELEASE) == [], p
    assert PV.tier_of({}) == PV.RELEASE
    with pytest.raises(PV.ProvenanceError):
        PV.tier_of({"tier": "EVAL"})


@needs_all
@pytest.mark.skipif(not os.path.exists(REAL), reason="cache/runs/phaseA_root_full/ckpt_A_010681.pt not found")
def test_the_phase_a_checkpoint_of_the_pilot_loads_as_release(tmp_path):
    # the v1 checkpoints are read under the archived records state they were born on (plan step M7): this one was
    # born on ca5a2d9e; 0a453d1c (batch 0002, fps filled for li_taati and remap_open) is read through the unchanged
    # drift policy; a default load compares with the live records, refused since the tiers rerun A23
    _archived_or_skip(STATE_CA5A, STATE_0A45)
    folder = os.path.dirname(REAL)
    before = sorted((n, os.stat(os.path.join(folder, n)).st_size, os.stat(os.path.join(folder, n)).st_mtime_ns)
                    for n in os.listdir(folder))
    with open(os.path.join(folder, "provenance.json"), encoding="utf-8") as f:
        assert json.load(f)["hashes"]["records_sha256"] == STATE_CA5A
    if PV.tiers()["records_sha256"] not in (STATE_CA5A, STATE_0A45):
        with pytest.raises(PV.ProvenanceError, match="drift policy refuses"):
            CK.load(REAL, drift_log=tmp_path / "live.jsonl", tier=PV.RELEASE)
    ck = CK.load(REAL, drift_log=tmp_path / "drift.jsonl", tier=PV.RELEASE, records_state=STATE_CA5A)
    assert ck["tier"] == PV.RELEASE and "tier" not in ck["provenance"]
    assert "records_sha256" not in ck["drift"] and ck["drift_evidence"] == {}
    assert ck["records_state"]["records_sha256"] == STATE_CA5A
    del ck
    ck = CK.load(REAL, drift_log=tmp_path / "drift.jsonl", tier=PV.RELEASE, records_state=STATE_0A45)
    assert ck["drift"][0] == "records_sha256" and ck["records_state"]["records_sha256"] == STATE_0A45
    ev = ck["drift_evidence"]["records_sha256"]
    assert ev["records_sha256"] == [STATE_CA5A, STATE_0A45]
    assert [(c["source"], c["columns"]) for c in ev["changes"]] == [("li_taati", ["fps"]), ("remap_open", ["fps"])]
    del ck
    after = sorted((n, os.stat(os.path.join(folder, n)).st_size, os.stat(os.path.join(folder, n)).st_mtime_ns)
                   for n in os.listdir(folder))
    assert before == after


@needs_all
def test_infer_states_the_tier(tmp_path):
    model = M.MFM(M.OPEN_TINY)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = {"format": "mdfm-loop/1", "in_phase": "A", "step": 5, "steps": [10, 30], "tallies": {}}
    tiny_cfg = replace(CF.RunConfig(name="tiny_tier", seed=3, status="test"),
                       model=CF.ModelSection("tiny", {"body": "open"}))
    paths_ = {}
    for tier in PV.TIERS:
        p = tmp_path / tier / "ckpt_A_000005.pt"
        CK.save(p, model, model, opt, sched, None, CK.rng_state(), replace(tiny_cfg, tier=tier), _provenance(), step=5)
        paths_[tier] = p
    for tier, p in paths_.items():
        got = IN.load_checkpoint(p)
        assert got.tier == tier and got.describe()["tier"] == tier
        assert got.describe()["licence_matrix_sha256"] == PV.sha256_file(PV.LICENSE_MATRIX)
        assert IN.load_checkpoint(p, cfg=tiny_cfg).tier == tier       # cfg compares drift, asks no tier
    assert IN.load_checkpoint(paths_["RELEASE"], tier=PV.RELEASE).tier == PV.RELEASE
    with pytest.raises(PV.ProvenanceError, match="INTERNAL"):
        IN.load_checkpoint(paths_["INTERNAL"], tier=PV.RELEASE)
    # a Loaded built without the fields (the test stand-ins of other files) reads RELEASE
    stand = IN.Loaded(model=None, path="", name="x", sha256="", weights="ema", step=0, phase="B", phase_steps=(),
                      config_json="{}", config_sha256="", persons={}, persons_sha256={}, hashes={}, drift=[])
    assert stand.tier == "RELEASE" and stand.licences == {}


# ---------------------------------------------------------------- the window store
class _ShardsReached(Exception):
    """Raised by the patched shard reader: check() passed its person check."""


def _fake_store(tier, person):
    ws = WS.WindowStore.__new__(WS.WindowStore)
    ws.tier = tier
    ws.records = pd.DataFrame({"source": ["gait120"], "stream": ["imu"], "subject_ns": [person],
                               "person_id": [person]})
    return ws


def test_a_release_store_check_refuses_an_internal_person(monkeypatch):
    idx = pd.DataFrame({"person_id": ["koa_pd_nm:K1", "gait120:P1"], "tier": ["INTERNAL", "RELEASE"],
                        "lockbox": [False, False], "cody": [False, False]})
    monkeypatch.setattr(WS, "lockbox_persons", lambda: frozenset())
    monkeypatch.setattr(C, "cody_namespaces", lambda: frozenset())

    def shards(self, source, stream):
        raise _ShardsReached(source)
    monkeypatch.setattr(WS.WindowStore, "_shard", shards)
    with pytest.raises(C.Refused, match="INTERNAL"):
        _fake_store("RELEASE", "koa_pd_nm:K1").check(index=idx)
    for tier, person in (("INTERNAL", "koa_pd_nm:K1"), ("RELEASE", "gait120:P1")):
        with pytest.raises(_ShardsReached):
            _fake_store(tier, person).check(index=idx)
    with pytest.raises(ValueError):
        WS.WindowStore(root=os.path.join(paths.CACHE, "nonexistent_tier_store"), tier="PUBLIC")


def test_a_release_record_refuses_an_internal_store():
    class Store:
        tier = "INTERNAL"
    with pytest.raises(PV.ProvenanceError, match="INTERNAL window store"):
        PV.record(None, None, Store())
