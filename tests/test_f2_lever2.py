"""F2 lever 2 (task F2L2; docs/proposals/F2_LEVER2_RULE.md): the amplitude randomization of the synthetic IMU renders
behind the config section render_aug (mdfm/train/config.py RenderAugSection, mdfm/factory/synth.py AmplitudeAug,
mdfm/train/loop.py Trainer), and the run config configs/stage1_pilot_f2l2.yaml.

- Backward compatibility: configs/stage1_pilot.yaml, stage1_pilot_s2.yaml and stage1_pilot_jepa.yaml keep their
  config SHA-256; a config whose section is at its defaults omits it from the canonical JSON; the f2l2 config is v1's
  with the name and the enabled section and nothing else, at the config SHA-256 the rule names.
- The section: defaults (off, the lower back and both thighs, half-widths 0.5), its checks, the round trip.
- AmplitudeAug: the gains (deterministic per window seed and stream, inside exp(+-half-width) at the lever's sites,
  1 elsewhere, the half-widths applied per feature), apply() (the deviation from the window mean scaled exactly, so
  that the H2 features G_pc and A_dyn scale by the gain; a unit gain leaves the channel bit for bit).
- SynthSampler (two windows of the fake body store of tests/sampler_fixture.py on the open body's latent skeleton,
  CPU; the KIT walk and stand windows on the SMPL+H skeleton left with plan decision P10): with zero half-widths every stream equals
  the render without the randomization bit for bit (the gains draw from a generator of their own); with the lever's
  half-widths only the channels of the lever's sites change, by m + g (x - m) exactly when the device noise is off,
  the truth records the gains, the clean spec is left alone, and the second render of a pair draws other gains.
- Trainer: an enabled section sets the renderer's amp_aug and the 'start' record carries the section; a disabled one
  leaves the renderer alone and refuses a renderer that carries one. A tiny CPU run (the open tiny model) with the
  real renderer under zero half-widths reproduces the run without the section bit for bit (losses, model and EMA),
  and the lever's half-widths change it.
- Added at the review of task F2L2 (task report F2L2.md, section Review):
  - the order of the operations: the gains act on the clean signal before the device noise and the saturation (the
    noise of a render is the same draw, unscaled, with and without the randomization; every value stays inside the
    device's ranges when they clip), and the stream index of the gain generator is the stream's place in the window
    (a layout whose IMU stream comes second);
  - the default path pinned as constants (the renders of the KIT windows and the tiny v1 Trainer run of task J2a,
    both on the SMPL+H body) left with that body (plan decision P10, 2026-11-25); their digests stay in this file's
    history and in reports/weekend_2026-10-01/tasks/J2a.md.
"""
import dataclasses
import hashlib
import json
import os

import numpy as np
import pytest
import torch

from mdfm import paths
from mdfm.data import canonical as C
from mdfm.factory import layouts as L
from mdfm.factory.imu_render import SITES
from mdfm.train import config as CF
from mdfm.train import loop as LP

import sampler_fixture as SF

TREE = paths.TREE
HAVE_MANIFEST = os.path.exists(C.manifest_path())
needs_all = pytest.mark.skipif(not HAVE_MANIFEST, reason="tiers records file not found")
CPU = torch.device("cpu")
PILOT_SHA = {"configs/stage1_pilot.yaml": "7f761b1ac425a2dfefc4e546908fa766e2545d915f9c2a88dcb8d199f140b2b5",
             "configs/stage1_pilot_s2.yaml": "a81f22e914d39dfd9cacee422dcfd3cd2f05cf36d9df7741abf47e8500c7470c",
             "configs/stage1_pilot_jepa.yaml": "b87dbc00594a7f01755585fe4781e1d214c6c647a419e7e1f1269c670ef48de6"}
F2L2_CONFIG = "configs/stage1_pilot_f2l2.yaml"
F2L2_SHA = "26503b1edfe1fe3f9f2161d0687ed482fc6d790fbe458a23af3d73a3f312ca6a"
LEVER_SITES = ("lower_back", "thigh_L", "thigh_R")


def _aug(gyro=0.5, acc=0.5, sites=LEVER_SITES):
    from mdfm.factory.synth import AmplitudeAug
    return AmplitudeAug(tuple(sites), gyro, acc)


# ---------------------------------------------------------------- configs
def test_pilot_configs_keep_their_sha256():
    for p, h in PILOT_SHA.items():
        cfg = CF.load(os.path.join(TREE, p))
        if cfg.jepa.enabled:
            # the E1 config is pinned at the smoke's weight 1.0: scripts/jepa_lambda.py --write-config later writes
            # the lambda of its smoke there (proposal 2.7), which must not break this pin
            cfg = dataclasses.replace(cfg, jepa=dataclasses.replace(cfg.jepa, weight=1.0))
        assert CF.sha256(cfg) == h, p
        assert "render_aug" not in CF.to_dict(cfg)
        assert cfg.render_aug == CF.RenderAugSection() and not cfg.render_aug.enabled


def test_f2l2_config_is_v1_plus_the_section_and_the_name():
    v1 = CF.load(os.path.join(TREE, "configs/stage1_pilot.yaml"))
    b = CF.load(os.path.join(TREE, F2L2_CONFIG))
    assert CF.sha256(b) == F2L2_SHA
    assert b.name == "stage1_pilot_f2l2"
    assert b.render_aug == CF.RenderAugSection(enabled=True, sites=LEVER_SITES, gyro_log_max=0.5, acc_log_max=0.5)
    assert dataclasses.replace(b, name=v1.name, render_aug=CF.RenderAugSection()) == v1
    da, db = CF.to_dict(v1), CF.to_dict(b)
    assert sorted(k for k in set(da) | set(db) if da.get(k) != db.get(k)) == ["name", "render_aug"]
    assert CF.step_counts(b) == CF.step_counts(v1) == (10681, 32044)
    assert not b.jepa.enabled


def test_render_aug_section_defaults_checks_and_round_trip():
    ra = CF.RenderAugSection()
    assert (ra.enabled, ra.sites, ra.gyro_log_max, ra.acc_log_max) == (False, LEVER_SITES, 0.5, 0.5)
    assert CF.render_aug_problems(ra) == []
    bad = CF.RenderAugSection(sites=("lower_back", "elbow", "lower_back"), gyro_log_max=1.5, acc_log_max=-0.1)
    msgs = " | ".join(CF.render_aug_problems(bad))
    for part in ("elbow", "repeat a site", "gyro_log_max 1.5", "acc_log_max -0.1"):
        assert part in msgs
    assert CF.render_aug_problems(CF.RenderAugSection(sites=())) == ["render_aug.sites: at least one site"]
    cfg = dataclasses.replace(CF.RunConfig(), render_aug=CF.RenderAugSection(enabled=True, gyro_log_max=0.25))
    back = CF.from_json(CF.canonical_json(cfg))
    assert back.render_aug == cfg.render_aug and CF.sha256(back) == CF.sha256(cfg)
    assert CF.sha256(cfg) != CF.sha256(CF.RunConfig())
    with pytest.raises(ValueError, match="unknown keys"):
        CF.from_dict({"render_aug": {"enabled": True, "exponent": 0.1}})
    with pytest.raises(ValueError, match="configuration refused"):
        CF.check(dataclasses.replace(CF.RunConfig(), render_aug=bad))


# ---------------------------------------------------------------- AmplitudeAug
def test_gains_are_deterministic_bounded_and_one_off_the_lever_sites():
    from mdfm.factory.synth import AmplitudeAug
    aug = _aug(gyro=0.5, acc=0.2)
    ids = list(range(len(SITES)))
    g = aug.gains(ids, 123, 0)
    assert g.shape == (len(SITES), 2)
    assert np.array_equal(g, aug.gains(ids, 123, 0))
    assert not np.array_equal(g, aug.gains(ids, 123, 1)) and not np.array_equal(g, aug.gains(ids, 124, 0))
    on = np.array([s in LEVER_SITES for s in SITES])
    assert np.all(g[~on] == 1.0)
    assert np.all(np.abs(np.log(g[on, 0])) <= 0.2) and np.all(np.abs(np.log(g[on, 1])) <= 0.5)
    assert np.all(g[on] != 1.0)
    # the draw of a site does not depend on the lever's site list: the same uniform u, other half-widths
    u = np.log(aug.gains(ids, 7, 2)[on]) / np.array([0.2, 0.5])
    u2 = np.log(_aug(gyro=0.3, acc=0.3).gains(ids, 7, 2)[on]) / 0.3
    assert np.allclose(u, u2)
    # many windows fill the range on both sides
    many = np.log(np.stack([aug.gains([2, 5, 6], s, 0) for s in range(400)]))
    assert many[..., 1].min() < -0.45 and many[..., 1].max() > 0.45
    assert many[..., 0].min() < -0.18 and many[..., 0].max() > 0.18
    with pytest.raises(ValueError):
        AmplitudeAug(("lower_back", "knee"), 0.5, 0.5)
    with pytest.raises(ValueError):
        AmplitudeAug(LEVER_SITES, -0.1, 0.5)
    assert AmplitudeAug.of(CF.RenderAugSection()) is None
    assert AmplitudeAug.of(CF.RenderAugSection(enabled=True)) == _aug()


def _g_pc(w):
    """Half the 2.5 to 97.5 percentile range of w (T, 3) projected on its first principal axis (H2's G_pc)."""
    c = w - w.mean(0)
    v = np.linalg.svd(c, full_matrices=False)[2][0]
    p = c @ v
    lo, hi = np.percentile(p, [2.5, 97.5])
    return (hi - lo) / 2.0


def _a_dyn(a):
    """RMS norm of a (T, 3) minus its mean (H2's A_dyn)."""
    return float(np.sqrt((np.linalg.norm(a - a.mean(0), axis=1) ** 2).mean()))


def test_apply_scales_the_deviation_from_the_window_mean():
    from mdfm.factory.synth import AmplitudeAug
    rng = np.random.default_rng(0)
    T = 500
    t = np.arange(T) / 100.0
    x = np.zeros((T, 3, 6))
    x[..., 0:3] = 0.3 * np.sin(2 * np.pi * 1.0 * t)[:, None, None] * rng.uniform(0.5, 1.5, (1, 3, 3))
    x[..., 1] += 1.0
    x[..., 3:6] = 80.0 * np.sin(2 * np.pi * 0.9 * t + 0.4)[:, None, None] * rng.uniform(0.5, 1.5, (1, 3, 3)) + 5.0
    gains = np.array([[0.8, 1.3], [1.0, 1.0], [1.2, 0.7]])
    y = AmplitudeAug.apply(x, gains)
    m = x.mean(0, keepdims=True)
    for s in range(3):
        ga, gg = gains[s]
        assert np.allclose(y[:, s, 0:3], m[:, s, 0:3] + ga * (x[:, s, 0:3] - m[:, s, 0:3]), rtol=0, atol=1e-12)
        assert np.allclose(y[:, s, 3:6], m[:, s, 3:6] + gg * (x[:, s, 3:6] - m[:, s, 3:6]), rtol=0, atol=1e-12)
        assert np.isclose(_g_pc(y[:, s, 3:6]), gg * _g_pc(x[:, s, 3:6]), rtol=1e-9)
        assert np.isclose(_a_dyn(y[:, s, 0:3]), ga * _a_dyn(x[:, s, 0:3]), rtol=1e-9)
        assert np.allclose(y[:, s].mean(0), x[:, s].mean(0), atol=1e-12)
    assert np.array_equal(y[:, 1], x[:, 1])          # unit gains: bit for bit
    assert not np.shares_memory(y, x)


# ---------------------------------------------------------------- SynthSampler
class _OpenFakeBodyStore(SF.FakeBodyStore):
    """SF.FakeBodyStore with the open body's shape vector: the phenotype latent u (6,) at the origin."""

    def windows(self, takes, starts, win_s=10.0):
        bw = super().windows(takes, starts, win_s)
        return bw._replace(betas=torch.zeros(len(takes), 6))


@pytest.fixture(scope="module")
def bodies():
    """(bank, BodyWindows): the open latent skeleton bank and two windows of the fake body store (module docstring)."""
    from mdfm.body.openbody import LatentSkeletonBank
    return LatentSkeletonBank(torch.float64), _OpenFakeBodyStore().windows([0, 3], [0, 0])


def _sampler(bank, aug=None, quiet=False):
    from mdfm.factory.synth import SynthSampler
    devices = None
    if quiet:
        devices = {k: dataclasses.replace(d, noise_acc=np.zeros_like(d.noise_acc),
                                          noise_gyro=np.zeros_like(d.noise_gyro))
                   for k, d in L.device_families().items()}
    return SynthSampler(skel=bank, dtype=torch.float32, device="cpu", devices=devices, amp_aug=aug)


def _layouts():
    lays = L.load_layouts()
    return {"xsens13": [L.concrete(lays["xsens13"], 3), L.concrete(lays["xsens13"], 4)],
            "lower_back": [L.concrete(lays["lower_back"], 3), L.concrete(lays["lower_back"], 4)],
            "g1_six": [L.concrete(lays["g1_six"], 3), L.concrete(lays["g1_six"], 4)]}


def _same_stream(a, b, skip=("amp_gain",)):
    assert np.array_equal(a.values, b.values) and np.array_equal(a.valid, b.valid) and np.array_equal(a.t, b.t)
    ta, tb = a.truth or {}, b.truth or {}
    assert set(ta) - set(skip) == set(tb) - set(skip)
    for k in set(ta) - set(skip):
        va, vb = ta[k], tb[k]
        if isinstance(va, np.ndarray):
            assert np.array_equal(va, vb), k
        elif isinstance(va, dict):
            assert va.keys() == vb.keys(), k
        else:
            assert va == vb, k


def test_zero_half_widths_render_bit_for_bit_like_no_randomization(bodies):
    bank, bw = bodies
    base, zero = _sampler(bank), _sampler(bank, _aug(0.0, 0.0))
    for fam, lays in _layouts().items():
        a = base.render(bw, lays, 31)
        b = zero.render(bw, lays, 31)
        for wa, wb in zip(a, b):
            for sa, sb in zip(wa.streams, wb.streams):
                _same_stream(sa, sb)
                if sa.modality == "imu":
                    assert "amp_gain" not in (sa.truth or {})
                    assert np.all(sb.truth["amp_gain"] == 1.0)


def test_lever_half_widths_change_only_the_lever_sites(bodies):
    bank, bw = bodies
    aug = _aug()
    lays = _layouts()["xsens13"]
    for band in (False, True):
        a = _sampler(bank, quiet=True).render(bw, lays, 31, band=band)
        b = _sampler(bank, aug, quiet=True).render(bw, lays, 31, band=band)
        for wa, wb in zip(a, b):
            for k, (sa, sb) in enumerate(zip(wa.streams, wb.streams)):
                if sa.modality != "imu":
                    _same_stream(sa, sb)
                    continue
                ids = list(sa.meta["site_ids"])
                g = sb.truth["amp_gain"]
                assert np.array_equal(g, aug.gains(ids, wb.body["seed"], k).astype(np.float32))
                on = np.array([SITES[i] in LEVER_SITES for i in ids])
                assert on.sum() == 3
                assert np.array_equal(sa.values[:, ~on], sb.values[:, ~on])
                assert not np.array_equal(sa.values[:, on], sb.values[:, on])
                if not band:   # no noise: x' = m + g (x - m) on the rendered channels, to float32 rounding
                    x = sa.values[:, on, :6].astype(np.float64)
                    m = x.mean(0, keepdims=True)
                    gg = np.repeat(g[on].astype(np.float64), 3, axis=1)[None]
                    want = m + gg * (x - m)
                    scale = np.abs(x).max(axis=0, keepdims=True) + 1e-3
                    assert np.abs(sb.values[:, on, :6] - want).max() / scale.max() < 1e-5
                    cm = sa.chan_mask[on][:, :6]
                    for j in range(on.sum()):
                        if cm[j, 3:6].all():
                            ratio = _g_pc(sb.values[:, on][:, j, 3:6].astype(np.float64)) / \
                                _g_pc(sa.values[:, on][:, j, 3:6].astype(np.float64))
                            assert abs(ratio / g[on][j, 1] - 1) < 1e-4
                for key in ("mount", "bias_acc", "bias_gyro", "offset", "noise_acc", "noise_gyro"):
                    assert np.array_equal(sa.truth[key], sb.truth[key]), key


def test_clean_specs_and_pairs(bodies):
    from mdfm.factory.synth import RenderSpec
    bank, bw = bodies
    lays = _layouts()["xsens13"]
    clean = [RenderSpec(x, None, True) for x in lays]
    a = _sampler(bank).render(bw, clean, 5)
    b = _sampler(bank, _aug()).render(bw, clean, 5)
    for wa, wb in zip(a, b):
        for sa, sb in zip(wa.streams, wb.streams):
            _same_stream(sa, sb, skip=())
    pairs = _sampler(bank, _aug()).render_pair(bw, lays, 9)
    for p, q in pairs:
        assert p.key == q.key
        assert not np.array_equal(p.streams[0].truth["amp_gain"], q.streams[0].truth["amp_gain"])


def _imu(windows):
    return [next(s for s in w.streams if s.modality == "imu") for w in windows]


def test_gains_act_before_the_device_noise_and_the_saturation(bodies):
    bank, bw = bodies
    aug = _aug()
    lays = _layouts()["xsens13"]

    def residual(a):
        """The render (at the layout rate, before band_copy) minus the same render with zero device noise (the same
        draws): the noise as rendered."""
        noisy = _imu(_sampler(bank, a).render(bw, lays, 31, band=False))
        quiet = _imu(_sampler(bank, a, quiet=True).render(bw, lays, 31, band=False))
        return [(n.values[..., :6].astype(np.float64) - q.values[..., :6].astype(np.float64), n)
                for n, q in zip(noisy, quiet)]

    for (r0, s0), (r1, s1) in zip(residual(None), residual(aug)):
        on = np.array([SITES[i] in LEVER_SITES for i in s1.meta["site_ids"]])
        assert np.any(s1.truth["amp_gain"][on] != 1.0)
        # the same noise draw, unscaled by the gains, to the float32 rounding of the values (per site and feature)
        for j in range(len(on)):
            for sl in (slice(0, 3), slice(3, 6)):
                scale = max(np.abs(s1.values[:, j, sl]).max(), np.abs(s0.values[:, j, sl]).max())
                assert np.abs(r1[:, j, sl] - r0[:, j, sl]).max() <= 5e-7 * scale, (j, sl)
        # and its level is the device's at the lever's sites (pooled over the three axes)
        for j in np.flatnonzero(on):
            for sl, key in ((slice(0, 3), "noise_acc"), (slice(3, 6), "noise_gyro")):
                level = s1.truth[key][j].astype(np.float64)
                ratio = np.sqrt(np.mean((r1[:, j, sl] / level[None]) ** 2))
                assert abs(ratio - 1.0) < 0.15, (j, key, ratio)
    # saturation after the gains: with ranges the walk exceeds, every value stays inside them (at the layout rate;
    # band_copy's filter may overshoot a clipped edge, with or without the randomization)
    small = {k: dataclasses.replace(d, acc_range_g=1.1, gyro_range_dps=40.0) for k, d in L.device_families().items()}
    from mdfm.factory.synth import SynthSampler
    for a in (None, aug):
        sm = SynthSampler(skel=bank, dtype=torch.float32, device="cpu", devices=small, amp_aug=a)
        clipped = 0
        for s in _imu(sm.render(bw, lays, 31, band=False)):
            on = np.array([SITES[i] in LEVER_SITES for i in s.meta["site_ids"]])
            acc, gyro = np.abs(s.values[..., 0:3]), np.abs(s.values[..., 3:6])
            assert acc.max() <= np.float32(1.1) and gyro.max() <= np.float32(40.0)
            clipped += int(np.sum(acc[:, on] == np.float32(1.1)) + np.sum(gyro[:, on] == np.float32(40.0)))
        assert clipped > 0          # the ranges do clip at the lever's sites, so the check bites


def test_the_gain_generator_takes_the_place_of_the_stream_in_the_window(bodies):
    bank, bw = bodies
    aug = _aug()
    lay = L.concrete(L.load_layouts()["xsens13_insoles"], 3)
    rev = dataclasses.replace(lay, streams=tuple(reversed(lay.streams)))     # the force stream first, the IMU second
    for w in _sampler(bank, aug).render(bw, [rev, rev], 31):
        assert [s.modality for s in w.streams] == ["force", "imu"]
        s = w.streams[1]
        ids = list(s.meta["site_ids"])
        assert np.array_equal(s.truth["amp_gain"], aug.gains(ids, w.body["seed"], 1).astype(np.float32))
        assert not np.array_equal(s.truth["amp_gain"], aug.gains(ids, w.body["seed"], 0).astype(np.float32))


def _feed(m, x):
    """Canonical bytes of a render's field into the hash m: arrays with their dtype and shape, dicts by sorted key."""
    if torch.is_tensor(x):
        x = x.detach().cpu().contiguous().numpy()
    if isinstance(x, np.ndarray):
        m.update(f"nd{x.dtype.str}{x.shape}".encode())
        m.update(np.ascontiguousarray(x).tobytes())
    elif isinstance(x, dict):
        m.update(b"{")
        for k in sorted(x, key=str):
            m.update(repr(k).encode())
            _feed(m, x[k])
        m.update(b"}")
    elif isinstance(x, (list, tuple)):
        m.update(b"[")
        for v in x:
            _feed(m, v)
        m.update(b"]")
    elif isinstance(x, (str, bool, int, float, type(None), np.generic)):
        m.update(repr(x).encode())
    else:
        raise TypeError(f"no canonical form for {type(x)}")


def _feed_window(m, w):
    for f in ("source", "person_id", "key", "synthetic", "t0", "duration", "cov", "body"):
        _feed(m, getattr(w, f))
    for s in w.streams:
        for f in ("modality", "role", "fps", "t", "values", "chan_mask", "valid", "meta", "truth"):
            _feed(m, getattr(s, f))


# ---------------------------------------------------------------- Trainer
class _Renderer(SF.FakeRenderer):
    pass


def _tiny(enabled, gyro=0.5, acc=0.5):
    from test_loop_smoke import tiny_config
    from mdfm.train import bodies as BD
    cfg = tiny_config(steps_a=1, steps_b=3, refine_every=2)
    # the open tiny model and its plausibility table (the v1 SMPL+H body left with plan decision P10)
    table = BD.OPEN_INPUTS["plausibility_table"]
    with open(BD.tree_path(table), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    cfg = CF.check(dataclasses.replace(cfg, model=CF.ModelSection("tiny", overrides={"body": "open"}),
                                       losses=dataclasses.replace(cfg.losses, plausibility_table=table,
                                                                  plausibility_table_sha256=sha)))
    if enabled is None:
        return cfg
    return CF.check(dataclasses.replace(cfg, render_aug=CF.RenderAugSection(enabled=enabled, gyro_log_max=gyro,
                                                                            acc_log_max=acc)))


def test_trainer_hands_the_section_to_the_renderer(tmp_path):
    r = _Renderer()
    tr = LP.Trainer(_tiny(True), _OpenFakeBodyStore(), None, r, CPU, str(tmp_path / "on"), check_reports=False,
                    echo=None)
    assert r.amp_aug == _aug() and tr.render_aug == _aug()
    assert tr.start_record()["render_aug"] == CF.to_dict(CF.RenderAugSection(enabled=True))
    r2 = _Renderer()
    tr2 = LP.Trainer(_tiny(None), _OpenFakeBodyStore(), None, r2, CPU, str(tmp_path / "off"), check_reports=False,
                     echo=None)
    assert not hasattr(r2, "amp_aug") and tr2.render_aug is None and "render_aug" not in tr2.start_record()
    r3 = _Renderer()
    r3.amp_aug = _aug()
    with pytest.raises(ValueError, match="render_aug section is off"):
        LP.Trainer(_tiny(None), _OpenFakeBodyStore(), None, r3, CPU, str(tmp_path / "bad"), check_reports=False,
                   echo=None)


def _digest(tensors):
    m = hashlib.sha256()
    for t in tensors:
        m.update(t.detach().cpu().contiguous().numpy().tobytes())
    return m.hexdigest()


@pytest.fixture(scope="module")
def fake_store(tmp_path_factory):
    return SF.build_fake_store(tmp_path_factory.mktemp("f2l2_store"))


def _tiny_run(cfg, run_dir, store, bank):
    from mdfm.factory.synth import SynthSampler
    torch.set_num_threads(1)
    synth = SynthSampler(skel=bank, dtype=torch.float32, device="cpu")
    tr = LP.Trainer(cfg, _OpenFakeBodyStore(), store, synth, CPU, str(run_dir), check_reports=False, echo=None)
    tr.run()
    with open(os.path.join(str(run_dir), "log.jsonl"), encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    return ([r["loss"] for r in tr.history], _digest(list(tr.model.state_dict().values())),
            _digest(list(tr.ema.state_dict().values())), recs, synth)


@needs_all
def test_tiny_run_with_the_real_renderer(tmp_path, fake_store, bodies):
    bank, _ = bodies
    base = _tiny_run(_tiny(None), tmp_path / "base", fake_store, bank)
    zero = _tiny_run(_tiny(True, 0.0, 0.0), tmp_path / "zero", fake_store, bank)
    lever = _tiny_run(_tiny(True), tmp_path / "lever", fake_store, bank)
    assert base[0] == zero[0] and base[1] == zero[1] and base[2] == zero[2]
    assert base[0] != lever[0] and base[1] != lever[1]
    assert base[4].amp_aug is None and zero[4].amp_aug == _aug(0.0, 0.0) and lever[4].amp_aug == _aug()
    starts = [r for r in lever[3] if r["event"] == "start"]
    assert starts and starts[0]["render_aug"]["enabled"] is True
    assert all("render_aug" not in r for r in base[3] if r["event"] == "start")

