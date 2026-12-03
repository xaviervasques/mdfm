"""Tests of the collate of the stage-1 pilot, mdfm/data/collate.py (spec docs/MFM_MODEL_CODE_SPEC_2026-09-28.md,
2.2, task B4.17).

- Packing is exact: every window's tokens sit in one row, contiguous, in the bucket's row length, equal to the
  tokens of the window tokenized alone (times, types, kinds, stem inputs, gathers); the placement is the
  bucket batcher's first-fit decreasing one.
- Knot coverage is exact: the knots hold the Hermite supports of every kernel point in float32 and float64,
  plus the supervision knots of the windows with a body truth only.
- Budgets: with a point or knot budget below the full selection, segments are dropped and every
  stream-window keeps at least one; each stream-window's weights sum to its sample count; a budget below one
  segment per stream-window raises. The knot budget counts the decoder's root-grid points
  (reports/bench/root_motion_diagnosis.md, fix 2): at the 32,768-knot cap, supports plus supervision knots plus
  grid points stay within it, the supervision knots sharing what is left.
- The encoder input carries no covariate: TokenBatch has no covariate, label, source, person or key field,
  and changing sex, age band, task, source, person, key or the synthetic flag leaves every token tensor equal.
- CODY windows are refused, by the 'cody' prefix and by the CODY namespaces of the denylist ('adult:P01'),
  without a guard and unless allow_eval; a guard given is run on the windows.
- With the tiny model (MoveAtlas SMPL+H files needed): a mixed micro-step (synthetic windows with a body truth,
  real windows without) runs through encode, forward and stage1_losses with the collate's Targets; direct
  supervision is 0 on the real windows and finite, non-zero on the synthetic ones.
"""
import os
from dataclasses import fields, replace

import numpy as np
import pytest
import torch

from mdfm import paths
from mdfm.body.hermite import support
from mdfm.data import collate as CO
from mdfm.data import sampler as S
from mdfm.data.canonical import Refused
from mdfm.factory import layouts as LY
from mdfm.model import mfm as M
from mdfm.model import tokenize as TK
from mdfm.model.decoder import grid_of

import model_fixture as FX
import sampler_fixture as SF

HAVE_MA = os.path.exists(paths.smplh_model("neutral"))
needs_ma = pytest.mark.skipif(not HAVE_MA, reason="MoveAtlas SMPL+H model not found")


def _synthetic(n=2, seed=0, n_betas=16):
    """Synthetic windows with a body truth: FakeBodyStore bodies (n_betas shape values: 6 for the open model)
    rendered by FakeRenderer in IMU layouts."""
    bs = SF.FakeBodyStore(n_betas=n_betas)
    lay = LY.load_layouts()
    bodies = bs.windows([0, 3, 5][:n], [10, 0, 40][:n], win_s=2.5)
    specs = [lay["lower_back"], lay["nonan3"], lay["wrist_L"]][:n]
    return SF.FakeRenderer().render(bodies, specs, seed)


def _windows(n_betas=16):
    return [FX.make_window(2.0, seed=0, source="weargait_pd"), FX.make_pose_window(1.0, seed=5, person="p2"),
            FX.make_window(1.5, seed=3, person="p1", sex=0, source="stroke_gait_vancriekinge")] + _synthetic(
        n_betas=n_betas)


# ---------------------------------------------------------------- packing
def test_packing_is_exact_and_each_window_equals_its_own_tokenization():
    wins = _windows()
    mb = CO.collate(wins, gen=0)
    tb = mb.batch.tokens
    counts = [TK.window_tokens(w).n for w in wins]
    pk = S.BucketBatcher(CO.CollateConfig().rows, max_windows=len(wins)).pack(counts)
    assert mb.row_len == pk.row_len == tb.t.shape[1] and mb.n_rows == pk.n_rows == tb.t.shape[0]
    assert mb.useful == sum(counts) and mb.padded == pk.padded
    seg = tb.seg.numpy()
    assert (seg >= -1).all() and ((seg >= 0).sum()) == sum(counts)
    L = tb.t.shape[1]
    for i, w in enumerate(wins):
        rows, pos = np.nonzero(seg == i)
        assert len(set(rows)) == 1 and len(pos) == counts[i]
        r, o = pk.placement[i]
        assert rows[0] == r and pos.min() == o and pos.max() == o + counts[i] - 1
        one = TK.tokenize([w])
        sl = slice(o, o + counts[i])
        assert torch.equal(tb.t[r, sl], one.t[0]) and torch.equal(tb.ttype[r, sl], one.ttype[0])
        assert torch.equal(tb.kind[r, sl], one.kind[0])
        assert torch.equal(tb.lat_idx[i][tb.lat_idx[i] >= 0] - (r * L + o), one.lat_idx[0][one.lat_idx[0] >= 0])
        assert int(tb.subj_idx[i]) - (r * L + o) == int(one.subj_idx[0])
        for name, si in tb.stems.items():
            a = (si.row == r) & (si.pos >= o) & (si.pos < o + counts[i])
            b = one.stems[name]
            ia, ib = torch.argsort(si.pos[a]), torch.argsort(b.pos)
            assert torch.equal(si.pos[a][ia] - o, b.pos[ib])
            for f in ("vals", "tau", "quad", "smask", "nyq", "site"):
                assert torch.equal(getattr(si, f)[a][ia], getattr(b, f)[ib]), (name, f)
        nw = tb.nuis_win == i
        assert torch.equal(tb.nuis_desc[nw], one.nuis_desc) and bool((tb.nuis_row[nw] == r).all())
        assert torch.equal(tb.nuis_pos[nw] - o, one.nuis_pos)


def test_a_given_bucket_is_used_and_a_bucket_too_small_refused():
    wins = _windows()
    assert CO.collate(wins, bucket=1536, gen=0).row_len == 1536
    with pytest.raises(ValueError):
        CO.collate(wins, bucket=64, gen=0)


# ---------------------------------------------------------------- knots and points
def _support_keys(p, lengths, T, rate=100.0):
    L = lengths[p.w]
    k = torch.cat([support(p.t.float(), L, rate), support(p.t.double(), L, rate)], 1)
    return set((p.w[:, None] * T + k).reshape(-1).tolist())


def test_knots_cover_every_point_support_and_supervise_truth_windows_only():
    wins = _windows()
    mb = CO.collate(wins, gen=1)
    b = mb.batch
    T = b.T
    keys = set((b.knots[0] * T + b.knots[1]).tolist())
    sup = set()
    for m, p in b.points.items():
        s = _support_keys(p, b.lengths, T)
        assert s <= keys, m
        sup |= s
    truth = [i for i, w in enumerate(wins) if w.body is not None]
    assert truth and mb.supervision_knots == 64 * len(truth)
    extra = keys - sup
    assert {k // T for k in extra} <= set(truth)
    for i in truth:
        own = {k for k in extra if k // T == i}
        assert 0 < len(own) <= 64 and all(k % T < int(b.lengths[i]) for k in own)
    assert mb.knots == len(keys) and mb.points == sum(int(p.w.numel()) for p in b.points.values())


def _stream_sizes(wins):
    out = {}
    for i, w in enumerate(wins):
        for m in M.MODALITIES:
            s = CO._stream(w, m, i)
            if s is not None:
                out[(i, m)] = len(s.t)
    return out


def test_point_budget_drops_segments_but_never_a_stream_windows_last():
    wins = _windows()
    sizes = _stream_sizes(wins)
    full = CO.collate(wins, gen=2)
    assert full.segments_dropped == 0
    cfg = replace(CO.CollateConfig(), max_points=16 * len(sizes) + 20)
    mb = CO.collate(wins, cfg=cfg, gen=2)
    assert mb.segments_dropped > 0 and mb.points <= cfg.max_points
    for m, p in mb.batch.points.items():
        for i in torch.unique(p.w).tolist():
            sel = p.w == i
            n = int(sel.sum())
            assert n >= 1
            wt = p.weight[sel]
            assert torch.allclose(wt, wt[0].expand_as(wt)) and float(wt.sum()) == pytest.approx(sizes[(i, m)], rel=1e-5)
    got = {(int(i), m) for m, p in mb.batch.points.items() for i in torch.unique(p.w).tolist()}
    assert got == set(sizes)
    with pytest.raises(ValueError):
        CO.collate(wins, cfg=replace(CO.CollateConfig(), max_points=len(sizes) * 16 - 1), gen=2)


def test_knot_budget_drops_segments_and_supervision_knots():
    wins = _windows()
    full = CO.collate(wins, gen=3)
    assert full.grid_knots == int(grid_of(full.batch.lengths).w.numel()) > 0
    cfg = replace(CO.CollateConfig(), max_knots=full.grid_knots + full.knots // 2)
    mb = CO.collate(wins, cfg=cfg, gen=3)
    b = mb.batch
    assert mb.knots + mb.grid_knots <= cfg.max_knots and mb.segments_dropped > 0
    keys = set((b.knots[0] * b.T + b.knots[1]).tolist())
    for p in b.points.values():
        assert _support_keys(p, b.lengths, b.T) <= keys
    with pytest.raises(ValueError):
        CO.collate(wins, cfg=replace(CO.CollateConfig(), max_knots=10), gen=3)


def test_the_knot_budget_counts_the_root_grid():
    """150 windows of 10 s with a body truth (lower-back IMU): at the 32,768-knot cap the root grid (101 points per
    window) takes its share first, the supports keep every point, and the supervision knots share what is left, so
    supports plus supervision knots plus grid points stay within max_knots."""
    bs = SF.FakeBodyStore(persons=20, takes=8, knots=(1100, 1300))
    lay = LY.load_layouts()["lower_back"]
    n = 150
    bodies = bs.windows(list(range(n)), [0] * n, win_s=10.0)
    wins = SF.FakeRenderer().render(bodies, [lay] * n, 7)
    cfg = CO.CollateConfig()
    mb = CO.collate(wins, cfg=cfg, gen=7)
    assert cfg.max_knots == 32768 and mb.grid_knots == n * 101
    assert mb.knots + mb.grid_knots <= cfg.max_knots
    assert 0 < mb.supervision_knots < 64 * n                      # the supervision knots were cut to fit
    b = mb.batch
    keys = set((b.knots[0] * b.T + b.knots[1]).tolist())
    for p in b.points.values():
        assert _support_keys(p, b.lengths, b.T) <= keys


def test_short_streams_are_taken_whole_with_unit_weights():
    w = FX.make_pose_window(0.5, seed=5, person="p2")              # 50 samples: at most 4 segments of 16
    mb = CO.collate([w], gen=0)
    p = mb.batch.points["pose3d"]
    assert p.w.numel() == 50 and torch.all(p.weight == 1.0)


# ---------------------------------------------------------------- the encoder input
def test_the_encoder_input_carries_no_covariate():
    names = {f.name for f in fields(TK.TokenBatch)} | {f.name for f in fields(TK.StemInput)}
    for bad in ("sex", "age", "age_band", "task", "cov", "source", "source_id", "person", "person_id", "key",
                "label", "synthetic", "truth", "gender", "body"):
        assert bad not in names
    wins = _windows()
    base = CO.collate(wins, gen=4).batch.tokens
    changed = [replace(w, cov={"sex": 2 - w.cov["sex"], "age_band": 3, "task": (w.cov["task"] + 1) % 5},
                       person_id=w.person_id + "x", key=w.key + "y",
                       source="gait120" if w.body is None else w.source, synthetic=w.body is not None)
               for w in wins]
    other = CO.collate(changed, gen=4).batch.tokens
    for f in fields(TK.TokenBatch):
        a, b = getattr(base, f.name), getattr(other, f.name)
        if f.name == "stems":
            for k in a:
                for g in fields(TK.StemInput):
                    assert torch.equal(getattr(a[k], g.name), getattr(b[k], g.name)), (k, g.name)
        else:
            assert torch.equal(a, b), f.name


# ---------------------------------------------------------------- refusals
def test_cody_windows_are_refused_and_the_guard_runs():
    wins = _windows()
    # by prefix and by the CODY namespaces of reports/manifest_tiers/cody_denylist.json, without a guard
    for pid in ("cody_1:P01", "Cody_3:x", "adult:P01", "ADULT:P7", "pedia:3", "ext_ds:q", " cody_external:z",
                "cody_canary:mdfm-v1"):
        with pytest.raises(Refused):
            CO.collate(wins[:1] + [replace(wins[1], person_id=pid)], gen=0)
    with pytest.raises(Refused):
        CO.collate([replace(wins[0], source="cody_2")], gen=0)
    # an evaluation stage passes allow_eval (the refusal test's own use of the flag)
    ev = CO.collate(wins[:1] + [replace(wins[1], person_id="adult:P01")], gen=0, allow_eval=True)
    assert ev.batch.n_windows == 2
    seen = []
    CO.collate(wins, gen=0, guard=lambda ws: seen.append(len(ws)))
    assert seen == [len(wins)]

    def refuse(ws):
        raise Refused("guard")
    with pytest.raises(Refused):
        CO.collate(wins, gen=0, guard=refuse)


# ---------------------------------------------------------------- with the model
@needs_ma
def test_a_mixed_micro_step_runs_through_the_model_and_the_losses():
    from mdfm.train import losses as LS
    wins = _windows(n_betas=6)                 # the open model's shape vector (plan decision P10)
    mb = CO.collate(wins, gen=5)
    b, tg = mb.batch, mb.targets
    has = np.array([w.body is not None for w in wins])
    assert b.truth is not None and b.truth.rot6d.shape[0] == len(wins)
    assert torch.equal(tg.has_truth, torch.from_numpy(has))
    eye = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    assert torch.equal(b.truth.rot6d[~torch.from_numpy(has)], eye.expand_as(b.truth.rot6d[~torch.from_numpy(has)]))
    torch.manual_seed(0)
    model = M.MFM(M.OPEN_TINY)
    post = model.encode(b)
    body, pred = LS.forward(model, b, post, generator=torch.Generator().manual_seed(1))
    out = LS.stage1_losses(model, b, post, body, pred, "B", targets=tg)
    out["total"].backward()
    assert torch.isfinite(out["total"])
    for t in ("sup_rot", "sup_pos", "sup_root", "sup_deriv", "sup_contact", "sup_beta"):
        v = out[t].detach()
        assert float(v[~torch.from_numpy(has)].abs().max()) == 0.0, t
        on = v[torch.from_numpy(has)]
        assert bool(torch.isfinite(on).all()) and float(on.abs().sum()) > 0, t
