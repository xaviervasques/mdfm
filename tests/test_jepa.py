"""Tests of the JEPA auxiliary loss (mdfm/model/jepa.py, its loop part in mdfm/train/loop.py; task J2a;
docs/proposals/JEPA_EXPLORATION_DRAFT.md, section 2), on the CPU with the tiny model, hand-made windows
(tests/model_fixture.py) and the fake stores of tests/sampler_fixture.py (no record opened).

- Masks (2.3): every eligible window of 14 to 40 patches masks 15 to 30 percent of its patches in 1 to 4
  non-overlapping blocks of 4 to 8 patches; a 14-patch window one block of 4; on 40 patches the mean share and the
  block counts of the proposal's Monte Carlo ([J1, E]); the draws follow the micro-step seed and leave the torch
  generator untouched; masks fall on real windows of at least 14 patches only, never on pose3d windows (2.2).
- Tokens (2.3): a masked patch hides its latent token and every measurement token of the patch, never the
  subject or a nuisance token.
- Context pass (2.4): the outputs at the kept positions equal those of the window with the masked tokens
  deleted; perturbing samples deeper than half a patch inside a block leaves them unchanged, while the edge zone
  and a kept patch reach them (the accepted edge leak, and the test's sensitivity); the pose3d heading leak exists
  when pose3d windows are admitted and the default rule gives such a window no JEPA term; recomputation gives the
  values and gradients of the plain pass, which equals Encoder.forward bit for bit. The same on JEPA.forward_pass,
  the code the micro-step runs: perturbing the samples only masked tokens read leaves every prediction unchanged
  bit for bit and moves the targets; its context mask, the predictor's kept and query positions and the order of
  predictions, targets and windows are checked against an independent derivation.
- Predictor (2.6): 3,422,720 parameters at 4 x 256 on the 512 encoder, output layer not zero; target (2.5):
  no gradient, the EMA formula and the cosine decay schedule, sync; gradients reach the encoder, the predictor
  and the tokenizer, never the decoder, the prior or the heads.
- Defaults unchanged: a micro-step without the jepa argument, with JEPA attached but not asked, and in phase A
  with it asked gives the same losses and gradients bit for bit; a run whose config has the section absent and
  one whose section is disabled with other values train identically.
- Training: a tiny CPU run with JEPA on lowers the JEPA loss and stays finite; the micro-step's gradient is the
  plain one plus the JEPA one, at a weight where the two are comparable, and g_J and g_R are the norms of the JEPA
  part and of the plain part of the encoder gradient (also on hand-made gradients); a Trainer run in phases A and
  B logs the jepa fields and the 'jepa_grad' events,
  its target follows the EMA, and the collapse alarm reads the log.
- Checkpoints: a JEPA run resumed from its checkpoints reproduces the uninterrupted run (target, predictor and
  references saved); a checkpoint without JEPA state loads into a JEPA model (target = the loaded tokenizer and
  encoder) and its optimizer state through loop.load_optimizer_state; a JEPA checkpoint's model weights load into
  a model without JEPA; a partial JEPA state is refused.
"""
import copy
import json
import math
import os
from dataclasses import replace

import numpy as np
import pytest
import torch

from mdfm import paths
from mdfm.body.frames import C15_LEFT_HIP, C15_RIGHT_HIP
from mdfm.data import canonical as C
from mdfm.data import collate as CO
from mdfm.data import sampler as S
from mdfm.data import windows as W
from mdfm.model import encoder as E
from mdfm.model import jepa as JP
from mdfm.model import masks as MK
from mdfm.model import mfm as M
from mdfm.model import tokenize as TK
from mdfm.train import checkpoint as CK
from mdfm.train import config as CF
from mdfm.train import loop as LP
from mdfm.train import losses as LS

import model_fixture as MF
import sampler_fixture as SF

HAVE_MANIFEST = os.path.exists(C.manifest_path())
HAVE_MA = os.path.exists(paths.smplh_model("neutral"))
needs_ma = pytest.mark.skipif(not HAVE_MA, reason="SMPL+H model not found")
needs_all = pytest.mark.skipif(not (HAVE_MANIFEST and HAVE_MA), reason="tiers records file or SMPL+H model not found")
CPU = torch.device("cpu")
RULE = JP.MaskRule()
TINY_JEPA = {"width": 32, "depth": 1, "heads": 2}


@pytest.fixture
def one_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def real_imu(duration, seed=0, person="p0", source="weargait_pd"):
    return W.Window(source, person, f"imu{seed}", False, 0.0, float(duration), [MF.imu_stream(duration, seed=seed)],
                    {"sex": 1, "age_band": W.AGE_UNKNOWN, "task": 0})


def real_pose3d(duration, seed=0, person="p1"):
    return MF.make_pose_window(duration, seed=seed, person=person, source="gait120")


class Micro:
    """A collate.MicroBatch stand-in for micro_step: batch, targets, token counts."""

    def __init__(self, wins):
        self.batch = M.batch_from_windows(wins, points_per_stream=32, gen=0)
        self.targets = LS.targets_from_windows(wins)
        self.useful = self.padded = self.row_len = int(self.batch.tokens.t.numel())


def mixed_windows():
    return [real_imu(4.0, 0, "a"), real_imu(6.0, 1, "b"), real_imu(10.0, 2, "c"), MF.make_window(2.0, seed=3)]


def tiny_model(seed=0, jepa=True):
    torch.manual_seed(seed)
    model = M.MFM(M.OPEN_TINY)
    if jepa:
        model.attach_jepa(**TINY_JEPA)
    return model


# ---------------------------------------------------------------- masks
def test_block_masks_follow_the_rule():
    rng = np.random.default_rng(1)
    for P in range(14, 41):
        for _ in range(200):
            blocks = JP.draw_blocks(P, rng, RULE)
            m = np.zeros(P, bool)
            for a, L in blocks:
                assert 4 <= L <= 8 and 0 <= a and a + L <= P and not m[a:a + L].any()
                m[a:a + L] = True
            assert 1 <= len(blocks) <= 4
            assert 0.15 - 1e-9 <= m.mean() <= 0.30 + 1e-9, (P, blocks)
    for _ in range(50):
        assert [L for _, L in JP.draw_blocks(14, rng, RULE)] == [4]          # 3.25 to 3.5 s: one block of 1.0 s
    assert JP.draw_blocks(13, rng, replace(RULE, min_patches=1)) == []      # budget floor(3.9) = 3 under 4
    assert not JP.block_mask(10, rng, RULE).any()


def test_the_mask_rule_reproduces_the_proposal_on_10_s_windows():
    """[J1, E]: P = 40, masked share mean 0.258 (0.150 to 0.300), 1, 2 or 3 blocks in 0.172, 0.806, 0.022 of the
    windows (20,000 draws there; 20,000 here with another generator)."""
    rng = np.random.default_rng(20261005)
    n = 20000
    share, counts = np.zeros(n), np.zeros(n, int)
    for i in range(n):
        b = JP.draw_blocks(40, rng, RULE)
        share[i], counts[i] = sum(L for _, L in b) / 40, len(b)
    assert share.mean() == pytest.approx(0.258, abs=0.004) and share.min() >= 0.15 and share.max() <= 0.30
    for k, p in ((1, 0.172), (2, 0.806), (3, 0.022)):
        assert np.mean(counts == k) == pytest.approx(p, abs=0.012), k
    assert set(np.unique(counts)) <= {1, 2, 3}


def test_masks_follow_the_seed_and_leave_the_torch_generator_alone():
    n_p = np.array([16, 40, 6, 20])
    elig = np.array([True, True, False, True])
    state = torch.get_rng_state()
    a, b = JP.draw_masks(n_p, elig, 7, RULE), JP.draw_masks(n_p, elig, 7, RULE)
    assert torch.equal(torch.get_rng_state(), state)
    assert np.array_equal(a, b) and a.shape == (4, 40)
    assert not np.array_equal(a, JP.draw_masks(n_p, elig, 8, RULE))
    assert not a[2].any() and not a[0, 16:].any() and not a[3, 20:].any()
    assert all(0.15 <= a[w, :n_p[w]].mean() <= 0.30 for w in (0, 1, 3))


def test_eligible_windows_are_real_long_and_not_pose3d():
    wins = [real_imu(4.0, 0, "a"), real_imu(3.0, 1, "b"), MF.make_window(4.0, seed=2), real_pose3d(4.0),
            replace(real_imu(4.0, 3, "c"), source="synthetic", synthetic=True)]
    tb = TK.tokenize(wins)
    syn = torch.tensor([w.synthetic for w in wins])
    assert tb.n_patches.tolist() == [16, 12, 16, 16, 16]
    assert JP.pose3d_windows(tb).tolist() == [False, False, True, True, False]
    assert JP.eligible_windows(tb, syn, RULE).tolist() == [True, False, False, False, False]
    assert JP.eligible_windows(tb, syn, replace(RULE, real_only=False)).tolist() == [True, False, False, False, True]
    assert JP.eligible_windows(tb, syn, replace(RULE, pose3d=True)).tolist() == [True, False, False, True, False]
    assert JP.eligible_windows(tb, syn, replace(RULE, min_patches=12)).tolist() == [True, True, False, False, False]


@needs_all
def test_masks_fall_on_the_real_windows_of_a_phase_b_micro_step(tmp_path):
    store = SF.build_fake_store(tmp_path / "store")
    cfg = jepa_config(enabled=True)
    sm = S.MixtureSampler(SF.FakeBodyStore(n_betas=6), store, SF.FakeRenderer(), "B", 3, cfg.mixture)
    seen = 0
    for _ in range(3):
        st = sm.next()
        mb = CO.collate(st.windows, cfg=CO.collate_config(cfg), gen=st.seed)
        tb = mb.batch.tokens
        syn = LS.is_synthetic(mb.batch)
        elig = JP.eligible_windows(tb, syn, RULE)
        pm = JP.draw_masks(tb.n_patches, elig, st.seed, RULE)
        for w in range(tb.n_windows):
            P = int(tb.n_patches[w])
            if elig[w]:
                assert not bool(syn[w]) and P >= 14 and 0.15 <= pm[w, :P].mean() <= 0.30
                seen += 1
            else:
                assert not pm[w].any()
        assert bool(syn.any())
    assert seen > 0


# ---------------------------------------------------------------- tokens and the context pass
def test_a_masked_patch_hides_its_latent_and_measurement_tokens():
    wins = [real_imu(4.0, 0, "a"), real_imu(5.0, 1, "b")]
    tb = TK.tokenize(wins, row_len=1000)
    pm = np.zeros((2, 20), bool)
    pm[0, 4:8] = True
    hid = JP.token_mask(tb, pm)
    seg, kind = tb.seg, tb.kind
    p = JP.token_patch(tb)
    assert not hid[seg == 1].any()
    w0 = seg == 0
    want = w0 & ((kind == TK.LATENT) | (kind == TK.MEASUREMENT)) & (p >= 4) & (p < 8)
    assert torch.equal(hid, want)
    # 3 sites with acc and gyro: one latent and 6 measurement tokens per patch
    assert int((hid & (kind == TK.LATENT)).sum()) == 4 and int((hid & (kind == TK.MEASUREMENT)).sum()) == 24
    assert not hid[(kind == TK.SUBJECT) | (kind == TK.NUISANCE)].any()


def _context(model, tb, pm, x=None):
    hid = JP.token_mask(tb, pm)
    x = model.tokenizer(tb) if x is None else x
    return JP.run_encoder(model.encoder, x, tb.t, JP.context_mask(tb.seg, tb.ttype, hid)), hid


def test_the_context_pass_equals_the_window_with_the_masked_tokens_deleted():
    torch.manual_seed(0)
    model = M.MFM(replace(M.TINY, skeleton=False)).eval()
    tb = TK.tokenize([real_imu(6.0, 0, "a")])
    pm = np.zeros((1, 24), bool)
    pm[0, 5:10] = pm[0, 15:19] = True
    with torch.no_grad():
        x = model.tokenizer(tb)
        h, hid = _context(model, tb, pm, x)
        keep = ~hid[0]
        m = MK.build_mask(tb.seg[:, keep], tb.ttype[:, keep])
        h_del = model.encoder(x[:, keep], tb.t[:, keep], m)
    assert int(hid.sum()) > 0
    assert torch.allclose(h[0, keep], h_del[0], atol=1e-5, rtol=1e-5)


def _block_window(seed=0, duration=4.0):
    """A real IMU window and a mask of one block of patches 5 to 9 (1.25 to 2.25 s)."""
    pm = np.zeros((1, 16), bool)
    pm[0, 5:9] = True
    return real_imu(duration, seed, "a"), pm


def _perturbed(win, lo, hi, scale=5.0):
    s = win.streams[0]
    return _perturbed_at(win, (s.t >= lo) & (s.t < hi), scale)


def _perturbed_at(win, sel, scale=5.0):
    """The window with the acc and gyro channels of its samples sel (T,) bool perturbed."""
    s = win.streams[0]
    v = s.values.copy()
    v[sel, :, :6] += scale * np.random.default_rng(0).standard_normal((int(sel.sum()), v.shape[1], 6))
    return replace(win, streams=[replace(s, values=v.astype(np.float32))])


def _deep(t, patches):
    """(T,) bool: the sample times t lying more than half a patch inside a run of the masked patches (P,) bool,
    which only masked tokens read (a token reads the 0.5 s Hann span centred on its patch)."""
    d = np.diff(np.concatenate([[0], np.asarray(patches, int), [0]]))
    sel = np.zeros(len(t), bool)
    for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
        sel |= (t >= a * TK.PATCH_S + TK.PATCH_S / 2) & (t < b * TK.PATCH_S - TK.PATCH_S / 2)
    return sel


def test_the_context_pass_never_attends_to_a_masked_patch():
    """Samples farther than half a patch (0.125 s) inside the block [1.25, 2.25) s are read by masked tokens only:
    changing them leaves every kept output unchanged. The edge zone (the accepted leak of the 0.5 s Hann span) and
    a kept patch do reach the kept outputs."""
    torch.manual_seed(0)
    model = M.MFM(replace(M.TINY, skeleton=False)).eval()
    win, pm = _block_window()
    with torch.no_grad():
        h0, hid = _context(model, TK.tokenize([win]), pm)
        keep = ~hid[0] & (TK.tokenize([win]).seg[0] >= 0)
        deep, _ = _context(model, TK.tokenize([_perturbed(win, 1.25 + 0.125, 2.25 - 0.125)]), pm)
        edge, _ = _context(model, TK.tokenize([_perturbed(win, 1.25, 1.25 + 0.1)]), pm)
        kept, _ = _context(model, TK.tokenize([_perturbed(win, 3.0, 3.25)]), pm)
    assert torch.equal(deep[0, keep], h0[0, keep])
    assert not torch.equal(deep[0, hid[0]], h0[0, hid[0]])                  # the masked tokens did change
    assert (edge[0, keep] - h0[0, keep]).abs().max() > 1e-6
    assert (kept[0, keep] - h0[0, keep]).abs().max() > 1e-4


def test_the_training_pass_lets_no_masked_sample_reach_a_prediction(monkeypatch):
    """JEPA.forward_pass itself, the code the micro-step runs (the tests above check its helpers): with the masks
    it draws (seed 5) on a 10 s and a 6 s IMU window, perturbing the samples that only masked tokens read leaves
    every prediction unchanged bit for bit while the target vectors of the window move. The masks the pass hands
    on are checked directly: the context mask lets no query but the token itself see a hidden key; the predictor
    reads no hidden token's context output (its keys hold no hidden measurement token, its queries are exactly
    the hidden latent tokens); prediction k, target k and window k refer to the same masked patch."""
    torch.manual_seed(0)
    model = M.MFM(replace(M.TINY, skeleton=False)).eval()
    jm = JP.JEPA(model.tokenizer, model.encoder, 32, 1, 2)
    syn = torch.zeros(2, dtype=torch.bool)
    seen = {}
    run = JP.run_encoder

    def run_spy(encoder, x, t, mask, recompute=False):
        seen["context_mask"] = mask
        return run(encoder, x, t, mask, recompute=recompute)
    monkeypatch.setattr(JP, "run_encoder", run_spy)
    jm.predictor.register_forward_hook(lambda mod, args, out: seen.update(pred_args=args, y=out))

    def forward(wins):
        tb = TK.tokenize(wins)
        with torch.no_grad():
            f = jm.forward_pass(model.encoder, tb, model.tokenizer(tb), syn, seed=5, rule=RULE, grad=False)
        return tb, f, dict(seen)

    wins = [real_imu(10.0, 0, "a"), real_imu(6.0, 1, "b")]
    tb, f0, s0 = forward(wins)
    assert f0.n_masked == int(f0.patches.sum()) > 0 and f0.patches.any(1).tolist() == [True, True]
    deep = _deep(wins[0].streams[0].t, f0.patches[0])
    assert deep.sum() > 0
    _, f1, _ = forward([_perturbed_at(wins[0], deep), wins[1]])
    assert np.array_equal(f1.patches, f0.patches) and torch.equal(f1.window, f0.window)
    assert torch.equal(f1.pred, f0.pred)                                       # no masked sample reaches it
    w0 = f0.window == 0
    assert not torch.equal(f1.target[w0], f0.target[w0])                      # the target reads them
    assert torch.equal(f1.target[~w0], f0.target[~w0])
    # the masks of the pass, against an independent derivation
    hidden = JP.token_mask(tb, f0.patches)
    rows = torch.nonzero(((tb.seg >= 0) & torch.as_tensor(f0.patches.any(1))[tb.seg.clamp_min(0)]).any(1))[:, 0]
    assert torch.equal(f0.rows, rows) and torch.equal(f0.hidden, hidden)
    hid, kind, seg = hidden[rows], tb.kind[rows], tb.seg[rows]
    L = seg.shape[1]
    others = ~torch.eye(L, dtype=torch.bool)
    assert not (s0["context_mask"][:, 0] & others & hid[:, None, :]).any()
    _, keep, query, _, pmask = s0["pred_args"]
    assert not (keep & hid).any() and torch.equal(query, hid & (kind == TK.LATENT) & (seg >= 0))
    assert not (pmask[:, 0] & others & (hid & (kind == TK.MEASUREMENT))[:, None, :]).any()
    q_flat = torch.nonzero(query.reshape(-1))[:, 0]
    y = s0["y"]
    assert torch.equal(f0.pred, y.reshape(-1, y.shape[-1])[q_flat].float())
    assert torch.equal(f0.window, seg.reshape(-1)[q_flat])
    with torch.no_grad():
        assert torch.equal(f0.target, jm.target_vectors(JP.select_rows(tb, rows), q_flat))
    patch = JP.token_patch(tb)[rows].reshape(-1)[q_flat]
    assert all(f0.patches[w, p] for w, p in zip(f0.window.tolist(), patch.tolist()))
    assert len(set(zip(f0.window.tolist(), patch.tolist()))) == f0.n_masked


def test_the_pose3d_heading_leak_and_its_remedy():
    """A pose3d window whose heading sample (the one nearest d / 2 = 2.0 s, patch 8) lies more than half a patch
    inside a block: turning the hips inside the block changes the kept pose3d tokens (the leak, with pose3d windows
    admitted); under the default rule the window carries no JEPA term."""
    torch.manual_seed(0)
    model = M.MFM(replace(M.TINY, skeleton=False)).eval()
    win = real_pose3d(4.0)
    tb = TK.tokenize([win])
    pm = np.zeros((1, 16), bool)
    pm[0, 6:11] = True                                                        # [1.5, 2.75) s holds 2.0 s deeply
    s = win.streams[0]
    v = s.values.copy()
    sel = (s.t >= 1.5 + 0.125) & (s.t < 2.75 - 0.125)
    hips = v[sel][:, [C15_LEFT_HIP, C15_RIGHT_HIP]]
    v[np.ix_(sel, [C15_LEFT_HIP, C15_RIGHT_HIP], [0, 2])] = hips[..., [2, 0]] * np.array([1.0, -1.0])   # turn 90 deg
    turned = replace(win, streams=[replace(s, values=v)])
    with torch.no_grad():
        h0, hid = _context(model, tb, pm)
        h1, _ = _context(model, TK.tokenize([turned]), pm)
    keep = ~hid[0] & (tb.kind[0] == TK.MEASUREMENT)
    assert int(keep.sum()) > 0 and (h1[0, keep] - h0[0, keep]).abs().max() > 1e-3     # the leak
    syn = torch.zeros(1, dtype=torch.bool)
    assert JP.eligible_windows(tb, syn, replace(RULE, pose3d=True)).tolist() == [True]
    assert JP.eligible_windows(tb, syn, RULE).tolist() == [False]
    with torch.no_grad():
        jm = JP.JEPA(model.tokenizer, model.encoder, 32, 1, 2)
        f = jm.forward_pass(model.encoder, tb, model.tokenizer(tb), syn, seed=3, rule=RULE, grad=False)
    assert f.n_masked == 0 and f.rows is None and not f.patches.any()


def test_recomputation_gives_the_same_values_and_gradients(one_thread):
    torch.manual_seed(0)
    enc = E.Encoder(32, 2, 4)
    tb = TK.tokenize([real_imu(4.0, 0, "a"), real_imu(5.0, 1, "b")], row_len=900)
    pm = JP.draw_masks(tb.n_patches, [True, True], 5, RULE)
    mask = JP.context_mask(tb.seg, tb.ttype, JP.token_mask(tb, pm))
    x0 = torch.randn(*tb.t.shape, 32)
    with torch.no_grad():
        assert torch.equal(JP.run_encoder(enc, x0, tb.t, mask, recompute=False), enc(x0, tb.t, mask))
    out = []
    for rc in (False, True):
        enc.zero_grad(set_to_none=True)
        x = x0.clone().requires_grad_(True)
        y = JP.run_encoder(enc, x, tb.t, mask, recompute=rc)
        (y * torch.linspace(-1, 1, 32)).sum().backward()
        out.append((y.detach(), x.grad.clone(), [p.grad.clone() for p in enc.parameters()]))
    assert torch.equal(out[0][0], out[1][0])
    assert torch.allclose(out[0][1], out[1][1], atol=1e-6, rtol=1e-5)
    assert all(torch.allclose(a, b, atol=1e-6, rtol=1e-5) for a, b in zip(out[0][2], out[1][2]))


def test_select_rows_keeps_the_tokens_of_the_rows():
    torch.manual_seed(0)
    tok = TK.Tokenizer(32, 64)
    wins = [real_imu(4.0, 0, "a"), MF.make_window(2.0, seed=1), real_imu(5.0, 2, "b")]
    tb = TK.tokenize(wins)
    sub = JP.select_rows(tb, torch.tensor([0, 2]))
    with torch.no_grad():
        assert torch.allclose(tok(sub), tok(tb)[[0, 2]], atol=1e-6)
    assert torch.equal(sub.mask(), tb.mask()[[0, 2]])
    L = tb.t.shape[1]
    assert sub.lat_idx[1].tolist() == [-1] * tb.lat_idx.shape[1] and int(sub.subj_idx[1]) == -1
    assert int(sub.subj_idx[2]) == int(tb.subj_idx[2]) - L and int(sub.subj_idx[0]) == int(tb.subj_idx[0])


# ---------------------------------------------------------------- predictor and target
def test_the_predictor_size_and_initialization():
    pred = JP.Predictor(512, 256, 4, 4)
    assert sum(p.numel() for p in pred.parameters()) == JP.PREDICTOR_PARAMETERS == 3_422_720
    assert float(pred.out.weight.detach().abs().sum()) > 0 and float(pred.mask_token.detach().abs().sum()) > 0


def test_the_target_gets_no_gradient_and_follows_the_ema():
    torch.manual_seed(0)
    tok, enc = TK.Tokenizer(32, 64), E.Encoder(32, 2, 4)
    jm = JP.JEPA(tok, enc, 16, 1, 2)
    assert all(not p.requires_grad for p in jm.target_parameters())
    online = list(tok.parameters()) + list(enc.parameters())
    assert all(torch.equal(a, b) for a, b in zip(jm.target_parameters(), online))
    assert not jm.is_ready() and jm.references() == (None, None)
    with torch.no_grad():
        for p in list(tok.parameters()) + list(enc.parameters()):
            p.add_(1.0)
    before = [p.clone() for p in jm.target_parameters()]
    jm.update_target(tok, enc, 0.9)
    for b, t, o in zip(before, jm.target_parameters(), list(tok.parameters()) + list(enc.parameters())):
        assert torch.allclose(t, 0.9 * b + 0.1 * o, atol=1e-6)
    jm.sync(tok, enc)
    assert jm.is_ready() and all(torch.equal(a, b) for a, b in zip(jm.target_parameters(),
                                                                     list(tok.parameters()) + list(enc.parameters())))
    assert JP.ema_decay(0, 32044) == pytest.approx(0.996) and JP.ema_decay(32044, 32044) == 1.0
    assert JP.ema_decay(16022, 32044) == pytest.approx(0.998)
    ms = [JP.ema_decay(s, 100) for s in range(101)]
    assert all(a <= b for a, b in zip(ms, ms[1:]))
    assert jm.set_references(0.5, 0.25) and jm.references() == (0.5, 0.25) and not jm.set_references(1.0, 1.0)
    assert JP.spread(torch.ones(1, 4)) is None and JP.spread(torch.tensor([[0.0, 1.0], [2.0, 1.0]])) == \
        pytest.approx(math.sqrt(2) / 2)


@needs_ma
def test_the_jepa_gradient_reaches_the_encoder_predictor_and_tokenizer_only():
    model = tiny_model()
    mb = Micro(mixed_windows())
    tb = mb.batch.tokens
    x = model.tokenizer(tb)
    f = model.jepa.forward_pass(model.encoder, tb, x, LS.is_synthetic(mb.batch), seed=4, rule=RULE)
    assert f.n_masked > 0
    LS.jepa_per_window(f.pred, f.target, f.window, tb.n_windows).sum().backward()
    torch.autograd.backward([x[f.rows]], [f.x_in.grad])
    got = lambda mod: any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in mod.parameters())  # noqa: E731
    assert got(model.encoder) and got(model.jepa.predictor) and got(model.tokenizer)
    for mod in (model.decoder, model.prior, model.latent_head, model.shape_head, model.heads, model.shape_prior,
                model.force_head, model.emg_decoder, model.source_offsets):
        assert all(p.grad is None for p in mod.parameters())
    assert all(p.grad is None for p in model.jepa.target_parameters())


# ---------------------------------------------------------------- defaults unchanged
def _grads(model, names=None):
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
            and (names is None or n in names)}


def _step(model, mb, phase, **kw):
    """micro_step with the global generator seeded first: the motion prior's condition dropout draws from it."""
    torch.manual_seed(123)
    return LP.micro_step(model, mb, phase, device=CPU, seed=9, **kw)


@needs_ma
def test_defaults_are_bitwise_unchanged_on_a_fixed_batch(one_thread):
    mb = Micro(mixed_windows())
    plain = tiny_model(jepa=False)
    attached = copy.deepcopy(plain)
    attached.attach_jepa(**TINY_JEPA)
    ref = _step(plain, mb, "B")
    g_ref = _grads(plain)
    same = _step(attached, mb, "B")                                            # attached, not asked
    assert same.sums == ref.sums and same.jepa is None
    g = _grads(attached)
    assert set(g) == set(g_ref) and all(torch.equal(g[k], g_ref[k]) for k in g_ref)
    for model in (plain, attached):
        model.zero_grad(set_to_none=True)
    a_ref = _step(plain, mb, "A")
    a_jp = _step(attached, mb, "A", jepa=LP.JepaArgs(RULE, 1.0))              # phase A: no term
    assert a_jp.sums == a_ref.sums and a_jp.jepa is None
    g, g_ref = _grads(attached), _grads(plain)
    assert set(g) == set(g_ref) and all(torch.equal(g[k], g_ref[k]) for k in g_ref)


@needs_ma
def test_the_jepa_part_leaves_the_global_generator_alone(tmp_path):
    mb = Micro(mixed_windows())
    model = tiny_model()
    tb = mb.batch.tokens
    state = torch.get_rng_state()
    f = model.jepa.forward_pass(model.encoder, tb, model.tokenizer(tb), LS.is_synthetic(mb.batch), seed=4, rule=RULE)
    LS.jepa_per_window(f.pred, f.target, f.window, tb.n_windows).sum().backward()
    assert f.n_masked > 0 and torch.equal(torch.get_rng_state(), state)
    cfg = jepa_config()
    states = []
    for i, c in enumerate((cfg, replace(cfg, jepa=CF.JepaSection()))):
        tr = LP.Trainer(c, SF.FakeBodyStore(n_betas=6), None, SF.FakeRenderer(), CPU, tmp_path / str(i), check_reports=False,
                        echo=None)
        assert (tr.model.jepa is not None) == (i == 0)
        states.append(torch.get_rng_state())
    assert torch.equal(states[0], states[1])


def _norm(grads, names):
    return math.sqrt(sum(float((grads[k].double() ** 2).sum()) for k in names if k in grads))


def _close(v, want, *parts):
    """v equals want to 1e-5 of the largest gradient element among the parts: the float32 sums leave about 1e-4
    absolute on parameters whose gradient elements reach 1e3, whatever the JEPA weight, so an elementwise rtol
    fails where the plain and the JEPA parts nearly cancel."""
    scale = max(float(p.abs().max()) for p in parts)
    return float((v - want).abs().max()) <= 1e-5 + 1e-5 * scale


@needs_ma
def test_the_micro_step_gradient_is_the_plain_one_plus_the_jepa_one(one_thread):
    """At a weight that makes the two parts of the encoder gradient comparable (at weight 1 the JEPA part is about
    1e-4 of the rest on this batch, inside the tolerance): the micro-step's gradient is the plain one plus the
    JEPA one, the list handed in (JepaArgs.grad) receives the JEPA part of the encoder gradient, and
    jepa_grad_norms gives its norm (g_J) and the norm of the plain part (g_R), not of the total."""
    lam = 1e4
    mb = Micro(mixed_windows())
    model = tiny_model()
    n = mb.batch.n_windows
    enc = ["encoder." + k for k, _ in model.encoder.named_parameters()]
    jgrad = [None] * len(enc)
    st = _step(model, mb, "B", jepa=LP.JepaArgs(RULE, lam, stats=True, grad=jgrad))
    g_J, g_R = LP.jepa_grad_norms(model.encoder, jgrad)
    g_all = _grads(model)
    model.zero_grad(set_to_none=True)
    plain = _step(model, mb, "B")
    g_plain = _grads(model)
    model.zero_grad(set_to_none=True)
    tb = mb.batch.tokens
    x = model.tokenizer(tb)
    f = model.jepa.forward_pass(model.encoder, tb, x, LS.is_synthetic(mb.batch), seed=9, rule=RULE)
    term = LS.jepa_per_window(f.pred, f.target, f.window, n)
    (lam * term.sum() / n).backward()
    torch.autograd.backward([x[f.rows]], [f.x_in.grad])
    g_j = _grads(model)
    assert st.jepa["windows"] == 3 and st.jepa["eligible"] == 3
    assert st.sums["per_window"] == pytest.approx(plain.sums["per_window"] + lam * float(term.detach().sum()), rel=1e-6)
    assert st.jepa["loss_sum"] == pytest.approx(float(term.detach().sum()), rel=1e-6)
    for k, v in g_all.items():
        a, b = g_plain.get(k, torch.zeros_like(v)), g_j.get(k, torch.zeros_like(v))
        assert _close(v, a + b, a, b), k
    assert any(k.startswith("jepa.predictor") for k in g_all) and not any(k.startswith("jepa.target") for k in g_all)
    for k, gj in zip(enc, jgrad):
        assert (gj is None) == (k not in g_j), k
        assert gj is None or _close(gj, g_j[k], g_j[k]), k
    assert g_J == pytest.approx(_norm(g_j, enc), rel=1e-5) and g_R == pytest.approx(_norm(g_plain, enc), rel=1e-5)
    assert 0.2 < g_J / g_R < 5 and abs(_norm(g_all, enc) - g_R) > 0.05 * g_R      # the parts are told apart


def test_jepa_grad_norms_splits_the_gradient():
    """g_J the norm of the summed JEPA gradient, g_R the norm of .grad minus it; a parameter without a JEPA part
    counts in g_R whole, one without .grad in neither."""
    enc = torch.nn.Linear(3, 2)
    w_rest, w_jepa = torch.tensor([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]]), torch.tensor([[0.0, 0.0, 1.0], [2.0, 0.0, 2.0]])
    enc.weight.grad = w_rest + w_jepa
    assert LP.jepa_grad_norms(enc, [w_jepa, None]) == (pytest.approx(3.0), pytest.approx(5.0))
    enc.bias.grad = torch.tensor([12.0, 0.0])
    assert LP.jepa_grad_norms(enc, [w_jepa, None]) == (pytest.approx(3.0), pytest.approx(13.0))
    enc.bias.grad = None
    assert LP.jepa_grad_norms(enc, [None, None]) == (pytest.approx(0.0), pytest.approx(math.sqrt(9 + 16 + 1 + 8)))


@needs_ma
def test_a_tiny_cpu_run_with_jepa_lowers_the_jepa_loss():
    mb = Micro(mixed_windows())
    model = tiny_model()
    decay, rest = LP.param_groups(model, 0.05)
    opt = torch.optim.AdamW([decay, rest], lr=1e-3)
    losses = []
    for s in range(25):
        opt.zero_grad(set_to_none=True)
        st = LP.micro_step(model, mb, "B", device=CPU, seed=100, jepa=LP.JepaArgs(RULE, 1.0, stats=True))
        assert st.finite and np.isfinite(st.jepa["std_pred"]) and np.isfinite(st.jepa["std_target"])
        gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], 1.0)
        assert math.isfinite(float(gn))
        opt.step()
        model.jepa.update_target(model.tokenizer, model.encoder, JP.ema_decay(s, 25))
        losses.append(st.jepa["loss_sum"] / st.jepa["windows"])
    first, last = float(np.mean(losses[:5])), float(np.mean(losses[-5:]))
    assert all(np.isfinite(losses)) and last < 0.8 * first, (first, last)


# ---------------------------------------------------------------- the trainer
def jepa_config(enabled=True, steps_a=1, steps_b=4, log_every=2, tokens=2400, **jepa):
    """A checked RunConfig of the tiny model on the fake data with 4 s windows (16 patches, so that the IMU
    windows of the fake real sources carry the JEPA term) and a tiny predictor."""
    mixture = replace(CF.MixtureSection(), tokens_per_micro=tokens, win_s=4.0, layouts=SF.IMU_ONLY,
                      sources=tuple(SF.PLAN), source_cap=0.3)
    total = steps_a + steps_b
    sched = replace(CF.ScheduleSection(), micro_per_step=2, tokens_total=float(total * 2 * tokens),
                    share_a=steps_a / total, lr=1e-3, lr_min=1e-4, warmup_steps=2, rewarmup_steps=2, fused="auto",
                    refine_every=2, refine_steps=2, refine_points=16, checkpoint_every=10_000, log_every=log_every,
                    dev_every=0)
    jp = dict({"enabled": enabled, "pred_width": 32, "pred_depth": 1, "pred_heads": 2}, **jepa)
    cfg = replace(CF.RunConfig(name="tiny_jepa", seed=11, status="test"), model=CF.ModelSection("tiny"),
                  mixture=mixture, collate=replace(CF.CollateSection(), segments=1, supervision_knots=16),
                  schedule=sched, jepa=CF.JepaSection(**jp))
    cfg = SF.open_run(cfg)                     # the open tiny model (the v1 SMPL+H skeleton left, P10)
    assert CF.step_counts(cfg) == (steps_a, steps_b)
    return CF.check(cfg)


@pytest.fixture(scope="module")
def fake_store(tmp_path_factory):
    return SF.build_fake_store(tmp_path_factory.mktemp("jepa_store"))


def trainer(cfg, run_dir, store, **kw):
    kw.setdefault("echo", None)
    return LP.Trainer(cfg, SF.FakeBodyStore(n_betas=6), store, SF.FakeRenderer(), CPU, run_dir, check_reports=False,
                      layouts=None, **kw)


def read_log(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def recorded(tr):
    out = []
    real = tr.optimizer_step

    def step(timed=False):
        res = real(timed)
        out.append((tr.sched.in_phase, tr.sched.step, tr.last["loss"]))
        return res
    tr.optimizer_step = step
    return out


@needs_all
def test_a_disabled_section_trains_as_an_absent_one(tmp_path, fake_store, one_thread):
    absent = jepa_config(enabled=False, pred_width=256, pred_depth=4, pred_heads=4)
    assert absent.jepa == CF.JepaSection() and "jepa" not in CF.to_dict(absent)
    other = replace(absent, jepa=CF.JepaSection(enabled=False, weight=0.5, mask_max=0.4))
    assert CF.sha256(other) != CF.sha256(absent)
    runs = []
    for cfg, name in ((absent, "absent"), (other, "disabled")):
        tr = trainer(cfg, tmp_path / name, fake_store)
        losses = recorded(tr)
        tr.run(max_steps=3)
        assert tr.model.jepa is None
        runs.append((losses, tr.model.state_dict(), tr.ema.state_dict()))
    assert runs[0][0] == runs[1][0]
    for a, b in ((runs[0][1], runs[1][1]), (runs[0][2], runs[1][2])):
        assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)
    recs = read_log(tmp_path / "absent" / "log.jsonl")
    assert all("jepa" not in r for r in recs) and not any(r["event"] == "jepa_grad" for r in recs)


@needs_all
def test_a_jepa_run_logs_its_fields_and_its_target_follows_the_ema(tmp_path, fake_store):
    cfg = jepa_config(steps_a=1, steps_b=4, log_every=2)
    tr = trainer(cfg, tmp_path / "run", fake_store, jepa_grad_steps=2)
    jm = tr.model.jepa
    assert jm is not None and tr.ema.jepa is None and not any(k.startswith("jepa.") for k in tr.ema.state_dict())
    opt_ids = {id(p) for g in tr.opt.param_groups for p in g["params"]}
    assert all(id(p) in opt_ids for p in jm.predictor.parameters())
    assert not any(id(p) in opt_ids for p in jm.target_parameters())
    seen = {}
    real = jm.update_target

    def spy(tok, enc, decay):
        seen["before"] = [p.clone() for p in jm.target_parameters()]
        seen["decay"] = decay
        real(tok, enc, decay)
        seen["online"] = [p.detach().clone() for p in list(tok.parameters()) + list(enc.parameters())]
    jm.update_target = spy
    tr.run()
    for b, t, o in zip(seen["before"], jm.target_parameters(), seen["online"]):
        assert torch.allclose(t, seen["decay"] * b + (1 - seen["decay"]) * o, atol=1e-6)
    assert seen["decay"] == pytest.approx(JP.ema_decay(3, 4))
    assert jm.is_ready() and not all(torch.equal(a, b) for a, b in zip(jm.target_parameters(), seen["online"]))
    recs = read_log(tmp_path / "run" / "log.jsonl")
    start = recs[0]
    assert start["jepa"]["predictor_parameters"] == sum(p.numel() for p in jm.predictor.parameters())
    assert start["jepa"]["section"]["enabled"] is True and start["jepa"]["grad_steps"] == 2
    logs = [r for r in recs if r["event"] == "log"]
    a_log, b_logs = logs[0], [r for r in logs if r["phase"] == "B"]
    assert a_log["phase"] == "A" and a_log["jepa"]["loss"] is None and a_log["jepa"]["micro_steps"] == 0
    for r in b_logs:
        j = r["jepa"]
        assert j["windows"] > 0 and np.isfinite(j["loss"]) and 0.15 <= j["masked_fraction"] <= 0.30
        assert j["std_target"] > 0 and j["std_pred"] > 0 and j["collapse_ratio"] > 0.01
        assert 0.996 <= j["ema_decay"] < 1.0 and j["weight"] == 1.0 and j["micro_steps"] == 4
    assert b_logs[0]["jepa"]["ref_std_target"] == b_logs[0]["jepa"]["std_target"]       # step 0, before the update
    assert b_logs[0]["jepa"]["grad_steps"] == 2 and b_logs[1]["jepa"]["grad_steps"] == 0
    grads = [r for r in recs if r["event"] == "jepa_grad"]
    assert [(r["phase"], r["step"]) for r in grads] == [("B", 0), ("B", 1)]
    assert all(r["g_J"] > 0 and r["g_R"] > 0 and np.isfinite(r["g_J"] + r["g_R"]) for r in grads)
    assert not any(r["event"] == "alarm" for r in recs)


@needs_ma
def test_the_collapse_alarm_reads_the_jepa_entry(tmp_path):
    cfg = jepa_config(steps_a=1, steps_b=4)
    soft = LP.Trainer(replace(cfg, schedule=replace(cfg.schedule, stop_on_alarm=False)), SF.FakeBodyStore(n_betas=6), None,
                      SF.FakeRenderer(), CPU, tmp_path / "soft", check_reports=False, echo=None)
    assert LP.ALARMS["jepa_collapse"] == ("log", "below", 0.01, 0)
    assert soft.check_alarms({"jepa": {"collapse_ratio": 0.5}}, "log") == []
    assert soft.check_alarms({"jepa": {"collapse_ratio": None}}, "log") == []        # no masked patch
    assert [h["name"] for h in soft.check_alarms({"jepa": {"collapse_ratio": 0.005}}, "log")] == ["jepa_collapse"]
    soft.acc["jepa"]["first"] = {"std_target": 0.002, "std_pred": 0.3}
    soft.model.jepa.set_references(0.4, 0.3)
    assert soft.jepa_record()["collapse_ratio"] == pytest.approx(0.005)
    soft.acc["jepa"]["first"] = {"std_target": None, "std_pred": None}
    assert soft.jepa_record()["collapse_ratio"] is None and soft.jepa_record()["loss"] is None


# ---------------------------------------------------------------- checkpoints
@needs_all
def test_a_jepa_run_resumes_bit_for_bit(tmp_path, fake_store, one_thread):
    cfg = jepa_config(steps_a=1, steps_b=4)
    full = trainer(cfg, tmp_path / "full", fake_store)
    want = recorded(full)
    full.run()
    first = trainer(cfg, tmp_path / "cut", fake_store)
    a = recorded(first)
    first.run(max_steps=2)
    ck = CK.load(first.checkpoints[-1], cfg=cfg)
    assert ck["drift"] == [] and any(k.startswith("jepa.target_encoder.") for k in ck["model"])
    assert any(k.startswith("jepa.predictor.") for k in ck["model"]) and not any(k.startswith("jepa.")
                                                                                 for k in ck["ema"])
    assert int(ck["model"]["jepa.ready"]) == 1 and not torch.isnan(ck["model"]["jepa.ref_std"]).any()
    second = trainer(cfg, tmp_path / "cut", fake_store)
    b = recorded(second)
    second.run(resume=first.checkpoints[-1])
    assert a + b == want
    for x, y in ((full.model, second.model), (full.ema, second.ema)):
        sx, sy = x.state_dict(), y.state_dict()
        assert list(sx) == list(sy) and all(torch.equal(sx[k], sy[k]) for k in sx)


@needs_all
def test_a_checkpoint_without_jepa_state_loads_into_a_jepa_model(tmp_path, fake_store):
    plain_cfg = jepa_config(enabled=False)
    plain = trainer(plain_cfg, tmp_path / "plain", fake_store)
    plain.run(max_steps=1)
    ck = CK.load(plain.checkpoints[-1], cfg=plain_cfg)
    assert not any(k.startswith("jepa.") for k in ck["model"])
    tr = trainer(jepa_config(), tmp_path / "jepa", fake_store)
    jm = tr.model.jepa
    pred0 = [p.detach().clone() for p in jm.predictor.parameters()]
    tr.model.load_state_dict(ck["model"])
    tr.ema.load_state_dict(ck["ema"])
    online = list(tr.model.tokenizer.parameters()) + list(tr.model.encoder.parameters())
    assert jm.is_ready() and all(torch.equal(a, b) for a, b in zip(jm.target_parameters(), online))
    assert all(torch.equal(a, b) for a, b in zip(pred0, jm.predictor.parameters()))
    assert torch.equal(tr.model.encoder.blocks[0].qkv.weight, ck["model"]["encoder.blocks.0.qkv.weight"])
    with pytest.raises(ValueError):
        tr.opt.load_state_dict(ck["opt"])                       # the predictor's parameters make the groups longer
    LP.load_optimizer_state(tr.opt, ck["opt"])
    pids = {id(p) for p in jm.predictor.parameters()}
    stored = ck["opt"]["state"]
    for go, g in zip(ck["opt"]["param_groups"], tr.opt.param_groups):
        n_old = len(go["params"])
        assert all(id(p) in pids for p in g["params"][n_old:]) and len(g["params"]) - n_old == sum(
            id(p) in pids for p in g["params"])
        for j, p in enumerate(g["params"]):
            assert (p in tr.opt.state) == (j < n_old and go["params"][j] in stored)
        assert g["lr"] == go["lr"]
    # a JEPA model's weights load into a model without JEPA (the evaluations), a partial JEPA state does not
    sd = tr.model.state_dict()
    bare = M.MFM(M.OPEN_TINY)
    bare.load_state_dict(sd, strict=True)
    assert bare.jepa is None and torch.equal(bare.encoder.norm.weight, tr.model.encoder.norm.weight)
    partial = {k: v for k, v in sd.items() if not k.startswith("jepa.predictor.")}
    with pytest.raises(RuntimeError, match="jepa.predictor"):
        tr.model.load_state_dict(partial)


def test_load_optimizer_state_moves_the_stored_states():
    a, b, c = (torch.nn.Parameter(torch.randn(3)) for _ in range(3))
    d = torch.nn.Parameter(torch.randn(2))
    old = torch.optim.AdamW([{"params": [a], "weight_decay": 0.1}, {"params": [b], "weight_decay": 0.0}], lr=1e-3)
    for p in (a, b):
        p.grad = torch.ones_like(p)
    old.step()
    new = torch.optim.AdamW([{"params": [a, c], "weight_decay": 0.1}, {"params": [b, d], "weight_decay": 0.0}],
                            lr=5e-3)
    LP.load_optimizer_state(new, old.state_dict())
    assert torch.equal(new.state[a]["exp_avg"], old.state[a]["exp_avg"]) and c not in new.state and d not in new.state
    assert torch.equal(new.state[b]["exp_avg_sq"], old.state[b]["exp_avg_sq"])
    assert new.param_groups[0]["lr"] == 1e-3 and new.param_groups[0]["params"] == [a, c]
    bad = torch.optim.AdamW([{"params": [d]}, {"params": [b]}], lr=1e-3)
    with pytest.raises(ValueError):
        LP.load_optimizer_state(bad, old.state_dict())
    with pytest.raises(ValueError):
        LP.load_optimizer_state(torch.optim.AdamW([a, b], lr=1e-3), old.state_dict())
