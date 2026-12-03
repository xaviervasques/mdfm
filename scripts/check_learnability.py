"""Gate G-b of reports/bench/phaseA_diagnosis.md (fix 9) and reports/bench/root_motion_diagnosis.md (fix 7): can
the stage-1 pilot model learn one fixed batch, its root displacement and its turns included?

Batch (--batch gb, the default). One phase A micro-step of the train body store, drawn by the training sampler
and collate (data.sampler.MixtureSampler seed SEED = 777, configs/stage1_pilot.yaml with tokens_per_micro TOKENS
= 8,192, which draws 20 windows; data.collate.collate with the step's seed), rendered by factory.synth.SynthSampler
on the GPU. The sampler's guard (train.provenance.assert_clean) runs on the windows.

Batch (--batch turns). The turning batch of the root-motion diagnosis (the heading investigation's turn_fit
pick): from a pool of TURN_POOL windows of the train body store (BodyStore.sample, numpy Generator seeded
TURN_SEED = 31), the full-length windows whose true root yaw turns by at least TURN_MIN = 60 deg about the centre
heading (the mean over the window's knots of |yaw - yaw at the centre knot|), one per take, most turning first,
rendered with layouts drawn from the config's mixture (factory.layouts.sample_layout, the same Generator) until
TOKENS tokens (17 windows), collated with the seed TURN_SEED. A window turns only where it has a heading: the turn
reads the knots where the root's forward axis lies more than 26 deg from the vertical (losses.heading_defined),
and a window needs such a heading on at least TURN_DEFINED_MIN = 95 percent of its knots. The diagnosis' pick read
every knot and took CMU/125/125_05, a swimming take whose root lies near the vertical on 87 percent of its knots,
whose "turn" of 107 deg is atan2 noise (interval yaw rates up to 30 rad/s); the first run of this gate on that
batch is recorded in reports/bench/learnability_turns_undefined_heading.md.

Batch (--batch turns) on the open body (a configuration with model.overrides.body open; step M4 of
docs/MODEL_OPEN_PORT_PLAN.md). v1's rule draws its pool from the whole store and keeps the windows by root yaw alone;
on AMASS that pool held circle walks and scampers, on the open store it held dance spins and acrobatic CMU takes, so the
intent of the batch, turning walks, is written as a rule here. The rule was written on 2026-11-14 after the first open
reading of v1's rule (reports/bench_open/learnability_turns.md, learnability_turns_rest10.md), before this one was read:
takes OPEN_TURN_TAKES (the forward walks of the G2 walk rule, OPEN_WALK_RULES, and the takes whose key names a turn or a
circle); a pool of TURN_POOL windows drawn by person (a person uniformly among those holding such a take, one of the
person's such takes with probability proportional to its knots, a first knot uniformly among those that fit a whole
window; numpy default_rng(TURN_SEED)); kept when full length, with v1's heading share (TURN_DEFINED_MIN) and turn
(TURN_MIN), walking (the mean horizontal pelvis speed at least OPEN_WALK_SPEED) and turning while walking (the share of
knots where the walking direction turns, the inverse of the G2 straight mask of mdfm/readouts/straight.py, at least
OPEN_TURNING_SHARE); one window per person, most turning first, at most TURN_MAX_WINDOWS, then the tokens as v1.

Plan decision P10 (2026-11-25): the v1 body (SMPL+H, the AMASS body store) left the working tree; the script runs on
the open body only (train/bodies refuses a v1 configuration), and the default --config is configs/stage1_open.yaml.
The body store holds the train and dev splits and this script opens the train split alone. No lockbox,
EVAL or CODY record is read, and mdfm.gates is never imported.

Training. The pilot model from initialization (torch.manual_seed(cfg.seed), as train/loop.Trainer), STEPS =
1,500 optimizer steps on that one micro-step through train/loop.micro_step (the training forward: the bf16
autocast of the stems, encoder and prior, the float32 decoder, the phase A loss at full KL weight with the
config's weights and sigmas, a fresh posterior draw each step seeded 1000 + step), the loop's AdamW
(param_groups, betas, eps, weight decay of the config), lr LR = 3e-4 after a linear warmup of WARMUP = 50
steps, gradient clip CLIP = 1.0.

Measured every EVAL_EVERY steps (and at 0), without gradient, the model in eval mode, by train/loop.evaluate
(posterior means decoded, the decoded knots of the batch; its terms from one posterior draw) and
train/loop.health: the heading-frame joint error (mm), the same rotations on the true skeleton, with z = 0,
and the constant mean pose on each window's prior-mean skeleton (the prior); the root orientation error
(deg); spread_ratio; the terms sup_deriv, sup_rot, sup_pos, sup_root, sup_root_rate, imu_nll per window; the
mean absolute error of mu_b against the true betas and of the rest height (m); the decoder's attention entropy
per block; logvar_z. The global motion (root_motion): every knot of every window decoded from the posterior
means, against the truth in the window frame: the horizontal root RMS error (m), the mean absolute root yaw
error (deg) and the pooled slope through 0 of the decoded on the true yaw about the centre heading (turn slope)
at the knots whose true heading is defined (losses.heading_defined),
the lateral and along-heading displacement slopes, the speed ratio (0.25 s smoothed horizontal root speed,
pooled), and the dev numbers of train/loop.evaluate at the grid points (root_speed_ratio, heading_gain,
lateral_slope).

Pass lines of G-b at the last step, --batch gb: joint error under 10 mm, sup_deriv under 1e4, root orientation
under 3 deg, beta error under 1, rest height within 1 cm, attention entropy above 1 nat in every block. The
reference of the phase A diagnosis (the old model with its decoder alone in float32, same batch and settings,
step 1,500): 6.8 mm, sup_deriv 8.87e3, root 2.0 deg, beta error 0.90; with the bf16 decoder 44.0 mm. --batch
turns: horizontal root RMS error under 0.10 m and root yaw error under 5 deg [cfg]; the references of the
root-motion diagnosis (the decoder before its integrated root): 0.76 m at step 1,500 on 6 circle-walk windows at
sigma_xz 0.20, 6.6 deg on this turning batch.

On CUDA the run is not bit-reproducible: the backward of the attention (the memory-efficient kernel of the
decoder, the cuDNN kernel of the encoder) is not deterministic in torch, so two runs of this script on the same
batch give different curves, and the verdict is one sample.

Writes reports/bench/learnability.md and reports/bench/learnability.json (--batch turns: learnability_turns; --tag
appends a suffix), nothing else. Memory: the caching allocator is capped at --cap-gb (4.8 GB by default). About 10
minutes on the RTX 5080.

Run: <conda>/envs/mdfm/python.exe scripts/check_learnability.py
"""
import argparse
import datetime
import json
import math
import os
import sys
import time
from dataclasses import replace

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TREE)
import mdfm  # noqa: E402,F401  (sets the torch cache folder before torch is imported)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from mdfm.data import collate as CO  # noqa: E402
from mdfm.data import sampler as S  # noqa: E402
from mdfm.body.rotations import rot6d_to_matrix, yaw_angle  # noqa: E402
from mdfm.factory import layouts as LY  # noqa: E402
from mdfm.factory import synth as SY  # noqa: E402
from mdfm.model.decoder import all_knots  # noqa: E402
from mdfm.model.posterior import subject_pool  # noqa: E402
from mdfm.model import mfm as M  # noqa: E402
from mdfm.train import bodies as BD  # noqa: E402
from mdfm.train import config as CF  # noqa: E402
from mdfm.train import loop as LP  # noqa: E402
from mdfm.train import provenance as PV  # noqa: E402
from mdfm.train.losses import heading_defined as LS_heading_defined  # noqa: E402

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", LP.ALLOC_CONF)

CONFIG = os.path.join(TREE, "configs", "stage1_open.yaml")     # configs/stage1_pilot.yaml (v1) until plan decision P10
OUT = os.path.join(TREE, "reports", "bench")
SEED = 777
TOKENS = 8192
STEPS = 1500
LR = 3e-4
WARMUP = 50
CLIP = 1.0
EVAL_EVERY = 100
CAP_GB = 4.8
# gate G-b: (field, 'below' or 'above', line)
PASS = (("joint_error_mm", "below", 10.0), ("sup_deriv", "below", 1e4), ("root_orient_deg", "below", 3.0),
        ("beta_error", "below", 1.0), ("rest_height_error_m", "below", 0.01), ("entropy_min_block", "above", 1.0))
REFERENCE = {"joint_error_mm": 6.8, "sup_deriv": 8.87e3, "root_orient_deg": 2.0, "beta_error": 0.90}
# --batch turns (reports/bench/root_motion_diagnosis.md, fix 7 and section 6)
TURN_PASS = (("root_rms_xz_m", "below", 0.10), ("root_yaw_err_deg", "below", 5.0))
TURN_REFERENCE = {"root_rms_xz_m": 0.76, "root_yaw_err_deg": 6.6}
TURN_SEED = 31
TURN_POOL = 2000
TURN_MIN = 60.0             # deg, mean |yaw - yaw at the centre knot| over the window, at least
TURN_DEFINED_MIN = 0.95     # share of a turning window's knots with a defined heading, at least
TURN_MAX_WINDOWS = 64
BATCHES = ("gb", "turns")
# the open turning batch (module docstring): written on 2026-11-14 after the first open reading, before its own
OPEN_WALK_RULES = {"ceti_age_kinematics": r"_w0[12]_", "stroke_gait_vancriekinge": r"^gait_",
                   "gait120": r"^level_walking_trial\d+$", "lencioni_gait_stairs": r"^walking_\d+$",
                   "style100": r"^Neutral_FW$"}     # equal to mdfm.gates.g3.OPEN_WALK_RULES (tests)
OPEN_TURN_KEY = r"(?i)turn|circle"
OPEN_WALK_SPEED = 0.4       # m/s, mean horizontal pelvis speed over the window, at least
OPEN_TURNING_SHARE = 0.25   # share of the window's knots where the walking direction turns (inverse G2 mask)


def fixed_batch(cfg, device, seed=SEED, tokens=TOKENS):
    """(MicroBatch, description) of the first micro-step of a phase A MixtureSampler over the train store."""
    bs = BD.train_body_store(cfg)
    synth = BD.synth_sampler(cfg, bs, device=device)
    sm = S.MixtureSampler(bs, None, synth, "A", seed, replace(cfg.mixture, tokens_per_micro=int(tokens)))
    st = sm.next()
    mb = CO.collate(st.windows, cfg=CO.collate_config(cfg), gen=st.seed)
    desc = {"windows": mb.batch.n_windows, "useful_tokens": int(mb.useful), "padded_tokens": int(mb.padded),
            "row_len": int(mb.row_len), "points": int(mb.points), "knots": int(mb.knots),
            "grid_knots": int(mb.grid_knots), "supervision_knots": int(mb.supervision_knots),
            "persons": len(set(str(w.person_id) for w in st.windows)),
            "layouts": sorted({str((w.streams[0].meta or {}).get("layout")) for w in st.windows if w.streams}),
            "render_pairs": int((mb.targets.pair >= 0).sum()), "step_seed": int(st.seed), "sampler_seed": int(seed),
            "tokens_per_micro": int(tokens), "train_persons_sha256": PV.person_list_sha256(
                sorted(set(str(p) for p in bs.takes["person_id"])))}
    del synth
    return mb, desc


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def window_turn_deg(bodies):
    """((n,) deg, (n,) share): the mean over each window's valid knots with a defined heading (losses.
    heading_defined) of |root yaw - root yaw at the centre knot L // 2|, and the share of its knots with one."""
    from mdfm.train.losses import heading_defined
    R = rot6d_to_matrix(bodies.rot6d[:, :, 0].double())
    yaw, ok = yaw_angle(R).numpy(), heading_defined(R).numpy()
    out, share = [], []
    for i in range(len(yaw)):
        L = int(bodies.lengths[i])
        d = ok[i, :L]
        share.append(float(d.mean()))
        out.append(float(np.degrees(np.abs(_wrap(yaw[i, :L] - yaw[i, L // 2]))[d].mean())) if d.any() else 0.0)
    return np.asarray(out), np.asarray(share)


def open_turn_takes(store):
    """Row indices of the open store's OPEN_TURN_TAKES (module docstring)."""
    import re
    t = store.takes
    return np.asarray([i for i, (s, k) in enumerate(zip(t["source"], t["key"]))
                       if (s in OPEN_WALK_RULES and re.search(OPEN_WALK_RULES[s], k)) or re.search(OPEN_TURN_KEY, k)],
                      np.int64)


def open_turn_pool(store, gen, n, win_s=10.0):
    """n windows of the open turning takes drawn by person (module docstring)."""
    rows = open_turn_takes(store)
    t = store.takes
    nk = t["n_knots"].to_numpy(np.int64)
    persons = sorted(set(t["person_id"].iloc[rows]))
    by = {p: rows[(t["person_id"].iloc[rows] == p).to_numpy()] for p in persons}
    K = int(round(win_s * store.rate))
    takes, starts = np.empty(n, np.int64), np.empty(n, np.int64)
    for b, j in enumerate(gen.integers(len(persons), size=n)):
        cand = by[persons[j]]
        i = cand[gen.choice(len(cand), p=nk[cand] / nk[cand].sum())]
        takes[b], starts[b] = i, gen.integers(max(nk[i] - K, 0) + 1)
    return store.windows(takes, starts, win_s)


def walking_turns(bodies, rate=100.0):
    """((n,) mean horizontal pelvis speed m/s, (n,) share of knots where the walking direction turns) of windows."""
    from mdfm.readouts.straight import straight_frames
    tr = bodies.transl.double().numpy()[..., [0, 2]]      # the pelvis minus a constant rest offset: its displacements
    speed, turning = [], []
    for i in range(len(tr)):
        L = int(bodies.lengths[i])
        p = tr[i, :L]
        speed.append(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / max((L - 1) / rate, 1e-9)))
        turning.append(float(1.0 - straight_frames(p, rate).mean()))
    return np.asarray(speed), np.asarray(turning)


def turn_batch(cfg, device, seed=TURN_SEED, tokens=TOKENS, pool=TURN_POOL, turn_min=TURN_MIN):
    """(MicroBatch, description) of the turning batch on the open body (module docstring: its open rule; v1's
    rule on the AMASS body store left with that store, plan decision P10)."""
    bs = BD.train_body_store(cfg)
    synth = BD.synth_sampler(cfg, bs, device=device)
    gen = np.random.default_rng(seed)
    b = open_turn_pool(bs, gen, pool)
    turn, share = window_turn_deg(b)
    L = b.lengths.numpy()
    speed, turning = walking_turns(b)
    ok = [i for i in np.argsort(-turn)
          if turn[i] >= turn_min and L[i] == L.max() and share[i] >= TURN_DEFINED_MIN
          and speed[i] >= OPEN_WALK_SPEED and turning[i] >= OPEN_TURNING_SHARE]
    chosen, takes = [], set()
    for i in ok:
        t = str(b.person[i])        # open: one window per person
        if t not in takes:
            takes.add(t)
            chosen.append(i)
        if len(chosen) >= TURN_MAX_WINDOWS:
            break
    idx = np.asarray(chosen, np.int64)
    bodies = bs.windows(b.take.numpy()[idx], b.start.numpy()[idx])
    mixture = dict(cfg.mixture.layouts)
    specs = [SY.RenderSpec(LY.sample_layout(gen, mixture)) for _ in range(len(idx))]
    wins = synth.render(bodies, specs, gen)
    keep, tok = [], 0
    for w in wins:
        t = LY.window_tokens(w)
        if keep and tok + t > tokens:
            break
        keep.append(w)
        tok += t
    mb = CO.collate(keep, cfg=CO.collate_config(cfg), gen=seed)
    n = len(keep)
    desc = {"windows": mb.batch.n_windows, "useful_tokens": int(mb.useful), "padded_tokens": int(mb.padded),
            "row_len": int(mb.row_len), "points": int(mb.points), "knots": int(mb.knots),
            "grid_knots": int(mb.grid_knots), "supervision_knots": int(mb.supervision_knots),
            "persons": len(set(str(w.person_id) for w in keep)),
            "layouts": sorted({str((w.streams[0].meta or {}).get("layout")) for w in keep if w.streams}),
            "render_pairs": int((mb.targets.pair >= 0).sum()), "step_seed": int(seed), "sampler_seed": int(seed),
            "tokens_per_micro": int(tokens), "turn_true_deg": [float(x) for x in turn[idx][:n]],
            "heading_defined_share": [float(x) for x in share[idx][:n]],
            "window_layouts": [str((w.streams[0].meta or {}).get("layout")) if w.streams else "" for w in keep],
            "takes": [str(bs.takes["take_id"].iloc[int(t)]) for t in b.take.numpy()[idx][:n]],
            "train_persons_sha256": PV.person_list_sha256(sorted(set(str(p) for p in bs.takes["person_id"])))}
    del synth
    return mb, desc


@torch.no_grad()
def root_motion(model, mb, device, amp):
    """The global motion of the decoded posterior means against the truth at every knot (module docstring)."""
    from scipy.ndimage import uniform_filter1d
    was = model.training
    model.eval()
    try:
        batch = mb.batch.to(device)
        with LP.amp_context(device, amp):
            post = LP.encode(model, batch)
        z = post.mu_z * post.mask[..., None]
        mu_b, _ = subject_pool(post.mu_b, post.logvar_b, batch.person.to(device))
        w, k = all_knots(batch.lengths.to(device))
        out = model.decode(z, mu_b, (w, k), batch.tokens.n_patches.to(device), batch.lengths.to(device))
        tr = batch.truth
        Tp = out.transl.double().cpu().numpy()
        Tt = tr.transl[w, k].double().cpu().numpy()
        yp = yaw_angle(rot6d_to_matrix(out.rot6d[:, 0].double())).cpu().numpy()
        Rt = rot6d_to_matrix(tr.rot6d[w, k, 0].double())
        yt = yaw_angle(Rt).cpu().numpy()
        defined = LS_heading_defined(Rt).cpu().numpy()
        wn = w.cpu().numpy()
    finally:
        model.train(was)
    has = mb.targets.has_truth.numpy()
    sums = dict.fromkeys(("xz2", "n", "yaw", "ny", "tt", "tp", "lx", "lxx", "fz", "fzz", "sp", "st"), 0.0)
    for i in np.flatnonzero(has):
        s = wn == i
        L = int(s.sum())
        c = L // 2
        a, b = Tt[s], Tp[s]
        sums["xz2"] += float(((b[:, [0, 2]] - a[:, [0, 2]]) ** 2).sum())
        sums["n"] += L
        d = defined[s]
        sums["yaw"] += float(np.abs(_wrap(yp[s] - yt[s]))[d].sum())
        sums["ny"] += int(d.sum())
        if d.all():
            ut, up = np.unwrap(yt[s]), np.unwrap(yp[s])
            ut, up = ut - ut[c], up - up[c]
            sums["tt"] += float((ut * ut).sum())
            sums["tp"] += float((ut * up).sum())
        dt_, dp = a[:, [0, 2]] - a[c, [0, 2]], b[:, [0, 2]] - b[c, [0, 2]]
        sums["lx"] += float((dt_[:, 0] * dp[:, 0]).sum())
        sums["lxx"] += float((dt_[:, 0] ** 2).sum())
        sums["fz"] += float((dt_[:, 1] * dp[:, 1]).sum())
        sums["fzz"] += float((dt_[:, 1] ** 2).sum())
        if L > 2:
            vt = uniform_filter1d(np.gradient(a[:, [0, 2]], 0.01, axis=0), 25, axis=0, mode="nearest")
            vp = uniform_filter1d(np.gradient(b[:, [0, 2]], 0.01, axis=0), 25, axis=0, mode="nearest")
            sums["st"] += float(np.linalg.norm(vt, axis=1).sum())
            sums["sp"] += float(np.linalg.norm(vp, axis=1).sum())
    r = lambda x, y: x / y if y > 0 else None                                          # noqa: E731
    return {"root_rms_xz_m": float(np.sqrt(sums["xz2"] / sums["n"])) if sums["n"] else None,
            "root_yaw_err_deg": float(np.degrees(sums["yaw"] / sums["ny"])) if sums["ny"] else None,
            "turn_slope": r(sums["tp"], sums["tt"]), "lateral_disp_slope": r(sums["lx"], sums["lxx"]),
            "forward_disp_slope": r(sums["fz"], sums["fzz"]), "speed_ratio_knots": r(sums["sp"], sums["st"])}


def measure(model, mb, device, loss_cfg, amp):
    """The measured fields (module docstring) of the model on the batch."""
    ev = LP.evaluate(model, [mb], "A", device=device, loss_cfg=loss_cfg, amp=amp, seed=SEED)
    h = LP.health(model, mb, device=device, amp=amp)
    ents = [b["entropy"] for b in h["decoder"]]
    rec = {k: ev[k] for k in ("joint_error_mm", "joint_error_true_skeleton_mm", "joint_error_z0_mm",
                              "prior_joint_error_mm", "root_orient_deg", "spread_ratio")}
    rec.update({k: ev["terms"][k] for k in ("sup_deriv", "sup_rot", "sup_pos", "sup_root", "sup_root_xz",
                                            "sup_root_y", "sup_root_rate", "sup_root_rate_u", "sup_root_rate_yaw",
                                            "imu_nll", "sup_beta", "kl_z", "plausibility", "per_window")})
    rec.update({k: ev[k] for k in ("root_speed_ratio", "root_speed_ratio_far", "heading_gain", "heading_corr",
                                   "lateral_slope", "root_points")})
    rec.update(root_motion(model, mb, device, amp))
    rec.update(beta_error=h["beta_error"], rest_height_error_m=h["rest_height_error_m"],
               rest_height_ratio=h["rest_height_ratio"], logvar_z=h["logvar_z"], entropy_blocks=ents,
               entropy_min_block=min(ents), near_mass_blocks=[b["near_mass"] for b in h["decoder"]],
               gap_max_blocks=[b["gap_max"] for b in h["decoder"]], rotation_rms_rad=h["rotation_rms_rad"],
               mu_z_sd_between=h["mu_z_sd_between"], mu_z_sd_within=h["mu_z_sd_within"])
    return rec


def verdicts(last, lines=PASS):
    out = []
    for key, side, line in lines:
        v = last.get(key)
        ok = v is not None and math.isfinite(v) and (v < line if side == "below" else v > line)
        out.append({"field": key, "value": v, side: line, "pass": bool(ok)})
    return out


def fmt(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, (list, tuple)):
        return ", ".join(fmt(v, nd) for v in x)
    if abs(x) >= 1e4 or (abs(x) < 1e-2 and x != 0):
        return f"{x:.{nd}g}"
    return f"{x:.{max(nd - 1, 1)}f}" if abs(x) < 100 else f"{x:.1f}"


def write_report(path_md, path_json, doc):
    with open(path_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(LP._finite(doc), f, indent=1)
        f.write("\n")
    last, first = doc["curve"][-1], doc["curve"][0]
    turns = doc.get("batch_kind") == "turns"
    bdesc = (f"the turning batch of the root-motion diagnosis ({doc['batch']['windows']} train windows turning by "
             f"at least {TURN_MIN:g} deg about the centre heading, one per take, pool of {TURN_POOL:,} windows seed "
             f"{doc['batch']['sampler_seed']})" if turns else
             f"one phase A micro-step of the train body store (MixtureSampler seed {doc['batch']['sampler_seed']}, "
             f"{doc['batch']['tokens_per_micro']:,} tokens per micro-step)")
    L = [f"# Learnability of one fixed batch (gate G-b){doc['tag_title']}", "",
         f"Written by scripts/check_learnability.py on {doc['run_at']} (reports/bench/phaseA_diagnosis.md, fix 9; "
         f"reports/bench/root_motion_diagnosis.md, fix 7). "
         f"MoveAtlas {doc['moveatlas_head'][:7]}, config SHA-256 {doc['config_sha256'][:12]}, code SHA-256 "
         f"{doc['code_sha256'][:12]}, torch {doc['torch']}, {doc['device']}.", "",
         "## Setup", "",
         f"- Batch: {bdesc}: {doc['batch']['windows']} windows of "
         f"{doc['batch']['persons']} persons, {doc['batch']['useful_tokens']:,} useful tokens, "
         f"{doc['batch']['points']:,} kernel points, {doc['batch']['knots']:,} decoded knots and "
         f"{doc['batch'].get('grid_knots', 0):,} root-grid points, "
         f"{doc['batch']['render_pairs']} windows in render pairs; layouts {', '.join(doc['batch']['layouts'])}.",
         f"- Training: the pilot model ({doc['parameters']:,} parameters) from initialization, {doc['steps']:,} "
         f"optimizer steps of train/loop.micro_step (phase A loss at full KL weight, bf16 autocast of the stems, "
         f"encoder and prior, float32 decoder, a fresh posterior draw per step), AdamW of the loop, lr {doc['lr']:g} "
         f"after {doc['warmup']} warmup steps, clip {doc['clip']:g}.",
         f"- Wall time {doc['seconds'] / 60:.1f} min; peak allocated {fmt(doc['peak_allocated_gb'])} GB, peak "
         f"reserved {fmt(doc['peak_reserved_gb'])} GB (cap {doc['cap_gb']:g} GB).", "",
         "## Gate G-b at the last step", "",
         "| field | value | line | pass | diagnosis reference |", "|---|---|---|---|---|"]
    ref = TURN_REFERENCE if turns else REFERENCE
    for v in doc["verdicts"]:
        side = "below" if "below" in v else "above"
        L.append(f"| {v['field']} | {fmt(v['value'])} | {side} {fmt(v[side])} | {'yes' if v['pass'] else 'no'} | "
                 f"{fmt(ref.get(v['field']))} |")
    L += ["", f"Verdict: {'PASS' if doc['pass'] else 'FAIL'} ({sum(v['pass'] for v in doc['verdicts'])} of "
          f"{len(doc['verdicts'])} lines).", "",
          f"The constant mean pose on each window's prior-mean skeleton scores {fmt(last['prior_joint_error_mm'])} mm "
          f"on the same knots (the population prior); the model starts at {fmt(first['joint_error_mm'])} mm and ends "
          f"at {fmt(last['joint_error_mm'])} mm, {fmt(last['joint_error_true_skeleton_mm'])} mm on the true skeleton "
          f"and {fmt(last['joint_error_z0_mm'])} mm with z = 0.", "",
          "## Global motion", "",
          "Every knot decoded from the posterior means against the truth in the window frame: horizontal root RMS "
          "error, mean absolute root yaw error, pooled slopes of the decoded on the true yaw about the centre heading "
          "(turn), lateral (x) and along-heading (z) displacement from the centre knot, pooled 0.25 s smoothed speed "
          "ratio; and train/loop.evaluate's root dev numbers at the grid points of the heading-observable windows.", "",
          "| step | root RMS m | root yaw deg | turn slope | lateral slope | forward slope | speed ratio | "
          "grid speed ratio | heading gain | grid lateral slope | sup_root_xz | sup_root_rate |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in doc["curve"]:
        L.append(f"| {r['step']} | {fmt(r['root_rms_xz_m'])} | {fmt(r['root_yaw_err_deg'])} | {fmt(r['turn_slope'])} | "
                 f"{fmt(r['lateral_disp_slope'])} | {fmt(r['forward_disp_slope'])} | {fmt(r['speed_ratio_knots'])} | "
                 f"{fmt(r['root_speed_ratio'])} | {fmt(r['heading_gain'])} | {fmt(r['lateral_slope'])} | "
                 f"{fmt(r['sup_root_xz'])} | {fmt(r['sup_root_rate'])} |")
    L += ["",
          "## Curve", "",
          "| step | joint mm | true skel. mm | z = 0 mm | root deg | spread ratio | sup_deriv | sup_rot | imu_nll | "
          "beta err | rest h. err m | entropy per block | logvar_z |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in doc["curve"]:
        L.append(f"| {r['step']} | {fmt(r['joint_error_mm'])} | {fmt(r['joint_error_true_skeleton_mm'])} | "
                 f"{fmt(r['joint_error_z0_mm'])} | {fmt(r['root_orient_deg'])} | {fmt(r['spread_ratio'])} | "
                 f"{fmt(r['sup_deriv'])} | {fmt(r['sup_rot'])} | {fmt(r['imu_nll'])} | {fmt(r['beta_error'])} | "
                 f"{fmt(r['rest_height_error_m'])} | {fmt(r['entropy_blocks'], 2)} | {fmt(r['logvar_z'])} |")
    L += ["", "Terms are per-window sums (losses.stage1_losses) of one posterior draw in eval mode; errors decode the "
          "posterior means. On CUDA the run is not bit-reproducible (the attention backward is not deterministic in "
          "torch): another run gives another curve, and the verdict is one sample. Every number above "
          "comes from reports/bench/" + os.path.basename(path_json) + ".", ""]
    with open(path_md, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--clip", type=float, default=CLIP)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tokens", type=int, default=TOKENS)
    ap.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    ap.add_argument("--cap-gb", type=float, default=CAP_GB)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--batch", default="gb", choices=BATCHES, help="gb: the G-b micro-step; turns: the turning batch")
    ap.add_argument("--tag", default="", help="suffix of the report names (learnability_<tag>.md)")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    dev = torch.device(a.device)
    LP.cap_memory(dev, a.cap_gb)
    cfg = CF.load(a.config)
    t0 = time.perf_counter()
    mb, desc = fixed_batch(cfg, dev, a.seed, a.tokens) if a.batch == "gb" else turn_batch(cfg, dev, tokens=a.tokens)
    print(json.dumps(desc), flush=True)
    torch.manual_seed(int(cfg.seed))
    model = M.MFM(cfg.model.mfm_config()).to(dev)
    opt, kind = LP.build_optimizer(model, replace(cfg.schedule, lr=a.lr), dev)
    loss_cfg = cfg.losses.loss_config()
    amp = LP.default_amp(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    curve = []

    def record(step, gn=None, lr=None, loss=None):
        rec = {"step": step, "grad_norm": gn, "lr": lr, "train_loss": loss, **measure(model, mb, dev, loss_cfg, amp),
               "t": time.perf_counter() - t0}
        curve.append(rec)
        print(f"[{step:5d}] joint {fmt(rec['joint_error_mm'])} mm (true skel. {fmt(rec['joint_error_true_skeleton_mm'])}, "
              f"z0 {fmt(rec['joint_error_z0_mm'])}, prior {fmt(rec['prior_joint_error_mm'])}) root "
              f"{fmt(rec['root_orient_deg'])} deg spread {fmt(rec['spread_ratio'])} deriv {fmt(rec['sup_deriv'])} "
              f"rot {fmt(rec['sup_rot'])} imu {fmt(rec['imu_nll'])} beta {fmt(rec['beta_error'])} rest "
              f"{fmt(rec['rest_height_error_m'])} ent {fmt(rec['entropy_blocks'], 2)} lv {fmt(rec['logvar_z'])} "
              f"root rms {fmt(rec['root_rms_xz_m'])} m yaw {fmt(rec['root_yaw_err_deg'])} deg turn "
              f"{fmt(rec['turn_slope'])} lat {fmt(rec['lateral_disp_slope'])} speed {fmt(rec['speed_ratio_knots'])} "
              f"gn {fmt(gn)} t {rec['t']:.0f} s", flush=True)

    record(0)
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1.0, step / a.warmup) if a.warmup else a.lr
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        st = LP.micro_step(model, mb, "A", device=dev, loss_cfg=loss_cfg, progress=1.0, seed=1000 + step, amp=amp)
        gn = float(torch.nn.utils.clip_grad_norm_(params, a.clip))
        if math.isfinite(gn) and st.finite:
            opt.step()
        opt.zero_grad(set_to_none=True)
        if step % a.eval_every == 0 or step == a.steps:
            record(step, gn, lr, st.sums["per_window"] / max(st.W, 1))
    last = curve[-1]
    ver = verdicts(last, PASS if a.batch == "gb" else TURN_PASS)
    name = a.tag or ("turns" if a.batch == "turns" else "")
    tag = f"_{name}" if name else ""
    doc = {"tag": name, "tag_title": f" ({name})" if name else "", "batch_kind": a.batch,
           "run_at": datetime.datetime.now().isoformat(timespec="seconds"), "script": "scripts/check_learnability.py",
           "moveatlas_head": PV.moveatlas_head(), "config_sha256": CF.sha256(cfg), "code_sha256": PV.code_sha256(),
           "torch": torch.__version__, "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
           "optimizer": kind, "parameters": int(sum(p.numel() for p in model.parameters())), "batch": desc,
           "steps": a.steps, "lr": a.lr, "warmup": a.warmup, "clip": a.clip, "cap_gb": a.cap_gb,
           "seconds": time.perf_counter() - t0,
           "peak_allocated_gb": torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else None,
           "peak_reserved_gb": torch.cuda.max_memory_reserved(dev) / 1e9 if dev.type == "cuda" else None,
           "pass_lines": [list(p) for p in (PASS if a.batch == "gb" else TURN_PASS)],
           "reference": REFERENCE if a.batch == "gb" else TURN_REFERENCE, "verdicts": ver,
           "pass": all(v["pass"] for v in ver), "curve": curve}
    os.makedirs(a.out, exist_ok=True)
    md, js = os.path.join(a.out, f"learnability{tag}.md"), os.path.join(a.out, f"learnability{tag}.json")
    write_report(md, js, doc)
    print(json.dumps({"pass": doc["pass"], "verdicts": ver}, indent=1))
    print(f"wrote {md} and {js}")


if __name__ == "__main__":
    main()
