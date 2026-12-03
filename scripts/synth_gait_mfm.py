"""The foundation model on the catalogue's walks: the gait benchmark's model channel (docs/notes/
PUBLICATION_STRATEGY_2026-11-29.md section 4, item 1), beside the foot-sensor method of
scripts/synth_gait_benchmark.py (reports/synth/benchmark/gait_v1/).

Clips: the walks of the gait benchmark, built the same way (render_skeleton_catalogue.set_specs on the walking
segments E8, E8t and E19, the catalogue's own builds with their background, the same WALK_MIN_M rule). The build runs
once, on the CPU, and is kept in a gitignored cache keyed by the synth code digest (--build); the model runs read it.

Body for the model: the catalogue body is the open body in its one shape (openbody.catalogue_phenotype). The model's
skeleton is the latent skeleton bank (openbody.LatentSkeletonBank), so each walk is handed to the renderer with the
latent of that phenotype (openbody.to_latent) as its shape. The bank's rest at that latent differs from the exact
catalogue rest by rest_error_mm (summary.json, under the basis tolerance openbody.BASIS_TOL_M): the renderer and the
same-instant truth use the bank's rest, the true strides the exact body, as in gait_v1.

Render and inference: those of scripts/eval_gait_insim.py (the model's own synthetic domain). Training's open sampler
renders the whole walk in one frame with the concrete xsens13 layout (13 sites, acc and gyro; xsens13 mount prior and
device family). The render seed per clip is the same for every checkpoint, so the three seeds read identical
sensors. The stream is band-copied whole and cut into 10 s windows every 5 s (eval_gait_insim.model_windows), and
inference uses eval_gait_insim's settings (infer.infer, 20 refinement steps, shape pooled per walk). The model's
initial contacts come from its stitched contact probabilities, its strides are its ankle chord between two
successive ICs of a foot (readouts/gait.strides), and its stance labels are not otherwise read.

Scoring, gait_v1's rules on the model's strides:
- true strides: those of gait_v1 (two consecutive stance runs of one foot from the body's contact labels, the
  instep point's displacement between their least-speed samples), on the same knots, so the counts agree with
  gait_v1 (checked: true_strides_gait_v1);
- found: a model stride whose first IC lies in a stance run and whose second lies in the next one, both within
  MATCH_TOL_S (gait_v1's tolerance); spurious: a model stride matched to no true stride;
- length: the model's length against the same-instant truth (the true ankle chord between the model's two ICs, the
  model's own definition on the true body) and against the matched true stride;
- turning: the true ankle heading change over the stride beyond TURN_DEG (gait_v1's rule);
- IC timing: the model's first IC against the start of the matched true stance run (ms, signed).
The comparison table reads gait_v1's summary.json (the foot-sensor method on two instep IMUs with the real foot
sensors' noise) beside the model (13 sites rendered with training's device model). The inputs differ, and the
summary says so.

Outputs reports/synth/benchmark/gait_mfm_v1/: per checkpoint <run name>/strides.csv, clips.csv and summary.json, and
summary.json (the set's provenance: commits, digests, settings) and summary.md for the set.

    PYTHONDONTWRITEBYTECODE=1 USERPROFILE=... CUDA_VISIBLE_DEVICES=-1 python scripts/synth_gait_mfm.py --build
    PYTHONDONTWRITEBYTECODE=1 MOVEATLAS_ROOT=<moveatlas> python scripts/synth_gait_mfm.py
        --checkpoint <ckpt> [--checkpoint <ckpt> ...]
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

OUT = os.path.join(ROOT, "reports", "synth", "benchmark", "gait_mfm_v1")
GAIT_V1 = os.path.join(ROOT, "reports", "synth", "benchmark", "gait_v1", "summary.json")
CACHE = os.path.join(ROOT, "cache", "synth_bench")
SEED = 20261202                 # [cfg] the benchmark's seed (gait_v1's)
ANKLE = {"L": 7, "R": 8}
SIDE = {"L": "left", "R": "right"}


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def git_head():
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def cache_path(synth_sha):
    return os.path.join(CACHE, f"gait_walks_{synth_sha[:12]}.npz")


# ---------------------------------------------------------------- build (CPU, once)
def build(only=None):
    """Build the benchmark's walks (gait_v1's selection) and write them to the cache: per clip rot6d, transl and
    contact (float64, bool), the exact catalogue rest joints once, and a JSON record of the clips and the left-out."""
    import torch
    torch.set_num_threads(4)
    from mdfm.synth import body as SB
    BM = _load("synth_gait_benchmark_for_mfm", "scripts/synth_gait_benchmark.py")
    R = BM._load("render_skeleton_catalogue_for_gait_mfm", "scripts/render_skeleton_catalogue.py")
    all_specs = R.set_specs("catalogue", list(R.DEFAULT_MODULES))
    specs = [s for s in all_specs if s.segment in BM.SEGMENTS]
    if only:
        specs = [s for s in specs if any(o in s.clip_id for o in only)]
    state = R.CodeState(all_specs, [])
    arrays, clips, left_out, t0 = {}, [], {}, time.time()
    for s in specs:
        try:
            body, _ = s.build()
        except Exception as e:                       # listed, never hidden (gait_v1's rule)
            left_out[s.clip_id] = f"its build fails: {type(e).__name__}: {str(e)[:160]}"
            continue
        J = body.joints().detach().cpu().numpy()
        pel = J[:, 0, [0, 2]]
        travel = float(np.max(np.linalg.norm(pel - pel[0], axis=1)))
        if travel < BM.WALK_MIN_M:
            left_out[s.clip_id] = f"the pelvis travels {travel:.2f} m, under {BM.WALK_MIN_M} m: not a walk"
            continue
        k = len(clips)
        arrays[f"rot6d_{k}"] = body.rot6d.numpy()
        arrays[f"transl_{k}"] = body.transl.numpy()
        arrays[f"contact_{k}"] = body.contact.numpy()
        clips.append({"clip_id": s.clip_id, "group": BM.group_of(s), "family": s.family, "grade_text": s.grade_text,
                      "rate": float(body.rate), "knots": int(body.T), "travel_m": round(travel, 2)})
        print(f"{s.clip_id}: {body.T} knots, travel {travel:.1f} m ({time.time() - t0:.0f} s)", flush=True)
    arrays["rest_exact"] = SB.rest_joints().numpy()
    os.makedirs(CACHE, exist_ok=True)
    path = cache_path(state.synth)
    np.savez_compressed(path, **arrays)
    rec = {"synth_code_sha256": state.synth, "git_head": git_head(), "only": only, "clips": clips,
           "left_out": left_out, "npz_sha256": file_sha256(path),
           "built_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    with open(path[:-4] + ".json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(rec, f, indent=1)
    print(f"wrote {path} ({len(clips)} walks, {len(left_out)} left out)")


def read_cache():
    """(record, npz) of the cache built for the current synth code; refuses a missing or stale cache."""
    from mdfm.train.provenance import code_sha256   # the digest of render_skeleton_catalogue.CodeState.synth
    synth = code_sha256(os.path.join(ROOT, "mdfm", "synth"))
    path = cache_path(synth)
    if not os.path.exists(path):
        raise SystemExit(f"no cache for synth code {synth[:12]}: run --build first")
    with open(path[:-4] + ".json", encoding="utf-8") as f:
        rec = json.load(f)
    if rec["synth_code_sha256"] != synth or rec["npz_sha256"] != file_sha256(path):
        raise SystemExit(f"{path}: stale or altered cache, run --build again")
    return rec, np.load(path)


# ---------------------------------------------------------------- one walk, one checkpoint
def heading_change_deg(Rt, i, j):
    Rr = Rt[j] @ Rt[i].T
    return float(math.degrees(math.atan2(Rr[0, 2], Rr[2, 2])))


def true_strides_v1(BM, J, Gl, contact, rate):
    """gait_v1's true strides per foot ({"L": [...], "R": [...]}, knot indices of the whole body): its instep
    point and its stance runs on the knots 1 .. T-2, shifted back by one knot."""
    out = {}
    for i, foot in enumerate(("L", "R")):
        side = SIDE[foot]
        p = 0.5 * (J[:, BM.ANKLE[side]] + J[:, BM.FOOT[side]])
        truth, runs = BM.true_strides(p[1:-1], contact[1:-1, i], rate)
        out[foot] = [{"a": t["a"] + 1, "b": t["b"] + 1, "run_a": (t["run_a"][0] + 1, t["run_a"][1] + 1),
                      "run_b": (t["run_b"][0] + 1, t["run_b"][1] + 1), "length_m": t["length_m"]} for t in truth]
    return out


def score_model_foot(st, truth, Jr, Gl_ex, knot0, rate, tol_s, turn_deg):
    """(stride rows, foot counts) of one foot: st the model's strides of that foot (DataFrame t0, t1, length_m on the
    stream clock), truth gait_v1's true strides of the foot (knots), Jr the rendered true body on the stream clock."""
    from mdfm.readouts import gait
    tol = int(round(tol_s * rate))
    used, rows = set(), []
    for r in st.itertuples():
        f0, f1 = int(gait.frame_of(r.t0, rate)), int(gait.frame_of(r.t1, rate))
        k0, k1 = f0 + knot0, f1 + knot0
        a = ANKLE[r.foot]
        d = Jr[f1, a] - Jr[f0, a]
        same = float(math.hypot(d[0], d[2]))
        match = None
        for i, t in enumerate(truth):
            if i in used:
                continue
            if t["run_a"][0] - tol <= k0 < t["run_a"][1] + tol and t["run_b"][0] - tol <= k1 < t["run_b"][1] + tol:
                match = i
                break
        if match is not None:
            used.add(match)
        turn = heading_change_deg(Gl_ex[:, a], min(k0, len(Gl_ex) - 1), min(k1, len(Gl_ex) - 1))
        L = float(r.length_m)
        rows.append({"t_a_s": round(k0 / rate, 3), "t_b_s": round(k1 / rate, 3), "model_m": round(L, 4),
                     "same_instant_true_m": round(same, 4), "error_cm": round(100.0 * (L - same), 2),
                     "relative_error_pct": round(100.0 * (L - same) / same, 2) if same > 0.05 else None,
                     "matched": match is not None,
                     "matched_true_m": round(truth[match]["length_m"], 4) if match is not None else None,
                     "error_vs_matched_cm": (round(100.0 * (L - truth[match]["length_m"]), 2)
                                             if match is not None else None),
                     "ic_error_ms": (round(1000.0 * (k0 - truth[match]["run_a"][0]) / rate, 1)
                                     if match is not None else None),
                     "true_turn_deg": round(turn, 1), "turning": abs(turn) > turn_deg})
    return rows, {"true_strides": len(truth), "found": len(used), "detected": len(st),
                  "spurious": sum(not r["matched"] for r in rows)}


def leg_length_m(rest):
    """Pelvis to ankle height of a rest skeleton (22, 3), the mean of both sides (m)."""
    return float(0.5 * ((rest[0, 1] - rest[7, 1]) + (rest[0, 1] - rest[8, 1])))


def walk_diagnostics(EG, wb, sp, Jr, Rr, bank, latent):
    """Per walk, where a stride error comes from: the model's pooled shape against the true one (pelvis to ankle
    rest height) and, per decoded window, eval_gait_insim.window_errors (walking speed ratio, local pose error, root
    tilt), their medians over the walk's windows."""
    import torch
    with torch.no_grad():
        leg_true = leg_length_m(bank.rest(latent[None])[0].numpy())
        leg_model = leg_length_m(bank.rest(torch.as_tensor(wb[0].beta, dtype=torch.float64)[None])[0].numpy())
    rows = []
    for (s, _), b in zip(sp, wb):
        pos, Rg = EG.decoded_pose(b, bank)
        m = len(b.joints)
        rows.append(EG.window_errors(pos, Rg, Jr[s:s + m], Rr[s:s + m]))
    med = lambda k: round(float(np.nanmedian([r[k] for r in rows])), 4)  # noqa: E731
    return {"leg_true_m": round(leg_true, 4), "leg_model_m": round(leg_model, 4),
            "leg_ratio": round(leg_model / leg_true, 4), "speed_ratio_median": med("pelvis_speed_ratio"),
            "pose_err_mm_median": med("pose_err_mm"), "root_tilt_err_deg_median": med("root_tilt_err_deg")}


def run_walk(EG, BM, model, sampler, layout, bank, latent, clip, arrays, k, rest_exact, seed, refine_steps, points,
             batch_windows):
    import torch
    from mdfm.body.joints import fk
    from mdfm.body.rotations import rot6d_to_matrix
    from mdfm.eval import infer as I
    from mdfm.factory.synth import RenderSpec
    from mdfm.gates import g3
    from mdfm.readouts import gait
    from mdfm.synth import body as SB
    cid, rate = clip["clip_id"], float(clip["rate"])
    r6 = torch.as_tensor(arrays[f"rot6d_{k}"])
    tr = torch.as_tensor(arrays[f"transl_{k}"])
    ct = torch.as_tensor(arrays[f"contact_{k}"])
    with torch.no_grad():
        J_ex, Gl_ex = (x.numpy() for x in fk(rot6d_to_matrix(r6), tr, torch.as_tensor(rest_exact)))
    truth = true_strides_v1(BM, J_ex, Gl_ex, ct.numpy().astype(bool), rate)
    bw = SB.to_windows([SB.Body(r6, tr, ct)], person="synthetic:catalogue")
    bw = bw._replace(betas=latent[None].float())
    t0 = time.perf_counter()
    win = sampler.render(bw, [RenderSpec(layout)], int(I.seed_of(seed, "render", cid)), band=False)[0]
    raw = win.streams[0]
    wins, sp, fps, tb, idx = EG.model_windows(raw, "synthetic:catalogue", cid, win.cov)
    if abs(fps - EG.RATE) > 1e-9 or not np.array_equal(idx, np.arange(len(raw.t))):
        raise ValueError(f"{cid}: the band copy is not on the {EG.RATE:g} Hz clock of the body")
    knot0 = int(round(float(tb[0]) * rate))
    stats = {}
    wb = I.infer(model, wins, refine_steps=refine_steps, points=points, groups=[cid] * len(wins),
                 batch_windows=batch_windows, seed=I.seed_of(seed, cid), stats=stats)
    starts = [int(round(s / fps * EG.RATE)) for s, _ in sp]
    mb = g3.stitched_body(cid, [b.joints for b in wb], [b.contact for b in wb], None, starts, EG.RATE)
    Jr, Rr, _ = EG.truth_on_clock(bw, bank, tb)
    diag = walk_diagnostics(EG, wb, sp, Jr, Rr, bank, latent)
    ics = gait.initial_contacts(mb.contact, EG.RATE)
    st = gait.strides(mb.joints, ics, mb.window_of_frame, EG.RATE)
    rows, counts = [], []
    for foot in ("L", "R"):
        r_, c_ = score_model_foot(st[st["foot"] == foot], truth[foot], Jr, Gl_ex, knot0, rate,
                                  BM.MATCH_TOL_S, BM.TURN_DEG)
        base = {"clip_id": cid, "side": SIDE[foot], "group": clip["group"], "family": clip["family"],
                "grade_text": clip["grade_text"]}
        rows += [{**base, **r} for r in r_]
        counts.append({**base, **c_, "windows": len(wins), "travel_m": clip["travel_m"], **diag})
    return rows, counts, {"seconds": round(time.perf_counter() - t0, 1), "windows": len(wins), "knot0": knot0}


# ---------------------------------------------------------------- pooling and the report
def _q(v, q):
    return round(float(np.quantile(v, q)), 3) if len(v) else None


def pooled(rows):
    def block(rs):
        e = [abs(r["error_cm"]) for r in rs]
        rel = [abs(r["relative_error_pct"]) for r in rs if r["relative_error_pct"] is not None]
        em = [abs(r["error_vs_matched_cm"]) for r in rs if r["error_vs_matched_cm"] is not None]
        return {"n": len(rs), "abs_error_cm_median": _q(e, 0.5), "abs_error_cm_q90": _q(e, 0.9),
                "signed_error_cm_median": _q([r["error_cm"] for r in rs], 0.5),
                "abs_relative_error_pct_median": _q(rel, 0.5), "abs_relative_error_pct_q90": _q(rel, 0.9),
                "abs_error_vs_matched_cm_median": _q(em, 0.5)}
    ic = [abs(r["ic_error_ms"]) for r in rows if r["ic_error_ms"] is not None]
    return {"straight": block([r for r in rows if not r["turning"]]),
            "turning": block([r for r in rows if r["turning"]]),
            "ic_abs_error_ms_median": _q(ic, 0.5), "ic_abs_error_ms_q90": _q(ic, 0.9)}


def counts(cr):
    t, fnd = sum(c["true_strides"] for c in cr), sum(c["found"] for c in cr)
    walks = {c["clip_id"]: c for c in cr}.values()       # the diagnostics are per walk (both sides carry them)
    med = lambda k: round(float(np.median([c[k] for c in walks])), 4) if walks else None  # noqa: E731
    return {"true_strides": t, "found": fnd, "found_share": round(fnd / t, 4) if t else None,
            "detected": sum(c["detected"] for c in cr), "spurious": sum(c["spurious"] for c in cr),
            "leg_ratio_median": med("leg_ratio"), "speed_ratio_median": med("speed_ratio_median"),
            "pose_err_mm_median": med("pose_err_mm_median")}


def summarise(stride_rows, clip_rows):
    overall = {**counts(clip_rows), "length": pooled(stride_rows)}
    groups = {}
    for g in sorted({c["group"] for c in clip_rows}):
        cr = [c for c in clip_rows if c["group"] == g]
        groups[g] = {"walks": len({c["clip_id"] for c in cr}), **counts(cr),
                     "length": pooled([r for r in stride_rows if r["group"] == g])}
    return overall, groups


def seed_tag(name):
    """The training seed in a run name (s20261001), else the name."""
    m = re.search(r"s\d{8}", name)
    return m.group(0) if m else name


def md(meta, per_ckpt, v1):
    names = list(per_ckpt)
    L = ["# The foundation model on the catalogue's walks (gait benchmark, model channel, version 1)", "",
         f"SYNTHETIC clips, no person. scripts/synth_gait_mfm.py at {meta['git_head']} (SHA-256 "
         f"{meta['script_sha256'][:12]}), synth code {meta['synth_code_sha256'][:12]}, seed {SEED}; "
         f"{meta['walks']} walks, {len(meta['left_out'])} left out; checkpoints: "
         + "; ".join(f"{n} ({per_ckpt[n]['checkpoint_sha256'][:12]})" for n in names) + ".", "",
         "Input: the model reads 13 xsens13 sites rendered by training's own sampler and device model (its synthetic "
         "domain, no real-sensor gap); the foot-sensor method of gait_v1 reads two instep IMUs with the noise of the "
         "corpus's real foot sensors. True strides and the matching rule are gait_v1's, on the same knots "
         f"(true strides here {meta['true_strides']}, gait_v1 {v1['overall']['true_strides']}). The model's rest "
         f"skeleton differs from the exact catalogue body by at most {meta['rest_error_mm']} mm.", "",
         "## Overall", "",
         "| channel | true strides | found (share) | detected | spurious | straight n | abs error cm, median (q90) | "
         "signed cm median | abs relative error %, median (q90) | IC error ms, median (q90) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    o = v1["overall"]
    s = o["length"]["straight"]
    L.append(f"| foot sensors, zupt-v2 (gait_v1) | {o['true_strides']} | {o['found']} ({o['found_share']}) | "
             f"{o['detected']} | {o['spurious']} | {s['n']} | {s['abs_error_cm_median']} ({s['abs_error_cm_q90']}) | "
             f"{s['signed_error_cm_median']} | {s['abs_relative_error_pct_median']} ({s['abs_relative_error_pct_q90']}) "
             "| not read |")
    for n in names:
        o = per_ckpt[n]["overall"]
        s = o["length"]["straight"]
        L.append(f"| MFM {n} | {o['true_strides']} | {o['found']} ({o['found_share']}) | {o['detected']} | "
                 f"{o['spurious']} | {s['n']} | {s['abs_error_cm_median']} ({s['abs_error_cm_q90']}) | "
                 f"{s['signed_error_cm_median']} | {s['abs_relative_error_pct_median']} "
                 f"({s['abs_relative_error_pct_q90']}) | {o['length']['ic_abs_error_ms_median']} "
                 f"({o['length']['ic_abs_error_ms_q90']}) |")
    L += ["", "Where the model's error comes from, medians over the walks: the model's pooled shape (pelvis to ankle "
          "height over the true one), its walking speed over the true speed per window, its local pose error per "
          "window.", "", "| checkpoint | leg ratio | speed ratio | pose error mm |", "|---|---|---|---|"]
    for n in names:
        o = per_ckpt[n]["overall"]
        L.append(f"| {n} | {o['leg_ratio_median']} | {o['speed_ratio_median']} | {o['pose_err_mm_median']} |")
    L += ["", "## By group: strides found (share), straight abs error cm median, and the model's speed ratio", "",
          "| group | walks | true strides | zupt-v2 found | zupt-v2 cm | " +
          " | ".join(f"MFM {seed_tag(n)} found | cm | speed ratio" for n in names) + " |",
          "|---|---|---|---|---|" + "---|---|---|" * len(names)]
    for g in sorted(per_ckpt[names[0]]["groups"]):
        z = v1["groups"].get(g)
        m0 = per_ckpt[names[0]]["groups"][g]
        cells = [g, str(m0["walks"]), str(m0["true_strides"]),
                 f"{z['found_share']}" if z else "absent", f"{z['length']['straight']['abs_error_cm_median']}"
                 if z else "absent"]
        for n in names:
            m = per_ckpt[n]["groups"].get(g)
            cells += [f"{m['found_share']}", f"{m['length']['straight']['abs_error_cm_median']}",
                      f"{m['speed_ratio_median']}"]
        L.append("| " + " | ".join(cells) + " |")
    if meta["left_out"]:
        L += ["", "## Left out", ""] + [f"- {c}: {w}" for c, w in sorted(meta["left_out"].items())]
    return "\n".join(L) + "\n"


def write_csv(rows, path):
    import csv
    cols = list(rows[0]) if rows else ["clip_id"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run_models(ckpts, a):
    import torch
    from mdfm import paths
    from mdfm.body import openbody as OBB
    from mdfm.body.openbody import LatentSkeletonBank
    from mdfm.eval import infer as I
    from mdfm.factory import synth as SY
    from mdfm.synth import openbody as SOB
    from mdfm.train import bodies as TB
    from mdfm.train import loop as LP
    from mdfm.train import provenance as PV
    EG = _load("eval_gait_insim_for_mfm", "scripts/eval_gait_insim.py")
    BM = _load("synth_gait_benchmark_for_mfm", "scripts/synth_gait_benchmark.py")
    rec, arrays = read_cache()
    clips = rec["clips"]
    if a.only:
        clips = [c for c in clips if any(o in c["clip_id"] for o in a.only)]
    rest_exact = arrays["rest_exact"]
    bank = LatentSkeletonBank(torch.float64)
    phen = torch.as_tensor(OBB.phenotype_array(SOB.catalogue_phenotype()), dtype=torch.float64)
    latent = OBB.to_latent(phen)
    with torch.no_grad():
        rest_err = float((bank.rest(latent[None])[0] - torch.as_tensor(rest_exact)).norm(dim=-1).max()) * 1000.0
    if rest_err > 1000.0 * OBB.BASIS_TOL_M + 1e-9:
        raise SystemExit(f"the bank's rest at the catalogue latent is {rest_err:.3f} mm from the exact rest")
    dev = torch.device(a.device)
    LP.cap_memory(dev, a.memory_gb)
    layout = TB.layouts(TB.OPEN)[EG.LAYOUT]
    sampler = SY.SynthSampler(None, skel=TB.skeleton(TB.OPEN), layouts=TB.layouts(TB.OPEN),
                              priors=TB.mount_priors(TB.OPEN), device=dev)
    per_ckpt, t_all = {}, time.time()
    for path in ckpts:
        loaded = I.load_checkpoint(path, weights="ema", device=dev)
        if not EG.is_open(loaded):
            raise SystemExit(f"{path}: not an open-body checkpoint")
        name = loaded.name
        print(f"checkpoint {name} ({loaded.sha256[:12]})", flush=True)
        stride_rows, clip_rows, timing = [], [], []
        for k, clip in enumerate(rec["clips"]):
            if clip not in clips:
                continue
            rows, cr, info = run_walk(EG, BM, loaded.model, sampler, layout, bank, latent, clip, arrays, k,
                                      rest_exact, SEED, a.refine_steps, a.points, a.batch_windows)
            stride_rows += rows
            clip_rows += cr
            timing.append(info["seconds"])
            print(f"  {clip['clip_id']}: " + "; ".join(f"{c['side']} {c['found']}/{c['true_strides']} found, "
                                                       f"{c['spurious']} spurious" for c in cr)
                  + f" ({info['windows']} windows, {info['seconds']} s)", flush=True)
        overall, groups = summarise(stride_rows, clip_rows)
        od = os.path.join(a.out, name)
        os.makedirs(od, exist_ok=True)
        write_csv(stride_rows, os.path.join(od, "strides.csv"))
        write_csv(clip_rows, os.path.join(od, "clips.csv"))
        per_ckpt[name] = {"checkpoint": loaded.describe(), "checkpoint_sha256": loaded.sha256, "overall": overall,
                          "groups": groups, "seconds": round(sum(timing), 1)}
        with open(os.path.join(od, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(per_ckpt[name], f, indent=1, default=str)
        del loaded
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    with open(GAIT_V1, encoding="utf-8") as f:
        v1 = json.load(f)
    true_n = {n: v["overall"]["true_strides"] for n, v in per_ckpt.items()}
    meta = {"label": "SYNTHETIC (no person)", "script": "scripts/synth_gait_mfm.py",
            "script_sha256": file_sha256(os.path.abspath(__file__)), "git_head": git_head(),
            "synth_code_sha256": rec["synth_code_sha256"], "cache_built_at": rec["git_head"],
            "walks": len(clips), "left_out": rec["left_out"], "true_strides": sorted(set(true_n.values())),
            "true_strides_gait_v1": v1["overall"]["true_strides"], "rest_error_mm": round(rest_err, 4),
            "latent": [round(float(x), 6) for x in latent], "only": a.only,
            "inference": {"refine_steps": a.refine_steps, "points": a.points, "batch_windows": a.batch_windows,
                          "weights": "ema", "layout": EG.LAYOUT, "shape_pooling": "per walk"},
            "gait_v1": {"summary": "reports/synth/benchmark/gait_v1/summary.json", "git_head": v1.get("git_head")},
            "moveatlas_head": PV.moveatlas_head(), "seconds": round(time.time() - t_all, 1),
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if len(meta["true_strides"]) == 1:
        meta["true_strides"] = meta["true_strides"][0]
    paths.assert_not_moveatlas(a.out)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({**meta, "per_checkpoint": {n: {k: v for k, v in d.items() if k != "groups"}
                                              for n, d in per_ckpt.items()}}, f, indent=1, default=str)
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(md(meta, per_ckpt, v1))
    print("wrote", a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build", action="store_true", help="build the walks into the cache (CPU)")
    ap.add_argument("--checkpoint", action="append", default=[], help="an open-body checkpoint (repeatable)")
    ap.add_argument("--only", nargs="*", default=None, help="clip id substrings")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--memory-gb", type=float, default=6.0)
    ap.add_argument("--refine-steps", type=int, default=None)
    ap.add_argument("--points", type=int, default=None)
    ap.add_argument("--batch-windows", type=int, default=16)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.build:
        build(a.only)
        return
    if not a.checkpoint:
        ap.error("--checkpoint is needed (or --build)")
    from mdfm.eval import infer as I
    a.refine_steps = I.STEPS_EVAL if a.refine_steps is None else a.refine_steps
    a.points = I.POINTS_EVAL if a.points is None else a.points
    run_models(a.checkpoint, a)


if __name__ == "__main__":
    main()
