"""Gait measurement benchmark on the synthetic patient's truth (docs/notes/PUBLICATION_STRATEGY_2026-11-29.md section 4,
item 1, its second family after tremor_v1): the program's foot-sensor stride method (mdfm/readouts/zupt.py, zupt-v2,
unchanged: its constants were fixed on analytic trajectories and synthetic renders in October, never here) run on
virtual foot IMUs of the catalogue's walks, scored against the body the walk was generated as.

Clips: the catalogue set's specs on a walking segment (physio.WALK_SEGMENTS but E7p, the pull test: E8, E8t, E19),
built here (scripts/render_skeleton_catalogue.py set_specs, the catalogue's own builds with their background);
a clip whose pelvis travels less than WALK_MIN_M is left out with its reason (no silent cap).

Sensor (seeded, SEED): an IMU on the instep of each foot (the midpoint of the ankle and foot joints, the ankle
joint's global rotation: the foot segment), at the body's rate (100 Hz); specific force R^T (a - g) and angular rate
from successive orientations, with the foot site's noise of reports/g2_renderer/device_noise.json (foot_L, foot_R:
per-axis sigma) and a constant gyro bias drawn from its sd, the noise of the real foot sensors of the corpus.

Truth (the body, not the specification):
- stance runs: the body's contact labels (mdfm/body/frames.py contact_labels: the ankle or foot joint within 5 cm of
  the floor and slower than its threshold), runs at least MIN_STANCE_S long; a true stride joins two consecutive
  stance runs of one foot, its length the horizontal distance of the sensor between the two runs' least-speed
  samples;
- same-instant truth of a detected stride: the sensor's horizontal displacement between the method's own m_a and m_b
  (the error is then the integration's, not the segmentation's).
Readings, per clip and pooled by group (the clip's family and grade text):
- detection: true strides found (a detected stride whose m_a lies in the first stance run and m_b in the next,
  within MATCH_TOL_S), detected strides with no true stride (spurious);
- length: the detected length against the same-instant truth (error cm, relative error percent), and against the
  matched true stride;
- straight and turning strides apart (the sensor's true heading change over the stride beyond TURN_DEG).
Outputs reports/synth/benchmark/gait_v1/: strides.csv (one row per detected stride), clips.csv (one row per clip and
foot), summary.json and summary.md.

    PYTHONDONTWRITEBYTECODE=1 USERPROFILE=... CUDA_VISIBLE_DEVICES=-1 <conda>/envs/mdfm/python.exe
        scripts/synth_gait_benchmark.py [--only SUBSTRING ...]
"""
import argparse
import csv
import datetime
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

OUT = os.path.join(ROOT, "reports", "synth", "benchmark", "gait_v1")
NOISE = os.path.join(ROOT, "reports", "g2_renderer", "device_noise.json")
SEED = 20261202                 # [cfg]
G = 9.80665                     # m/s^2
SEGMENTS = ("E8", "E8t", "E19")  # [cfg] the walking segments (physio.WALK_SEGMENTS less E7p, the pull test)
WALK_MIN_M = 1.0                # [cfg] a walk: the pelvis goes this far from its first position (the kit's rule)
MIN_STANCE_S = 0.05             # [cfg] a true stance run lasts at least this (zupt.MIN_STILL_S)
MATCH_TOL_S = 0.10              # [cfg] a detected stride's ends may lie this far outside the true stance runs
TURN_DEG = 20.0                 # [cfg] a stride whose sensor heading changes more than this is a turning stride
ANKLE = {"left": 7, "right": 8}
FOOT = {"left": 10, "right": 11}
SIDES = ("left", "right")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def foot_imu(J, Gl, side, rate, rng, noise):
    """(acc g (T-2, 3), gyro deg/s (T-2, 3), sensor position m (T-2, 3), sensor rotation (T-2, 3, 3)) of the instep
    IMU of one foot; the samples are the knots 1 .. T-2 (central differences)."""
    p = 0.5 * (J[:, ANKLE[side]] + J[:, FOOT[side]])
    a = (p[2:] - 2 * p[1:-1] + p[:-2]) * rate * rate
    R = Gl[1:-1, ANKLE[side]]
    f = a - np.array([0.0, -G, 0.0])
    acc = np.einsum("tji,tj->ti", R, f)
    dR = np.einsum("tji,tjk->tik", Gl[:-2, ANKLE[side]], Gl[2:, ANKLE[side]])     # central: knot k-1 to k+1
    w = 0.5 * np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], -1)
    w = w * rate / 2.0
    acc = acc + rng.normal(0.0, 1.0, acc.shape) * np.asarray(noise["acc_sigma_g"]) * G
    gyro = np.degrees(w) + (rng.normal(0.0, 1.0, w.shape) * np.asarray(noise["gyro_sigma_dps"])
                            + rng.normal(0.0, 1.0, 3) * np.asarray(noise["gyro_bias_sd_dps"]))
    return acc / G, gyro, p[1:-1], R


def runs_of(mask, rate, min_s=MIN_STANCE_S):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    m = max(1, int(round(min_s * rate)))
    return [(int(a), int(b)) for a, b in zip(s, e) if b - a >= m]


def heading_change_deg(R, i, j):
    """The heading change about the vertical (+y) of a rotation track between samples i and j (degrees)."""
    Rr = R[j] @ R[i].T
    return float(math.degrees(math.atan2(Rr[0, 2], Rr[2, 2])))


def true_strides(pos, contact, rate):
    """[{'a', 'b' (least-speed samples), 'run_a', 'run_b', 'length_m'}] of one foot from its stance runs."""
    sp = np.zeros(len(pos))
    sp[1:-1] = np.linalg.norm(pos[2:] - pos[:-2], axis=1) * rate / 2.0
    runs = runs_of(contact, rate)
    mids = [r[0] + int(np.argmin(sp[r[0]:r[1]])) for r in runs]
    out = []
    for (ra, rb), (ma, mb) in zip(zip(runs[:-1], runs[1:]), zip(mids[:-1], mids[1:])):
        d = pos[mb] - pos[ma]
        out.append({"a": ma, "b": mb, "run_a": ra, "run_b": rb, "length_m": float(math.hypot(d[0], d[2]))})
    return out, runs


def group_of(spec):
    """The benchmark's group of a clip: its family and grade text (the catalogue's own words)."""
    return f"{spec.family}: {spec.grade_text}"


def score_foot(zs, truth, pos, R, rate):
    """(stride rows, foot counts) of one foot."""
    tol = int(round(MATCH_TOL_S * rate))
    used, rows = set(), []
    for z in zs:
        ma, mb = z["m_a"], z["m_b"]
        d = pos[mb] - pos[ma]
        same = float(math.hypot(d[0], d[2]))
        match = None
        for i, t in enumerate(truth):
            if i in used:
                continue
            if t["run_a"][0] - tol <= ma < t["run_a"][1] + tol and t["run_b"][0] - tol <= mb < t["run_b"][1] + tol:
                match = i
                break
        if match is not None:
            used.add(match)
        turn = heading_change_deg(R, ma, mb)
        rows.append({"t_a_s": round(ma / rate, 3), "t_b_s": round(mb / rate, 3),
                     "zupt_m": round(z["length_m"], 4), "same_instant_true_m": round(same, 4),
                     "error_cm": round(100.0 * (z["length_m"] - same), 2),
                     "relative_error_pct": round(100.0 * (z["length_m"] - same) / same, 2) if same > 0.05 else None,
                     "matched": match is not None,
                     "matched_true_m": round(truth[match]["length_m"], 4) if match is not None else None,
                     "true_turn_deg": round(turn, 1), "turning": abs(turn) > TURN_DEG,
                     "v_end_m_s": round(z["v_end_m_s"], 4)})
    return rows, {"true_strides": len(truth), "found": len(used), "detected": len(zs),
                  "spurious": sum(not r["matched"] for r in rows)}


def _q(v, q):
    return round(float(np.quantile(v, q)), 3) if len(v) else None


def pooled(rows):
    st = [r for r in rows if not r["turning"]]
    tu = [r for r in rows if r["turning"]]

    def block(rs):
        e = [abs(r["error_cm"]) for r in rs]
        rel = [abs(r["relative_error_pct"]) for r in rs if r["relative_error_pct"] is not None]
        sg = [r["error_cm"] for r in rs]
        return {"n": len(rs), "abs_error_cm_median": _q(e, 0.5), "abs_error_cm_q90": _q(e, 0.9),
                "signed_error_cm_median": _q(sg, 0.5), "abs_relative_error_pct_median": _q(rel, 0.5),
                "abs_relative_error_pct_q90": _q(rel, 0.9)}
    return {"straight": block(st), "turning": block(tu)}


def git_head():
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def md(meta, overall, groups, left_out):
    L = ["# Gait measurement benchmark on the synthetic patient's truth (version 1)", "",
         f"SYNTHETIC clips, no person. scripts/synth_gait_benchmark.py at {meta['git_head']} (SHA-256 "
         f"{meta['script_sha256'][:12]}), synth code {meta['synth_code_sha256'][:12]}, seed {SEED}; method "
         f"{meta['method']}; {meta['clips_read']} walks read, {len(left_out)} left out (listed in summary.json).", "",
         "Truth: the body each walk was generated as. A true stride joins two stance runs of one foot (the body's "
         "contact labels); a detected stride is scored against the sensor's own displacement between its two "
         "instants (same-instant truth). Sensor: an instep IMU per foot at 100 Hz with the noise of the corpus's real "
         "foot sensors (reports/g2_renderer/device_noise.json).", "",
         "## Overall", "",
         f"- true strides {overall['true_strides']}, found {overall['found']} "
         f"({overall['found_share']}), detected {overall['detected']}, spurious {overall['spurious']}",
         f"- straight strides: {overall['length']['straight']}",
         f"- turning strides: {overall['length']['turning']}", "",
         "## By group (family: grade text)", "",
         "| group | walks | true strides | found | spurious | straight n | abs error cm, median (q90) | signed cm "
         "median | abs relative error %, median (q90) |", "|---|---|---|---|---|---|---|---|---|"]
    for g, v in sorted(groups.items()):
        s = v["length"]["straight"]
        L.append(f"| {g} | {v['walks']} | {v['true_strides']} | {v['found']} ({v['found_share']}) | {v['spurious']} | "
                 f"{s['n']} | {s['abs_error_cm_median']} ({s['abs_error_cm_q90']}) | {s['signed_error_cm_median']} | "
                 f"{s['abs_relative_error_pct_median']} ({s['abs_relative_error_pct_q90']}) |")
    if left_out:
        L += ["", "## Left out", ""] + [f"- {c}: {w}" for c, w in sorted(left_out.items())]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", default=None, help="clip id substrings")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    import torch
    torch.set_num_threads(4)
    from mdfm.readouts import zupt as Z
    R = _load("render_skeleton_catalogue_for_gait_bench", "scripts/render_skeleton_catalogue.py")
    all_specs = R.set_specs("catalogue", list(R.DEFAULT_MODULES))
    specs = [s for s in all_specs if s.segment in SEGMENTS]
    if a.only:
        specs = [s for s in specs if any(o in s.clip_id for o in a.only)]
    state = R.CodeState(all_specs, [])
    with open(NOISE, encoding="utf-8") as f:
        noise = {s["site"]: s for s in json.load(f)["per_site"]}
    stride_rows, clip_rows, left_out, t0 = [], [], {}, time.time()
    for k, s in enumerate(specs):
        try:
            body, truth = s.build()
        except Exception as e:                       # a clip the catalogue itself refuses: listed, never hidden
            left_out[s.clip_id] = f"its build fails: {type(e).__name__}: {str(e)[:160]}"
            print(f"{s.clip_id}: left out ({left_out[s.clip_id]})", flush=True)
            continue
        J, Gl = (x.detach().cpu().numpy() for x in body.fk())
        rate = float(body.rate)
        pel = J[:, 0, [0, 2]]
        travel = float(np.max(np.linalg.norm(pel - pel[0], axis=1)))
        if travel < WALK_MIN_M:
            left_out[s.clip_id] = f"the pelvis travels {travel:.2f} m, under {WALK_MIN_M} m: not a walk"
            print(f"{s.clip_id}: left out ({left_out[s.clip_id]})", flush=True)
            continue
        contact = body.contact.detach().cpu().numpy().astype(bool)[1:-1]
        rng = np.random.default_rng([SEED, k])
        line = []
        for i, side in enumerate(SIDES):
            acc, gyro, pos, Rs = foot_imu(J, Gl, side, rate, rng, noise["foot_L" if side == "left" else "foot_R"])
            truth_s, runs = true_strides(pos, contact[:, i], rate)
            zs = Z.strides(acc, gyro, rate)
            rows, cnt = score_foot(zs, truth_s, pos, Rs, rate)
            base = {"clip_id": s.clip_id, "side": side, "group": group_of(s), "family": s.family,
                    "grade_text": s.grade_text}
            stride_rows += [{**base, **r} for r in rows]
            clip_rows.append({**base, **cnt, "stance_runs": len(runs), "travel_m": round(travel, 2)})
            line.append(f"{side} {cnt['found']}/{cnt['true_strides']} found, {cnt['spurious']} spurious")
        print(f"{s.clip_id}: " + "; ".join(line) + f" ({time.time() - t0:.0f} s)", flush=True)

    def counts(cr):
        t, fnd = sum(c["true_strides"] for c in cr), sum(c["found"] for c in cr)
        return {"true_strides": t, "found": fnd, "found_share": round(fnd / t, 4) if t else None,
                "detected": sum(c["detected"] for c in cr), "spurious": sum(c["spurious"] for c in cr)}
    overall = {**counts(clip_rows), "length": pooled(stride_rows)}
    groups = {}
    for g in sorted({c["group"] for c in clip_rows}):
        cr = [c for c in clip_rows if c["group"] == g]
        groups[g] = {"walks": len({c["clip_id"] for c in cr}), **counts(cr),
                     "length": pooled([r for r in stride_rows if r["group"] == g])}
    with open(os.path.abspath(__file__), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    meta = {"label": "SYNTHETIC (no person)", "script": "scripts/synth_gait_benchmark.py", "script_sha256": sha,
            "git_head": git_head(), "synth_code_sha256": state.synth, "method": Z.VERSION,
            "method_constants": Z.CONSTANTS,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "clips_read": len({c["clip_id"] for c in clip_rows}),
            "config": {"seed": SEED, "segments": SEGMENTS, "walk_min_m": WALK_MIN_M, "min_stance_s": MIN_STANCE_S,
                       "match_tol_s": MATCH_TOL_S, "turn_deg": TURN_DEG,
                       "noise": "reports/g2_renderer/device_noise.json foot_L, foot_R"}}
    os.makedirs(a.out, exist_ok=True)
    for name, rows in (("strides.csv", stride_rows), ("clips.csv", clip_rows)):
        cols = list(rows[0]) if rows else ["clip_id"]
        with open(os.path.join(a.out, name), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, cols, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({**meta, "overall": overall, "groups": groups, "left_out": left_out}, f, indent=1)
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(md(meta, overall, groups, left_out))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
