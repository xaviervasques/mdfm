"""Tremor measurement benchmark on the synthetic patient's truth (docs/notes/PUBLICATION_STRATEGY_2026-11-29.md section 4,
item 1): standard estimators of tremor frequency, amplitude and MDS-UPDRS amplitude grade, run on virtual sensors of
the catalogue's arm tremor clips, scored against the truth each clip was generated from.

Clips: the catalogue set's tremor_* clips (scripts/render_skeleton_catalogue.py set_specs), read arm by arm
(limbs_of: the 'tremor' operator's one side, the 'tremor_catalogue' operator's limbs, a level 0's two arms; an arm
without tremor is a negative control); a clip whose drives lie beyond the arm, or of another operator,
is listed as left out with its reason (no silent cap). Truth: the limb's frequency_hz, its fingertip peak-to-peak
chord (the 'tremor' operator's readback of the tip that moves most on the skinned mesh; the 'tremor_catalogue'
operator's chord at its read point at the full envelope) and the MDS-UPDRS amplitude grade of that chord.

Sensors (all seeded, SEED):
- watch: a wrist-worn IMU on the distal forearm (the elbow joint's global rotation, the wrist joint's position), at
  the body's rate (100 Hz); accelerometer R^T (a - g) and gyroscope from successive orientations, with the wrist
  site's noise of reports/g2_renderer/device_noise.json (per-axis sigma) and a constant gyro bias drawn from its sd;
- hand: the same on the back of the hand (the wrist joint's global rotation);
- video: the read fingertip's keypoint (the catalogue data file's thumb or index tip, 30 frames per second; the
  index tip where the truth reads another finger), with
  isotropic 3D noise KEYPOINT_SD_MM (0, 3 and 6 mm).
Estimators (the usual ones, none tuned on the truth):
- frequency: the peak of a Welch spectrum (scipy.signal.welch, WELCH_S segments) of the first principal component in
  BAND_HZ (gyroscope for the IMUs, displacement for the video);
- presence: the peak's power over the band's median power at least SNR_MIN, and the amplitude at least
  PRESENT_MIN_CM; otherwise grade 0;
- amplitude: the signal band-passed at the peak (PASS_HALF_HZ either side, zero phase), its Hilbert envelope, the
  peak-to-peak taken as twice the median envelope where the envelope is above half its 99th percentile;
  video: that pp in cm; IMU gyro: the integrated angle's pp times a lever arm LEVER_M (a population hand length,
  the usual assumption) in cm; IMU accelerometer: the displacement pp a / (2 pi f)^2 in cm (gravity left in, as a
  naive reading does);
- grade: the MDS-UPDRS amplitude bands of items 3.15 to 3.17 (GRADE_BANDS_CM) on the estimated cm.
Outputs reports/synth/benchmark/tremor_v1/: clips.csv (one row per clip and estimator), summary.json and summary.md
(frequency error, amplitude ratio, grade accuracy and confusion, overall and by tremor condition).

    PYTHONDONTWRITEBYTECODE=1 USERPROFILE=... <conda>/envs/mdfm/python.exe
        scripts/synth_tremor_benchmark.py [--only SUBSTRING ...]
"""
import argparse
import csv
import datetime
import gzip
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
from scipy import signal  # noqa: E402

OUT = os.path.join(ROOT, "reports", "synth", "benchmark", "tremor_v1")
DATA_FROM = "<store>/synth_viewer/catalogue_open"     # the catalogue's data files (the video channel's keypoints)
NOISE = os.path.join(ROOT, "reports", "g2_renderer", "device_noise.json")
SEED = 20261129                 # [cfg]
G = 9.80665                     # m/s^2
BAND_HZ = (2.5, 14.0)           # [cfg] the tremor band searched (below the 15 Hz Nyquist of a 30 fps video)
WELCH_S = 4.0                   # [cfg] Welch segment length (s)
PASS_HALF_HZ = 1.5              # [cfg] the band-pass half width about the peak
SNR_MIN = 10.0                  # [cfg] peak power over the band's median power, for a tremor to be present
PRESENT_MIN_CM = 0.1            # [cfg] and an amplitude at least this
LEVER_M = 0.19                  # [assumption] wrist to fingertip, an adult hand length
KEYPOINT_SD_MM = (0.0, 3.0, 6.0)   # [cfg] the video keypoint's 3D noise
GRADE_BANDS_CM = (1.0, 3.0, 10.0)  # MDS-UPDRS 3.15 to 3.17: grade 1 below 1 cm, 2 below 3, 3 below 10, 4 at 10 or more
WRIST = {"left": 20, "right": 21}
ELBOW = {"left": 18, "right": 19}
ARM = {"left": {13, 16, 18, 20}, "right": {14, 17, 19, 21}}   # collar, shoulder, elbow, wrist


def grade_of_cm(cm, present=True):
    if not present or cm is None:
        return 0
    return 1 + sum(cm >= b for b in GRADE_BANDS_CM)


def pc1(x):
    x = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    return x @ vt[0]


def spectrum_peak(x, fs):
    f, p = signal.welch(x, fs=fs, nperseg=min(len(x), int(WELCH_S * fs)))
    band = (f >= BAND_HZ[0]) & (f <= BAND_HZ[1])
    if not band.any():
        return None, 0.0
    i = int(np.argmax(np.where(band, p, -np.inf)))
    return float(f[i]), float(p[i] / max(np.median(p[band]), 1e-30))


def envelope_pp(x, fs, f0):
    lo, hi = max(0.5, f0 - PASS_HALF_HZ), min(0.45 * fs, f0 + PASS_HALF_HZ)
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, x)
    env = np.abs(signal.hilbert(y))
    on = env >= 0.5 * np.percentile(env, 99)
    return float(2.0 * np.median(env[on])) if on.any() else 0.0


def read(x, fs, to_cm):
    """(frequency Hz or None, present, amplitude cm or None) of one 1-D signal; to_cm(pp, f) converts its pp."""
    f0, snr = spectrum_peak(x, fs)
    if f0 is None:
        return None, False, None
    cm = to_cm(envelope_pp(x, fs, f0), f0)
    present = snr >= SNR_MIN and cm >= PRESENT_MIN_CM
    return f0, present, cm


def imu_signals(J, Gl, seg, joint, rate, rng, noise):
    """(acc (T-2, 3) m/s^2, gyro (T-2, 3) rad/s) of a sensor on segment `seg` (global rotation index) at the position
    of `joint`, with the wrist site's noise."""
    p = J[:, joint]
    a = (p[2:] - 2 * p[1:-1] + p[:-2]) * rate * rate
    R = Gl[1:-1, seg]
    f = a - np.array([0.0, -G, 0.0])
    acc = np.einsum("tji,tj->ti", R, f)
    dR = np.einsum("tji,tjk->tik", Gl[1:-1, seg], Gl[2:, seg])
    w = 0.5 * np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], -1) * rate
    acc = acc + rng.normal(0.0, 1.0, acc.shape) * np.asarray(noise["acc_sigma_g"]) * G
    gyro = w + np.radians(rng.normal(0.0, 1.0, w.shape) * np.asarray(noise["gyro_sigma_dps"])
                          + rng.normal(0.0, 1.0, 3) * np.asarray(noise["gyro_bias_sd_dps"]))
    return acc, gyro


def gyro_to_cm(pp_rad_s, f0):
    return pp_rad_s / (2 * math.pi * f0) * LEVER_M * 100.0          # angle pp (rad) times the lever, cm


def acc_to_cm(pp_m_s2, f0):
    return pp_m_s2 / (2 * math.pi * f0) ** 2 * 100.0


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def keypoint(clip, tip_name, side):
    p = f"{DATA_FROM}/data/SYNTHETIC_{clip}_skeleton.json.gz"
    if not os.path.exists(p):
        return None, None
    with gzip.open(p, "rb") as f:
        d = json.loads(f.read().decode("utf-8"))
    s = d["skeleton"]
    names = s["names"]
    nm = f"{side}_{tip_name}_tip"
    if nm not in names:
        nm = f"{side}_index_tip"
    a = np.asarray(s["positions_mm_delta"], dtype=np.float64).reshape(s["n_frames"], s["n_points"], 3)
    return np.cumsum(a, axis=0)[:, names.index(nm)] / 10.0, float(s["fps"])   # cm


def _negative(side, truth, condition=""):
    """An arm without tremor in the truth: the negative control (pp 0, grade 0)."""
    return {"side": side, "frequency_hz": None, "pp_cm": 0.0, "tip": "index", "grade_cm": 0, "condition": condition,
            "tremor_type": "", "clip_grade": truth.get("grade"), "scale": truth.get("scale"), "role": "negative"}


def limbs_of(truth):
    """([limb truth], None) of a clip's arms, or (None, reason). Three truth layouts:
    - 'tremor' (mdfm/synth/tremors.py): one side, frequency_hz, readings.fingertips (the read tip's pp_cm_max) and
      grade_of_cm; a grade 0 of the series (cm_pp 0) is a negative; the other arm is a negative;
    - 'tremor_catalogue' (mdfm/synth/tremor_catalogue): params.limbs per side, each with frequency_hz, cm_pp (the
      chord at the full envelope, at the module's read point) and its drives; a side without a limb is a negative;
    - 'none' (a series' level 0): both arms negative.
    A limb whose driven joints lie outside its arm (collar to wrist) is left out with the clip."""
    op = truth.get("operator")
    p = truth.get("params") or {}
    if op == "none":
        return [_negative(s, truth) for s in WRIST], None
    if op == "tremor":
        side = p.get("side")
        if side not in WRIST:
            return None, f"side {side!r} (not one arm)"
        fp = ((p.get("readings") or {}).get("fingertips") or {})
        if "pp_cm_max" not in fp and p.get("cm_pp") == 0.0 and not p.get("share"):
            return [_negative(s, truth, p.get("condition") or "") for s in WRIST], None
        if p.get("frequency_hz") is None or "pp_cm_max" not in fp:
            return None, "no frequency or fingertip reading in the truth"
        if not set(p.get("joints") or []) <= ARM[side]:
            return None, f"driven joints {p.get('joints')} beyond the arm"
        lim = {"side": side, "frequency_hz": float(p["frequency_hz"]), "pp_cm": float(fp["pp_cm_max"]),
               "tip": fp.get("tip") or "index",
               "grade_cm": int(p["grade_of_cm"]) if p.get("grade_of_cm") is not None else
               grade_of_cm(fp["pp_cm_max"], fp["pp_cm_max"] > 0),
               "condition": p.get("condition") or p.get("driver") or "", "tremor_type": p.get("tremor_type") or "",
               "clip_grade": truth.get("grade"), "scale": truth.get("scale"), "role": "tremor"}
        other = "right" if side == "left" else "left"
        return [lim, _negative(other, truth, lim["condition"])], None
    if op == "tremor_catalogue":
        limbs = p.get("limbs") or {}
        if not limbs and (p.get("side") or p.get("frequency_hz") is not None):
            return None, (f"{p.get('symptom')}: a finger tremor without a limb chord in its truth (version 1 reads "
                          "limbs only)")
        out = []
        for side in WRIST:
            L = limbs.get(side)
            if not L:
                out.append(_negative(side, truth, p.get("condition") or ""))
                continue
            joints = {d["joint"] for d in L.get("drives") or []}
            if not joints <= ARM[side]:
                return None, f"{side} drives joints {sorted(joints)} beyond the arm"
            cm = float(L.get("cm_pp") or 0.0)
            if L.get("frequency_hz") is None:
                return None, f"{side} limb without a frequency"
            out.append({"side": side, "frequency_hz": float(L["frequency_hz"]), "pp_cm": cm, "tip": "index",
                        "grade_cm": grade_of_cm(cm, cm > 0), "condition": p.get("condition") or "",
                        "tremor_type": p.get("tremor_type") or "", "clip_grade": truth.get("grade"),
                        "scale": truth.get("scale"), "role": "tremor" if cm > 0 else "negative"})
        return out, None
    return None, f"operator {op!r}, not an arm tremor truth"


def summarise(rows):
    by = {}
    for r in rows:
        by.setdefault(r["estimator"], []).append(r)
    out = {}
    for est, rs in sorted(by.items()):
        sym = [r for r in rs if r["true_grade_cm"] > 0]
        fe = [abs(r["frequency_hz"] - r["true_frequency_hz"]) for r in sym if r["frequency_hz"] is not None]
        ratio = [r["pp_cm"] / r["true_pp_cm"] for r in sym if r["pp_cm"] is not None and r["true_pp_cm"] > 0]
        g_ok = [r["grade"] == r["true_grade_cm"] for r in rs]
        conf = {}
        for r in rs:
            conf.setdefault(str(r["true_grade_cm"]), {}).setdefault(str(r["grade"]), 0)
            conf[str(r["true_grade_cm"])][str(r["grade"])] += 1
        out[est] = {"clips": len(rs), "with_tremor": len(sym),
                    "frequency_abs_error_hz": {"n": len(fe), "median": _q(fe, 0.5), "q90": _q(fe, 0.9),
                                               "within_0p5": sum(e <= 0.5 for e in fe)},
                    "amplitude_ratio": {"n": len(ratio), "median": _q(ratio, 0.5), "q10": _q(ratio, 0.1),
                                        "q90": _q(ratio, 0.9)},
                    "grade_exact": {"k": sum(g_ok), "n": len(g_ok),
                                    "share": round(sum(g_ok) / len(g_ok), 4) if g_ok else None},
                    "grade_within_one": sum(abs(r["grade"] - r["true_grade_cm"]) <= 1 for r in rs),
                    "detected_at_grade0": sum(r["grade"] > 0 for r in rs if r["true_grade_cm"] == 0),
                    "grade0_clips": sum(r["true_grade_cm"] == 0 for r in rs),
                    "confusion_true_by_estimated": conf,
                    "by_condition": {c: {"n": len(v), "grade_exact": sum(r["grade"] == r["true_grade_cm"] for r in v),
                                         "amplitude_ratio_median": _q([r["pp_cm"] / r["true_pp_cm"] for r in v
                                                                       if r["pp_cm"] is not None
                                                                       and r["true_pp_cm"] > 0], 0.5)}
                                     for c, v in sorted(_group(rs, "condition").items())}}
    return out


def _group(rs, k):
    g = {}
    for r in rs:
        g.setdefault(r[k] or "(none)", []).append(r)
    return g


def _q(v, q):
    return round(float(np.quantile(v, q)), 4) if len(v) else None


def git_head():
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def md(summary, meta, left_out):
    L = ["# Tremor measurement benchmark on the synthetic patient's truth (version 1)", "",
         f"SYNTHETIC clips, no person. scripts/synth_tremor_benchmark.py at {meta['git_head']} (SHA-256 "
         f"{meta['script_sha256'][:12]}), synth code {meta['synth_code_sha256'][:12]}, seed {SEED}; "
         f"{meta['clips_read']} tremor clips read ({meta['limbs_read']} arms), {len(left_out)} left out (listed in summary.json).",
         "", "Truth: the generating module's frequency and fingertip peak-to-peak chord (its own readback), and the "
         "MDS-UPDRS amplitude grade of that chord. Estimators: Welch peak, band-passed Hilbert envelope; IMU noise of "
         f"the real wrist sensors (reports/g2_renderer/device_noise.json); the gyroscope's angle times a {LEVER_M} m "
         "lever; the accelerometer's displacement with gravity left in.", "",
         "| estimator | arms (with tremor) | frequency error, median (q90) Hz | within 0.5 Hz | amplitude ratio, median "
         "[q10, q90] | grade exact | within one | arms without tremor called tremor |", "|---|---|---|---|---|---|---|---|"]
    for est, s in summary.items():
        fe, ar, ge = s["frequency_abs_error_hz"], s["amplitude_ratio"], s["grade_exact"]
        L.append(f"| {est} | {s['clips']} ({s['with_tremor']}) | {fe['median']} ({fe['q90']}) | {fe['within_0p5']} of "
                 f"{fe['n']} | {ar['median']} [{ar['q10']}, {ar['q90']}] | {ge['k']} of {ge['n']} ({ge['share']}) | "
                 f"{s['grade_within_one']} | {s['detected_at_grade0']} of {s['grade0_clips']} |")
    L += ["", "## Grade exact by tremor condition", "", "| estimator | condition | clips | grade exact | amplitude ratio "
          "median |", "|---|---|---|---|---|"]
    for est, s in summary.items():
        for c, v in s["by_condition"].items():
            L.append(f"| {est} | {c} | {v['n']} | {v['grade_exact']} | {v['amplitude_ratio_median']} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", default=None, help="clip id substrings")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    import torch
    torch.set_num_threads(4)
    R = _load("render_skeleton_catalogue_for_bench", "scripts/render_skeleton_catalogue.py")
    specs = [s for s in R.set_specs("catalogue", list(R.DEFAULT_MODULES)) if s.clip_id.startswith("tremor_")]
    if a.only:
        specs = [s for s in specs if any(o in s.clip_id for o in a.only)]
    state = R.CodeState(R.set_specs("catalogue", list(R.DEFAULT_MODULES)), [])
    with open(NOISE, encoding="utf-8") as f:
        noise = {s["site"]: s for s in json.load(f)["per_site"]}
    rows, left_out, t0 = [], {}, time.time()
    for k, s in enumerate(specs):
        body, truth = s.build()
        limbs, why = limbs_of(truth)
        if limbs is None:
            left_out[s.clip_id] = why
            print(f"{s.clip_id}: left out ({why})", flush=True)
            continue
        rng = np.random.default_rng([SEED, k])
        J, Gl = (x.detach().cpu().numpy() for x in body.fk())
        rate = float(body.rate)
        for tr in limbs:
            side = tr["side"]
            site = noise["wrist_L" if side == "left" else "wrist_R"]
            base = {"clip_id": s.clip_id, "side": side, "role": tr["role"], "condition": tr["condition"],
                    "tremor_type": tr["tremor_type"], "true_frequency_hz": tr["frequency_hz"],
                    "true_pp_cm": round(tr["pp_cm"], 4), "true_grade_cm": tr["grade_cm"],
                    "clip_grade": tr["clip_grade"], "scale": tr["scale"]}

            def add(est, f0, present, cm, base=base):
                rows.append({**base, "estimator": est, "frequency_hz": None if f0 is None else round(f0, 3),
                             "present": bool(present), "pp_cm": None if cm is None else round(cm, 4),
                             "grade": grade_of_cm(cm, present)})
            for name, seg in (("watch", ELBOW[side]), ("hand", WRIST[side])):
                acc, gyro = imu_signals(J, Gl, seg, WRIST[side], rate, rng, site)
                add(f"{name}_gyro", *read(pc1(gyro), rate, gyro_to_cm))
                add(f"{name}_acc", *read(pc1(acc), rate, acc_to_cm))
            kp, fps = keypoint(s.clip_id, tr["tip"], side)
            if kp is not None:
                for sd in KEYPOINT_SD_MM:
                    x = kp + rng.normal(0.0, sd / 10.0, kp.shape)
                    add(f"video_{sd:g}mm", *read(pc1(x), fps, lambda pp, f0: pp))
        print(f"{s.clip_id}: " + "; ".join(f"{t['side']} grade {t['grade_cm']} {t['pp_cm']:.2f} cm" for t in limbs)
              + f" ({time.time() - t0:.0f} s)", flush=True)
    summary = summarise(rows)
    with open(os.path.abspath(__file__), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    meta = {"label": "SYNTHETIC (no person)", "script": "scripts/synth_tremor_benchmark.py", "script_sha256": sha,
            "git_head": git_head(), "synth_code_sha256": state.synth, "data_from": DATA_FROM,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "clips_read": len({r["clip_id"] for r in rows}), "limbs_read": len({(r["clip_id"], r["side"]) for r in rows}), "config": {
                "seed": SEED, "band_hz": BAND_HZ, "welch_s": WELCH_S, "pass_half_hz": PASS_HALF_HZ, "snr_min": SNR_MIN,
                "present_min_cm": PRESENT_MIN_CM, "lever_m": LEVER_M, "keypoint_sd_mm": KEYPOINT_SD_MM,
                "grade_bands_cm": GRADE_BANDS_CM, "noise": "reports/g2_renderer/device_noise.json wrist_L, wrist_R"}}
    os.makedirs(a.out, exist_ok=True)
    cols = ["clip_id", "side", "role", "estimator", "condition", "tremor_type", "scale", "clip_grade", "true_frequency_hz",
            "frequency_hz", "true_pp_cm", "pp_cm", "true_grade_cm", "grade", "present"]
    with open(os.path.join(a.out, "clips.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({**meta, "summary": summary, "left_out": left_out}, f, indent=1)
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(md(summary, meta, left_out))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
